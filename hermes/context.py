"""Keep the conversation within the model's context window.

Measuring
---------
Everything is measured in tokens. ``ContextManager.estimate`` approximates
the size of the next request from its character count. After every model
call the estimate is calibrated against the token count the provider
reported, so it adapts to the model's tokenizer and to hidden overhead such
as replayed thinking blocks.

The *budget* is the size Hermes tries to stay under: by default 70% of the
model's context window, capped at 200,000 tokens (see ``llm/limits.py``).

Two stages
----------
1. **Trimming.** Old tool results (file contents, command output) are
   usually most of the history and are rarely needed again word for word.
   When the estimate is over budget, the oldest large results are replaced
   by a one-line note until the estimate is down to 75% of the budget. The
   margin means trimming happens in occasional batches rather than on every
   request, which matters because each edit resets the provider's prompt
   cache from that point on. Trimming keeps every message in place, so it
   is safe at any point, including between the steps of a tool loop.
2. **Summarising.** If trimming is not enough, the oldest whole turns are
   replaced by a model-written summary. This runs at the start of a turn,
   and in the middle of one only when the request would otherwise not fit
   in the window. The cut is always placed on a user message, so a tool
   call is never separated from its result.

Failures are never fatal. If the summary request fails, the conversation
continues with trimming only, and a warning is reported.

Thinking blocks
---------------
Claude's thinking blocks (kept under ``_provider_content``) are bound to
everything that came before them. Removing a trailing run of them is
allowed, but editing a message in front of one is not. So after an edit,
the blocks of every later message are dropped and those messages are sent
in the plain internal format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .llm.base import LLMClient, Message, Usage
from .llm.limits import context_window_for, default_budget

SUMMARY_KIND = "context_summary"
TRIMMED_KIND = "trimmed_tool_result"

# Code and JSON average about 3-4 characters per token; the lower figure
# errs towards overestimating. Calibration corrects it at runtime.
CHARS_PER_TOKEN = 3.5
MESSAGE_OVERHEAD = 4  # tokens of role and formatting per message

TRIM_TARGET = 0.75  # trim down to this share of the budget
HARD_LIMIT = 0.9  # share of the window at which a mid-turn summary is forced
KEEP_RECENT_SHARE = 0.3  # share of the budget kept word for word when summarising
KEEP_RECENT_TOOL_RESULTS = 3  # the newest results are never trimmed proactively
MIN_TRIM_CHARS = 500  # smaller results are not worth trimming
SUMMARY_SNIPPET_CHARS = 1_500  # tool output and arguments are clipped to this for the summariser
MAX_SUMMARY_CHUNK_CHARS = 100_000  # the summariser reads long histories in chunks of this size

_SUMMARIZER_SYSTEM = (
    "You write precise, compact summaries of conversations with a coding assistant."
)

_SUMMARIZER_PROMPT = """\
Summarize the earlier part of a conversation between a user and a coding
assistant. The summary replaces these messages, so it is the only record of
them. Preserve:

- the user's goals, preferences and instructions;
- decisions that were made, and why;
- files that were created or changed, and the project structure;
- important technical details (names, commands, versions, errors);
- problems that came up and how they were resolved;
- unfinished tasks and agreed next steps.

Leave out small talk, repetition, raw tool output and dead ends. Tool
output below is shortened; describe what it showed instead of copying it.

Write structured Markdown, at most about {words} words. If a previous
summary is given, merge it with the new messages into one summary.

PREVIOUS SUMMARY:

{previous}

CONVERSATION TO SUMMARIZE:

{conversation}
"""


# --- message helpers -------------------------------------------------------


def is_summary(message: Message) -> bool:
    meta = message.get("_meta")
    return isinstance(meta, dict) and meta.get("kind") == SUMMARY_KIND


def is_trimmed(message: Message) -> bool:
    meta = message.get("_meta")
    return isinstance(meta, dict) and meta.get("kind") == TRIMMED_KIND


def message_chars(message: Message) -> int:
    """Characters of a message that the provider will see."""
    size = len(str(message.get("content") or ""))
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        size += len(str(function.get("name", ""))) + len(str(function.get("arguments", "")))
    return size


def heuristic_tokens(messages: list[Message], tools: list[dict[str, Any]] | None = None) -> int:
    """Uncalibrated token estimate for a request."""
    chars = sum(message_chars(message) for message in messages)
    if tools:
        chars += len(json.dumps(tools))
    return int(chars / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD * len(messages)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n[... {len(text) - limit:,} more characters]"


def render_for_summary(message: Message) -> str:
    """Render one message as text for the summariser, with long parts clipped."""
    role = str(message.get("role", "unknown")).upper()
    content = str(message.get("content") or "")
    parts: list[str] = []
    if role == "TOOL":
        name = message.get("name") or "tool"
        parts.append(f"TOOL RESULT ({name}):\n{_clip(content, SUMMARY_SNIPPET_CHARS)}")
    elif content:
        parts.append(f"{role}:\n{content}")
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = _clip(str(function.get("arguments")), SUMMARY_SNIPPET_CHARS)
        parts.append(f"ASSISTANT TOOL CALL: {function.get('name')}\nArguments: {arguments}")
    return "\n\n".join(parts)


def messages_to_text(messages: list[Message]) -> str:
    return "\n\n".join(text for text in map(render_for_summary, messages) if text)


def find_cut(messages: list[Message], start: int, keep_tokens: int) -> int:
    """Return the index of the first message to keep, or ``start`` for no cut.

    The cut is placed on the earliest user message after ``start`` whose
    tail fits in ``keep_tokens``. If even the newest turn is larger than
    that, the cut keeps just the newest turn.
    """
    users = [i for i in range(start + 1, len(messages)) if messages[i].get("role") == "user"]
    if not users:
        return start
    tail_tokens = [0] * (len(messages) + 1)
    for index in range(len(messages) - 1, -1, -1):
        tail_tokens[index] = tail_tokens[index + 1] + heuristic_tokens([messages[index]])
    for index in users:
        if tail_tokens[index] <= keep_tokens:
            return index
    return users[-1]


def trimmed_result(message: Message) -> Message:
    """A copy of a tool result with its content replaced by a short note."""
    name = message.get("name") or "tool"
    size = len(str(message.get("content") or ""))
    trimmed = {key: value for key, value in message.items() if key != "content"}
    trimmed["content"] = (
        f"[Earlier {name} output removed to save context ({size:,} characters). "
        "Run the tool again if you need it.]"
    )
    trimmed["_meta"] = {"kind": TRIMMED_KIND, "chars": size}
    return trimmed


def drop_thinking_after(messages: list[Message], index: int) -> list[Message]:
    """Drop replayable provider blocks from every message after ``index``."""
    return [
        message if position <= index else _without_provider_content(message)
        for position, message in enumerate(messages)
    ]


def _without_provider_content(message: Message) -> Message:
    if "_provider_content" not in message:
        return message
    return {key: value for key, value in message.items() if key != "_provider_content"}


def clip_summary(text: str, limit: int) -> str:
    """Shorten an over-long summary at a line or word boundary."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = text.rfind(" ", 0, limit)
    if cut <= 0:
        cut = limit
    return text[:cut].rstrip() + "\n\n[Summary shortened.]"


def summary_message(summary: str) -> dict[str, Any]:
    return {
        "role": "system",
        "content": (
            "The following summary is derived from earlier parts of this "
            "conversation. Use it as background information, but give "
            "priority to newer messages.\n\n"
            f"--- CONTEXT SUMMARY ---\n{summary}\n--- END CONTEXT SUMMARY ---"
        ),
        "_meta": {"kind": SUMMARY_KIND, "text": summary},
    }


# --- the manager -----------------------------------------------------------


@dataclass
class ContextChange:
    """The outcome of one attempt to shorten the conversation."""

    messages: list[Message]
    tokens_before: int
    tokens_after: int
    trimmed: int = 0
    summarized: int = 0
    usage: Usage = field(default_factory=Usage)  # tokens spent on summaries
    warning: str | None = None

    @property
    def changed(self) -> bool:
        return bool(self.trimmed or self.summarized)


@dataclass
class ContextManager:
    llm: LLMClient
    context_window: int | None = None  # overrides the model lookup
    context_budget: int | None = None  # overrides the default budget
    max_summary_chars: int = 12_000
    keep_recent_tool_results: int = KEEP_RECENT_TOOL_RESULTS
    # Ratio of reported to estimated tokens, from the most recent request.
    ratio: float = field(default=1.0, repr=False)
    # Input tokens of the most recent request, as reported by the provider.
    last_input_tokens: int = field(default=0, repr=False)

    # --- measuring ---

    @property
    def window(self) -> int:
        return self.context_window or context_window_for(self.llm.model)

    @property
    def budget(self) -> int:
        return min(self.context_budget or default_budget(self.window), self.window)

    def set_llm(self, llm: LLMClient) -> None:
        """Switch models; the calibration belonged to the old tokenizer."""
        self.llm = llm
        self.ratio = 1.0

    def estimate(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> int:
        return int(heuristic_tokens(messages, tools) * self.ratio)

    def observe(
        self, messages: list[Message], tools: list[dict[str, Any]] | None, usage: Usage
    ) -> None:
        """Calibrate the estimate with the token count the provider reported."""
        if usage.input_tokens <= 0:
            return  # some compatible servers report no usage
        self.last_input_tokens = usage.input_tokens
        guess = heuristic_tokens(messages, tools)
        if guess > 0:
            self.ratio = min(3.0, max(0.5, usage.input_tokens / guess))

    # --- entry points ---

    def prepare_turn(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ContextChange:
        """At the start of a turn: trim, then summarise if still over budget."""
        change = self._start(messages, tools)
        if change.tokens_before <= self.budget:
            return change
        self._trim(change, tools, target=int(self.budget * TRIM_TARGET))
        if change.tokens_after > self.budget:
            self._summarize(change, tools, keep_tokens=int(self.budget * KEEP_RECENT_SHARE))
        return change

    def fit(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ContextChange:
        """Between steps of a tool loop: trim, and summarise only if it would not fit."""
        change = self._start(messages, tools)
        if change.tokens_before <= self.budget:
            return change
        self._trim(change, tools, target=int(self.budget * TRIM_TARGET))
        if change.tokens_after > self.window * HARD_LIMIT:
            self._summarize(change, tools, keep_tokens=0)
        return change

    def recover(
        self, messages: list[Message], tools: list[dict[str, Any]] | None = None
    ) -> ContextChange:
        """After the provider rejected a request as too long.

        The estimate was evidently too low, so the calibration is raised.
        Then every tool result except the newest is trimmed; if there was
        nothing left to trim, everything before the current turn is
        summarised instead.
        """
        change = self._start(messages, tools)
        if change.tokens_before > 0:
            self.ratio = min(3.0, self.ratio * max(1.1, self.window / change.tokens_before))
            change.tokens_before = change.tokens_after = self.estimate(messages, tools)
        self._trim(change, tools, target=0, keep=1)
        if not change.trimmed:
            self._summarize(change, tools, keep_tokens=0)
        return change

    # --- stages ---

    def _start(self, messages: list[Message], tools: list[dict[str, Any]] | None) -> ContextChange:
        tokens = self.estimate(messages, tools)
        return ContextChange(messages, tokens, tokens)

    def _trim(
        self,
        change: ContextChange,
        tools: list[dict[str, Any]] | None,
        target: int,
        keep: int | None = None,
    ) -> None:
        keep = self.keep_recent_tool_results if keep is None else keep
        messages = list(change.messages)
        results = [i for i, message in enumerate(messages) if message.get("role") == "tool"]
        protected = set(results[-keep:]) if keep else set()
        candidates = [
            i
            for i in results
            if i not in protected
            and not is_trimmed(messages[i])
            and len(str(messages[i].get("content") or "")) >= MIN_TRIM_CHARS
        ]

        tokens = change.tokens_after
        first_edit: int | None = None
        for index in candidates:  # oldest first
            if tokens <= target:
                break
            original = messages[index]
            messages[index] = trimmed_result(original)
            saved = message_chars(original) - message_chars(messages[index])
            tokens -= int(saved / CHARS_PER_TOKEN * self.ratio)
            first_edit = index if first_edit is None else first_edit
            change.trimmed += 1

        if first_edit is None:
            return
        change.messages = drop_thinking_after(messages, first_edit)
        change.tokens_after = self.estimate(change.messages, tools)

    def _summarize(
        self, change: ContextChange, tools: list[dict[str, Any]] | None, keep_tokens: int
    ) -> None:
        messages = change.messages
        has_summary = len(messages) > 1 and is_summary(messages[1])
        start = 2 if has_summary else 1
        cut = find_cut(messages, start, keep_tokens)
        if cut <= start:
            return  # only the current turn is left; there is nothing older to summarise

        previous = str(messages[1]["_meta"]["text"]) if has_summary else ""
        old = messages[start:cut]
        try:
            summary, usage = self._write_summary(old, previous)
        except Exception as error:  # a failed summary must never block the conversation
            change.warning = (
                f"Could not summarise older messages ({error}). Continuing without a summary."
            )
            return

        kept = [_without_provider_content(message) for message in messages[cut:]]
        change.messages = [messages[0], summary_message(summary), *kept]
        change.summarized += len(old)
        change.usage += usage
        change.tokens_after = self.estimate(change.messages, tools)

    def _write_summary(self, old: list[Message], previous: str) -> tuple[str, Usage]:
        """Fold the old messages, chunk by chunk, into the previous summary."""
        summary, usage = previous, Usage()
        words = max(200, self.max_summary_chars // 7)
        for chunk in self._chunks(old):
            completion = self.llm.complete(
                [
                    {"role": "system", "content": _SUMMARIZER_SYSTEM},
                    {
                        "role": "user",
                        "content": _SUMMARIZER_PROMPT.format(
                            previous=summary or "(none)", conversation=chunk, words=words
                        ),
                    },
                ]
            )
            usage += completion.usage
            text = str(completion.message.get("content") or "").strip()
            summary = clip_summary(text, self.max_summary_chars) if text else summary
        return summary or "(No earlier details were recorded.)", usage

    def _chunks(self, old: list[Message]) -> list[str]:
        """Split the rendered messages into pieces the summariser can read at once."""
        limit = min(MAX_SUMMARY_CHUNK_CHARS, int(self.window * CHARS_PER_TOKEN * 0.5))
        chunks: list[str] = []
        current: list[str] = []
        size = 0
        for message in old:
            text = render_for_summary(message)[:limit]
            if not text:
                continue
            if current and size + len(text) > limit:
                chunks.append("\n\n".join(current))
                current, size = [], 0
            current.append(text)
            size += len(text) + 2
        if current:
            chunks.append("\n\n".join(current))
        return chunks
