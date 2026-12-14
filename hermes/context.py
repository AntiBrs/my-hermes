"""Keep long conversations within the model's context window.

When the history grows past a threshold, older turns are replaced by a
model-written summary. Two rules keep the history valid:

* The cut is always placed on a ``user`` message. A whole turn (the user
  message, the assistant's tool calls and their results) is either kept or
  summarised, so a tool call is never separated from its result.
* Compression runs only at the start of a turn, never in the middle of a
  tool loop.

The summary lives inside the conversation as a system message tagged with
``_meta``, so each session carries its own summary. The proof of concept
wrote one shared CONTEXT_SUMMARY.md file that every session overwrote.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm.base import LLMClient, Message, Usage

SUMMARY_KIND = "context_summary"

_SUMMARIZER_SYSTEM = "You create precise, concise conversation context summaries."

_SUMMARIZER_PROMPT = """\
Summarize the earlier conversation context concisely and accurately. The
summary will be the only record of these turns, so preserve:

- the user's goals and preferences;
- important decisions;
- created or modified files and the project structure;
- important technical details;
- errors encountered and how they were resolved;
- unfinished tasks;
- relevant tool results.

Leave out casual conversation, repetition, lengthy raw tool output and
irrelevant debugging details. Write a concise, structured Markdown summary.

PREVIOUS SUMMARY:

{previous}

CONVERSATION TO SUMMARIZE:

{conversation}
"""


def is_summary(message: Message) -> bool:
    meta = message.get("_meta")
    return isinstance(meta, dict) and meta.get("kind") == SUMMARY_KIND


def messages_to_text(messages: list[Message]) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "unknown")).upper()
        if message.get("content"):
            parts.append(f"{role}:\n{message['content']}")
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            parts.append(
                f"ASSISTANT TOOL CALL: {function.get('name')}\n"
                f"Arguments: {function.get('arguments')}"
            )
    return "\n\n".join(parts)


def find_cut_index(messages: list[Message], start: int, keep_recent: int) -> int:
    """Return the index of the first message to keep, or ``start`` for no cut.

    Searches backwards from ``len - keep_recent`` for a user message, so at
    least ``keep_recent`` messages survive. If there is none, it searches
    forwards instead, which keeps fewer messages but still a valid history.
    """
    target = max(start + 1, len(messages) - keep_recent)
    for index in range(target, start, -1):
        if messages[index].get("role") == "user":
            return index
    for index in range(target, len(messages)):
        if messages[index].get("role") == "user":
            return index
    return start


@dataclass
class ContextCompressor:
    llm: LLMClient
    summarize_after_messages: int = 20
    keep_recent_messages: int = 12
    max_summary_chars: int = 12_000
    # Token usage of the most recent summary request, for cost tracking.
    last_usage: Usage = field(default_factory=Usage)

    def should_compress(self, messages: list[Message]) -> bool:
        conversation = [m for m in messages if m.get("role") != "system"]
        return len(conversation) >= self.summarize_after_messages

    def compress(self, messages: list[Message]) -> tuple[list[Message], int]:
        """Return the (possibly) compressed history and how many messages were summarised.

        ``messages[0]`` must be the system prompt. An existing summary, if
        any, is ``messages[1]``.
        """
        if not self.should_compress(messages):
            return messages, 0

        has_summary = len(messages) > 1 and is_summary(messages[1])
        start = 2 if has_summary else 1
        cut = find_cut_index(messages, start, self.keep_recent_messages)
        if cut <= start:
            return messages, 0

        previous = messages[1]["_meta"]["text"] if has_summary else "(none)"
        old_messages = messages[start:cut]
        summary = self._summarize(old_messages, previous)

        kept = [_without_provider_content(m) for m in messages[cut:]]
        return [messages[0], summary_message(summary), *kept], len(old_messages)

    def _summarize(self, old_messages: list[Message], previous: str) -> str:
        prompt = _SUMMARIZER_PROMPT.format(
            previous=previous, conversation=messages_to_text(old_messages)
        )
        completion = self.llm.complete(
            [
                {"role": "system", "content": _SUMMARIZER_SYSTEM},
                {"role": "user", "content": prompt},
            ]
        )
        self.last_usage = completion.usage
        text = str(completion.message.get("content") or "").strip()
        return text[: self.max_summary_chars]


def _without_provider_content(message: Message) -> Message:
    """Drop replayable provider data (such as Claude's thinking blocks).

    Those blocks are bound to the exact conversation that preceded them.
    After older turns are replaced by a summary that prefix no longer
    exists, so the kept messages are re-sent in the plain internal format.
    """
    return {key: value for key, value in message.items() if key != "_provider_content"}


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
