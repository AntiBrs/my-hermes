"""Adapter for Anthropic's Messages API (Claude models).

Translation between the internal chat format and Anthropic's format:

* System messages become blocks of the top-level ``system`` field. The
  first one is the fixed system prompt and carries its own cache
  breakpoint, so the tools and the prompt stay cached when a context
  summary (a later system message) is replaced.
* Assistant tool calls become ``tool_use`` content blocks.
* Tool results become ``tool_result`` blocks. Consecutive results are sent
  together in one user message, as the API expects for parallel tool use.

Claude models think before answering, and their responses contain
``thinking`` blocks that must be sent back unchanged on the next request.
The internal format has no place for them, so the adapter keeps the
original content blocks of each response under the internal key
``_provider_content`` and replays them when that message is sent again.
A thinking block is only valid while everything before it in the
conversation is unchanged, so ``ContextManager`` drops this key from
every message after the first one it edits.

Requests that do not fit in the context window raise
``ContextWindowExceeded``, so the agent can shorten the conversation. The
API's error message for this is not a stable interface and is not parsed;
the token-counting endpoint is asked instead.
"""

from __future__ import annotations

import json
from typing import Any

from .base import Completion, ContextWindowExceeded, LLMError, Message, TextCallback, Usage
from .limits import context_window_for

PROVIDER = "anthropic"
DEFAULT_MAX_TOKENS = 64_000

# Server-side fallback: if the model's safety classifier declines a request,
# the API retries it on a model Anthropic recommends for that category,
# within the same call. Supported on the current Opus, Sonnet and Fable models.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_MODELS = (
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
)

# Block types that may not be echoed back when they precede a fallback block.
_PRE_FALLBACK_DROP = {"thinking", "redacted_thinking", "tool_use", "server_tool_use"}

# How often to re-issue a turn whose tool-call JSON the SDK could not parse.
_MAX_JSON_RETRIES = 2

# Requests whose rough size is above this share of the window are counted
# exactly before they are sent.
_PREFLIGHT_SHARE = 0.8


def supports_fallback(model: str) -> bool:
    return model in _FALLBACK_MODELS


def convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert function-calling schemas to Anthropic tool definitions."""
    return [
        {
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "input_schema": tool["function"]["parameters"],
            # Stream large inputs (such as file contents) as they are written.
            # The server then skips input validation, which the tool registry
            # performs before any tool runs.
            "eager_input_streaming": True,
        }
        for tool in tools
    ]


def _assistant_blocks(message: Message) -> list[dict[str, Any]]:
    stored = message.get("_provider_content")
    if isinstance(stored, dict) and stored.get("provider") == PROVIDER:
        return list(stored["blocks"])

    blocks: list[dict[str, Any]] = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        try:
            arguments = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": call["function"]["name"],
                "input": arguments if isinstance(arguments, dict) else {},
            }
        )
    return blocks


def to_anthropic(messages: list[Message]) -> tuple[list[str], list[dict[str, Any]]]:
    """Return (system texts in order, Anthropic messages)."""
    system_parts: list[str] = []
    wire: list[dict[str, Any]] = []

    for message in messages:
        role = message.get("role")
        if role == "system":
            system_parts.append(str(message.get("content") or ""))
        elif role == "user":
            wire.append({"role": "user", "content": str(message.get("content") or "")})
        elif role == "assistant":
            blocks = _assistant_blocks(message)
            if blocks:
                wire.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": str(message.get("content") or ""),
            }
            if message.get("_error"):
                result["is_error"] = True
            previous = wire[-1] if wire else None
            if (
                previous
                and previous["role"] == "user"
                and isinstance(previous["content"], list)
                and all(block.get("type") == "tool_result" for block in previous["content"])
            ):
                previous["content"].append(result)
            else:
                wire.append({"role": "user", "content": [result]})

    return [part for part in system_parts if part], wire


def sanitize_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the echo rules for responses that switched to a fallback model.

    Thinking and tool-use blocks produced before the last ``fallback`` block
    belong to the declined attempt and must not be sent back. The fallback
    block itself stays where it is.
    """
    boundaries = [i for i, block in enumerate(blocks) if block.get("type") == "fallback"]
    if not boundaries:
        return blocks
    last = boundaries[-1]
    return [
        block
        for i, block in enumerate(blocks)
        if i >= last or block.get("type") not in _PRE_FALLBACK_DROP
    ]


def from_anthropic(blocks: list[dict[str, Any]], stop_reason: str | None) -> Message:
    """Build an internal assistant message from response content blocks."""
    blocks = sanitize_blocks(blocks)
    text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")

    if stop_reason in ("refusal", "max_tokens"):
        # A refusal can cut a tool call off mid-input, and a max_tokens stop
        # leaves a truncated one. Neither may be run, so keep only the text.
        note = (
            "\n\n[The model declined to continue this request.]"
            if stop_reason == "refusal"
            else "\n\n[The response hit the output limit and was cut off.]"
        )
        return {"role": "assistant", "content": (text + note).strip()}

    message: Message = {"role": "assistant", "content": text}
    calls = [
        {
            "id": block["id"],
            "type": "function",
            "function": {"name": block["name"], "arguments": json.dumps(block.get("input", {}))},
        }
        for block in blocks
        if block.get("type") == "tool_use"
    ]
    if calls:
        message["tool_calls"] = calls
    message["_provider_content"] = {"provider": PROVIDER, "blocks": blocks}
    return message


class AnthropicClient:
    provider = PROVIDER

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        effort: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        context_window: int | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.context_window = context_window or context_window_for(model)

    def build_request(
        self, messages: list[Message], tools: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        system, wire = to_anthropic(messages)
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": wire,
            # Cache the stable prefix (tools, system prompt, earlier turns).
            # The agent only ever appends to the history, so later requests
            # read most of their input from the cache.
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": text} for text in system]
            # An explicit breakpoint on the fixed system prompt (tools render
            # before it, so they are included) survives any later change.
            blocks[0]["cache_control"] = {"type": "ephemeral"}
            request["system"] = blocks
        if tools:
            request["tools"] = convert_tools(tools)
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        if supports_fallback(self.model):
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
    ) -> Completion:
        import anthropic

        request = self.build_request(messages, tools)
        if _rough_tokens(request) > self.context_window * _PREFLIGHT_SHARE and self._too_long(
            request
        ):
            raise ContextWindowExceeded("The request is larger than Claude's context window.")
        for attempt in range(_MAX_JSON_RETRIES + 1):
            try:
                with self.client.beta.messages.stream(**request) as stream:
                    for event in stream:
                        if event.type == "text" and on_text:
                            on_text(event.text)
                    final = stream.get_final_message()
                break
            except ValueError:
                # The SDK could not parse a streamed tool input at all. No
                # tool_use block exists to answer, so re-issue the turn.
                if attempt == _MAX_JSON_RETRIES:
                    raise LLMError("Claude produced unparseable tool input repeatedly.") from None
            except anthropic.AuthenticationError as error:
                raise LLMError(
                    "Anthropic rejected the credentials. Run `ant auth login` "
                    "or set ANTHROPIC_API_KEY."
                ) from error
            except anthropic.RateLimitError as error:
                raise LLMError("Anthropic rate limit reached. Wait a moment and retry.") from error
            except anthropic.BadRequestError as error:
                if self._too_long(request):
                    raise ContextWindowExceeded(str(error)) from error
                raise LLMError(f"Anthropic API error ({error.status_code}): {error}") from error
            except anthropic.APIStatusError as error:
                raise LLMError(f"Anthropic API error ({error.status_code}): {error}") from error
            except anthropic.APIConnectionError as error:
                raise LLMError(f"Could not reach the Anthropic API: {error}") from error

        if final.stop_reason == "model_context_window_exceeded":
            # The input fitted, but the reply ran into the end of the window.
            # Shortening the history and asking again is the only remedy.
            raise ContextWindowExceeded("Claude's reply ran out of context window.")

        blocks = [block.to_dict() for block in final.content]
        usage = final.usage
        input_tokens = (
            (usage.input_tokens or 0)
            + (getattr(usage, "cache_read_input_tokens", 0) or 0)
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
        )
        return Completion(
            from_anthropic(blocks, final.stop_reason),
            Usage(input_tokens, usage.output_tokens or 0),
            final.stop_reason,
        )

    def _too_long(self, request: dict[str, Any]) -> bool:
        """Ask the token-counting endpoint whether the request exceeds the window."""
        params = {
            key: request[key] for key in ("model", "messages", "system", "tools") if key in request
        }
        try:
            counted = self.client.beta.messages.count_tokens(**params)
        except Exception:
            return False  # cannot tell; the original error is reported instead
        return int(counted.input_tokens) >= self.context_window


def _rough_tokens(request: dict[str, Any]) -> int:
    """A cheap overestimate of the request size, to decide whether to count exactly."""
    return len(json.dumps(request, default=str)) // 3


def create_anthropic_client(model: str, effort: str | None) -> AnthropicClient:
    """Create a client. Credentials are resolved by the SDK: ANTHROPIC_API_KEY,
    or a profile created with `ant auth login`."""
    import anthropic

    return AnthropicClient(anthropic.Anthropic(), model, effort=effort)
