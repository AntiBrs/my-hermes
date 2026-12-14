"""The interface between the agent and a language model provider.

Conversation format
-------------------
Internally, Hermes stores the conversation in the widely used "chat
completions" shape: a list of dicts with ``role`` (system, user, assistant
or tool), ``content``, and for assistant messages an optional
``tool_calls`` list. Each adapter translates this shape to and from its
provider's wire format, so the agent never sees provider-specific types.

Keys that start with an underscore are internal metadata (for example a
marker on the context summary). Adapters must never send them to a
provider; ``public_message`` strips them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

Message = dict[str, Any]
TextCallback = Callable[[str], None]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class Completion:
    """One model response, already converted to the internal message shape."""

    message: Message
    usage: Usage
    stop_reason: str | None = None


class LLMError(Exception):
    """A provider error that the user should see as a readable message."""


class ContextWindowExceeded(LLMError):
    """The request did not fit in the model's context window.

    Adapters raise this instead of a plain ``LLMError`` so the agent can
    shorten the conversation and retry.
    """


class LLMClient(Protocol):
    """What the agent needs from a model provider."""

    provider: str
    model: str

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
    ) -> Completion:
        """Send the conversation and return the model's next message.

        ``tools`` uses the function-calling schema produced by the tool
        registry. When ``on_text`` is given, adapters that support streaming
        call it with each fragment of answer text as it arrives.
        """
        ...


def public_message(message: Message) -> Message:
    """Return a copy without internal (underscore-prefixed) keys."""
    return {key: value for key, value in message.items() if not key.startswith("_")}
