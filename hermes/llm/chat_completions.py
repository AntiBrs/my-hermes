"""Adapter for chat-completions APIs: Groq, OpenAI and OpenAI-compatible servers.

Groq, OpenAI, Ollama, LM Studio, vLLM and many others accept the same
request shape, which is also Hermes's internal message format, so a single
adapter covers all of them. The only differences are the SDK client and a
few optional request fields.

With streaming, the answer arrives as many small chunks. Text chunks are
forwarded to the UI immediately. Tool calls also arrive in fragments (the
name first, then the JSON arguments a few characters at a time, keyed by an
index), so ``StreamAssembler`` stitches them back together.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .base import (
    Completion,
    ContextWindowExceeded,
    LLMError,
    Message,
    TextCallback,
    Usage,
    public_message,
)

# Groq rejects a response whose tool-call arguments the model wrote as
# invalid JSON. One retry with an explicit reminder almost always fixes it.
_TOOL_JSON_ERROR = "Failed to parse tool call arguments as JSON"
# OpenAI and Groq report an over-long request with this error code. Other
# compatible servers only describe it in the message, so a few common
# phrasings are recognised as well.
_OVERFLOW_CODES = {"context_length_exceeded"}
_OVERFLOW_PHRASES = (
    "context length",
    "context window",
    "maximum context",
    "reduce the length of the messages",
    "prompt is too long",
)


def is_context_overflow(error: BaseException) -> bool:
    """Whether a provider error means the request did not fit in the context window."""
    codes = {getattr(error, "code", None)}
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        codes.add(body.get("code"))
        inner = body.get("error")
        if isinstance(inner, dict):
            codes.add(inner.get("code"))
    if codes & _OVERFLOW_CODES:
        return True
    text = str(error).lower()
    return any(phrase in text for phrase in _OVERFLOW_PHRASES)


_TOOL_JSON_RETRY_PROMPT = (
    "Your previous tool call could not be parsed. Retry using valid JSON and "
    "only the parameters declared in the selected tool's schema."
)

_ALLOWED_KEYS = {"role", "content", "tool_calls", "tool_call_id", "name"}


def to_wire(messages: list[Message]) -> list[Message]:
    """Drop internal keys and anything the API does not accept."""
    return [
        {key: value for key, value in public_message(message).items() if key in _ALLOWED_KEYS}
        for message in messages
    ]


def _usage_from(raw: Any) -> Usage | None:
    if raw is None:
        return None
    return Usage(raw.prompt_tokens or 0, raw.completion_tokens or 0)


@dataclass
class _PartialToolCall:
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class StreamAssembler:
    """Rebuild one complete message from streamed chunks."""

    on_text: TextCallback | None = None
    text: list[str] = field(default_factory=list)
    calls: dict[int, _PartialToolCall] = field(default_factory=dict)
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)

    def feed(self, chunk: Any) -> None:
        # OpenAI reports usage in a final chunk without choices; Groq puts it
        # in a vendor-specific `x_groq` field on the last chunk.
        usage = _usage_from(getattr(chunk, "usage", None)) or _usage_from(
            getattr(getattr(chunk, "x_groq", None), "usage", None)
        )
        if usage:
            self.usage = usage

        if not chunk.choices:
            return
        choice = chunk.choices[0]
        delta = choice.delta

        if delta.content:
            self.text.append(delta.content)
            if self.on_text:
                self.on_text(delta.content)

        for fragment in delta.tool_calls or []:
            partial = self.calls.setdefault(fragment.index, _PartialToolCall())
            if fragment.id:
                partial.id = fragment.id
            if fragment.function:
                partial.name += fragment.function.name or ""
                partial.arguments += fragment.function.arguments or ""

        if choice.finish_reason:
            self.finish_reason = choice.finish_reason

    def completion(self) -> Completion:
        message: Message = {"role": "assistant", "content": "".join(self.text)}
        if self.calls:
            message["tool_calls"] = [
                {
                    "id": call.id or f"call_{index}",
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments or "{}"},
                }
                for index, call in sorted(self.calls.items())
            ]
        return Completion(message, self.usage, self.finish_reason)


def assemble(chunks: Iterable[Any], on_text: TextCallback | None = None) -> Completion:
    assembler = StreamAssembler(on_text)
    for chunk in chunks:
        assembler.feed(chunk)
    return assembler.completion()


class ChatCompletionsClient:
    """Works with any SDK client exposing ``client.chat.completions.create``."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        provider: str,
        reasoning_effort: str | None = None,
        stream_usage_option: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.provider = provider
        self.reasoning_effort = reasoning_effort
        # OpenAI only reports token usage for streams when asked to.
        self.stream_usage_option = stream_usage_option

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
    ) -> Completion:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": to_wire(messages),
            "stream": True,
        }
        if self.stream_usage_option:
            request["stream_options"] = {"include_usage": True}
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort

        try:
            return self._stream(request, on_text)
        except LLMError:
            raise
        except Exception as error:
            if is_context_overflow(error):
                raise ContextWindowExceeded(f"{self.provider}: {error}") from error
            if _TOOL_JSON_ERROR not in str(error):
                raise LLMError(f"{self.provider} request failed: {error}") from error

        retry = {
            **request,
            "messages": [
                *request["messages"],
                {"role": "system", "content": _TOOL_JSON_RETRY_PROMPT},
            ],
        }
        try:
            return self._stream(retry, on_text)
        except Exception as error:
            if is_context_overflow(error):
                raise ContextWindowExceeded(f"{self.provider}: {error}") from error
            raise LLMError(
                "The model produced an invalid tool call twice. Try rephrasing the request."
            ) from error

    def _stream(self, request: dict[str, Any], on_text: TextCallback | None) -> Completion:
        return assemble(self.client.chat.completions.create(**request), on_text)


def create_groq_client(
    api_key: str | None, model: str, reasoning_effort: str | None
) -> ChatCompletionsClient:
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set. Add it to your .env file.")
    from groq import Groq

    return ChatCompletionsClient(
        Groq(api_key=api_key), model, provider="groq", reasoning_effort=reasoning_effort
    )


def create_openai_client(
    api_key: str | None,
    model: str,
    base_url: str | None,
    reasoning_effort: str | None,
) -> ChatCompletionsClient:
    """OpenAI itself, or any compatible server when ``base_url`` is set.

    Local servers such as Ollama (http://localhost:11434/v1) ignore the API
    key but the SDK requires one, so a placeholder is used.
    """
    if not api_key and not base_url:
        raise LLMError("OPENAI_API_KEY is not set. Add it to .env, or set OPENAI_BASE_URL.")
    from openai import OpenAI

    return ChatCompletionsClient(
        OpenAI(api_key=api_key or "not-needed", base_url=base_url),
        model,
        provider="openai",
        reasoning_effort=reasoning_effort,
        stream_usage_option=True,
    )
