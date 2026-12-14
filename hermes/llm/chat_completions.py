"""Adapter for chat-completions APIs (Groq today)."""

from __future__ import annotations

from typing import Any

from .base import Completion, LLMError, Message, TextCallback, Usage, public_message

# Groq rejects a response whose tool-call arguments the model wrote as
# invalid JSON. One retry with an explicit reminder almost always fixes it.
_TOOL_JSON_ERROR = "Failed to parse tool call arguments as JSON"
_TOOL_JSON_RETRY_PROMPT = (
    "Your previous tool call could not be parsed. Retry using valid JSON and "
    "only the parameters declared in the selected tool's schema."
)

_ALLOWED_KEYS = {"role", "content", "tool_calls", "tool_call_id", "name"}


def to_wire(messages: list[Message]) -> list[Message]:
    """Drop internal keys and anything the API does not accept."""
    wire = []
    for message in messages:
        clean = {k: v for k, v in public_message(message).items() if k in _ALLOWED_KEYS}
        wire.append(clean)
    return wire


def message_from_response(message: Any) -> Message:
    """Convert an SDK response message into the internal dict shape."""
    result: Message = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments or "{}",
                },
            }
            for call in message.tool_calls
        ]
    return result


class ChatCompletionsClient:
    """Works with any SDK client exposing ``client.chat.completions.create``."""

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        provider: str,
        reasoning_effort: str | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.provider = provider
        self.reasoning_effort = reasoning_effort

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        on_text: TextCallback | None = None,
    ) -> Completion:
        request: dict[str, Any] = {"model": self.model, "messages": to_wire(messages)}
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort

        try:
            response = self._create(request)
        except Exception as error:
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
                response = self._create(retry)
            except Exception as retry_error:
                raise LLMError(
                    "The model produced an invalid tool call twice. "
                    "Try rephrasing the request."
                ) from retry_error

        choice = response.choices[0]
        message = message_from_response(choice.message)
        if on_text and message["content"]:
            on_text(message["content"])

        usage = Usage()
        if getattr(response, "usage", None):
            usage = Usage(
                response.usage.prompt_tokens or 0,
                response.usage.completion_tokens or 0,
            )
        return Completion(message, usage, choice.finish_reason)

    def _create(self, request: dict[str, Any]) -> Any:
        return self.client.chat.completions.create(**request)


def create_groq_client(api_key: str | None, model: str, reasoning_effort: str | None) -> ChatCompletionsClient:
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set. Add it to your .env file.")
    from groq import Groq

    return ChatCompletionsClient(
        Groq(api_key=api_key), model, provider="groq", reasoning_effort=reasoning_effort
    )
