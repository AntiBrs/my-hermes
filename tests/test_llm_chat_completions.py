"""Chat-completions adapter: streaming assembly, retries and wire cleanup."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import pytest

from hermes.llm.base import ContextWindowExceeded, LLMError, Usage
from hermes.llm.chat_completions import (
    ChatCompletionsClient,
    assemble,
    is_context_overflow,
    to_wire,
)


def chunk(
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish: str | None = None,
    **extra: Any,
) -> NS:
    delta = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(delta=delta, finish_reason=finish)], **extra)


def call_fragment(
    index: int, id: str | None = None, name: str | None = None, args: str | None = None
) -> NS:
    return NS(index=index, id=id, function=NS(name=name, arguments=args))


def test_text_is_streamed_and_assembled() -> None:
    seen: list[str] = []
    completion = assemble(
        [
            chunk("Hel"),
            chunk("lo"),
            chunk(finish="stop", x_groq=NS(usage=NS(prompt_tokens=7, completion_tokens=2))),
        ],
        seen.append,
    )
    assert seen == ["Hel", "lo"]
    assert completion.message == {"role": "assistant", "content": "Hello"}
    assert completion.usage == Usage(7, 2)
    assert completion.stop_reason == "stop"


def test_parallel_tool_calls_are_stitched_together_from_fragments() -> None:
    completion = assemble(
        [
            chunk(tool_calls=[call_fragment(0, "a", "read_file", '{"pa')]),
            chunk(tool_calls=[call_fragment(1, "b", "list_files", "")]),
            chunk(tool_calls=[call_fragment(0, args='th": "x"}')]),
            chunk(finish="tool_calls"),
            NS(choices=[], usage=NS(prompt_tokens=1, completion_tokens=1)),
        ]
    )
    assert completion.message["tool_calls"] == [
        {
            "id": "a",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "x"}'},
        },
        {"id": "b", "type": "function", "function": {"name": "list_files", "arguments": "{}"}},
    ]
    assert completion.usage == Usage(1, 1)


def test_internal_keys_never_reach_the_provider() -> None:
    messages = [
        {"role": "system", "content": "s", "_meta": {"kind": "context_summary"}},
        {"role": "tool", "tool_call_id": "1", "name": "x", "content": "r", "_error": True},
        {"role": "assistant", "content": "a", "_provider_content": {"blocks": []}},
    ]
    assert to_wire(messages) == [
        {"role": "system", "content": "s"},
        {"role": "tool", "tool_call_id": "1", "name": "x", "content": "r"},
        {"role": "assistant", "content": "a"},
    ]


class FakeCompletions:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> Any:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_client(
    outcomes: list[Any], **kwargs: Any
) -> tuple[ChatCompletionsClient, FakeCompletions]:
    completions = FakeCompletions(outcomes)
    fake_sdk = NS(chat=NS(completions=completions))
    return ChatCompletionsClient(fake_sdk, "m", provider="groq", **kwargs), completions


def test_request_shape() -> None:
    client, completions = make_client([[chunk("ok", finish="stop")]], reasoning_effort="medium")
    tools = [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {}}}]
    client.complete([{"role": "user", "content": "hi"}], tools)

    request = completions.requests[0]
    assert request["stream"] is True
    assert request["tool_choice"] == "auto"
    assert request["reasoning_effort"] == "medium"
    assert "stream_options" not in request


def test_openai_asks_for_stream_usage() -> None:
    client, completions = make_client([[chunk("ok")]], stream_usage_option=True)
    client.complete([{"role": "user", "content": "hi"}])
    assert completions.requests[0]["stream_options"] == {"include_usage": True}
    assert "reasoning_effort" not in completions.requests[0]


def test_invalid_tool_json_is_retried_once_with_a_reminder() -> None:
    client, completions = make_client(
        [Exception("400 Failed to parse tool call arguments as JSON"), [chunk("fixed")]]
    )
    completion = client.complete([{"role": "user", "content": "hi"}])

    assert completion.message["content"] == "fixed"
    retry_messages = completions.requests[1]["messages"]
    assert retry_messages[-1]["role"] == "system"
    assert "could not be parsed" in retry_messages[-1]["content"]


def test_other_errors_become_llm_errors() -> None:
    client, _ = make_client([Exception("401 invalid api key")])
    with pytest.raises(LLMError, match="groq request failed: 401"):
        client.complete([{"role": "user", "content": "hi"}])


class ProviderError(Exception):
    def __init__(self, message: str, code: str | None = None, body: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.body = body


def test_context_overflow_is_recognised() -> None:
    assert is_context_overflow(ProviderError("400", code="context_length_exceeded"))
    assert is_context_overflow(
        ProviderError("400", body={"error": {"code": "context_length_exceeded"}})
    )
    assert is_context_overflow(ProviderError("This model's maximum context length is 8192"))
    assert not is_context_overflow(ProviderError("401 invalid api key", code="invalid_api_key"))
    assert not is_context_overflow(ProviderError("Rate limit reached for tokens per minute"))


def test_context_overflow_raises_a_dedicated_error() -> None:
    client, _ = make_client([ProviderError("too long", code="context_length_exceeded")])
    with pytest.raises(ContextWindowExceeded):
        client.complete([{"role": "user", "content": "hi"}])


def test_second_tool_json_failure_gives_up_cleanly() -> None:
    error = Exception("Failed to parse tool call arguments as JSON")
    client, _ = make_client([error, error])
    with pytest.raises(LLMError, match="invalid tool call twice"):
        client.complete([{"role": "user", "content": "hi"}])
