"""Anthropic adapter: format translation, thinking-block replay and edge cases."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any

import anthropic
import httpx
import pytest

from hermes.context import ContextManager, heuristic_tokens
from hermes.llm.anthropic import (
    FALLBACK_BETA,
    AnthropicClient,
    from_anthropic,
    sanitize_blocks,
    to_anthropic,
)
from hermes.llm.base import ContextWindowExceeded, LLMError, Usage

from .conftest import ScriptedLLM, assistant, tool_call

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]


def test_conversation_is_translated() -> None:
    system, wire = to_anthropic(
        [
            {"role": "system", "content": "be helpful"},
            {"role": "system", "content": "summary", "_meta": {"kind": "context_summary"}},
            {"role": "user", "content": "read two files"},
            assistant(
                "Sure.",
                tool_call("a", "read_file", path="x"),
                tool_call("b", "read_file", path="y"),
            ),
            {"role": "tool", "tool_call_id": "a", "name": "read_file", "content": "X"},
            {
                "role": "tool",
                "tool_call_id": "b",
                "name": "read_file",
                "content": "nope",
                "_error": True,
            },
            assistant("Done."),
        ]
    )

    assert system == ["be helpful", "summary"]
    assert wire == [
        {"role": "user", "content": "read two files"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Sure."},
                {"type": "tool_use", "id": "a", "name": "read_file", "input": {"path": "x"}},
                {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "y"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "X"},
                {"type": "tool_result", "tool_use_id": "b", "content": "nope", "is_error": True},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
    ]


def test_original_blocks_including_thinking_are_replayed_unchanged() -> None:
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "tool_use", "id": "a", "name": "read_file", "input": {"path": "x"}},
    ]
    message = from_anthropic(blocks, "tool_use")
    assert message["tool_calls"][0]["function"] == {
        "name": "read_file",
        "arguments": json.dumps({"path": "x"}),
    }

    _, wire = to_anthropic([{"role": "user", "content": "go"}, message])
    assert wire[1]["content"] == blocks


def test_compression_drops_replayable_blocks_from_kept_messages() -> None:
    thinking_reply = from_anthropic(
        [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "hi"}],
        "end_turn",
    )
    messages: list[Any] = [{"role": "system", "content": "sys"}]
    for i in range(10):
        messages += [{"role": "user", "content": f"q{i}"}, dict(thinking_reply)]
    context = ContextManager(
        ScriptedLLM([assistant("summary")]),
        context_budget=heuristic_tokens(messages) // 2,
        context_window=100_000,
    )

    compressed = context.prepare_turn(messages).messages

    assert any(m.get("_meta", {}).get("kind") == "context_summary" for m in compressed)

    assert all("_provider_content" not in m for m in compressed)
    _, wire = to_anthropic(compressed)
    assert all(
        b["type"] != "thinking"
        for m in wire
        if isinstance(m["content"], list)
        for b in m["content"]
    )


def test_blocks_before_a_fallback_boundary_are_not_echoed() -> None:
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "declined"},
        {"type": "text", "text": "Partial "},
        {"type": "tool_use", "id": "x", "name": "read_file", "input": {}},
        {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
        {"type": "thinking", "thinking": "", "signature": "ok"},
        {"type": "text", "text": "answer"},
    ]
    assert [b.get("signature", b["type"]) for b in sanitize_blocks(blocks)] == [
        "text",
        "fallback",
        "ok",
        "text",
    ]
    message = from_anthropic(blocks, "end_turn")
    assert "tool_calls" not in message
    assert message["content"] == "Partial answer"


@pytest.mark.parametrize(
    ("stop_reason", "note"),
    [("refusal", "declined"), ("max_tokens", "output limit")],
)
def test_truncated_or_refused_tool_calls_are_never_run(stop_reason: str, note: str) -> None:
    blocks = [
        {"type": "text", "text": "Writing"},
        {"type": "tool_use", "id": "a", "name": "write_file", "input": {"path": "x"}},
    ]
    message = from_anthropic(blocks, stop_reason)
    assert "tool_calls" not in message
    assert "_provider_content" not in message
    assert note in message["content"]


def test_request_enables_fallback_caching_effort_and_eager_streaming() -> None:
    client = AnthropicClient(None, "claude-opus-5-5", effort="high")
    request = client.build_request(
        [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}], TOOLS
    )

    assert request["system"] == [
        {"type": "text", "text": "s", "cache_control": {"type": "ephemeral"}}
    ]
    assert request["betas"] == [FALLBACK_BETA]
    assert request["fallbacks"] == "default"
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["output_config"] == {"effort": "high"}
    assert request["tools"][0]["input_schema"] == TOOLS[0]["function"]["parameters"]
    assert request["tools"][0]["eager_input_streaming"] is True
    assert "thinking" not in request
    assert "temperature" not in request


def test_a_summary_does_not_move_the_system_prompt_cache_breakpoint() -> None:
    request = AnthropicClient(None, "claude-opus-5-5").build_request(
        [
            {"role": "system", "content": "fixed prompt"},
            {"role": "system", "content": "summary", "_meta": {"kind": "context_summary"}},
            {"role": "user", "content": "hi"},
        ],
        None,
    )
    assert request["system"] == [
        {"type": "text", "text": "fixed prompt", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "summary"},
    ]


def test_models_without_server_fallback_do_not_send_it() -> None:
    request = AnthropicClient(None, "claude-haiku-5-5").build_request(
        [{"role": "user", "content": "hi"}], None
    )
    assert "fallbacks" not in request
    assert "betas" not in request


class FakeBlock:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)


class FakeStream:
    def __init__(self, events: list[Any], final: Any) -> None:
        self.events = events
        self.final = final

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __iter__(self) -> Any:
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield event

    def get_final_message(self) -> Any:
        return self.final


def fake_sdk(streams: list[FakeStream], counted_tokens: int | None = None) -> Any:
    def stream(**request: Any) -> FakeStream:
        return streams.pop(0)

    def count_tokens(**request: Any) -> NS:
        if counted_tokens is None:
            raise AssertionError("count_tokens was not expected")
        assert set(request) <= {"model", "messages", "system", "tools"}
        return NS(input_tokens=counted_tokens)

    return NS(beta=NS(messages=NS(stream=stream, count_tokens=count_tokens)))


def bad_request() -> anthropic.BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com"))
    return anthropic.BadRequestError("invalid request", response=response, body=None)


def final_message(blocks: list[dict[str, Any]], stop_reason: str = "end_turn") -> NS:
    usage = NS(
        input_tokens=10, output_tokens=4, cache_read_input_tokens=90, cache_creation_input_tokens=0
    )
    return NS(content=[FakeBlock(b) for b in blocks], stop_reason=stop_reason, usage=usage)


def test_complete_streams_text_and_counts_cached_input() -> None:
    seen: list[str] = []
    sdk = fake_sdk(
        [
            FakeStream(
                [NS(type="text", text="Hi "), NS(type="text", text="there")],
                final_message([{"type": "text", "text": "Hi there"}]),
            )
        ]
    )
    completion = AnthropicClient(sdk, "claude-opus-5-5").complete(
        [{"role": "user", "content": "x"}], None, seen.append
    )

    assert seen == ["Hi ", "there"]
    assert completion.message["content"] == "Hi there"
    assert completion.usage == Usage(100, 4)


def test_unparseable_tool_input_reissues_the_turn() -> None:
    sdk = fake_sdk(
        [
            FakeStream([ValueError("bad json")], None),
            FakeStream([], final_message([{"type": "text", "text": "ok"}])),
        ]
    )
    completion = AnthropicClient(sdk, "claude-opus-5-5").complete(
        [{"role": "user", "content": "x"}]
    )
    assert completion.message["content"] == "ok"


def test_reply_that_runs_out_of_window_asks_for_a_shorter_history() -> None:
    sdk = fake_sdk(
        [
            FakeStream(
                [],
                final_message([{"type": "text", "text": "par"}], "model_context_window_exceeded"),
            )
        ]
    )
    with pytest.raises(ContextWindowExceeded):
        AnthropicClient(sdk, "claude-opus-5-5").complete([{"role": "user", "content": "x"}])


def test_a_rejected_request_is_classified_with_the_token_counter() -> None:
    too_long = fake_sdk([FakeStream([bad_request()], None)], counted_tokens=1_200_000)
    with pytest.raises(ContextWindowExceeded):
        AnthropicClient(too_long, "claude-opus-5-5").complete([{"role": "user", "content": "x"}])

    other = fake_sdk([FakeStream([bad_request()], None)], counted_tokens=50)
    with pytest.raises(LLMError) as error:
        AnthropicClient(other, "claude-opus-5-5").complete([{"role": "user", "content": "x"}])
    assert not isinstance(error.value, ContextWindowExceeded)


def test_very_large_requests_are_counted_before_sending() -> None:
    client = AnthropicClient(
        fake_sdk([], counted_tokens=5_000), "claude-opus-5-5", context_window=4_000
    )
    with pytest.raises(ContextWindowExceeded):
        client.complete([{"role": "user", "content": "x" * 20_000}])


def test_repeated_unparseable_input_gives_up() -> None:
    sdk = fake_sdk([FakeStream([ValueError("bad")], None) for _ in range(3)])
    with pytest.raises(LLMError, match="unparseable"):
        AnthropicClient(sdk, "claude-opus-5-5").complete([{"role": "user", "content": "x"}])
