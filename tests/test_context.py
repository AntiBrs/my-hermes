from __future__ import annotations

from hermes.context import ContextCompressor, find_cut_index, is_summary, messages_to_text
from hermes.llm.base import Message

from .conftest import ScriptedLLM, assistant, tool_call


def conversation(turns: int) -> list[Message]:
    """System prompt plus `turns` turns of: user, tool call, tool result, answer."""
    messages: list[Message] = [{"role": "system", "content": "system prompt"}]
    for turn in range(turns):
        messages += [
            {"role": "user", "content": f"request {turn}"},
            assistant("", tool_call(f"c{turn}", "read_file", path=f"f{turn}.txt")),
            {"role": "tool", "tool_call_id": f"c{turn}", "name": "read_file", "content": "data"},
            assistant(f"answer {turn}"),
        ]
    return messages


def test_cut_is_always_on_a_user_message() -> None:
    messages = conversation(6)
    for keep in range(1, 20):
        cut = find_cut_index(messages, 1, keep)
        assert cut == 1 or messages[cut]["role"] == "user"


def test_no_compression_below_the_threshold() -> None:
    llm = ScriptedLLM([])
    compressor = ContextCompressor(llm, summarize_after_messages=50)
    messages = conversation(3)
    assert compressor.compress(messages) == (messages, 0)
    assert llm.requests == []


def test_compression_summarises_whole_turns() -> None:
    llm = ScriptedLLM([assistant("## Summary\nEarlier work.")])
    compressor = ContextCompressor(llm, summarize_after_messages=10, keep_recent_messages=6)
    messages = conversation(6)

    compressed, summarized = compressor.compress(messages)

    assert compressed[0] == messages[0]
    assert is_summary(compressed[1])
    assert "Earlier work." in compressed[1]["content"]
    assert compressed[2]["role"] == "user"
    assert summarized == len(messages) - len(compressed) + 1
    # Every tool call that survived still has its result.
    kept_calls = {c["id"] for m in compressed for c in m.get("tool_calls", [])}
    kept_results = {m["tool_call_id"] for m in compressed if m["role"] == "tool"}
    assert kept_calls == kept_results


def test_previous_summary_is_folded_into_the_next_one() -> None:
    llm = ScriptedLLM([assistant("first summary"), assistant("second summary")])
    compressor = ContextCompressor(llm, summarize_after_messages=10, keep_recent_messages=6)

    once, _ = compressor.compress(conversation(6))
    twice, _ = compressor.compress(once + conversation(4)[1:])

    assert sum(is_summary(m) for m in twice) == 1
    assert twice[1]["_meta"]["text"] == "second summary"
    second_prompt = llm.requests[1]["messages"][1]["content"]
    assert "first summary" in second_prompt
    assert "--- CONTEXT SUMMARY ---" not in second_prompt


def test_summary_is_capped() -> None:
    llm = ScriptedLLM([assistant("x" * 500)])
    compressor = ContextCompressor(
        llm, summarize_after_messages=10, keep_recent_messages=6, max_summary_chars=100
    )
    compressed, _ = compressor.compress(conversation(6))
    assert len(compressed[1]["_meta"]["text"]) == 100


def test_messages_to_text_includes_tool_calls() -> None:
    text = messages_to_text(conversation(1)[1:])
    assert "USER:\nrequest 0" in text
    assert "ASSISTANT TOOL CALL: read_file" in text
