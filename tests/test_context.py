"""Context management: token estimates, trimming, summarising and recovery."""

from __future__ import annotations

from typing import Any

import pytest

from hermes.context import (
    SUMMARY_SNIPPET_CHARS,
    ContextManager,
    clip_summary,
    find_cut,
    heuristic_tokens,
    is_summary,
    is_trimmed,
    messages_to_text,
)
from hermes.llm.base import LLMError, Message, Usage
from hermes.llm.limits import BUDGET_CAP, DEFAULT_CONTEXT_WINDOW, context_window_for

from .conftest import ScriptedLLM, assistant, tool_call


def conversation(turns: int, output: str = "data", answer: str = "answer") -> list[Message]:
    """System prompt plus `turns` turns of: user, tool call, tool result, answer."""
    messages: list[Message] = [{"role": "system", "content": "system prompt"}]
    for turn in range(turns):
        messages += [
            {"role": "user", "content": f"request {turn}"},
            assistant("", tool_call(f"c{turn}", "read_file", path=f"f{turn}.txt")),
            {"role": "tool", "tool_call_id": f"c{turn}", "name": "read_file", "content": output},
            assistant(f"{answer} {turn}"),
        ]
    return messages


def manager(llm: Any = None, budget: int = 1_000, window: int = 10_000) -> ContextManager:
    return ContextManager(llm or ScriptedLLM([]), context_window=window, context_budget=budget)


def tool_pairs_intact(messages: list[Message]) -> bool:
    calls = {c["id"] for m in messages for c in m.get("tool_calls", [])}
    results = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    return calls == results


# --- limits ----------------------------------------------------------------


def test_context_windows_and_default_budget() -> None:
    assert context_window_for("claude-opus-5-5") == 1_000_000
    assert context_window_for("claude-haiku-4-5") == 200_000
    assert context_window_for("openai/gpt-oss-120b") == 131_072
    assert context_window_for("some-local-model") == DEFAULT_CONTEXT_WINDOW

    llm = ScriptedLLM([], model="claude-opus-5-5")
    assert ContextManager(llm).budget == BUDGET_CAP  # 70% of 1M, capped
    assert ContextManager(ScriptedLLM([], model="openai/gpt-oss-120b")).budget == 91_750
    assert ContextManager(llm, context_window=8_000, context_budget=50_000).budget == 8_000


def test_estimate_is_calibrated_by_reported_usage() -> None:
    context = manager()
    messages = conversation(2)
    guess = context.estimate(messages)

    context.observe(messages, None, Usage(guess * 2, 10))

    assert context.estimate(messages) == pytest.approx(guess * 2, rel=0.01)
    assert context.last_input_tokens == guess * 2
    context.observe(messages, None, Usage(0, 0))  # servers without usage change nothing
    assert context.last_input_tokens == guess * 2


# --- nothing to do ---------------------------------------------------------


def test_nothing_changes_under_budget() -> None:
    llm = ScriptedLLM([])
    messages = conversation(3)
    change = manager(llm, budget=100_000).prepare_turn(messages)
    assert change.messages is messages
    assert not change.changed
    assert llm.requests == []


# --- trimming --------------------------------------------------------------


def test_trimming_clears_the_oldest_large_results_first() -> None:
    llm = ScriptedLLM([])
    messages = conversation(8, output="x" * 2_000)
    context = manager(llm, budget=heuristic_tokens(messages) - 100)

    change = context.prepare_turn(messages)

    assert change.trimmed >= 1
    assert change.summarized == 0
    assert llm.requests == []  # trimming needs no model call
    results = [m for m in change.messages if m["role"] == "tool"]
    trimmed = [is_trimmed(m) for m in results]
    assert trimmed == sorted(trimmed, reverse=True)  # oldest first
    assert not any(trimmed[-3:])  # the newest results are protected
    assert "read_file output removed" in results[0]["content"]
    assert len(change.messages) == len(messages)  # structure is untouched
    assert tool_pairs_intact(change.messages)
    assert change.tokens_after <= context.budget * 0.75 + 10


def test_trimming_drops_thinking_blocks_only_after_the_first_edit() -> None:
    messages = conversation(6, output="x" * 2_000)
    for message in messages:
        if message["role"] == "assistant":
            message["_provider_content"] = {"provider": "anthropic", "blocks": []}
    context = manager(budget=heuristic_tokens(messages) - 100)

    change = context.prepare_turn(messages)

    first = next(i for i, m in enumerate(change.messages) if is_trimmed(m))
    assert all(
        "_provider_content" in m for m in change.messages[:first] if m["role"] == "assistant"
    )
    assert all("_provider_content" not in m for m in change.messages[first:])


def test_small_results_are_not_trimmed() -> None:
    messages = conversation(10, output="short")
    change = manager(budget=10).fit(messages)
    assert change.trimmed == 0


# --- summarising -----------------------------------------------------------


def test_summarises_whole_turns_when_trimming_is_not_enough() -> None:
    llm = ScriptedLLM([assistant("## Summary\nEarlier work.")])
    messages = conversation(10, answer="a long answer " * 40)
    context = manager(llm, budget=heuristic_tokens(messages) // 2)

    change = context.prepare_turn(messages)

    assert change.summarized > 0
    assert change.messages[0] == messages[0]
    assert is_summary(change.messages[1])
    assert "Earlier work." in change.messages[1]["content"]
    assert change.messages[2]["role"] == "user"
    assert tool_pairs_intact(change.messages)
    assert change.tokens_after < change.tokens_before
    assert change.usage == llm.usage


def test_previous_summary_is_folded_into_the_next_one() -> None:
    llm = ScriptedLLM([assistant("first summary"), assistant("second summary")])
    long_answer = "a long answer " * 40
    context = manager(llm, budget=heuristic_tokens(conversation(10, answer=long_answer)) // 2)

    once = context.prepare_turn(conversation(10, answer=long_answer)).messages
    twice = context.prepare_turn(once + conversation(10, answer=long_answer)[1:]).messages

    assert sum(is_summary(m) for m in twice) == 1
    assert twice[1]["_meta"]["text"] == "second summary"
    second_prompt = llm.requests[1]["messages"][1]["content"]
    assert "first summary" in second_prompt
    assert "--- CONTEXT SUMMARY ---" not in second_prompt


def test_a_failed_summary_is_a_warning_not_an_error() -> None:
    def fail(_: list[Message]) -> Message:
        raise LLMError("rate limited")

    messages = conversation(10, answer="a long answer " * 40)
    context = manager(ScriptedLLM([fail]), budget=heuristic_tokens(messages) // 2)

    change = context.prepare_turn(messages)

    assert change.summarized == 0
    assert change.warning is not None and "rate limited" in change.warning
    assert tool_pairs_intact(change.messages)


def test_summariser_input_is_clipped_and_chunked() -> None:
    llm = ScriptedLLM([assistant(f"summary {i}") for i in range(10)])
    messages = conversation(12, output="y" * 50_000, answer="a long answer " * 40)
    # A small window forces small chunks: 3.5 chars/token * 10k * 0.5 = 17.5k chars.
    context = manager(llm, budget=1_000, window=10_000)
    context.keep_recent_tool_results = 99  # keep every result so the summary must happen

    change = context.prepare_turn(messages)

    assert change.summarized > 0
    assert len(llm.requests) > 1  # read in several chunks
    for request in llm.requests:
        prompt = request["messages"][1]["content"]
        assert "y" * (SUMMARY_SNIPPET_CHARS + 1) not in prompt
        assert len(prompt) < 20_000
    assert change.messages[1]["_meta"]["text"] == f"summary {len(llm.requests) - 1}"


def test_summary_is_shortened_at_a_line_boundary() -> None:
    text = "\n".join(f"- point {i}" for i in range(100))
    clipped = clip_summary(text, 100)
    assert len(clipped) < 130
    assert clipped.endswith("[Summary shortened.]")
    assert "- point" in clipped.splitlines()[-3]
    assert clip_summary("short", 100) == "short"


def test_cut_is_on_a_user_message_and_keeps_at_least_the_newest_turn() -> None:
    messages = conversation(6)
    for keep in (0, 10, 50, 200, 10_000):
        cut = find_cut(messages, 1, keep)
        assert cut == 1 or messages[cut]["role"] == "user"
    assert find_cut(messages, 1, 0) == len(messages) - 4  # just the newest turn
    assert find_cut(messages[:5], 1, 0) == 1  # a single turn cannot be cut


# --- mid-turn and recovery -------------------------------------------------


def test_fit_trims_but_does_not_summarise_below_the_hard_limit() -> None:
    llm = ScriptedLLM([])
    messages = conversation(10, answer="a long answer " * 40)
    change = manager(llm, budget=100, window=100_000).fit(messages)
    assert change.summarized == 0
    assert llm.requests == []


def test_recover_trims_everything_but_the_newest_result_then_summarises() -> None:
    llm = ScriptedLLM([assistant("summary")])
    context = manager(llm, budget=100_000, window=100_000)
    messages = conversation(5, output="x" * 2_000)

    first = context.recover(messages)
    results = [m for m in first.messages if m["role"] == "tool"]
    assert [is_trimmed(m) for m in results] == [True, True, True, True, False]
    assert context.ratio > 1.0  # the estimate was too low, so it is raised
    assert llm.requests == []

    second = context.recover(first.messages)
    assert second.summarized > 0
    assert second.messages[-4]["role"] == "user"  # only the newest turn is kept


def test_messages_to_text_includes_tool_calls_and_clips_arguments() -> None:
    messages: list[Message] = [
        {"role": "user", "content": "request 0"},
        assistant("", tool_call("c", "write_file", path="a.txt", content="z" * 10_000)),
    ]
    text = messages_to_text(messages)
    assert "USER:\nrequest 0" in text
    assert "ASSISTANT TOOL CALL: write_file" in text
    assert "more characters]" in text
    assert len(text) < 2_000
