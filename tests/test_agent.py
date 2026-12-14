"""The agent loop, driven by a scripted fake model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes.agent import INTERRUPTED_RESULT, Agent
from hermes.app import build_agent
from hermes.config import Settings
from hermes.events import Event
from hermes.llm.base import LLMError, Message

from .conftest import ScriptedLLM, assistant, tool_call


def make_agent(
    settings: Settings, responses: list[Message], **kwargs: object
) -> tuple[Agent, ScriptedLLM, list[Event]]:
    llm = ScriptedLLM(responses)
    agent = build_agent(settings, llm=llm, **kwargs)  # type: ignore[arg-type]
    events: list[Event] = []
    agent.subscribe(events.append)
    return agent, llm, events


def test_plain_answer(settings: Settings) -> None:
    agent, _, events = make_agent(settings, [assistant("Hello!")])

    assert agent.run("hi") == "Hello!"
    assert [e.type for e in events] == [
        "turn_started",
        "llm_call_started",
        "text_delta",
        "llm_call_finished",
        "assistant_message",
        "turn_finished",
    ]
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant"]


def test_skills_are_in_the_system_prompt(settings: Settings) -> None:
    agent, _, _ = make_agent(settings, [])
    prompt = agent.messages[0]["content"]
    assert "{SKILLS}" not in prompt
    assert "--- SKILL: testing ---" in prompt


def test_tool_loop_runs_tools_and_feeds_back_results(settings: Settings, workspace: Path) -> None:
    agent, llm, events = make_agent(
        settings,
        [
            assistant(
                "Writing it.", tool_call("1", "write_file", path="hello.py", content="print(1)\n")
            ),
            assistant("", tool_call("2", "read_file", path="hello.py")),
            assistant("All done."),
        ],
    )

    assert agent.run("create hello.py") == "All done."
    assert (workspace / "hello.py").read_text(encoding="utf-8") == "print(1)\n"

    third_request = llm.requests[2]["messages"]
    assert third_request[-1] == {
        "role": "tool",
        "tool_call_id": "2",
        "name": "read_file",
        "content": "print(1)\n",
    }
    finished = [e for e in events if e.type == "tool_call_finished"]
    assert [e.to_dict()["ok"] for e in finished] == [True, True]


def test_invalid_json_arguments_are_reported_to_the_model(settings: Settings) -> None:
    broken = {
        "id": "1",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{oops"},
    }
    agent, llm, _ = make_agent(settings, [assistant("", broken), assistant("Sorry.")])

    agent.run("read")
    result = llm.requests[1]["messages"][-1]
    assert result["role"] == "tool"
    assert result["content"].startswith("Error: the arguments were not valid JSON")


def test_long_tool_output_is_truncated(settings: Settings, workspace: Path) -> None:
    (workspace / "big.txt").write_text("x" * 50, encoding="utf-8")
    agent, llm, _ = make_agent(
        settings, [assistant("", tool_call("1", "read_file", path="big.txt")), assistant("ok")]
    )
    agent.max_tool_output = 10

    agent.run("read big")
    content = llm.requests[1]["messages"][-1]["content"]
    assert content.startswith("x" * 10 + "\n\n[Output truncated: showing 10 of 50 characters.]")


def test_step_limit(settings: Settings) -> None:
    loop = [assistant("", tool_call(str(i), "list_files")) for i in range(3)]
    agent, _, _ = make_agent(settings, loop)
    agent.max_steps = 3
    assert agent.run("loop forever").startswith("Stopped after 3 steps")


def test_errors_emit_turn_failed_and_keep_history_valid(settings: Settings) -> None:
    def fail(messages: list[Message]) -> Message:
        raise LLMError("rate limited")

    agent, _, events = make_agent(settings, [assistant("", tool_call("1", "list_files")), fail])

    with pytest.raises(LLMError):
        agent.run("go")
    assert events[-1].type == "turn_failed"
    assert agent.messages[-1]["role"] == "tool"


def test_interrupted_tool_calls_get_a_placeholder_result(settings: Settings) -> None:
    agent, _, _ = make_agent(settings, [assistant("Recovered.")])
    agent.messages += [
        {"role": "user", "content": "do two things"},
        assistant("", tool_call("a", "list_files"), tool_call("b", "list_files")),
        {"role": "tool", "tool_call_id": "a", "name": "list_files", "content": "ok"},
    ]

    agent.run("continue")

    results = [m for m in agent.messages if m["role"] == "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in results] == [
        ("a", "ok"),
        ("b", INTERRUPTED_RESULT),
    ]


def test_cancel_stops_before_the_next_tool(settings: Settings) -> None:
    agent, _, _ = make_agent(
        settings, [assistant("", tool_call("1", "list_files"), tool_call("2", "list_files"))]
    )

    def cancel_after_first(event: Event) -> None:
        if event.type == "tool_call_finished":
            agent.cancel()

    agent.subscribe(cancel_after_first)
    assert agent.run("go") == "Stopped by the user."
    second = [m for m in agent.messages if m.get("tool_call_id") == "2"]
    assert second[0]["content"] == INTERRUPTED_RESULT


def test_context_is_compressed_at_turn_start(settings: Settings) -> None:
    history: list[Message] = []
    for i in range(12):
        history += [{"role": "user", "content": f"q{i}"}, assistant(f"a{i}")]
    agent, llm, events = make_agent(
        settings, [assistant("summary text"), assistant("fresh answer")]
    )
    agent.messages += history

    agent.run("new question")

    assert any(e.type == "context_compressed" for e in events)
    final_request = llm.requests[1]["messages"]
    assert "summary text" in final_request[1]["content"]
    assert final_request[-1] == {"role": "user", "content": "new question"}


def test_tool_arguments_reach_listeners(settings: Settings) -> None:
    agent, _, events = make_agent(
        settings, [assistant("", tool_call("1", "list_files", path=".")), assistant("ok")]
    )
    agent.run("list")
    started = next(e for e in events if e.type == "tool_call_started")
    assert json.loads(json.dumps(started.to_dict())) == {
        "type": "tool_call_started",
        "call_id": "1",
        "name": "list_files",
        "arguments": {"path": "."},
    }
