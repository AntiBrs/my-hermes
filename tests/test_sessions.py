"""Session persistence, tracing, cost tracking and resume."""

from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path

import pytest
from rich.console import Console

from hermes.app import open_session
from hermes.cli import main
from hermes.config import Settings
from hermes.llm.base import Usage
from hermes.pricing import Price, PriceTable, format_cost, format_tokens
from hermes.sessions import SessionMeta, SessionStore
from hermes.ui.repl import ChatApp

from .conftest import ScriptedLLM, assistant, tool_call


def test_price_estimates() -> None:
    table = PriceTable({"m": Price(input=2.0, output=10.0)})
    assert table.estimate("m", Usage(1_000_000, 100_000)) == pytest.approx(3.0)
    assert table.estimate("unknown", Usage(1, 1)) is None


def test_price_overrides_are_loaded(tmp_path: Path) -> None:
    override = tmp_path / "prices.json"
    override.write_text(json.dumps({"local-model": {"input": 0, "output": 0}}), encoding="utf-8")
    table = PriceTable.load(override)
    assert table.estimate("local-model", Usage(10, 10)) == 0
    assert table.estimate("claude-opus-5-5", Usage(1_000_000, 0)) == pytest.approx(4.0)


def test_formatting() -> None:
    assert (format_tokens(950), format_tokens(12_345), format_tokens(2_500_000)) == (
        "950",
        "12.3k",
        "2.5M",
    )
    assert (format_cost(0.01234), format_cost(12.3)) == ("$0.0123", "$12.30")


def test_a_turn_is_saved_with_usage_cost_and_trace(settings: Settings) -> None:
    llm = ScriptedLLM(
        [assistant("", tool_call("1", "list_files")), assistant("Nothing here yet.")],
        usage=Usage(1_000, 100),
        model="claude-opus-5-5",
    )
    session = open_session(settings, llm=llm)

    session.agent.run("What is in   the workspace?")

    store = SessionStore(settings.sessions_dir)
    meta, messages = store.load(session.meta.id)
    assert meta.title == "What is in the workspace?"
    assert (meta.input_tokens, meta.output_tokens) == (2_000, 200)
    assert meta.cost_usd == pytest.approx((2_000 * 4 + 200 * 20) / 1_000_000)
    assert meta.message_count == 3
    assert messages == session.agent.messages

    trace = store.read_trace(meta.id)
    types = [record["type"] for record in trace]
    assert "text_delta" not in types
    assert types.count("llm_call_finished") == 2
    tool = next(record for record in trace if record["type"] == "tool_call_finished")
    assert tool["name"] == "list_files"
    assert all("time" in record for record in trace)


def test_unknown_models_are_counted_as_unpriced(settings: Settings) -> None:
    session = open_session(settings, llm=ScriptedLLM([assistant("hi")], model="mystery"))
    session.agent.run("hello")
    assert session.meta.unpriced_calls == 1
    assert session.meta.cost_usd == 0


def test_local_models_are_free_unless_priced(settings: Settings, tmp_path: Path) -> None:
    local = replace(settings, provider="openai", openai_base_url="http://localhost:11434/v1")
    remote = replace(settings, provider="openai", openai_base_url="https://api.example.com/v1")
    assert local.local_model
    assert not remote.local_model
    assert not replace(settings, provider="groq").local_model

    session = open_session(local, llm=ScriptedLLM([assistant("hi")], model="qwen3:1.7b"))
    session.agent.run("hello")
    assert session.meta.unpriced_calls == 0
    assert session.meta.cost_usd == 0

    override = tmp_path / "prices.json"
    override.write_text(json.dumps({"qwen3:1.7b": {"input": 1, "output": 1}}), encoding="utf-8")
    priced = PriceTable.load(override, local=True)
    assert priced.estimate("qwen3:1.7b", Usage(1_000_000, 0)) == pytest.approx(1.0)


def test_resume_continues_the_conversation(settings: Settings) -> None:
    first = open_session(settings, llm=ScriptedLLM([assistant("Nice to meet you, Ada.")]))
    first.agent.run("My name is Ada.")

    llm = ScriptedLLM([assistant("Your name is Ada.")])
    resumed = open_session(settings, resume="latest", llm=llm)
    resumed.agent.run("What is my name?")

    sent = [m["content"] for m in llm.requests[0]["messages"] if m["role"] == "user"]
    assert sent == ["My name is Ada.", "What is my name?"]
    assert resumed.meta.id == first.meta.id
    assert resumed.meta.title == "My name is Ada."


def test_resume_by_prefix_and_errors(settings: Settings) -> None:
    store = SessionStore(settings.sessions_dir)
    store.save(SessionMeta("20260101-000000-aaaa", "p", "m"), [{"role": "system", "content": "s"}])
    store.save(SessionMeta("20260101-000000-aabb", "p", "m"), [{"role": "system", "content": "s"}])

    assert store.resolve("20260101-000000-aaa") == "20260101-000000-aaaa"
    with pytest.raises(KeyError, match="several sessions"):
        store.resolve("20260101")
    with pytest.raises(KeyError, match="No session"):
        store.resolve("nope")
    with pytest.raises(KeyError, match="no saved sessions"):
        open_session(
            Settings(settings.workspace_dir, settings.data_dir / "empty", settings.skills_dir),
            resume="latest",
        )


def test_damaged_sessions_are_skipped(settings: Settings) -> None:
    store = SessionStore(settings.sessions_dir)
    store.save(SessionMeta("good", "p", "m"), [])
    (settings.sessions_dir / "bad").mkdir()
    (settings.sessions_dir / "bad" / "session.json").write_text("{not json", encoding="utf-8")
    assert [meta.id for meta in store.list()] == ["good"]


def test_reset_starts_a_new_session(settings: Settings) -> None:
    session = open_session(settings, llm=ScriptedLLM([assistant("one"), assistant("two")]))
    output = io.StringIO()
    app = ChatApp(
        settings,
        session.agent,
        console=Console(file=output, width=120, color_system=None),
        read_input=lambda _: "",
        recorder=session.recorder,
    )

    app.handle("first")
    first_id = session.meta.id
    app.handle("/reset")
    app.handle("second")
    app.handle("/cost")
    app.handle("/sessions")

    assert session.meta.id != first_id
    assert len(SessionStore(settings.sessions_dir).list()) == 2
    text = output.getvalue()
    assert "Input tokens" in text
    assert first_id in text


def test_sessions_command_line(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = SessionStore(settings.sessions_dir)
    store.save(SessionMeta("20260101-000000-abcd", "groq", "m", title="Fix the parser"), [])
    monkeypatch.setenv("HERMES_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("HERMES_WORKSPACE", str(settings.workspace_dir))

    assert main(["sessions"]) == 0
    output = capsys.readouterr().out
    assert "20260101-000000-abcd" in output
    assert "Fix the" in output
    assert main(["sessions", "--delete", "20260101"]) == 0
    assert store.list() == []
    assert main(["sessions", "--delete", "missing"]) == 1
