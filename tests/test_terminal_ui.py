"""Terminal UI: event rendering, slash commands and the CLI parser."""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from hermes.app import build_agent
from hermes.cli import build_parser, settings_from_args
from hermes.config import Settings
from hermes.ui import repl
from hermes.ui.render import describe_call, describe_result
from hermes.ui.repl import ChatApp

from .conftest import ScriptedLLM, assistant, tool_call


def make_app(
    settings: Settings, responses: list, inputs: list[str] | None = None
) -> tuple[ChatApp, io.StringIO]:
    output = io.StringIO()
    console = Console(file=output, width=100, force_terminal=False, color_system=None)
    agent = build_agent(settings, llm=ScriptedLLM(responses))
    pending = list(inputs or [])

    def read_input(prompt: str) -> str:
        if not pending:
            raise EOFError
        return pending.pop(0)

    return ChatApp(settings, agent, console=console, read_input=read_input), output


def test_tool_calls_and_answers_are_rendered(settings: Settings) -> None:
    app, output = make_app(
        settings,
        [
            assistant(
                "", tool_call("1", "write_file", path="hi.py", content="print(1)\nprint(2)\n")
            ),
            assistant("", tool_call("2", "read_file", path="missing.py")),
            assistant("**Done** - created `hi.py`."),
        ],
    )

    app.handle("make hi.py")
    text = output.getvalue()

    assert "● write_file  hi.py (2 lines)" in text
    assert "✓ Created hi.py (2 lines)" in text
    assert "✗ Error: File does not exist: missing.py" in text
    assert "Done - created hi.py." in text


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("execute_shell", {"command": "g++ main.cpp &&\n ./a.out"}, "g++ main.cpp && ./a.out"),
        ("list_files", {}, "."),
        ("write_memory", {"content": "abc"}, "(3 characters)"),
        ("custom", {"x": 1}, '{"x": 1}'),
    ],
)
def test_describe_call(name: str, arguments: dict, expected: str) -> None:
    assert describe_call(name, arguments) == expected


def test_describe_result_hides_file_contents_and_previews_long_output() -> None:
    assert describe_result("read_file", True, "a\nb\nc\n") == ("Read 3 lines", None)
    summary, body = describe_result(
        "execute_shell", True, "\n".join(f"line {i}" for i in range(20))
    )
    assert summary == "line 0"
    assert body is not None
    assert body.endswith("… 13 more lines")


def test_commands(settings: Settings) -> None:
    app, output = make_app(settings, [])

    assert app.handle("/help")
    assert app.handle("/tools")
    assert app.handle("/memory")
    assert app.handle("/nonsense")
    text = output.getvalue()

    assert "/model [name]" in text
    assert "execute_shell" in text
    assert "Memory is empty." in text
    assert "Unknown command /nonsense" in text
    assert app.handle("/exit") is False
    assert app.handle("quit") is False


def test_model_command_switches_the_model(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, output = make_app(settings, [])
    monkeypatch.setattr(
        repl, "create_llm", lambda provider, model, **kwargs: ScriptedLLM([], model=model)
    )

    app.handle("/model bigger-model")

    assert app.agent.llm.model == "bigger-model"
    assert app.agent.context_manager is not None
    assert app.agent.context_manager.llm is app.agent.llm
    assert "Switched to fake · bigger-model" in output.getvalue()


def test_reset_keeps_only_the_system_prompt(settings: Settings) -> None:
    app, _ = make_app(settings, [assistant("hello")])
    app.handle("hi")
    app.handle("/reset")
    assert [m["role"] for m in app.agent.messages] == ["system"]


def test_run_loop_ends_on_end_of_input(settings: Settings) -> None:
    app, output = make_app(settings, [assistant("Hi there")], inputs=["hello"])
    assert app.run() == 0
    assert "Hi there" in output.getvalue()


def test_flags_before_and_after_the_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HERMES_PROVIDER", "HERMES_MODEL", "HERMES_WORKSPACE"):
        monkeypatch.delenv(name, raising=False)
    parser = build_parser()

    before = settings_from_args(parser.parse_args(["--model", "a", "chat"]))
    after = settings_from_args(parser.parse_args(["chat", "--model", "b"]))

    assert before.model == "a"
    assert after.model == "b"
