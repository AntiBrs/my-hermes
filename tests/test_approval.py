"""Permission modes, approvals and previews."""

from __future__ import annotations

import dataclasses
import io
from pathlib import Path

import pytest
from rich.console import Console

from hermes.app import build_agent
from hermes.approval import ApprovalRequest, ApprovalResponse, Decision, Mode
from hermes.config import Settings
from hermes.events import Event
from hermes.tools import ToolContext, build_default_registry
from hermes.tools.preview import Preview, unified_diff
from hermes.ui.approve import TerminalApprover

from .conftest import ScriptedLLM, assistant, tool_call


class RecordingApprover:
    def __init__(self, *responses: ApprovalResponse) -> None:
        self.responses = list(responses)
        self.requests: list[ApprovalRequest] = []

    def review(self, request: ApprovalRequest) -> ApprovalResponse:
        self.requests.append(request)
        return self.responses.pop(0)


def ask_settings(settings: Settings, mode: Mode = Mode.ASK) -> Settings:
    return dataclasses.replace(settings, mode=mode)


WRITE = tool_call("1", "write_file", path="notes.txt", content="hello\n")


def test_approved_calls_run(settings: Settings, workspace: Path) -> None:
    approver = RecordingApprover(ApprovalResponse(Decision.APPROVE))
    agent = build_agent(
        ask_settings(settings),
        llm=ScriptedLLM([assistant("", WRITE), assistant("ok")]),
        approver=approver,
    )

    agent.run("write notes")

    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "hello\n"
    request = approver.requests[0]
    assert (request.tool, request.preview.kind, request.preview.title) == (
        "write_file",
        "diff",
        "Create notes.txt",
    )


def test_denied_calls_do_not_run_and_the_model_hears_why(
    settings: Settings, workspace: Path
) -> None:
    llm = ScriptedLLM([assistant("", WRITE), assistant("Understood.")])
    approver = RecordingApprover(ApprovalResponse(Decision.DENY, "use docs/ instead"))
    agent = build_agent(ask_settings(settings), llm=llm, approver=approver)

    agent.run("write notes")

    assert not (workspace / "notes.txt").exists()
    result = llm.requests[1]["messages"][-1]
    assert result["content"] == (
        "The user declined this tool call. It was not executed. The user said: use docs/ instead"
    )
    assert result["_error"] is True


def test_always_stops_asking_for_that_tool(settings: Settings) -> None:
    second = tool_call("2", "write_file", path="b.txt", content="b")
    approver = RecordingApprover(ApprovalResponse(Decision.ALWAYS))
    llm = ScriptedLLM([assistant("", WRITE), assistant("", second), assistant("done")])
    agent = build_agent(ask_settings(settings), llm=llm, approver=approver)

    agent.run("write two files")

    assert len(approver.requests) == 1
    assert (settings.workspace_dir / "b.txt").exists()


def test_read_only_tools_never_need_approval(settings: Settings) -> None:
    approver = RecordingApprover()
    llm = ScriptedLLM([assistant("", tool_call("1", "list_files")), assistant("ok")])
    build_agent(ask_settings(settings), llm=llm, approver=approver).run("list")
    assert approver.requests == []


def test_invalid_calls_are_rejected_before_asking(settings: Settings) -> None:
    approver = RecordingApprover()
    bad = tool_call("1", "write_file", path="x.txt")  # missing content
    llm = ScriptedLLM([assistant("", bad), assistant("ok")])
    build_agent(ask_settings(settings), llm=llm, approver=approver).run("write")

    assert approver.requests == []
    assert "Missing required parameter" in llm.requests[1]["messages"][-1]["content"]


def test_without_an_approver_ask_mode_denies(settings: Settings, workspace: Path) -> None:
    llm = ScriptedLLM([assistant("", WRITE), assistant("ok")])
    build_agent(ask_settings(settings), llm=llm).run("write")
    assert not (workspace / "notes.txt").exists()


def test_read_only_mode_hides_and_refuses_mutating_tools(
    settings: Settings, workspace: Path
) -> None:
    llm = ScriptedLLM([assistant("", WRITE), assistant("ok")])
    agent = build_agent(ask_settings(settings, Mode.READ_ONLY), llm=llm)

    agent.run("write anyway")

    offered = {t["function"]["name"] for t in llm.requests[0]["tools"]}
    assert offered == {"list_files", "read_file", "read_memory"}
    assert not (workspace / "notes.txt").exists()
    assert llm.requests[1]["messages"][-1]["content"] == (
        "Error: write_file is disabled in read-only mode."
    )


def test_approval_events_carry_the_preview(settings: Settings) -> None:
    approver = RecordingApprover(ApprovalResponse(Decision.DENY))
    agent = build_agent(
        ask_settings(settings),
        llm=ScriptedLLM([assistant("", WRITE), assistant("ok")]),
        approver=approver,
    )
    events: list[Event] = []
    agent.subscribe(events.append)

    agent.run("write")

    requested = next(e.to_dict() for e in events if e.type == "approval_requested")
    resolved = next(e.to_dict() for e in events if e.type == "approval_resolved")
    assert requested["preview"]["kind"] == "diff"
    assert "+hello" in requested["preview"]["content"]
    assert resolved == {
        "type": "approval_resolved",
        "request_id": requested["request_id"],
        "decision": "deny",
        "feedback": None,
    }


# --- previews -------------------------------------------------------------

registry = build_default_registry()


def test_write_preview_shows_a_diff_against_the_current_file(
    ctx: ToolContext, workspace: Path
) -> None:
    (workspace / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    preview = registry.preview("write_file", {"path": "a.py", "content": "x = 1\ny = 3\n"}, ctx)

    assert preview.title == "Overwrite a.py"
    assert "--- a/a.py" in preview.content
    assert "-y = 2\n+y = 3" in preview.content


def test_diff_marks_a_missing_final_newline() -> None:
    diff = unified_diff("one\ntwo", "one\ntwo\nthree\n", "notes.md")
    assert "-two\n\\ No newline at end of file\n+two\n+three\n" in diff
    assert "\\ No newline" not in unified_diff("a\n", "b\n", "x.txt")


def test_edit_preview(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.py").write_text("x = 1\n", encoding="utf-8")
    good = registry.preview("edit_file", {"path": "a.py", "old_text": "1", "new_text": "2"}, ctx)
    bad = registry.preview("edit_file", {"path": "a.py", "old_text": "zzz", "new_text": "2"}, ctx)

    assert "-x = 1\n+x = 2" in good.content
    assert bad.kind == "text"
    assert "will fail" in bad.content


def test_shell_and_memory_previews(ctx: ToolContext) -> None:
    shell = registry.preview("execute_shell", {"command": "make test"}, ctx)
    memory = registry.preview("write_memory", {"content": "# Likes tabs\n"}, ctx)

    assert (shell.kind, shell.content) == ("command", "make test")
    assert memory.kind == "diff"
    assert "+# Likes tabs" in memory.content


def test_preview_errors_do_not_crash(ctx: ToolContext) -> None:
    preview = registry.preview("write_file", {"path": "../escape", "content": "x"}, ctx)
    assert preview.kind == "text"
    assert "outside the workspace" in preview.content


# --- terminal approver ----------------------------------------------------


def terminal_approver(*answers: str) -> tuple[TerminalApprover, io.StringIO]:
    output = io.StringIO()
    pending = list(answers)
    approver = TerminalApprover(
        Console(file=output, width=80, color_system=None), lambda _: pending.pop(0)
    )
    return approver, output


REQUEST = ApprovalRequest(
    "execute_shell", {"command": "ls"}, Preview("command", "Run in the sandbox", "ls -la")
)


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["y"], ApprovalResponse(Decision.APPROVE)),
        (["maybe", "NO"], ApprovalResponse(Decision.DENY)),
        (["a"], ApprovalResponse(Decision.ALWAYS)),
        (["f", "run the tests first"], ApprovalResponse(Decision.DENY, "run the tests first")),
    ],
)
def test_terminal_approver(answers: list[str], expected: ApprovalResponse) -> None:
    approver, output = terminal_approver(*answers)
    assert approver.review(REQUEST) == expected
    assert "Run in the sandbox" in output.getvalue()
    assert "ls -la" in output.getvalue()


def test_mode_command(settings: Settings) -> None:
    from hermes.ui.repl import ChatApp

    output = io.StringIO()
    agent = build_agent(ask_settings(settings), llm=ScriptedLLM([]))
    app = ChatApp(
        settings, agent, console=Console(file=output, color_system=None), read_input=lambda _: ""
    )

    app.handle("/mode read-only")
    app.handle("/mode sideways")

    assert agent.policy.mode is Mode.READ_ONLY
    assert isinstance(agent.policy.approver, TerminalApprover)
    assert "Unknown mode 'sideways'" in output.getvalue()
