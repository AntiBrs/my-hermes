"""Sandbox isolation. The Docker command is checked without running Docker;
a real container run is marked `docker` and skipped when Docker is unavailable."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from hermes.sandbox import Sandbox, SandboxResult
from hermes.tools import ToolContext, build_default_registry


def flag_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_docker_command_applies_every_isolation_setting(tmp_path: Path) -> None:
    sandbox = Sandbox(tmp_path, image="img:1", timeout_seconds=7)
    command = sandbox.build_command("docker", "echo hi", "box-1")

    assert command[:3] == ["docker", "run", "--rm"]
    assert flag_value(command, "--network") == "none"
    assert "--read-only" in command
    assert flag_value(command, "--cap-drop") == "ALL"
    assert flag_value(command, "--security-opt") == "no-new-privileges"
    assert flag_value(command, "--pids-limit") == "64"
    assert flag_value(command, "--memory") == "512m"
    assert flag_value(command, "--cpus") == "1.0"
    assert flag_value(command, "--tmpfs").startswith("/tmp:rw,noexec,nosuid")
    assert flag_value(command, "--mount") == (
        f"type=bind,source={tmp_path.resolve()},target=/workspace"
    )
    assert command[-7:] == ["img:1", "timeout", "--signal=KILL", "7s", "/bin/sh", "-lc", "echo hi"]


def test_command_is_passed_as_one_argument_not_through_a_host_shell(tmp_path: Path) -> None:
    hostile = "echo safe; rm -rf / && $(whoami)"
    command = Sandbox(tmp_path).build_command("docker", hostile, "box")
    assert command[-1] == hostile


def test_empty_command_is_rejected(tmp_path: Path) -> None:
    assert Sandbox(tmp_path).run("   ").to_tool_output() == (
        "Error: command must be a non-empty string."
    )


def test_missing_docker_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert "Docker is not installed" in Sandbox(tmp_path).run("ls").to_tool_output()


@pytest.mark.parametrize(
    ("returncode", "stderr", "expected"),
    [
        (0, "", "Command completed successfully."),
        (2, "boom", "Command exited with code 2.\nboom"),
        (137, "", "Error: command exceeded the time limit."),
        (
            1,
            "Cannot connect to the Docker daemon",
            "Error: Docker is installed, but its engine is not running.",
        ),
        (
            125,
            "Unable to find image 'x'",
            "Error: sandbox image 'my-hermes-sandbox:latest' is not available.",
        ),
    ],
)
def test_results_are_translated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int, stderr: str, expected: str
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: "docker")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, returncode, "", stderr),
    )
    assert Sandbox(tmp_path).run("ls").to_tool_output().startswith(expected)


def test_host_side_timeout_removes_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(shutil, "which", lambda name: "docker")
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = Sandbox(tmp_path).run("sleep 999")
    assert result == SandboxResult(None, "", timed_out=True)
    assert calls[1][:3] == ["docker", "rm", "--force"]


def _docker_ready() -> bool:
    return Sandbox(Path.cwd()).check() is None


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ready(), reason="Docker or the sandbox image is not available.")
def test_real_container_is_isolated(tmp_path: Path) -> None:
    # The container user (uid 10001) must be able to write to the workspace.
    tmp_path.chmod(0o777)
    sandbox = Sandbox(tmp_path, timeout_seconds=20)

    assert sandbox.run("echo hello > out.txt && cat out.txt").output == "hello"
    assert (tmp_path / "out.txt").read_text().strip() == "hello"
    assert sandbox.run("touch /etc/evil").exit_code != 0
    assert sandbox.run("id -u").output == "10001"
    network = sandbox.run(
        "python -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\""
    )
    assert network.exit_code != 0


@pytest.mark.parametrize(
    ("result", "ok", "content"),
    [
        (SandboxResult(0, "hi"), True, "hi"),
        (SandboxResult(1, "boom"), False, "Error: Command exited with code 1.\nboom"),
        (SandboxResult(None, "", timed_out=True), False, "Error: command exceeded the time limit."),
        (
            SandboxResult(None, "", error="Docker is not running."),
            False,
            "Error: Docker is not running.",
        ),
    ],
)
def test_shell_tool_reports_failures_as_failed_calls(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch, result: SandboxResult, ok: bool, content: str
) -> None:
    monkeypatch.setattr(Sandbox, "run", lambda self, command: result)
    outcome = build_default_registry().execute("execute_shell", {"command": "x"}, ctx)
    assert (outcome.ok, outcome.content) == (ok, content)
