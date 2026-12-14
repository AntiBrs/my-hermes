"""Run shell commands in a short-lived, locked-down Docker container."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

# Exit codes produced by `timeout --signal=KILL` (137) and `timeout` (124).
_TIMEOUT_EXIT_CODES = {124, 137}

_ENGINE_ERRORS = (
    "Cannot connect to the Docker daemon",
    "error during connect",
    "docker_engine",
    "failed to connect to the docker API",
)


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int | None
    output: str
    timed_out: bool = False
    error: str | None = None  # set when the command could not be run at all

    def to_tool_output(self) -> str:
        if self.error:
            return f"Error: {self.error}"
        if self.timed_out:
            return f"Error: command exceeded the time limit.\n{self.output}".rstrip()
        if self.exit_code == 0:
            return self.output or "Command completed successfully."
        return f"Command exited with code {self.exit_code}.\n{self.output}".rstrip()


@dataclass(frozen=True)
class Sandbox:
    """Isolation settings for one workspace.

    Every command runs in a fresh container with:
    no network, a read-only root filesystem, all Linux capabilities dropped,
    no privilege escalation, a non-root user, and limits on processes,
    memory and CPU. Only the workspace is mounted, and it is the only
    writable location apart from a small, non-executable /tmp.
    """

    workspace: Path
    image: str = "my-hermes-sandbox:latest"
    timeout_seconds: int = 30
    memory: str = "512m"
    cpus: str = "1.0"
    pids_limit: int = 64

    def build_command(self, docker: str, command: str, container_name: str) -> list[str]:
        """Return the full `docker run` argument list (pure, so it can be tested)."""
        return [
            docker,
            "run",
            "--rm",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(self.pids_limit),
            "--memory",
            self.memory,
            "--cpus",
            self.cpus,
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=64m",
            "--mount",
            f"type=bind,source={self.workspace.resolve()},target=/workspace",
            "--workdir",
            "/workspace",
            self.image,
            "timeout",
            "--signal=KILL",
            f"{self.timeout_seconds}s",
            "/bin/sh",
            "-lc",
            command,
        ]

    def run(self, command: str) -> SandboxResult:
        if not command.strip():
            return SandboxResult(None, "", error="command must be a non-empty string.")

        docker = shutil.which("docker")
        if docker is None:
            return SandboxResult(None, "", error="Docker is not installed or is not on PATH.")

        container_name = f"my-hermes-sandbox-{uuid4().hex}"
        try:
            completed = subprocess.run(
                self.build_command(docker, command, container_name),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout_seconds + 5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self._force_remove(docker, container_name)
            return SandboxResult(None, "", timed_out=True)
        except OSError as error:
            return SandboxResult(None, "", error=f"unable to start Docker: {error}")

        output = "\n".join(
            part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
        )

        if completed.returncode in _TIMEOUT_EXIT_CODES:
            return SandboxResult(completed.returncode, output, timed_out=True)
        if completed.returncode != 0:
            if any(marker in output for marker in _ENGINE_ERRORS):
                return SandboxResult(
                    None, "", error="Docker is installed, but its engine is not running."
                )
            if "Unable to find image" in output:
                return SandboxResult(
                    None,
                    "",
                    error=(
                        f"sandbox image '{self.image}' is not available. "
                        f"Build it with: docker build -t {self.image} ."
                    ),
                )
        return SandboxResult(completed.returncode, output)

    def check(self) -> str | None:
        """Return a human-readable problem, or None if the sandbox is ready."""
        docker = shutil.which("docker")
        if docker is None:
            return "Docker is not installed, so execute_shell will not work."
        try:
            completed = subprocess.run(
                [docker, "image", "inspect", self.image],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return "Docker did not respond, so execute_shell may not work."
        if completed.returncode == 0:
            return None
        if any(marker in completed.stderr for marker in _ENGINE_ERRORS):
            return "Docker is not running. Start Docker Desktop to use execute_shell."
        return (
            f"Sandbox image '{self.image}' is missing. "
            f"Build it with: docker build -t {self.image} ."
        )

    @staticmethod
    def _force_remove(docker: str, container_name: str) -> None:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                [docker, "rm", "--force", container_name],
                capture_output=True,
                timeout=10,
                check=False,
            )
