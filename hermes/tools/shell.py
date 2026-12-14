"""The sandboxed shell tool."""

from __future__ import annotations

from .context import ToolContext
from .registry import tool


@tool(mutating=True)
def execute_shell(ctx: ToolContext, command: str) -> str:
    """Run a non-interactive shell command in the isolated Docker sandbox.

    The workspace is mounted at /workspace and is the working directory. The
    sandbox has no network access, and only the workspace is writable.

    Args:
        command: Shell command to run, for example "python main.py".
    """
    return ctx.sandbox.run(command).to_tool_output()
