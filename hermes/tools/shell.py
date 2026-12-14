"""The sandboxed shell tool."""

from __future__ import annotations

from .context import ToolContext, ToolError
from .preview import Preview
from .registry import tool


def _preview_shell(ctx: ToolContext, command: str) -> Preview:
    return Preview("command", "Run in the sandbox", command)


@tool(mutating=True, preview=_preview_shell)
def execute_shell(ctx: ToolContext, command: str) -> str:
    """Run a non-interactive shell command in the isolated Docker sandbox.

    The workspace is mounted at /workspace and is the working directory. The
    sandbox has no network access, and only the workspace is writable.

    Args:
        command: Shell command to run, for example "python main.py".
    """
    result = ctx.sandbox.run(command)
    output = result.to_tool_output()
    if result.error or result.timed_out or result.exit_code != 0:
        # Reported as a failed tool call, so the UI and the model both see it.
        raise ToolError(output.removeprefix("Error: "))
    return output
