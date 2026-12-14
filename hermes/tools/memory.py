"""Persistent memory tools.

Memory lives in the data directory, outside the workspace, so the file tools
and the sandboxed shell cannot read or alter it. A file in the workspace
containing a prompt injection therefore cannot quietly rewrite the
assistant's long-term memory: only these two tools touch it, and in "ask"
mode writing requires the user's approval.
"""

from __future__ import annotations

from .context import ToolContext
from .preview import Preview, unified_diff
from .registry import tool


@tool()
def read_memory(ctx: ToolContext) -> str:
    """Read the assistant's persistent memory of long-term preferences and decisions."""
    if not ctx.memory_file.exists():
        return "Memory is empty."
    return ctx.memory_file.read_text(encoding="utf-8") or "Memory is empty."


def _preview_memory(ctx: ToolContext, content: str) -> Preview:
    old = ctx.memory_file.read_text(encoding="utf-8") if ctx.memory_file.exists() else ""
    return Preview("diff", "Update persistent memory", unified_diff(old, content, "MEMORY.md"))


@tool(mutating=True, preview=_preview_memory)
def write_memory(ctx: ToolContext, content: str) -> str:
    """Replace the persistent memory. Store only information that stays useful long-term.

    Args:
        content: The complete new memory, in Markdown. Never include secrets.
    """
    ctx.memory_file.parent.mkdir(parents=True, exist_ok=True)
    ctx.memory_file.write_text(content, encoding="utf-8")
    return "Memory updated."
