"""Tools the assistant can call."""

from __future__ import annotations

from . import files, memory, shell
from .context import ToolContext, ToolError
from .registry import Tool, ToolRegistry, ToolResult, tool


def build_default_registry() -> ToolRegistry:
    """Return a registry with every built-in tool."""
    registry = ToolRegistry()
    for module in (files, shell, memory):
        registry.add_module(module)
    return registry


__all__ = [
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "build_default_registry",
    "tool",
]
