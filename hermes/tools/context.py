"""State shared by all tools during one agent session."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..sandbox import Sandbox


class ToolError(Exception):
    """An expected failure, reported to the model as a normal error result."""


@dataclass
class ToolContext:
    workspace: Path
    memory_file: Path
    sandbox: Sandbox

    def resolve(self, relative_path: str) -> Path:
        """Resolve a model-supplied path and refuse anything outside the workspace.

        ``resolve()`` follows symlinks and normalises ``..``, so the check also
        covers absolute paths, traversal and links that point elsewhere.
        """
        root = self.workspace.resolve()
        candidate = (root / relative_path).resolve()
        if candidate != root and root not in candidate.parents:
            raise ToolError(f"The path {relative_path!r} is outside the workspace.")
        return candidate

    def display_path(self, path: Path) -> str:
        """Return a workspace-relative path with forward slashes."""
        relative = path.resolve().relative_to(self.workspace.resolve())
        return relative.as_posix() or "."
