"""Previews: what a tool call is about to do, shown before the user approves it."""

from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass
from typing import Any, Literal

PreviewKind = Literal["diff", "command", "text"]


@dataclass(frozen=True)
class Preview:
    kind: PreviewKind
    title: str
    content: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def unified_diff(old: str, new: str, path: str) -> str:
    """A standard unified diff, as `git diff` would show it."""
    lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}" if old else "/dev/null",
        tofile=f"b/{path}",
    )
    text = "".join(line if line.endswith("\n") else line + "\n" for line in lines)
    return text or "(no changes)\n"
