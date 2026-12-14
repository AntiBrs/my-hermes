"""File tools. Every path is resolved through ``ToolContext.resolve``."""

from __future__ import annotations

from .context import ToolContext, ToolError
from .preview import Preview, unified_diff
from .registry import tool


def _read_text(ctx: ToolContext, path: str) -> str:
    file_path = ctx.resolve(path)
    if not file_path.exists():
        raise ToolError(f"File does not exist: {path}")
    if not file_path.is_file():
        raise ToolError(f"Not a file: {path}")
    try:
        return file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ToolError(f"{path} is not a UTF-8 text file.") from error


@tool()
def list_files(ctx: ToolContext, path: str = ".") -> str:
    """List the files and subdirectories of a workspace directory.

    Args:
        path: Directory path relative to the workspace root. Defaults to the root.
    """
    directory = ctx.resolve(path)
    if not directory.exists():
        raise ToolError(f"Directory does not exist: {path}")
    if not directory.is_dir():
        raise ToolError(f"Not a directory: {path}")

    entries = sorted(directory.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
    if not entries:
        return "The directory is empty."
    return "\n".join(
        f"[DIR]  {ctx.display_path(item)}/" if item.is_dir() else f"[FILE] {ctx.display_path(item)}"
        for item in entries
    )


@tool()
def read_file(ctx: ToolContext, path: str) -> str:
    """Read the complete contents of a UTF-8 text file in the workspace.

    Args:
        path: File path relative to the workspace root.
    """
    return _read_text(ctx, path)


def _current_text(ctx: ToolContext, path: str) -> str:
    file_path = ctx.resolve(path)
    return file_path.read_text(encoding="utf-8") if file_path.is_file() else ""


def _preview_write(ctx: ToolContext, path: str, content: str) -> Preview:
    old = _current_text(ctx, path)
    title = f"Overwrite {path}" if ctx.resolve(path).exists() else f"Create {path}"
    return Preview("diff", title, unified_diff(old, content, path))


def _preview_edit(ctx: ToolContext, path: str, old_text: str, new_text: str) -> Preview:
    old = _current_text(ctx, path)
    if not old_text or old.count(old_text) != 1:
        return Preview(
            "text",
            f"Edit {path}",
            "The text to replace was not found exactly once, so this edit will fail.",
        )
    return Preview(
        "diff", f"Edit {path}", unified_diff(old, old.replace(old_text, new_text, 1), path)
    )


@tool(mutating=True, preview=_preview_write)
def write_file(ctx: ToolContext, path: str, content: str) -> str:
    """Create a file, or completely overwrite an existing one, in the workspace.

    Args:
        path: File path relative to the workspace root. Missing folders are created.
        content: The complete new content of the file.
    """
    file_path = ctx.resolve(path)
    if file_path.is_dir():
        raise ToolError(f"{path} is a directory.")
    existed = file_path.exists()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
    verb = "Overwrote" if existed else "Created"
    unit = "line" if lines == 1 else "lines"
    return f"{verb} {ctx.display_path(file_path)} ({lines} {unit})."


@tool(mutating=True, preview=_preview_edit)
def edit_file(ctx: ToolContext, path: str, old_text: str, new_text: str) -> str:
    """Replace one exact, unique text fragment in an existing workspace file.

    Args:
        path: File path relative to the workspace root.
        old_text: Text to replace. It must occur exactly once in the file.
        new_text: Replacement text.
    """
    if not old_text:
        raise ToolError("old_text must not be empty.")
    content = _read_text(ctx, path)
    occurrences = content.count(old_text)
    if occurrences == 0:
        raise ToolError(
            "old_text was not found in the file. Read the file and copy the text exactly."
        )
    if occurrences > 1:
        raise ToolError(
            f"old_text occurs {occurrences} times. Include more surrounding text to make it unique."
        )
    file_path = ctx.resolve(path)
    file_path.write_text(content.replace(old_text, new_text, 1), encoding="utf-8")
    return f"Updated {ctx.display_path(file_path)}."
