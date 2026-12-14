"""File tools, including the workspace boundary."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes.tools import ToolContext, build_default_registry

registry = build_default_registry()


def run(ctx: ToolContext, name: str, **arguments: object) -> tuple[bool, str]:
    result = registry.execute(name, arguments, ctx)
    return result.ok, result.content


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "sub/../../outside.txt",
        str(Path(os.path.abspath(os.sep)) / "outside.txt"),
    ],
)
@pytest.mark.parametrize("tool_name", ["read_file", "write_file", "list_files"])
def test_paths_outside_the_workspace_are_refused(
    ctx: ToolContext, workspace: Path, path: str, tool_name: str
) -> None:
    arguments: dict[str, object] = {"path": path}
    if tool_name == "write_file":
        arguments["content"] = "x"
    ok, content = run(ctx, tool_name, **arguments)

    assert not ok
    assert "outside the workspace" in content
    assert not (workspace.parent / "outside.txt").exists()


def test_symlink_pointing_outside_is_refused(
    ctx: ToolContext, workspace: Path, tmp_path: Path
) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    link = workspace / "link.txt"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("Creating symlinks needs extra privileges on this system.")

    ok, content = run(ctx, "read_file", path="link.txt")
    assert not ok
    assert "top secret" not in content


def test_write_read_and_list(ctx: ToolContext) -> None:
    assert run(ctx, "write_file", path="src/main.py", content="print('hi')\n") == (
        True,
        "Created src/main.py (1 line).",
    )
    assert run(ctx, "read_file", path="src/main.py") == (True, "print('hi')\n")
    assert run(ctx, "write_file", path="src/main.py", content="a\nb\n")[1] == (
        "Overwrote src/main.py (2 lines)."
    )
    assert run(ctx, "list_files") == (True, "[DIR]  src/")
    assert run(ctx, "list_files", path="src") == (True, "[FILE] src/main.py")


def test_list_empty_and_missing_directories(ctx: ToolContext) -> None:
    assert run(ctx, "list_files") == (True, "The directory is empty.")
    ok, content = run(ctx, "list_files", path="nope")
    assert not ok
    assert "does not exist" in content


def test_read_missing_and_binary_files(ctx: ToolContext, workspace: Path) -> None:
    assert not run(ctx, "read_file", path="missing.txt")[0]
    (workspace / "image.bin").write_bytes(b"\xff\xfe\x00\x81")
    ok, content = run(ctx, "read_file", path="image.bin")
    assert not ok
    assert "not a UTF-8 text file" in content


def test_edit_replaces_a_unique_match(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "app.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    assert run(ctx, "edit_file", path="app.py", old_text="y = 2", new_text="y = 3")[0]
    assert (workspace / "app.py").read_text(encoding="utf-8") == "x = 1\ny = 3\n"


@pytest.mark.parametrize(
    ("old_text", "message"),
    [("z = 9", "was not found"), ("= 1", "occurs 2 times"), ("", "must not be empty")],
)
def test_edit_rejects_missing_ambiguous_and_empty_matches(
    ctx: ToolContext, workspace: Path, old_text: str, message: str
) -> None:
    (workspace / "app.py").write_text("x = 1\ny = 1\n", encoding="utf-8")
    ok, content = run(ctx, "edit_file", path="app.py", old_text=old_text, new_text="!")
    assert not ok
    assert message in content
    assert (workspace / "app.py").read_text(encoding="utf-8") == "x = 1\ny = 1\n"


def test_memory_lives_outside_the_workspace(ctx: ToolContext, workspace: Path) -> None:
    assert run(ctx, "read_memory") == (True, "Memory is empty.")
    assert run(ctx, "write_memory", content="# Prefers tabs") == (True, "Memory updated.")
    assert run(ctx, "read_memory") == (True, "# Prefers tabs")

    assert workspace not in ctx.memory_file.parents
    assert not run(ctx, "read_file", path="../data/MEMORY.md")[0]
