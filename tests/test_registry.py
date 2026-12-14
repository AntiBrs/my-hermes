from __future__ import annotations

import pytest

from hermes.tools import ToolContext, ToolError, ToolRegistry, build_default_registry, tool


@tool()
def greet(ctx: ToolContext, name: str, times: int = 1, loud: bool | None = None) -> str:
    """Greet someone.

    Args:
        name: Who to greet.
        times: How many times to greet,
            on one line.
        loud: Shout the greeting.
    """
    text = " ".join([f"Hello {name}"] * times)
    return text.upper() if loud else text


@tool()
def explode(ctx: ToolContext) -> str:
    """Always fails."""
    raise RuntimeError("boom")


@tool()
def refuse(ctx: ToolContext) -> str:
    """Fails in an expected way."""
    raise ToolError("not allowed")


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    for function in (greet, explode, refuse):
        registry.add(function)
    return registry


def test_schema_is_generated_from_signature_and_docstring(registry: ToolRegistry) -> None:
    schema = registry.get("greet").schema()  # type: ignore[union-attr]

    assert schema["function"]["description"] == "Greet someone."
    parameters = schema["function"]["parameters"]
    assert parameters["required"] == ["name"]
    assert parameters["additionalProperties"] is False
    assert parameters["properties"] == {
        "name": {"type": "string", "description": "Who to greet."},
        "times": {"type": "integer", "description": "How many times to greet, on one line."},
        "loud": {"type": "boolean", "description": "Shout the greeting."},
    }


def test_context_parameter_is_hidden_from_the_model(registry: ToolRegistry) -> None:
    properties = registry.get("greet").parameters["properties"]  # type: ignore[union-attr]
    assert "ctx" not in properties


def test_execute_runs_the_tool(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = registry.execute("greet", {"name": "Ada", "times": 2}, ctx)
    assert result.ok
    assert result.content == "Hello Ada Hello Ada"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"name": "Ada", "timeout": 5}, "Unknown parameter(s) for greet: timeout"),
        ({}, "Missing required parameter(s) for greet: name"),
        ({"name": 42}, "'name' must be of type string"),
        ({"name": "Ada", "times": True}, "'times' must be of type integer"),
        ("not a dict", "must be a JSON object"),
    ],
)
def test_invalid_arguments_are_reported_not_raised(
    registry: ToolRegistry, ctx: ToolContext, arguments: object, message: str
) -> None:
    result = registry.execute("greet", arguments, ctx)
    assert not result.ok
    assert message in result.content


def test_unknown_tool_lists_available_tools(registry: ToolRegistry, ctx: ToolContext) -> None:
    result = registry.execute("delete_everything", {}, ctx)
    assert not result.ok
    assert "unknown tool" in result.content
    assert "greet" in result.content


def test_tool_errors_and_crashes_become_results(registry: ToolRegistry, ctx: ToolContext) -> None:
    expected = registry.execute("refuse", {}, ctx)
    crash = registry.execute("explode", {}, ctx)
    assert (expected.ok, expected.content) == (False, "Error: not allowed")
    assert not crash.ok
    assert "RuntimeError: boom" in crash.content


def test_duplicate_and_undecorated_tools_are_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError, match="already registered"):
        registry.add(greet)

    def plain(ctx: ToolContext) -> str:
        """Not a tool."""
        return ""

    with pytest.raises(ValueError, match="not decorated"):
        registry.add(plain)


def test_unsupported_annotations_fail_at_registration() -> None:
    @tool()
    def bad(ctx: ToolContext, items: list[str]) -> str:
        """Takes a list."""
        return ""

    with pytest.raises(TypeError, match="Unsupported"):
        ToolRegistry().add(bad)


def test_default_registry_exposes_every_builtin_tool() -> None:
    registry = build_default_registry()
    assert registry.names() == [
        "list_files",
        "read_file",
        "write_file",
        "edit_file",
        "execute_shell",
        "read_memory",
        "write_memory",
    ]
    mutating = {t.name for t in registry if t.mutating}
    assert mutating == {"write_file", "edit_file", "execute_shell", "write_memory"}


def test_subset_filters_tools(registry: ToolRegistry) -> None:
    only_greet = registry.subset(lambda t: t.name == "greet")
    assert only_greet.names() == ["greet"]
    assert registry.names() == ["greet", "explode", "refuse"]
