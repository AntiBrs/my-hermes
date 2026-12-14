"""A small tool registry: one decorated function per tool.

Before this module, adding a tool meant editing three places (the function,
a hand-written JSON schema and an if/elif dispatcher). Forgetting the last
one is exactly how ``read_memory`` ended up advertised but unusable. Here the
schema is generated from the function's signature and docstring, so the
three can no longer drift apart.

A tool function looks like this::

    @tool(mutating=True)
    def write_file(ctx: ToolContext, path: str, content: str) -> str:
        \"\"\"Create or overwrite a file in the workspace.

        Args:
            path: File path relative to the workspace root.
            content: Complete new file content.
        \"\"\"

The first parameter is always the ``ToolContext`` and is hidden from the
model. Every other parameter becomes a JSON-schema property.
"""

from __future__ import annotations

import inspect
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Union

from .context import ToolContext, ToolError
from .preview import Preview

__all__ = ["Tool", "ToolContext", "ToolError", "ToolRegistry", "ToolResult", "tool"]

ToolFunction = Callable[..., str]
PreviewFunction = Callable[..., Preview]

_JSON_TYPES: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    content: str


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    function: ToolFunction
    # Mutating tools change state (files, memory, processes). They are
    # removed in read-only mode and need approval in "ask" mode.
    mutating: bool = False
    # Describes what a call would do, for the approval prompt.
    preview: PreviewFunction | None = None

    def schema(self) -> dict[str, Any]:
        """Return the tool in the OpenAI-style function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into a summary and per-argument text."""
    if not doc:
        return "", {}

    doc = inspect.cleandoc(doc)
    summary_part, _, args_part = doc.partition("\nArgs:\n")
    summary = " ".join(summary_part.split())

    descriptions: dict[str, str] = {}
    current: str | None = None
    for line in args_part.splitlines():
        match = re.match(r"^\s{2,}(\w+):\s*(.*)$", line)
        if match and len(line) - len(line.lstrip()) <= 4:
            current = match.group(1)
            descriptions[current] = match.group(2).strip()
        elif current and line.strip():
            descriptions[current] += " " + line.strip()
        elif not line.strip():
            current = None
    return summary, descriptions


def _json_type(annotation: Any) -> tuple[str, bool]:
    """Map a Python annotation to (json type, is_optional)."""
    origin = typing.get_origin(annotation)
    if origin in (Union, types.UnionType):
        members = [arg for arg in typing.get_args(annotation) if arg is not type(None)]
        if len(members) != 1:
            raise TypeError(f"Unsupported union annotation: {annotation!r}")
        json_type, _ = _json_type(members[0])
        return json_type, True

    if annotation not in _JSON_TYPES:
        raise TypeError(f"Unsupported tool parameter type: {annotation!r}")
    return _JSON_TYPES[annotation], False


def build_parameters(function: ToolFunction) -> dict[str, Any]:
    """Generate a JSON schema for every parameter after the context."""
    signature = inspect.signature(function)
    hints = typing.get_type_hints(function)
    _, arg_docs = _parse_docstring(function.__doc__)

    properties: dict[str, Any] = {}
    required: list[str] = []

    for index, (name, parameter) in enumerate(signature.parameters.items()):
        if index == 0:
            continue  # the ToolContext
        json_type, optional = _json_type(hints[name])
        prop: dict[str, Any] = {"type": json_type}
        if name in arg_docs:
            prop["description"] = arg_docs[name]
        properties[name] = prop
        if parameter.default is inspect.Parameter.empty and not optional:
            required.append(name)

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        schema["required"] = required
    return schema


def validate_arguments(tool: Tool, arguments: Any) -> dict[str, Any]:
    """Check model-supplied arguments against the tool's schema.

    Models occasionally invent parameters or send the wrong types. A clear
    message lets the model correct itself on the next step, where a raw
    ``TypeError`` from Python would not.
    """
    if not isinstance(arguments, dict):
        raise ToolError("Tool arguments must be a JSON object.")

    properties: dict[str, Any] = tool.parameters["properties"]
    unknown = sorted(set(arguments) - set(properties))
    if unknown:
        raise ToolError(
            f"Unknown parameter(s) for {tool.name}: {', '.join(unknown)}. "
            f"Accepted parameters: {', '.join(properties) or 'none'}."
        )

    missing = [name for name in tool.parameters.get("required", []) if name not in arguments]
    if missing:
        raise ToolError(f"Missing required parameter(s) for {tool.name}: {', '.join(missing)}.")

    for name, value in arguments.items():
        if value is None:
            continue
        expected = properties[name]["type"]
        valid = {
            "string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
        }[expected]
        if not valid:
            raise ToolError(f"Parameter {name!r} must be of type {expected}.")
    return arguments


_MARKER = "__hermes_tool__"


@dataclass(frozen=True)
class _ToolSpec:
    name: str | None
    mutating: bool
    preview: PreviewFunction | None


def tool(
    name: str | None = None,
    *,
    mutating: bool = False,
    preview: PreviewFunction | None = None,
) -> Callable[[ToolFunction], ToolFunction]:
    """Mark a function as a tool. ``ToolRegistry.add`` turns it into a ``Tool``.

    The decorator only attaches metadata and returns the function unchanged,
    so tool functions stay ordinary, directly testable Python functions.
    """

    def decorator(function: ToolFunction) -> ToolFunction:
        setattr(function, _MARKER, _ToolSpec(name, mutating, preview))
        return function

    return decorator


@dataclass
class ToolRegistry:
    _tools: dict[str, Tool] = field(default_factory=dict)

    def add(self, function: ToolFunction) -> Tool:
        """Register a function decorated with ``@tool``."""
        spec: _ToolSpec | None = getattr(function, _MARKER, None)
        if spec is None:
            raise ValueError(f"{function.__name__} is not decorated with @tool.")
        tool_name = spec.name or function.__name__
        if tool_name in self._tools:
            raise ValueError(f"Tool {tool_name!r} is already registered.")
        description, _ = _parse_docstring(function.__doc__)
        if not description:
            raise ValueError(f"Tool {tool_name!r} needs a docstring.")
        registered = Tool(
            name=tool_name,
            description=description,
            parameters=build_parameters(function),
            function=function,
            mutating=spec.mutating,
            preview=spec.preview,
        )
        self._tools[tool_name] = registered
        return registered

    def add_module(self, module: types.ModuleType) -> None:
        """Register every ``@tool`` function defined in a module, in source order."""
        for value in vars(module).values():
            if callable(value) and hasattr(value, _MARKER) and value.__module__ == module.__name__:
                self.add(value)

    def subset(self, include: Callable[[Tool], bool]) -> ToolRegistry:
        """Return a new registry containing only the matching tools."""
        return ToolRegistry({name: t for name, t in self._tools.items() if include(t)})

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def __iter__(self) -> typing.Iterator[Tool]:
        return iter(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def check(self, name: str, arguments: Any) -> str | None:
        """Return an error message if the call is invalid, without running it."""
        tool = self.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}. Available tools: {', '.join(self._tools)}."
        try:
            validate_arguments(tool, arguments)
        except ToolError as error:
            return f"Error: {error}"
        return None

    def preview(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> Preview:
        """Describe what a (valid) call would do. Never raises."""
        tool = self.get(name)
        if tool is not None and tool.preview is not None:
            try:
                return tool.preview(ctx, **arguments)
            except Exception as error:
                return Preview("text", f"{name} (preview unavailable)", f"{error}")
        lines = "\n".join(f"{key}: {value}" for key, value in arguments.items())
        return Preview("text", name, lines or "(no arguments)")

    def execute(self, name: str, arguments: Any, ctx: ToolContext) -> ToolResult:
        """Validate and run a tool. Never raises: errors become results."""
        tool = self.get(name)
        if tool is None:
            available = ", ".join(self._tools)
            return ToolResult(False, f"Error: unknown tool {name!r}. Available tools: {available}.")
        try:
            validated = validate_arguments(tool, arguments)
            return ToolResult(True, tool.function(ctx, **validated))
        except ToolError as error:
            return ToolResult(False, f"Error: {error}")
        except Exception as error:  # a bug in a tool must not crash the agent
            return ToolResult(
                False, f"Error: {name} failed unexpectedly: {type(error).__name__}: {error}"
            )
