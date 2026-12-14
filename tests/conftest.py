"""Shared test fixtures.

The central piece is ``ScriptedLLM``: a fake model that returns pre-written
responses. It lets the tests exercise the complete agent loop (tool calls,
results, final answers) without network access or an API key.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from hermes.approval import Mode
from hermes.config import Settings
from hermes.llm.base import Completion, Message, Usage
from hermes.sandbox import Sandbox
from hermes.tools import ToolContext


def tool_call(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def assistant(content: str = "", *calls: dict[str, Any]) -> Message:
    message: Message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = list(calls)
    return message


class ScriptedLLM:
    """A fake LLMClient that replays scripted responses in order."""

    provider = "fake"

    def __init__(
        self,
        responses: list[Message | Callable[[list[Message]], Message]],
        usage: Usage | None = None,
        model: str = "fake-model",
    ) -> None:
        self.responses = list(responses)
        self.usage = usage or Usage(100, 20)
        self.model = model
        self.requests: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> Completion:
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools})
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses.")
        response = self.responses.pop(0)
        message = response(messages) if callable(response) else response
        if on_text and message.get("content"):
            for word in str(message["content"]).split(" "):
                on_text(word + " ")
        return Completion(dict(message), self.usage, "stop")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "testing.md").write_text("# Testing skill\nAlways run the tests.", encoding="utf-8")
    result = Settings(
        workspace_dir=tmp_path / "workspace",
        data_dir=tmp_path / "data",
        skills_dir=skills,
        mode=Mode.AUTO,
    )
    result.ensure_dirs()
    return result


@pytest.fixture
def workspace(settings: Settings) -> Path:
    return settings.workspace_dir


@pytest.fixture
def ctx(settings: Settings) -> ToolContext:
    return ToolContext(
        workspace=settings.workspace_dir,
        memory_file=settings.memory_file,
        sandbox=Sandbox(settings.workspace_dir),
    )
