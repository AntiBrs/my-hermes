"""Render agent events in the terminal with rich.

``TerminalRenderer`` is an event listener. It shows a spinner while the
model is thinking, streams the answer as live-updating Markdown, and prints
each tool call as a compact line followed by a short preview of its result.
"""

from __future__ import annotations

import json
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.status import Status
from rich.text import Text

from ..events import (
    AssistantMessage,
    ContextCompressed,
    ContextWarning,
    Event,
    LlmCallStarted,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnStarted,
)
from ..pricing import format_tokens

RESULT_PREVIEW_LINES = 6


def describe_compaction(event: ContextCompressed) -> str:
    """One line saying how the conversation was shortened."""
    parts = []
    if event.trimmed_results:
        plural = "s" if event.trimmed_results != 1 else ""
        parts.append(f"cleared {event.trimmed_results} old tool output{plural}")
    if event.summarized_messages:
        plural = "s" if event.summarized_messages != 1 else ""
        parts.append(f"summarised {event.summarized_messages} older message{plural}")
    sizes = f"~{format_tokens(event.tokens_before)} → ~{format_tokens(event.tokens_after)} tokens"
    return f"Context: {' and '.join(parts)} ({sizes})."


def _shorten(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _line_count(text: str) -> int:
    return text.count("\n") + (1 if text and not text.endswith("\n") else 0)


def describe_call(name: str, arguments: dict[str, Any]) -> str:
    """A one-line, human-friendly summary of a tool call."""
    path = str(arguments.get("path", "."))
    if name == "write_file":
        return f"{path} ({_line_count(str(arguments.get('content', '')))} lines)"
    if name in ("read_file", "list_files", "edit_file"):
        return path
    if name == "execute_shell":
        return _shorten(str(arguments.get("command", "")))
    if name == "write_memory":
        return f"({len(str(arguments.get('content', '')))} characters)"
    if not arguments:
        return ""
    return _shorten(json.dumps(arguments, ensure_ascii=False))


def describe_result(name: str, ok: bool, result: str) -> tuple[str, str | None]:
    """Return (summary line, optional preview body) for a tool result."""
    if ok and name == "read_file":
        return f"Read {_line_count(result)} lines", None
    if ok and name == "read_memory":
        return "Read memory", None
    lines = result.rstrip().splitlines() or [""]
    summary, rest = lines[0], lines[1:]
    if not rest:
        return _shorten(summary, 160), None
    preview = rest[:RESULT_PREVIEW_LINES]
    hidden = len(rest) - len(preview)
    body = "\n".join(preview) + (f"\n… {hidden} more lines" if hidden > 0 else "")
    return _shorten(summary, 160), body


class TerminalRenderer:
    def __init__(self, console: Console) -> None:
        self.console = console
        self._status: Status | None = None
        self._live: Live | None = None
        self._buffer = ""
        self._last_shown = ""

    # --- listener ------------------------------------------------------

    def __call__(self, event: Event) -> None:
        if isinstance(event, TurnStarted):
            self._last_shown = ""
        elif isinstance(event, LlmCallStarted):
            self._spin("Thinking…")
        elif isinstance(event, TextDelta):
            self._stream(event.text)
        elif isinstance(event, AssistantMessage):
            self._finish_text(event.content)
        elif isinstance(event, ToolCallStarted):
            self.pause()
            detail = describe_call(event.name, event.arguments)
            self.console.print(
                Text.assemble(("● ", "cyan"), (event.name, "bold cyan"), ("  " + detail, "default"))
            )
            self._spin(f"Running {event.name}…")
        elif isinstance(event, ToolCallFinished):
            self.pause()
            self._print_result(event)
        elif isinstance(event, ContextCompressed):
            self.pause()
            self.console.print(f"[dim]{describe_compaction(event)}[/]")
        elif isinstance(event, ContextWarning):
            self.pause()
            self.console.print(f"[yellow]{escape(event.message)}[/]")
        elif isinstance(event, TurnFinished):
            self.pause()
            if event.answer and event.answer != self._last_shown:
                self.console.print(f"[yellow]{event.answer}[/]")
        elif isinstance(event, TurnFailed):
            self.pause()

    # --- helpers -------------------------------------------------------

    def pause(self) -> None:
        """Stop any spinner or live region, e.g. before asking the user something."""
        if self._status is not None:
            self._status.stop()
            self._status = None
        if self._live is not None:
            self._live.stop()
            self._live = None

    def _spin(self, message: str) -> None:
        self.pause()
        self._status = self.console.status(f"[dim]{message}[/]", spinner="dots")
        self._status.start()

    def _stream(self, text: str) -> None:
        if self._status is not None:
            self._status.stop()
            self._status = None
        self._buffer += text
        if not self.console.is_terminal:
            return  # no live updates when redirected: print once at the end
        if self._live is None:
            self.console.print()
            self._live = Live(
                Markdown(self._buffer),
                console=self.console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            self._live.start()
        else:
            self._live.update(Markdown(self._buffer))

    def _finish_text(self, content: str) -> None:
        if self._live is not None:
            self._live.update(Markdown(content))
            self.pause()
        else:
            self.pause()
            self.console.print()
            self.console.print(Markdown(content))
        self._buffer = ""
        self._last_shown = content

    def _print_result(self, event: ToolCallFinished) -> None:
        summary, body = describe_result(event.name, event.ok, event.result)
        mark, style = ("✓", "green") if event.ok else ("✗", "red")
        timing = f" · {event.duration_ms / 1000:.1f}s" if event.duration_ms >= 100 else ""
        self.console.print(
            Text.assemble(
                ("  └ ", "dim"),
                (mark + " ", style),
                (summary, "default" if event.ok else "red"),
                (timing, "dim"),
            )
        )
        if body:
            indented = "\n".join("    " + line for line in body.splitlines())
            self.console.print(Text(indented, style="dim"))
