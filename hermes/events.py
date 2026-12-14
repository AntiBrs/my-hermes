"""Events emitted by the agent while it works.

The agent does not print anything itself. It reports what happens through
these small immutable objects, and any number of listeners react to them:
the terminal UI renders them, the web server forwards them to the browser,
and the tracer writes them to disk. This keeps the agent loop independent
of every user interface.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Event:
    @property
    def type(self) -> str:
        """Snake-case event name, e.g. ``tool_call_started``."""
        return re.sub(r"(?<!^)(?=[A-Z])", "_", type(self).__name__).lower()

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **asdict(self)}


@dataclass(frozen=True)
class TurnStarted(Event):
    user_message: str


@dataclass(frozen=True)
class LlmCallStarted(Event):
    step: int


@dataclass(frozen=True)
class LlmCallFinished(Event):
    """Token usage of one model request (a turn step, or a context summary)."""

    step: int
    model: str
    input_tokens: int
    output_tokens: int
    duration_ms: int
    stop_reason: str | None = None
    purpose: str = "turn"


@dataclass(frozen=True)
class TextDelta(Event):
    """A fragment of the model's answer, for streaming display."""

    text: str


@dataclass(frozen=True)
class AssistantMessage(Event):
    """The complete text of one model response (may precede tool calls)."""

    content: str


@dataclass(frozen=True)
class ToolCallStarted(Event):
    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCallFinished(Event):
    call_id: str
    name: str
    ok: bool
    result: str
    duration_ms: int


@dataclass(frozen=True)
class ContextCompressed(Event):
    """The conversation was shortened to fit the context budget."""

    summarized_messages: int  # messages replaced by a summary
    trimmed_results: int  # old tool results replaced by a short note
    tokens_before: int  # estimated request size before and after
    tokens_after: int


@dataclass(frozen=True)
class ContextWarning(Event):
    """Something went wrong while shortening the conversation; the turn goes on."""

    message: str


@dataclass(frozen=True)
class TurnFinished(Event):
    answer: str


@dataclass(frozen=True)
class TurnFailed(Event):
    error: str


@dataclass(frozen=True)
class ApprovalRequested(Event):
    request_id: str
    tool: str
    arguments: dict[str, Any]
    preview: dict[str, Any]


@dataclass(frozen=True)
class ApprovalResolved(Event):
    request_id: str
    decision: str
    feedback: str | None = None


Listener = Callable[[Event], None]
