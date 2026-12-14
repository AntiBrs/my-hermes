"""Human-in-the-loop control over what the agent may do.

Three permission modes:

``ask``        (default) Tools that change state (writing files, editing,
               running commands, updating memory) need the user's approval.
               The user sees a diff or the exact command first.
``auto``       Everything runs without asking. For trusted, unattended use.
``read-only``  State-changing tools are removed from the model's tool list
               entirely, and refused if the model calls them anyway.

The policy only decides *whether* to ask. *How* to ask is the job of an
``Approver``: the terminal UI asks with a prompt, the web UI with buttons.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .tools import Tool
from .tools.preview import Preview


class Mode(str, Enum):
    ASK = "ask"
    AUTO = "auto"
    READ_ONLY = "read-only"

    @classmethod
    def parse(cls, value: str) -> Mode:
        try:
            return cls(value.strip().lower())
        except ValueError:
            options = ", ".join(mode.value for mode in cls)
            raise ValueError(f"Unknown mode {value!r}. Choose one of: {options}.") from None


class Decision(str, Enum):
    APPROVE = "approve"
    DENY = "deny"
    ALWAYS = "always"  # approve, and stop asking for this tool in this session


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    arguments: dict[str, Any]
    preview: Preview
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


@dataclass(frozen=True)
class ApprovalResponse:
    decision: Decision
    # Optional instruction from the user, passed to the model on a denial.
    feedback: str | None = None

    @property
    def approved(self) -> bool:
        return self.decision in (Decision.APPROVE, Decision.ALWAYS)


class Approver(Protocol):
    def review(self, request: ApprovalRequest) -> ApprovalResponse: ...


class DenyAll:
    """Refuses everything. A safe stand-in when no person can be asked."""

    def review(self, request: ApprovalRequest) -> ApprovalResponse:
        return ApprovalResponse(Decision.DENY, "No one is available to approve this action.")


@dataclass
class ApprovalPolicy:
    mode: Mode = Mode.ASK
    approver: Approver = field(default_factory=DenyAll)
    always_allowed: set[str] = field(default_factory=set)

    def is_available(self, tool: Tool) -> bool:
        """Whether the model may see and use the tool at all."""
        return not (self.mode is Mode.READ_ONLY and tool.mutating)

    def needs_approval(self, tool: Tool) -> bool:
        return self.mode is Mode.ASK and tool.mutating and tool.name not in self.always_allowed

    def review(self, request: ApprovalRequest) -> ApprovalResponse:
        response = self.approver.review(request)
        if response.decision is Decision.ALWAYS:
            self.always_allowed.add(request.tool)
        return response


def denial_message(response: ApprovalResponse) -> str:
    message = "The user declined this tool call. It was not executed."
    if response.feedback:
        message += f" The user said: {response.feedback}"
    return message
