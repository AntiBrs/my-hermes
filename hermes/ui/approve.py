"""Ask the user in the terminal before a state-changing tool runs."""

from __future__ import annotations

from collections.abc import Callable

from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from ..approval import ApprovalRequest, ApprovalResponse, Decision
from ..tools.preview import Preview

MAX_PREVIEW_LINES = 60

_CHOICES = {
    "y": Decision.APPROVE,
    "yes": Decision.APPROVE,
    "n": Decision.DENY,
    "no": Decision.DENY,
    "a": Decision.ALWAYS,
    "always": Decision.ALWAYS,
}


def render_preview(preview: Preview) -> Group:
    lines = preview.content.splitlines()
    shown = "\n".join(lines[:MAX_PREVIEW_LINES])
    body: Syntax | Text
    if preview.kind == "diff":
        body = Syntax(shown, "diff", theme="ansi_dark", background_color="default")
    elif preview.kind == "command":
        body = Syntax(shown, "bash", theme="ansi_dark", background_color="default", word_wrap=True)
    else:
        body = Text(shown)
    parts: list[Syntax | Text] = [body]
    if len(lines) > MAX_PREVIEW_LINES:
        parts.append(Text(f"… {len(lines) - MAX_PREVIEW_LINES} more lines", style="dim"))
    return Group(*parts)


class TerminalApprover:
    """Shows the preview and asks: [y]es, [n]o, [a]lways, or [f]eedback."""

    def __init__(
        self,
        console: Console,
        read_input: Callable[[str], str],
        before_prompt: Callable[[], None] | None = None,
    ) -> None:
        self.console = console
        self.read_input = read_input
        # Lets the renderer stop its spinner before we print.
        self.before_prompt = before_prompt

    def review(self, request: ApprovalRequest) -> ApprovalResponse:
        if self.before_prompt:
            self.before_prompt()
        self.console.print(
            Panel(
                render_preview(request.preview),
                title=f"[bold]{request.preview.title}[/]",
                title_align="left",
                border_style="yellow",
            )
        )
        while True:
            answer = self.read_input("Allow? [y]es / [n]o / [a]lways for this tool / [f]eedback: ")
            choice = answer.strip().lower()
            if choice in _CHOICES:
                return ApprovalResponse(_CHOICES[choice])
            if choice in ("f", "feedback"):
                feedback = self.read_input("What should Hermes do instead? ").strip()
                return ApprovalResponse(Decision.DENY, feedback or None)
            self.console.print("[dim]Please answer y, n, a or f.[/]")
