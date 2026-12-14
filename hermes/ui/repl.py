"""The interactive terminal session: prompt, slash commands and rendering."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .. import __version__
from ..agent import Agent
from ..approval import Mode
from ..config import Settings
from ..llm.base import LLMError
from ..llm.factory import create_llm
from ..pricing import format_cost, format_tokens
from ..sessions import SessionRecorder, SessionStore
from .approve import TerminalApprover
from .render import TerminalRenderer

ReadInput = Callable[[str], str]


@dataclass(frozen=True)
class Command:
    name: str
    help: str
    handler: Callable[[ChatApp, str], bool | None]
    usage: str = ""


class ChatApp:
    """Runs the read-eval-print loop around an ``Agent``.

    Lines starting with ``/`` are commands handled here; everything else is
    sent to the agent. A command handler returns ``False`` to end the session.
    """

    def __init__(
        self,
        settings: Settings,
        agent: Agent,
        *,
        console: Console | None = None,
        read_input: ReadInput | None = None,
        recorder: SessionRecorder | None = None,
    ) -> None:
        self.settings = settings
        self.agent = agent
        self.recorder = recorder
        self.console = console or Console()
        self.renderer = TerminalRenderer(self.console)
        agent.subscribe(self.renderer)
        self._read_input = read_input or self._default_reader()
        # The terminal app is the one that can ask the user, so it installs
        # its approver into the agent's policy.
        agent.policy.approver = TerminalApprover(
            self.console, self._read_input, self.renderer.pause
        )
        self.commands: dict[str, Command] = {}
        for command in _BUILTIN_COMMANDS:
            self.add_command(command)

    def add_command(self, command: Command) -> None:
        self.commands[command.name] = command

    # --- main loop -----------------------------------------------------

    def run(self) -> int:
        self.print_banner()
        while True:
            try:
                line = self._read_input("❯ ").strip()  # noqa: RUF001
            except (EOFError, KeyboardInterrupt):
                self.console.print()
                return 0
            if not line:
                continue
            if not self.handle(line):
                return 0

    def handle(self, line: str) -> bool:
        """Process one line of input. Returns False when the session should end."""
        if line.lower() in {"exit", "quit"}:
            return False
        if line.startswith("/"):
            name, _, argument = line[1:].partition(" ")
            command = self.commands.get(name.lower())
            if command is None:
                self.console.print(f"[red]Unknown command /{name}.[/] Type /help for a list.")
                return True
            return command.handler(self, argument.strip()) is not False
        self.ask(line)
        return True

    def ask(self, message: str) -> None:
        try:
            self.agent.run(message)
        except KeyboardInterrupt:
            self.renderer.pause()
            self.console.print("[yellow]Interrupted.[/] The conversation is intact.")
        except LLMError as error:
            self.renderer.pause()
            self.console.print(f"[red]Error:[/] {error}")

    # --- presentation --------------------------------------------------

    def status_line(self) -> str:
        llm, mode = self.agent.llm, self.agent.policy.mode.value
        line = f"{llm.provider} · {llm.model} · {mode} mode"
        if self.recorder and self.recorder.meta.total_tokens:
            line += f" · {usage_summary(self.recorder)}"
        context = self.agent.context_manager
        if context is not None and context.last_input_tokens:
            line += (
                f" · context {format_tokens(context.last_input_tokens)}"
                f"/{format_tokens(context.budget)}"
            )
        return line

    def print_banner(self) -> None:
        sandbox_problem = self.agent.tool_context.sandbox.check()
        sandbox = f"[yellow]{sandbox_problem}[/]" if sandbox_problem else "[green]ready (Docker)[/]"
        body = (
            f"[bold]Hermes[/] {__version__}  [dim]·  {self.status_line()}[/]\n"
            f"[dim]Workspace[/] {self.settings.workspace_dir}\n"
            f"[dim]Sandbox[/]   {sandbox}\n"
            f"{self._session_line()}\n"
            "[dim]Type a request, or /help for commands. "
            "Alt+Enter adds a new line, Ctrl+C interrupts.[/]"
        )
        self.console.print(Panel(body, border_style="cyan", expand=False))
        self._print_recent_history()

    def _session_line(self) -> str:
        if self.recorder is None:
            return ""
        meta = self.recorder.meta
        if meta.message_count:
            return f"[dim]Session[/]   {meta.id} [dim](resumed: {meta.title})[/]\n"
        return f"[dim]Session[/]   {meta.id}\n"

    def _print_recent_history(self, exchanges: int = 2) -> None:
        """After resuming, show the end of the conversation for context."""
        visible = [
            m
            for m in self.agent.messages
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        for message in visible[-exchanges * 2 :]:
            if message["role"] == "user":
                self.console.print(f"[bold]❯[/] {message['content']}")  # noqa: RUF001
            else:
                self.console.print(Markdown(str(message["content"])))
        if visible:
            self.console.rule(style="dim")

    def _default_reader(self) -> ReadInput:
        if not sys.stdin.isatty():
            return input
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings

        bindings = KeyBindings()

        @bindings.add("escape", "enter")
        def _newline(event):  # type: ignore[no-untyped-def]
            event.current_buffer.insert_text("\n")

        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        session: PromptSession[str] = PromptSession(
            history=FileHistory(str(self.settings.data_dir / "prompt_history")),
            key_bindings=bindings,
            bottom_toolbar=lambda: f" {self.status_line()} ",
        )
        return lambda prompt: session.prompt(prompt)


# --- built-in commands --------------------------------------------------


def _help(app: ChatApp, _: str) -> None:
    table = Table(show_header=False, box=None, padding=(0, 2))
    for command in sorted(app.commands.values(), key=lambda c: c.name):
        table.add_row(f"[cyan]/{command.name}[/] {escape(command.usage)}", command.help)
    app.console.print(table)


def _tools(app: ChatApp, _: str) -> None:
    table = Table("Tool", "Changes state", "Description", box=None, padding=(0, 2))
    for tool in app.agent.tools:
        table.add_row(f"[cyan]{tool.name}[/]", "yes" if tool.mutating else "", tool.description)
    app.console.print(table)


def _memory(app: ChatApp, _: str) -> None:
    memory_file = app.settings.memory_file
    if not memory_file.exists() or not memory_file.read_text(encoding="utf-8").strip():
        app.console.print("[dim]Memory is empty.[/]")
        return
    app.console.print(
        Panel(Markdown(memory_file.read_text(encoding="utf-8")), title=str(memory_file))
    )


def _model(app: ChatApp, argument: str) -> None:
    if not argument:
        app.console.print(f"Current model: [cyan]{app.status_line()}[/]")
        return
    try:
        llm = create_llm(
            app.agent.llm.provider,
            argument,
            reasoning_effort=app.settings.reasoning_effort,
            base_url=app.settings.openai_base_url,
        )
    except LLMError as error:
        app.console.print(f"[red]{error}[/]")
        return
    app.agent.set_llm(llm)
    app.console.print(f"Switched to [cyan]{app.status_line()}[/].")


def _mode(app: ChatApp, argument: str) -> None:
    if not argument:
        app.console.print(
            f"Mode: [cyan]{app.agent.policy.mode.value}[/]. "
            "Options: ask (approve changes), auto (no prompts), read-only."
        )
        return
    try:
        app.agent.policy.mode = Mode.parse(argument)
    except ValueError as error:
        app.console.print(f"[red]{error}[/]")
        return
    app.agent.policy.always_allowed.clear()
    app.console.print(f"Mode set to [cyan]{app.agent.policy.mode.value}[/].")


def usage_summary(recorder: SessionRecorder) -> str:
    meta = recorder.meta
    text = f"{format_tokens(meta.total_tokens)} tokens"
    if meta.cost_usd or not meta.unpriced_calls:
        text += f" · ≈{format_cost(meta.cost_usd)}"
    return text


def _cost(app: ChatApp, _: str) -> None:
    if app.recorder is None:
        app.console.print("[dim]Usage is not being recorded.[/]")
        return
    meta = app.recorder.meta
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("Input tokens", f"{meta.input_tokens:,}")
    table.add_row("Output tokens", f"{meta.output_tokens:,}")
    cost = format_cost(meta.cost_usd)
    table.add_row("Estimated cost", f"{cost} (local model)" if app.settings.local_model else cost)
    app.console.print(table)
    if meta.unpriced_calls:
        app.console.print(
            f"[dim]{meta.unpriced_calls} call(s) used a model without a known price; "
            f"add it to {app.settings.prices_file} for a complete estimate.[/]"
        )


def _sessions(app: ChatApp, _: str) -> None:
    print_sessions(app.console, SessionStore(app.settings.sessions_dir))
    app.console.print("[dim]Resume one with: hermes chat --resume <id>[/]")


def print_sessions(console: Console, store: SessionStore, limit: int = 20) -> None:
    sessions = store.list()
    if not sessions:
        console.print("[dim]No saved sessions yet.[/]")
        return
    table = Table(box=None, padding=(0, 1))
    # The id is needed for --resume, so it must never be truncated.
    table.add_column("ID", no_wrap=True, min_width=20)
    table.add_column("Updated", no_wrap=True, min_width=16)
    table.add_column("Msgs", justify="right", no_wrap=True)
    table.add_column("Tokens", justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    # The title gets whatever width is left; the other columns never shrink.
    title_width = max(12, console.width - 66)
    table.add_column("Title", overflow="ellipsis", no_wrap=True, max_width=title_width)
    for meta in sessions[:limit]:
        table.add_row(
            f"[cyan]{meta.id}[/]",
            meta.updated_at[:16].replace("T", " "),
            str(meta.message_count),
            format_tokens(meta.total_tokens),
            format_cost(meta.cost_usd),
            meta.title,
        )
    console.print(table)


def _reset(app: ChatApp, _: str) -> None:
    app.agent.reset()
    if app.recorder is not None:
        app.recorder.start_new(app.agent.llm.provider, app.agent.llm.model)
    app.console.print("[dim]Started a new conversation.[/]")


def _clear(app: ChatApp, _: str) -> None:
    app.console.clear()


def _exit(app: ChatApp, _: str) -> bool:
    return False


_BUILTIN_COMMANDS = [
    Command("help", "Show this list.", _help),
    Command("tools", "List the tools Hermes can use.", _tools),
    Command("memory", "Show the persistent memory.", _memory),
    Command("model", "Show or switch the model.", _model, "[name]"),
    Command("mode", "Show or set the permission mode.", _mode, "[ask|auto|read-only]"),
    Command("cost", "Show token usage and estimated cost.", _cost),
    Command("sessions", "List saved sessions.", _sessions),
    Command("reset", "Start a new conversation.", _reset),
    Command("clear", "Clear the screen.", _clear),
    Command("exit", "Quit Hermes.", _exit),
]
