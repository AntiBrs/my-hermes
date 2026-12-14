"""Command-line entry point: `hermes [chat]`."""

from __future__ import annotations

import argparse
import sys

from rich.console import Console

from . import __version__
from .app import open_session
from .approval import Mode
from .config import Settings
from .llm.base import LLMError
from .llm.factory import PROVIDERS


def _add_common_options(parser: argparse.ArgumentParser, *, subcommand: bool = False) -> None:
    # On subcommands the defaults are suppressed: otherwise `hermes --model x chat`
    # would have its --model value overwritten by the subcommand's default None.
    default = argparse.SUPPRESS if subcommand else None
    parser.add_argument(
        "--provider",
        choices=PROVIDERS,
        default=default,
        help="model provider (overrides HERMES_PROVIDER)",
    )
    parser.add_argument("--model", default=default, help="model name (overrides HERMES_MODEL)")
    parser.add_argument(
        "--workspace", default=default, help="workspace folder (overrides HERMES_WORKSPACE)"
    )
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in Mode],
        default=default,
        help="ask: approve each change (default), auto: no prompts, read-only: no changes",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hermes",
        description="A sandboxed AI coding assistant for the terminal.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    _add_common_options(parser)
    subcommands = parser.add_subparsers(dest="command", metavar="command")

    chat = subcommands.add_parser("chat", help="start an interactive session (default)")
    _add_common_options(chat, subcommand=True)
    chat.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        metavar="ID",
        help="continue a saved session (the most recent one if no ID is given)",
    )

    web = subcommands.add_parser("web", help="start the browser interface")
    _add_common_options(web, subcommand=True)
    web.add_argument(
        "--host", default="127.0.0.1", help="address to listen on (default: 127.0.0.1)"
    )
    web.add_argument("--port", type=int, default=8765, help="port to listen on (default: 8765)")
    web.add_argument("--no-browser", action="store_true", help="do not open a browser window")

    sessions = subcommands.add_parser("sessions", help="list or delete saved sessions")
    _add_common_options(sessions, subcommand=True)
    sessions.add_argument("--delete", metavar="ID", help="delete a saved session")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    overrides = {}
    if args.provider:
        overrides["HERMES_PROVIDER"] = args.provider
    if args.model:
        overrides["HERMES_MODEL"] = args.model
    if args.workspace:
        overrides["HERMES_WORKSPACE"] = args.workspace
    if args.mode:
        overrides["HERMES_MODE"] = args.mode
    return Settings.from_env(overrides=overrides)


def run_chat(settings: Settings, console: Console, resume: str | None = None) -> int:
    from .ui.repl import ChatApp

    try:
        session = open_session(settings, resume=resume)
    except KeyError as error:
        console.print(f"[red]{error.args[0]}[/]")
        return 1
    return ChatApp(settings, session.agent, console=console, recorder=session.recorder).run()


def run_web(settings: Settings, console: Console, host: str, port: int, browser: bool) -> int:
    from .web.server import serve

    if host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            f"[yellow]Warning:[/] listening on {host} makes Hermes reachable from other "
            "machines. Anyone who obtains the page can run commands in your sandbox."
        )
    serve(settings, host=host, port=port, open_browser=browser)
    return 0


def run_sessions(settings: Settings, console: Console, delete: str | None) -> int:
    from .sessions import SessionStore
    from .ui.repl import print_sessions

    store = SessionStore(settings.sessions_dir)
    if delete:
        try:
            store.delete(delete)
        except KeyError as error:
            console.print(f"[red]{error.args[0]}[/]")
            return 1
        console.print(f"Deleted session {delete}.")
        return 0
    print_sessions(console, store)
    return 0


def configure_output_encoding() -> None:
    """Make sure printing symbols such as ● or ✓ can never crash the program.

    On Windows, redirected output falls back to a legacy code page (cp1252)
    that has no such characters. Redirected streams are switched to UTF-8;
    for any other stream, unprintable characters are replaced, not raised.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None or (stream.encoding or "").lower().replace("-", "") == "utf8":
            continue
        if stream.isatty():
            reconfigure(errors="replace")
        else:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    configure_output_encoding()
    args = build_parser().parse_args(argv)
    console = Console()
    try:
        settings = settings_from_args(args)
        if args.command == "sessions":
            return run_sessions(settings, console, args.delete)
        if args.command == "web":
            return run_web(settings, console, args.host, args.port, not args.no_browser)
        return run_chat(settings, console, getattr(args, "resume", None))
    except ValueError as error:
        console.print(f"[red]Configuration error:[/] {error}")
        return 2
    except LLMError as error:
        console.print(f"[red]Error:[/] {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
