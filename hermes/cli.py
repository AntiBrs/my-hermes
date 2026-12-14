"""Command-line entry point."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .app import build_agent
from .config import Settings
from .events import Event, ToolCallFinished, ToolCallStarted
from .llm.base import LLMError
from .llm.factory import PROVIDERS

EXIT_COMMANDS = {"exit", "quit", "/exit"}


def _print_event(event: Event) -> None:
    if isinstance(event, ToolCallStarted):
        print(f"\n[TOOL] {event.name} {event.arguments}")
    elif isinstance(event, ToolCallFinished):
        status = "ok" if event.ok else "failed"
        print(f"[RESULT: {status}, {event.duration_ms} ms]\n{event.result[:1000]}")


def chat(settings: Settings) -> int:
    try:
        agent = build_agent(settings)
    except LLMError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    agent.subscribe(_print_event)

    print(f"Hermes {__version__} - type 'exit' to quit.")
    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user_input:
            continue
        if user_input.lower() in EXIT_COMMANDS:
            return 0
        try:
            print(f"\nHermes > {agent.run(user_input)}")
        except KeyboardInterrupt:
            print("\n[Interrupted]")
        except LLMError as error:
            print(f"\n[ERROR] {error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes", description="A sandboxed AI coding assistant.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--provider", choices=PROVIDERS, help="Model provider (overrides HERMES_PROVIDER)."
    )
    parser.add_argument("--model", help="Model name (overrides HERMES_MODEL).")
    args = parser.parse_args(argv)

    overrides = {}
    if args.provider:
        overrides["HERMES_PROVIDER"] = args.provider
    if args.model:
        overrides["HERMES_MODEL"] = args.model
    try:
        settings = Settings.from_env(overrides=overrides)
    except ValueError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    return chat(settings)


if __name__ == "__main__":
    sys.exit(main())
