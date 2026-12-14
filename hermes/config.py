"""Runtime settings, read from environment variables and an optional .env file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

from .approval import Mode

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from error


def _optional_int(env: Mapping[str, str], name: str) -> int | None:
    value = _int(env, name, 0)
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}.")
    return value or None


def _path(env: Mapping[str, str], name: str, default: Path) -> Path:
    raw = env.get(name)
    return Path(raw).expanduser().resolve() if raw else default.resolve()


@dataclass(frozen=True)
class Settings:
    """Everything that can be configured, in one immutable object.

    Settings are passed explicitly to the components that need them instead
    of being imported as module-level constants. This keeps modules
    importable without an API key and lets tests use temporary folders.
    """

    workspace_dir: Path
    data_dir: Path
    skills_dir: Path

    provider: str = "groq"
    model: str = "openai/gpt-oss-120b"
    reasoning_effort: str | None = "medium"
    # For the "openai" provider: any OpenAI-compatible server, e.g. Ollama.
    openai_base_url: str | None = None

    # Permission mode: ask (approve each change), auto, or read-only.
    mode: Mode = Mode.ASK

    max_agent_steps: int = 20
    max_tool_output: int = 12_000

    # Context management (see hermes/context.py). None means: look up the
    # model's window, and use 70% of it, capped at 200k tokens, as the budget.
    context_window: int | None = None
    context_budget: int | None = None
    max_summary_chars: int = 12_000

    sandbox_image: str = "my-hermes-sandbox:latest"
    sandbox_timeout_seconds: int = 30

    @property
    def memory_file(self) -> Path:
        return self.data_dir / "MEMORY.md"

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def prices_file(self) -> Path:
        return self.data_dir / "prices.json"

    @property
    def local_model(self) -> bool:
        """Whether the model runs on this machine (e.g. Ollama), so it costs nothing."""
        if self.provider != "openai" or not self.openai_base_url:
            return False
        return urlsplit(self.openai_base_url).hostname in {"localhost", "127.0.0.1", "::1"}

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        root: Path = PROJECT_ROOT,
        overrides: Mapping[str, str] | None = None,
    ) -> Settings:
        """Build settings from the environment (loading .env when env is None).

        ``overrides`` take precedence, which is how command-line flags win
        over environment variables.
        """
        if env is None:
            load_dotenv(root / ".env")
            env = os.environ
        env = {**env, **(overrides or {})}

        from .llm.factory import DEFAULT_MODELS, PROVIDERS

        provider = env.get("HERMES_PROVIDER", "").strip().lower() or cls.provider
        if provider not in PROVIDERS:
            raise ValueError(
                f"HERMES_PROVIDER must be one of {', '.join(PROVIDERS)}, got {provider!r}."
            )

        model = env.get("HERMES_MODEL", "").strip() or DEFAULT_MODELS[provider]
        if not model:
            raise ValueError(f"HERMES_MODEL must be set when HERMES_PROVIDER is {provider!r}.")

        # Reasoning effort is understood by Groq's reasoning models and by
        # Claude. Many OpenAI-compatible models reject it, so it is off by
        # default for that provider.
        default_effort = "" if provider == "openai" else "medium"
        effort = env.get("HERMES_REASONING_EFFORT", default_effort).strip()

        return cls(
            workspace_dir=_path(env, "HERMES_WORKSPACE", root / "workspace"),
            data_dir=_path(env, "HERMES_DATA_DIR", root / "data"),
            skills_dir=_path(env, "HERMES_SKILLS_DIR", root / "skills"),
            provider=provider,
            model=model,
            reasoning_effort=effort or None,
            openai_base_url=env.get("OPENAI_BASE_URL", "").strip() or None,
            mode=Mode.parse(env.get("HERMES_MODE", "") or cls.mode.value),
            max_agent_steps=_int(env, "HERMES_MAX_STEPS", cls.max_agent_steps),
            context_window=_optional_int(env, "HERMES_CONTEXT_WINDOW"),
            context_budget=_optional_int(env, "HERMES_CONTEXT_BUDGET"),
            sandbox_image=env.get("SANDBOX_IMAGE", cls.sandbox_image),
            sandbox_timeout_seconds=_int(
                env, "SANDBOX_TIMEOUT_SECONDS", cls.sandbox_timeout_seconds
            ),
        )

    def ensure_dirs(self) -> None:
        for directory in (self.workspace_dir, self.data_dir, self.skills_dir):
            directory.mkdir(parents=True, exist_ok=True)
