"""Create the configured model client."""

from __future__ import annotations

import os
from collections.abc import Mapping

from .base import LLMClient, LLMError

PROVIDERS = ("groq", "openai", "anthropic")

DEFAULT_MODELS: dict[str, str | None] = {
    "groq": "openai/gpt-oss-120b",
    "anthropic": "claude-opus-5-5",
    # OpenAI-compatible servers host very different models, so there is no
    # sensible default: HERMES_MODEL must name one.
    "openai": None,
}


def create_llm(
    provider: str,
    model: str,
    *,
    reasoning_effort: str | None = None,
    base_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> LLMClient:
    env = os.environ if env is None else env
    if provider == "groq":
        from .chat_completions import create_groq_client

        return create_groq_client(env.get("GROQ_API_KEY"), model, reasoning_effort)
    if provider == "openai":
        from .chat_completions import create_openai_client

        return create_openai_client(env.get("OPENAI_API_KEY"), model, base_url, reasoning_effort)
    if provider == "anthropic":
        from .anthropic import create_anthropic_client

        return create_anthropic_client(model, reasoning_effort)
    raise LLMError(f"Unknown provider {provider!r}. Choose one of: {', '.join(PROVIDERS)}.")
