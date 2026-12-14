"""Wiring: build a ready-to-use Agent from Settings.

This is the only place that knows how the parts fit together, which keeps
every other module free of global state and easy to test in isolation.
"""

from __future__ import annotations

import os

from .agent import Agent
from .config import Settings
from .context import ContextCompressor
from .llm.base import LLMClient, Message
from .llm.chat_completions import create_groq_client
from .prompts import build_system_prompt
from .sandbox import Sandbox
from .tools import ToolContext, build_default_registry


def create_llm(settings: Settings) -> LLMClient:
    return create_groq_client(
        os.environ.get("GROQ_API_KEY"), settings.model, settings.reasoning_effort
    )


def build_agent(
    settings: Settings,
    *,
    llm: LLMClient | None = None,
    messages: list[Message] | None = None,
) -> Agent:
    settings.ensure_dirs()
    llm = llm or create_llm(settings)
    sandbox = Sandbox(
        workspace=settings.workspace_dir,
        image=settings.sandbox_image,
        timeout_seconds=settings.sandbox_timeout_seconds,
    )
    context = ToolContext(
        workspace=settings.workspace_dir,
        memory_file=settings.memory_file,
        sandbox=sandbox,
    )
    compressor = ContextCompressor(
        llm,
        summarize_after_messages=settings.summarize_after_messages,
        keep_recent_messages=settings.keep_recent_messages,
        max_summary_chars=settings.max_summary_chars,
    )
    return Agent(
        llm,
        build_default_registry(),
        context,
        build_system_prompt(settings.skills_dir),
        messages=messages,
        max_steps=settings.max_agent_steps,
        max_tool_output=settings.max_tool_output,
        compressor=compressor,
    )
