"""Wiring: build a ready-to-use Agent from Settings.

This is the only place that knows how the parts fit together, which keeps
every other module free of global state and easy to test in isolation.
"""

from __future__ import annotations

from .agent import Agent
from .approval import ApprovalPolicy, Approver, DenyAll
from .config import Settings
from .context import ContextCompressor
from .llm.base import LLMClient, Message
from .llm.factory import create_llm as create_llm_for
from .prompts import build_system_prompt
from .sandbox import Sandbox
from .tools import ToolContext, build_default_registry


def create_llm(settings: Settings) -> LLMClient:
    return create_llm_for(
        settings.provider,
        settings.model,
        reasoning_effort=settings.reasoning_effort,
        base_url=settings.openai_base_url,
    )


def build_agent(
    settings: Settings,
    *,
    llm: LLMClient | None = None,
    messages: list[Message] | None = None,
    approver: Approver | None = None,
) -> Agent:
    """Build an agent.

    Without an ``approver``, calls that need approval are denied (``DenyAll``):
    a missing approver must never mean that everything runs unattended.
    """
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
        policy=ApprovalPolicy(settings.mode, approver or DenyAll()),
    )
