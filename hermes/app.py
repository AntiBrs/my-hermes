"""Wiring: build a ready-to-use Agent from Settings.

This is the only place that knows how the parts fit together, which keeps
every other module free of global state and easy to test in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

from .agent import Agent
from .approval import ApprovalPolicy, Approver, DenyAll
from .config import Settings
from .context import ContextManager
from .llm.base import LLMClient, Message
from .llm.factory import create_llm as create_llm_for
from .pricing import PriceTable
from .prompts import build_system_prompt
from .sandbox import Sandbox
from .sessions import SessionMeta, SessionRecorder, SessionStore, new_session_id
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
    context_manager = ContextManager(
        llm,
        context_window=settings.context_window,
        context_budget=settings.context_budget,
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
        context_manager=context_manager,
        policy=ApprovalPolicy(settings.mode, approver or DenyAll()),
    )


@dataclass
class Session:
    """An agent plus the recorder that persists it."""

    agent: Agent
    recorder: SessionRecorder

    @property
    def meta(self) -> SessionMeta:
        return self.recorder.meta

    def new_conversation(self) -> None:
        self.agent.reset()
        self.recorder.start_new(self.agent.llm.provider, self.agent.llm.model)


def open_session(
    settings: Settings,
    *,
    resume: str | None = None,
    llm: LLMClient | None = None,
    approver: Approver | None = None,
) -> Session:
    """Create a recorded session, or resume a saved one by id or id prefix.

    ``resume="latest"`` continues the most recently updated session.
    """
    store = SessionStore(settings.sessions_dir)
    messages: list[Message] | None = None
    if resume is not None:
        if resume == "latest":
            latest = store.latest()
            if latest is None:
                raise KeyError("There are no saved sessions to resume.")
            resume = latest.id
        meta, messages = store.load(resume)
    agent = build_agent(settings, llm=llm, messages=messages, approver=approver)
    if resume is None:
        meta = SessionMeta(new_session_id(), agent.llm.provider, agent.llm.model)
    recorder = SessionRecorder(
        store, meta, agent, PriceTable.load(settings.prices_file, local=settings.local_model)
    )
    agent.subscribe(recorder)
    return Session(agent, recorder)
