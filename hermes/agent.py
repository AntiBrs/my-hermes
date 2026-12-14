"""The agent loop: ask the model, run the tools it requests, repeat."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from .approval import ApprovalPolicy, ApprovalRequest, Mode, denial_message
from .context import ContextChange, ContextManager
from .events import (
    ApprovalRequested,
    ApprovalResolved,
    AssistantMessage,
    ContextCompressed,
    ContextWarning,
    Event,
    Listener,
    LlmCallFinished,
    LlmCallStarted,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    TurnFailed,
    TurnFinished,
    TurnStarted,
)
from .llm.base import Completion, ContextWindowExceeded, LLMClient, LLMError, Message, Usage
from .tools import ToolContext, ToolRegistry, ToolResult

INTERRUPTED_RESULT = "Error: the tool call was interrupted before it finished."

# How many times one model call is retried after shortening the conversation
# because the provider said it did not fit.
MAX_CONTEXT_RECOVERIES = 2
CONTEXT_FULL_MESSAGE = (
    "The conversation no longer fits in the model's context window, even after "
    "removing old tool output and summarising. Start a new conversation "
    "(/reset in the terminal, or a new session in the web interface)."
)


class TurnCancelled(Exception):
    """Raised inside the loop when ``Agent.cancel()`` was called."""


class Agent:
    """One conversation with the model.

    The agent owns the message history and nothing else: it talks to the
    model through an ``LLMClient``, runs tools through a ``ToolRegistry``,
    and reports progress as events. It has no knowledge of terminals or
    web pages, which is what lets the CLI and the web UI share it.
    """

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        tool_context: ToolContext,
        system_prompt: str,
        *,
        messages: list[Message] | None = None,
        max_steps: int = 20,
        max_tool_output: int = 12_000,
        context_manager: ContextManager | None = None,
        policy: ApprovalPolicy | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.tool_context = tool_context
        self.max_steps = max_steps
        self.max_tool_output = max_tool_output
        self.context_manager = context_manager
        # Without a policy every tool runs unattended (``auto`` mode).
        self.policy = policy or ApprovalPolicy(Mode.AUTO)
        self.messages: list[Message] = messages or [{"role": "system", "content": system_prompt}]
        self.usage = Usage()  # cumulative for this agent's lifetime
        self._listeners: list[Listener] = []
        self._cancel = threading.Event()

    # --- events --------------------------------------------------------

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        """Register a listener; returns a function that removes it."""
        self._listeners.append(listener)
        return lambda: self._listeners.remove(listener)

    def emit(self, event: Event) -> None:
        for listener in list(self._listeners):
            listener(event)

    # --- control -------------------------------------------------------

    def cancel(self) -> None:
        """Ask a running turn to stop at the next safe point."""
        self._cancel.set()

    def set_llm(self, llm: LLMClient) -> None:
        """Switch the model for the rest of the conversation."""
        self.llm = llm
        if self.context_manager is not None:
            self.context_manager.set_llm(llm)

    def reset(self) -> None:
        """Forget the conversation, keeping only the system prompt."""
        self.messages = self.messages[:1]

    # --- the loop ------------------------------------------------------

    def run(self, user_message: str) -> str:
        """Process one user message and return the final answer."""
        self._cancel.clear()
        self._repair_history()
        self.messages.append({"role": "user", "content": user_message})
        self.emit(TurnStarted(user_message))

        try:
            self._prepare_context()
            answer = self._loop()
        except TurnCancelled:
            answer = "Stopped by the user."
            self.emit(TurnFinished(answer))
            return answer
        except Exception as error:
            self.emit(TurnFailed(str(error)))
            raise
        finally:
            self._repair_history()

        self.emit(TurnFinished(answer))
        return answer

    def available_tools(self) -> ToolRegistry:
        """The tools the model may use under the current permission mode."""
        return self.tools.subset(self.policy.is_available)

    def _loop(self) -> str:
        for step in range(1, self.max_steps + 1):
            self._check_cancelled()
            tools = self.available_tools().schemas()
            if step > 1:
                self._fit_context(tools)
            completion = self._complete(step, tools)
            message = completion.message
            self.messages.append(message)

            content = str(message.get("content") or "")
            if content:
                self.emit(AssistantMessage(content))

            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                return content

            for call in tool_calls:
                self._check_cancelled()
                self._run_tool_call(call)

        return (
            f"Stopped after {self.max_steps} steps without a final answer. "
            "Ask me to continue if the task is not finished."
        )

    def _complete(self, step: int, tools: list[dict[str, Any]]) -> Completion:
        """Call the model, shortening the conversation and retrying if it did not fit."""
        recoveries = 0
        while True:
            self.emit(LlmCallStarted(step))
            started = time.perf_counter()
            try:
                completion = self.llm.complete(
                    self.messages, tools, on_text=lambda text: self.emit(TextDelta(text))
                )
            except ContextWindowExceeded as error:
                if recoveries >= MAX_CONTEXT_RECOVERIES or not self._recover_context(tools):
                    raise LLMError(CONTEXT_FULL_MESSAGE) from error
                recoveries += 1
                continue
            self._record_usage(step, completion.usage, started, completion.stop_reason)
            if self.context_manager is not None:
                self.context_manager.observe(self.messages, tools, completion.usage)
            return completion

    def _run_tool_call(self, call: dict[str, Any]) -> None:
        call_id = call["id"]
        name = call["function"]["name"]
        raw_arguments = call["function"].get("arguments") or "{}"

        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as error:
            arguments = {}
            result = ToolResult(False, f"Error: the arguments were not valid JSON ({error}).")
            self.emit(ToolCallStarted(call_id, name, arguments))
            self._finish_tool_call(call_id, name, result, started=time.perf_counter())
            return

        self.emit(ToolCallStarted(call_id, name, arguments))
        started = time.perf_counter()
        result = self._authorize(name, arguments) or self.tools.execute(
            name, arguments, self.tool_context
        )
        self._finish_tool_call(call_id, name, result, started)

    def _authorize(self, name: str, arguments: dict[str, Any]) -> ToolResult | None:
        """Return a refusal result, or None if the call may run.

        Invalid calls are rejected before the user is asked, so nobody is
        asked to approve something that would fail anyway.
        """
        tool = self.tools.get(name)
        if tool is not None and not self.policy.is_available(tool):
            return ToolResult(False, f"Error: {name} is disabled in read-only mode.")
        problem = self.tools.check(name, arguments)
        if problem:
            return ToolResult(False, problem)
        if tool is None or not self.policy.needs_approval(tool):
            return None

        request = ApprovalRequest(
            name, arguments, self.tools.preview(name, arguments, self.tool_context)
        )
        self.emit(ApprovalRequested(request.id, name, arguments, request.preview.to_dict()))
        response = self.policy.review(request)
        self.emit(ApprovalResolved(request.id, response.decision.value, response.feedback))
        return None if response.approved else ToolResult(False, denial_message(response))

    def _finish_tool_call(
        self, call_id: str, name: str, result: ToolResult, started: float
    ) -> None:
        content = self._limit(result.content)
        message: Message = {
            "role": "tool",
            "tool_call_id": call_id,
            "name": name,
            "content": content,
        }
        if not result.ok:
            message["_error"] = True  # lets adapters flag the result as an error
        self.messages.append(message)
        duration_ms = int((time.perf_counter() - started) * 1000)
        self.emit(ToolCallFinished(call_id, name, result.ok, content, duration_ms))

    # --- helpers -------------------------------------------------------

    # --- context ---------------------------------------------------------

    def _prepare_context(self) -> None:
        """At the start of a turn: trim and, if needed, summarise."""
        if self.context_manager is not None:
            started = time.perf_counter()
            tools = self.available_tools().schemas()
            self._apply_context(self.context_manager.prepare_turn(self.messages, tools), started)

    def _fit_context(self, tools: list[dict[str, Any]]) -> None:
        """Between the steps of a tool loop: trim if the history grew over budget."""
        if self.context_manager is not None:
            started = time.perf_counter()
            self._apply_context(self.context_manager.fit(self.messages, tools), started)

    def _recover_context(self, tools: list[dict[str, Any]]) -> bool:
        """After the provider said the request was too long. True if anything changed."""
        if self.context_manager is None:
            return False
        started = time.perf_counter()
        change = self.context_manager.recover(self.messages, tools)
        self._apply_context(change, started)
        return change.changed

    def _apply_context(self, change: ContextChange, started: float) -> None:
        self.messages = change.messages
        if change.usage.input_tokens or change.usage.output_tokens:
            self._record_usage(0, change.usage, started, None, purpose="summary")
        if change.changed:
            self.emit(
                ContextCompressed(
                    change.summarized, change.trimmed, change.tokens_before, change.tokens_after
                )
            )
        if change.warning:
            self.emit(ContextWarning(change.warning))

    # --- bookkeeping -----------------------------------------------------

    def _record_usage(
        self,
        step: int,
        usage: Usage,
        started: float,
        stop_reason: str | None,
        purpose: str = "turn",
    ) -> None:
        self.usage += usage
        self.emit(
            LlmCallFinished(
                step=step,
                model=self.llm.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                duration_ms=int((time.perf_counter() - started) * 1000),
                stop_reason=stop_reason,
                purpose=purpose,
            )
        )

    def _limit(self, text: str) -> str:
        if len(text) <= self.max_tool_output:
            return text
        return (
            text[: self.max_tool_output]
            + f"\n\n[Output truncated: showing {self.max_tool_output} of {len(text)} characters.]"
        )

    def _check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise TurnCancelled

    def _repair_history(self) -> None:
        """Give every tool call a result.

        If a turn is interrupted (Ctrl+C, a cancel, a crash) after the model
        requested tools but before they all ran, the history ends with
        unanswered tool calls, and every provider rejects that history on
        the next request. Adding an explicit "interrupted" result keeps the
        conversation usable.
        """
        repaired: list[Message] = []
        index = 0
        while index < len(self.messages):
            message = self.messages[index]
            repaired.append(message)
            index += 1
            calls = message.get("tool_calls") or []
            if not calls:
                continue
            answered: set[str] = set()
            while index < len(self.messages) and self.messages[index].get("role") == "tool":
                answered.add(self.messages[index].get("tool_call_id", ""))
                repaired.append(self.messages[index])
                index += 1
            for call in calls:
                if call["id"] not in answered:
                    repaired.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": call["function"]["name"],
                            "content": INTERRUPTED_RESULT,
                        }
                    )
        self.messages = repaired
