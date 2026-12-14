"""The agent loop: ask the model, run the tools it requests, repeat."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from .approval import ApprovalPolicy, ApprovalRequest, Mode, denial_message
from .context import ContextCompressor
from .events import (
    ApprovalRequested,
    ApprovalResolved,
    AssistantMessage,
    ContextCompressed,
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
from .llm.base import LLMClient, Message, Usage
from .tools import ToolContext, ToolRegistry, ToolResult

INTERRUPTED_RESULT = "Error: the tool call was interrupted before it finished."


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
        compressor: ContextCompressor | None = None,
        policy: ApprovalPolicy | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.tool_context = tool_context
        self.max_steps = max_steps
        self.max_tool_output = max_tool_output
        self.compressor = compressor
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
        if self.compressor is not None:
            self.compressor.llm = llm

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
            self._compress_if_needed()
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
            self.emit(LlmCallStarted(step))
            started = time.perf_counter()
            completion = self.llm.complete(
                self.messages,
                self.available_tools().schemas(),
                on_text=lambda text: self.emit(TextDelta(text)),
            )
            self._record_usage(step, completion.usage, started, completion.stop_reason)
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

    def _compress_if_needed(self) -> None:
        if self.compressor is None:
            return
        started = time.perf_counter()
        self.messages, summarized = self.compressor.compress(self.messages)
        if summarized:
            self._record_usage(0, self.compressor.last_usage, started, None, purpose="summary")
            self.emit(ContextCompressed(summarized))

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
