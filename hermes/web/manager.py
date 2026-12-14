"""Web sessions: run agents in background threads and stream their events.

The agent loop is synchronous and can block for a long time (model calls,
sandboxed commands, waiting for the user to approve something). Each turn
therefore runs in its own worker thread, while the web server stays
asynchronous. Events cross from the worker thread to the browser through
``asyncio`` queues, using ``loop.call_soon_threadsafe``, which is the
supported way to hand data to an event loop from another thread.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import asdict, dataclass, field
from typing import Any

from ..app import Session, open_session
from ..approval import ApprovalRequest, ApprovalResponse, Decision
from ..config import Settings
from ..context import is_summary
from ..events import Event
from ..llm.base import LLMClient, LLMError, Message
from ..sessions import SessionMeta, SessionStore

# Events that change the session's title, usage or cost.
_META_EVENTS = {"turn_started", "llm_call_finished", "turn_finished", "turn_failed"}


@dataclass
class _Pending:
    request: ApprovalRequest
    answered: threading.Event = field(default_factory=threading.Event)
    response: ApprovalResponse | None = None


class WebApprover:
    """Blocks the agent's worker thread until the browser answers."""

    def __init__(self) -> None:
        self._pending: dict[str, _Pending] = {}
        self._lock = threading.Lock()

    def review(self, request: ApprovalRequest) -> ApprovalResponse:
        pending = _Pending(request)
        with self._lock:
            self._pending[request.id] = pending
        try:
            pending.answered.wait()
        finally:
            with self._lock:
                self._pending.pop(request.id, None)
        return pending.response or ApprovalResponse(Decision.DENY)

    def answer(self, request_id: str, response: ApprovalResponse) -> bool:
        with self._lock:
            pending = self._pending.get(request_id)
        if pending is None:
            return False
        pending.response = response
        pending.answered.set()
        return True

    def deny_all(self, reason: str) -> None:
        """Release every waiting request, e.g. when the user presses Stop."""
        with self._lock:
            pending = list(self._pending.values())
        for item in pending:
            item.response = ApprovalResponse(Decision.DENY, reason)
            item.answered.set()

    def pending(self) -> list[ApprovalRequest]:
        with self._lock:
            return [item.request for item in self._pending.values()]


class WebSession:
    def __init__(self, session: Session, approver: WebApprover) -> None:
        self.session = session
        self.approver = approver
        self._subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
        ] = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        session.agent.subscribe(self._broadcast)

    @property
    def id(self) -> str:
        return self.session.meta.id

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # --- streaming ---------------------------------------------------------

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers.append((asyncio.get_running_loop(), queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [(loop, q) for loop, q in self._subscribers if q is not queue]

    def _broadcast(self, event: Event) -> None:
        payload = event.to_dict()
        if event.type in _META_EVENTS:
            payload["session"] = meta_dict(self.session.meta)
        self.publish(payload)

    def publish(self, payload: dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, payload)

    # --- control -----------------------------------------------------------

    def start_turn(self, message: str) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("A turn is already running in this session.")
            self._thread = threading.Thread(
                target=self._run, args=(message,), name=f"hermes-turn-{self.id}", daemon=True
            )
            self._thread.start()

    def _run(self, message: str) -> None:
        try:
            self.session.agent.run(message)
        except LLMError as error:
            self.publish({"type": "error", "message": str(error)})
        except Exception as error:  # report anything else instead of dying silently
            self.publish({"type": "error", "message": f"{type(error).__name__}: {error}"})
        finally:
            self.publish({"type": "idle", "session": meta_dict(self.session.meta)})

    def cancel(self) -> None:
        self.session.agent.cancel()
        self.approver.deny_all("The user stopped the turn.")

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def snapshot(self) -> dict[str, Any]:
        agent = self.session.agent
        return {
            "session": meta_dict(self.session.meta),
            "running": self.running,
            "mode": agent.policy.mode.value,
            "model": agent.llm.model,
            "provider": agent.llm.provider,
            "transcript": transcript(agent.messages),
            "pending_approvals": [
                {
                    "request_id": request.id,
                    "tool": request.tool,
                    "arguments": request.arguments,
                    "preview": request.preview.to_dict(),
                }
                for request in self.approver.pending()
            ],
        }


class SessionManager:
    """Keeps loaded sessions in memory and opens saved ones on demand."""

    def __init__(self, settings: Settings, llm_factory: Any = None) -> None:
        self.settings = settings
        self.store = SessionStore(settings.sessions_dir)
        # For tests: a callable returning an LLMClient, instead of the real provider.
        self.llm_factory = llm_factory
        self._sessions: dict[str, WebSession] = {}
        self._lock = threading.Lock()

    def _llm(self) -> LLMClient | None:
        return self.llm_factory() if self.llm_factory else None

    def create(self) -> WebSession:
        approver = WebApprover()
        web_session = WebSession(
            open_session(self.settings, llm=self._llm(), approver=approver), approver
        )
        with self._lock:
            self._sessions[web_session.id] = web_session
        return web_session

    def get(self, session_id: str) -> WebSession:
        """Return a loaded session, loading a saved one if needed. Raises KeyError."""
        with self._lock:
            if session_id in self._sessions:
                return self._sessions[session_id]
        resolved = self.store.resolve(session_id)
        with self._lock:
            if resolved in self._sessions:
                return self._sessions[resolved]
            approver = WebApprover()
            session = open_session(
                self.settings, resume=resolved, llm=self._llm(), approver=approver
            )
            web_session = WebSession(session, approver)
            self._sessions[resolved] = web_session
            return web_session

    def list(self) -> list[dict[str, Any]]:
        saved = {meta.id: meta for meta in self.store.list()}
        with self._lock:
            for web_session in self._sessions.values():
                saved.setdefault(web_session.id, web_session.session.meta)
        metas = sorted(saved.values(), key=lambda meta: meta.updated_at, reverse=True)
        return [meta_dict(meta) for meta in metas]

    def delete(self, session_id: str) -> None:
        with self._lock:
            web_session = self._sessions.pop(session_id, None)
        if web_session is not None:
            web_session.cancel()
        try:
            self.store.delete(session_id)
        except KeyError:
            if web_session is None:
                raise

    def shutdown(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
        for web_session in sessions:
            web_session.cancel()


def meta_dict(meta: SessionMeta) -> dict[str, Any]:
    return {**asdict(meta), "total_tokens": meta.total_tokens}


def transcript(messages: list[Message]) -> list[dict[str, Any]]:
    """Turn the stored conversation into display items for the browser."""
    items: list[dict[str, Any]] = []
    tools: dict[str, dict[str, Any]] = {}
    for message in messages:
        role = message.get("role")
        if role == "system":
            if is_summary(message):
                items.append({"kind": "note", "content": "Earlier messages were summarised."})
        elif role == "user":
            items.append({"kind": "user", "content": message.get("content") or ""})
        elif role == "assistant":
            if message.get("content"):
                items.append({"kind": "assistant", "content": message["content"]})
            for call in message.get("tool_calls") or []:
                item = {
                    "kind": "tool",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": _safe_json(call["function"].get("arguments")),
                    "result": None,
                    "ok": None,
                }
                tools[call["id"]] = item
                items.append(item)
        elif role == "tool" and message.get("tool_call_id") in tools:
            tool = tools[message["tool_call_id"]]
            tool["result"] = message.get("content")
            tool["ok"] = not message.get("_error")
    return items


def _safe_json(raw: Any) -> Any:
    import json

    try:
        return json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {"raw": raw}
