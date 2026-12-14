"""Persist conversations and record a trace of everything that happened.

Each session is a folder under ``data/sessions/<id>/``:

``session.json``   metadata: title, model, token usage, estimated cost
``messages.json``  the full conversation, so it can be resumed later
``trace.jsonl``    one JSON line per event (model calls, tool calls with
                   arguments, results and timings, approvals, errors)

The trace makes any session reviewable after the fact: what the model
asked for, what ran, how long it took and what it cost.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .events import Event, LlmCallFinished, TurnFailed, TurnFinished, TurnStarted
from .llm.base import Message, Usage
from .pricing import PriceTable

TITLE_LENGTH = 60


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_session_id() -> str:
    """Sortable and readable, e.g. ``20261214-153012-a1b2``."""
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


@dataclass
class SessionMeta:
    id: str
    provider: str
    model: str
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    title: str = "New session"
    message_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    # Model calls whose price is unknown, so cost_usd is a lower bound.
    unpriced_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionMeta:
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


def _write_json(path: Path, data: Any) -> None:
    """Write atomically, so a crash never leaves a half-written file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class SessionStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def folder(self, session_id: str) -> Path:
        return self.root / session_id

    def save(self, meta: SessionMeta, messages: list[Message]) -> None:
        folder = self.folder(meta.id)
        folder.mkdir(parents=True, exist_ok=True)
        _write_json(folder / "messages.json", messages)
        _write_json(folder / "session.json", asdict(meta))

    def append_trace(self, session_id: str, record: dict[str, Any]) -> None:
        folder = self.folder(session_id)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "trace.jsonl").open("a", encoding="utf-8") as trace:
            trace.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def resolve(self, session_id: str) -> str:
        """Accept a full id or a unique prefix."""
        if (self.root / session_id / "session.json").is_file():
            return session_id
        matches = [meta.id for meta in self.list() if meta.id.startswith(session_id)]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(f"No session matches {session_id!r}.")
        raise KeyError(f"{session_id!r} matches several sessions: {', '.join(matches[:5])}.")

    def load(self, session_id: str) -> tuple[SessionMeta, list[Message]]:
        folder = self.folder(self.resolve(session_id))
        meta = SessionMeta.from_dict(json.loads((folder / "session.json").read_text("utf-8")))
        messages = json.loads((folder / "messages.json").read_text("utf-8"))
        return meta, messages

    def read_trace(self, session_id: str) -> list[dict[str, Any]]:
        path = self.folder(self.resolve(session_id)) / "trace.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]

    def list(self) -> list[SessionMeta]:
        if not self.root.is_dir():
            return []
        sessions = []
        for path in self.root.glob("*/session.json"):
            try:
                sessions.append(SessionMeta.from_dict(json.loads(path.read_text("utf-8"))))
            except (OSError, ValueError, TypeError):
                continue  # skip damaged sessions instead of failing the listing
        return sorted(sessions, key=lambda meta: meta.updated_at, reverse=True)

    def latest(self) -> SessionMeta | None:
        sessions = self.list()
        return sessions[0] if sessions else None

    def delete(self, session_id: str) -> None:
        shutil.rmtree(self.folder(self.resolve(session_id)))


class SessionRecorder:
    """Event listener that keeps a session's files up to date.

    Usage and cost are updated on every model call; the conversation is
    saved at the end of every turn (including failed turns).
    """

    def __init__(
        self,
        store: SessionStore,
        meta: SessionMeta,
        messages_source: Any,
        prices: PriceTable,
    ) -> None:
        self.store = store
        self.meta = meta
        # Anything with a ``messages`` attribute: normally the Agent.
        self.messages_source = messages_source
        self.prices = prices

    def __call__(self, event: Event) -> None:
        if event.type == "text_delta":
            return  # streamed fragments are noise; the full message is recorded
        self.store.append_trace(self.meta.id, {"time": _now(), **event.to_dict()})

        if isinstance(event, TurnStarted) and self.meta.title == "New session":
            title = " ".join(event.user_message.split())
            self.meta.title = title[:TITLE_LENGTH] + ("…" if len(title) > TITLE_LENGTH else "")
        elif isinstance(event, LlmCallFinished):
            self._add_usage(event)
        elif isinstance(event, (TurnFinished, TurnFailed)):
            self.save()

    def _add_usage(self, event: LlmCallFinished) -> None:
        self.meta.model = event.model  # follows /model switches
        self.meta.input_tokens += event.input_tokens
        self.meta.output_tokens += event.output_tokens
        cost = self.prices.estimate(event.model, Usage(event.input_tokens, event.output_tokens))
        if cost is None:
            self.meta.unpriced_calls += 1
        else:
            self.meta.cost_usd += cost

    def save(self) -> None:
        messages = self.messages_source.messages
        self.meta.updated_at = _now()
        self.meta.message_count = sum(1 for m in messages if m.get("role") in ("user", "assistant"))
        self.store.save(self.meta, messages)

    def start_new(self, provider: str, model: str) -> None:
        """Begin recording a fresh session (after /reset)."""
        self.meta = SessionMeta(new_session_id(), provider, model)
