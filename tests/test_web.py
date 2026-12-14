"""Web interface: security checks, the session API, approvals and streaming."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from hermes.approval import Mode
from hermes.config import Settings
from hermes.llm.base import Message
from hermes.web.manager import SessionManager, transcript
from hermes.web.server import create_app, local_hosts

from .conftest import ScriptedLLM, assistant, tool_call

TOKEN = "test-token"


def make_client(
    settings: Settings,
    responses: list[Message],
    *,
    allowed_hosts: set[str] | None = None,
) -> tuple[TestClient, SessionManager]:
    script = list(responses)
    manager = SessionManager(settings, llm_factory=lambda: ScriptedLLM(script))
    app = create_app(settings, token=TOKEN, allowed_hosts=allowed_hosts, manager=manager)
    client = TestClient(app, headers={"X-Hermes-Token": TOKEN})
    return client, manager


def wait_for(condition: Callable[[], Any], timeout: float = 5.0) -> Any:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for condition.")


def test_api_requires_the_token(settings: Settings) -> None:
    client, _ = make_client(settings, [])
    assert client.get("/api/info", headers={"X-Hermes-Token": "wrong"}).status_code == 401
    anonymous = TestClient(client.app)
    assert anonymous.get("/api/sessions").status_code == 401
    assert anonymous.get("/api/sessions?token=" + TOKEN).status_code == 200


def test_host_header_is_checked(settings: Settings) -> None:
    client, _ = make_client(settings, [], allowed_hosts=local_hosts("127.0.0.1", 8765))
    assert client.get("/api/info", headers={"Host": "127.0.0.1:8765"}).status_code == 200
    assert client.get("/api/info", headers={"Host": "evil.example:8765"}).status_code == 403
    assert local_hosts("0.0.0.0", 80) is None


def test_index_embeds_the_token_with_a_strict_policy(settings: Settings) -> None:
    client, _ = make_client(settings, [])
    page = client.get("/")
    assert page.status_code == 200
    assert f'content="{TOKEN}"' in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


def test_a_full_turn_through_the_api(settings: Settings, workspace: Path) -> None:
    client, manager = make_client(
        settings,
        [
            assistant(
                "Writing.", tool_call("1", "write_file", path="hello.py", content="print('hi')\n")
            ),
            assistant("Created **hello.py**."),
        ],
    )

    session = client.post("/api/sessions").json()
    session_id = session["session"]["id"]
    assert (
        client.post(
            f"/api/sessions/{session_id}/messages", json={"content": "make hello.py"}
        ).status_code
        == 202
    )
    manager.get(session_id).join(5)

    snapshot = client.get(f"/api/sessions/{session_id}").json()
    kinds = [item["kind"] for item in snapshot["transcript"]]
    assert kinds == ["user", "assistant", "tool", "assistant"]
    assert snapshot["transcript"][2]["ok"] is True
    assert snapshot["session"]["title"] == "make hello.py"
    assert (workspace / "hello.py").exists()

    listed = client.get("/api/sessions").json()
    assert [item["id"] for item in listed] == [session_id]
    trace = client.get(f"/api/sessions/{session_id}/trace").json()
    assert any(record["type"] == "tool_call_finished" for record in trace)


def test_only_one_turn_at_a_time(settings: Settings) -> None:
    client, manager = make_client(settings, [])
    session_id = client.post("/api/sessions").json()["session"]["id"]
    web_session = manager.get(session_id)
    web_session._thread = type("Busy", (), {"is_alive": lambda self: True})()  # type: ignore[assignment]

    response = client.post(f"/api/sessions/{session_id}/messages", json={"content": "hi"})
    assert response.status_code == 409


def test_approval_flow(settings: Settings, workspace: Path) -> None:
    ask = dataclasses.replace(settings, mode=Mode.ASK)
    client, manager = make_client(
        ask,
        [
            assistant("", tool_call("1", "write_file", path="a.txt", content="A\n")),
            assistant("", tool_call("2", "write_file", path="b.txt", content="B\n")),
            assistant("Done."),
        ],
    )
    session_id = client.post("/api/sessions").json()["session"]["id"]
    client.post(f"/api/sessions/{session_id}/messages", json={"content": "write two files"})

    first = wait_for(lambda: client.get(f"/api/sessions/{session_id}").json()["pending_approvals"])
    assert first[0]["preview"]["title"] == "Create a.txt"
    client.post(
        f"/api/sessions/{session_id}/approvals/{first[0]['request_id']}",
        json={"decision": "approve"},
    )

    second = wait_for(lambda: client.get(f"/api/sessions/{session_id}").json()["pending_approvals"])
    answer = client.post(
        f"/api/sessions/{session_id}/approvals/{second[0]['request_id']}",
        json={"decision": "deny", "feedback": "not b"},
    )
    assert answer.status_code == 200
    manager.get(session_id).join(5)

    assert (workspace / "a.txt").exists()
    assert not (workspace / "b.txt").exists()
    stale = client.post(
        f"/api/sessions/{session_id}/approvals/{second[0]['request_id']}",
        json={"decision": "approve"},
    )
    assert stale.status_code == 404


def test_cancel_releases_a_waiting_approval(settings: Settings, workspace: Path) -> None:
    ask = dataclasses.replace(settings, mode=Mode.ASK)
    client, manager = make_client(
        ask, [assistant("", tool_call("1", "write_file", path="x.txt", content="x"))]
    )
    session_id = client.post("/api/sessions").json()["session"]["id"]
    client.post(f"/api/sessions/{session_id}/messages", json={"content": "write"})
    wait_for(lambda: client.get(f"/api/sessions/{session_id}").json()["pending_approvals"])

    client.post(f"/api/sessions/{session_id}/cancel")
    manager.get(session_id).join(5)

    assert not manager.get(session_id).running
    assert not (workspace / "x.txt").exists()


def test_mode_can_be_changed(settings: Settings) -> None:
    client, manager = make_client(settings, [])
    session_id = client.post("/api/sessions").json()["session"]["id"]
    response = client.patch(f"/api/sessions/{session_id}", json={"mode": "read-only"})
    assert response.json()["mode"] == "read-only"
    assert manager.get(session_id).session.agent.policy.mode is Mode.READ_ONLY
    assert client.patch(f"/api/sessions/{session_id}", json={"mode": "chaos"}).status_code == 422


def test_saved_sessions_can_be_reopened_and_deleted(settings: Settings) -> None:
    client, manager = make_client(settings, [assistant("Hello Ada.")])
    session_id = client.post("/api/sessions").json()["session"]["id"]
    client.post(f"/api/sessions/{session_id}/messages", json={"content": "I am Ada"})
    manager.get(session_id).join(5)

    fresh_client, _ = make_client(settings, [])  # a new server process
    reopened = fresh_client.get(f"/api/sessions/{session_id[:-2]}").json()
    assert [item["content"] for item in reopened["transcript"]] == ["I am Ada", "Hello Ada."]

    assert fresh_client.delete(f"/api/sessions/{session_id}").status_code == 204
    assert fresh_client.get(f"/api/sessions/{session_id}").status_code == 404


def test_workspace_endpoints(settings: Settings, workspace: Path) -> None:
    (workspace / "src").mkdir()
    (workspace / "src" / "main.py").write_bytes(b"print(1)\n")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules" / "big.js").write_text("x", encoding="utf-8")
    (workspace / "blob.bin").write_bytes(b"\xff\x00\xfe")
    client, _ = make_client(settings, [])

    tree = client.get("/api/workspace/tree").json()["entries"]
    names = [(entry["name"], entry["type"]) for entry in tree]
    assert names == [("node_modules", "dir"), ("src", "dir"), ("blob.bin", "file")]
    assert tree[0]["collapsed"] is True and tree[0]["children"] == []
    assert tree[1]["children"][0]["path"] == "src/main.py"

    assert (
        client.get("/api/workspace/file", params={"path": "src/main.py"}).json()["content"]
        == "print(1)\n"
    )
    assert client.get("/api/workspace/file", params={"path": "blob.bin"}).json()["binary"] is True
    assert client.get("/api/workspace/file", params={"path": "../secret"}).status_code == 400
    assert client.get("/api/workspace/file", params={"path": "missing"}).status_code == 404


def test_events_are_streamed(settings: Settings) -> None:
    client, manager = make_client(settings, [assistant("Streaming works.")])
    session_id = client.post("/api/sessions").json()["session"]["id"]
    web_session = manager.get(session_id)

    received: list[dict[str, Any]] = []
    with client.stream("GET", f"/api/sessions/{session_id}/events") as stream:
        lines = stream.iter_lines()
        assert json.loads(next(lines).removeprefix("data: ")) == {"type": "connected"}
        web_session.start_turn("hello")
        for line in lines:
            if line.startswith("data: "):
                received.append(json.loads(line.removeprefix("data: ")))
                if received[-1]["type"] == "idle":
                    break

    types = [event["type"] for event in received]
    assert types[0] == "turn_started"
    assert "text_delta" in types
    assert types[-2:] == ["turn_finished", "idle"]
    assert received[-1]["session"]["title"] == "hello"


def test_transcript_marks_failed_tools_and_summaries() -> None:
    items = transcript(
        [
            {"role": "system", "content": "s"},
            {
                "role": "system",
                "content": "sum",
                "_meta": {"kind": "context_summary", "text": "sum"},
            },
            {"role": "user", "content": "go"},
            assistant("", tool_call("1", "read_file", path="x")),
            {
                "role": "tool",
                "tool_call_id": "1",
                "name": "read_file",
                "content": "Error",
                "_error": True,
            },
        ]
    )
    assert [item["kind"] for item in items] == ["note", "user", "tool"]
    assert items[2]["ok"] is False
    assert items[2]["arguments"] == {"path": "x"}


@pytest.mark.parametrize("content", ["", "x" * 100_001])
def test_message_size_is_validated(settings: Settings, content: str) -> None:
    client, _ = make_client(settings, [])
    session_id = client.post("/api/sessions").json()["session"]["id"]
    assert (
        client.post(f"/api/sessions/{session_id}/messages", json={"content": content}).status_code
        == 422
    )
