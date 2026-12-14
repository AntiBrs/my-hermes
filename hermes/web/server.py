"""The web interface: a FastAPI app serving a single-page UI and a JSON API.

Security model
--------------
Hermes can write files and run commands, so its web API must not be
reachable by anything except the user's own browser tab:

* It listens on 127.0.0.1 by default.
* Every API call must carry a random token generated at startup. The token
  is embedded in the page that the server returns, which other websites
  cannot read (the browser's same-origin policy), so a malicious page
  cannot send commands to Hermes even though it runs on the same machine.
* The Host header is checked against the addresses the server listens on.
  This blocks DNS-rebinding attacks, where a hostile domain is made to
  resolve to 127.0.0.1 to get around the same-origin policy.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..approval import ApprovalResponse, Decision, Mode
from ..config import Settings
from ..sandbox import Sandbox
from ..tools import ToolContext, ToolError
from .manager import SessionManager, WebSession

STATIC_DIR = Path(__file__).parent / "static"
KEEPALIVE_SECONDS = 15
MAX_FILE_BYTES = 256_000
MAX_TREE_ENTRIES = 2_000
MAX_TRACE_RECORDS = 1_000
_HIDDEN_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "target", ".mypy_cache"}


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=100_000)


class ApprovalIn(BaseModel):
    decision: Decision
    feedback: str | None = Field(default=None, max_length=5_000)


class SettingsIn(BaseModel):
    mode: Mode


def create_app(
    settings: Settings,
    *,
    token: str | None = None,
    allowed_hosts: set[str] | None = None,
    manager: SessionManager | None = None,
) -> FastAPI:
    """Build the app. ``allowed_hosts=None`` disables the Host check (tests)."""
    token = token or secrets.token_urlsafe(32)
    manager = manager or SessionManager(settings)
    files = ToolContext(
        settings.workspace_dir, settings.memory_file, Sandbox(settings.workspace_dir)
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        manager.shutdown()  # release threads waiting for approvals

    app = FastAPI(
        title="Hermes", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan
    )
    app.state.token = token
    app.state.manager = manager

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        if allowed_hosts is not None and request.headers.get("host", "") not in allowed_hosts:
            return JSONResponse({"detail": "Host not allowed."}, status_code=403)
        if request.url.path.startswith("/api/"):
            supplied = request.headers.get("x-hermes-token") or request.query_params.get(
                "token", ""
            )
            if not secrets.compare_digest(supplied, token):
                return JSONResponse({"detail": "Missing or invalid token."}, status_code=401)
        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def session_or_404(session_id: str) -> WebSession:
        try:
            return manager.get(session_id)
        except KeyError as error:
            raise HTTPException(404, str(error.args[0])) from None

    # --- page -------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        response = HTMLResponse(
            page.replace("{{TOKEN}}", token).replace("{{VERSION}}", __version__)
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; script-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'"
        )
        response.headers["Cache-Control"] = "no-store"
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # --- API: general ------------------------------------------------------

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {
            "version": __version__,
            "provider": settings.provider,
            "model": settings.model,
            "mode": settings.mode.value,
            "workspace": str(settings.workspace_dir),
            "sandbox_problem": files.sandbox.check(),
        }

    # --- API: sessions -----------------------------------------------------

    @app.get("/api/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        return manager.list()

    @app.post("/api/sessions", status_code=201)
    def create_session() -> dict[str, Any]:
        return manager.create().snapshot()

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        return session_or_404(session_id).snapshot()

    @app.delete("/api/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> Response:
        try:
            manager.delete(session_id)
        except KeyError as error:
            raise HTTPException(404, str(error.args[0])) from None
        return Response(status_code=204)

    @app.patch("/api/sessions/{session_id}")
    def update_session(session_id: str, body: SettingsIn) -> dict[str, Any]:
        web_session = session_or_404(session_id)
        web_session.session.agent.policy.mode = body.mode
        web_session.session.agent.policy.always_allowed.clear()
        return web_session.snapshot()

    @app.post("/api/sessions/{session_id}/messages", status_code=202)
    def send_message(session_id: str, body: MessageIn) -> dict[str, str]:
        web_session = session_or_404(session_id)
        try:
            web_session.start_turn(body.content)
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from None
        return {"status": "started"}

    @app.post("/api/sessions/{session_id}/cancel")
    def cancel(session_id: str) -> dict[str, str]:
        session_or_404(session_id).cancel()
        return {"status": "cancelling"}

    @app.post("/api/sessions/{session_id}/approvals/{request_id}")
    def answer_approval(session_id: str, request_id: str, body: ApprovalIn) -> dict[str, str]:
        web_session = session_or_404(session_id)
        response = ApprovalResponse(body.decision, (body.feedback or "").strip() or None)
        if not web_session.approver.answer(request_id, response):
            raise HTTPException(404, "This approval request is no longer pending.")
        return {"status": "answered"}

    @app.get("/api/sessions/{session_id}/trace")
    def trace(session_id: str) -> list[dict[str, Any]]:
        """The recorded events of a session, for rebuilding the activity view."""
        web_session = session_or_404(session_id)
        try:
            records = manager.store.read_trace(web_session.id)
        except KeyError:
            return []  # a new session that has not been saved yet
        return records[-MAX_TRACE_RECORDS:]

    @app.get("/api/sessions/{session_id}/events")
    async def events(session_id: str, request: Request) -> StreamingResponse:
        web_session = session_or_404(session_id)
        queue = web_session.subscribe()

        async def stream() -> AsyncIterator[str]:
            try:
                yield f"data: {json.dumps({'type': 'connected'})}\n\n"
                while True:
                    try:
                        payload = await asyncio.wait_for(queue.get(), KEEPALIVE_SECONDS)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield ": keepalive\n\n"
                        continue
                    yield f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
            finally:
                web_session.unsubscribe(queue)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- API: workspace ----------------------------------------------------

    @app.get("/api/workspace/tree")
    def workspace_tree() -> dict[str, Any]:
        root = settings.workspace_dir
        root.mkdir(parents=True, exist_ok=True)
        count = 0

        def walk(directory: Path) -> list[dict[str, Any]]:
            nonlocal count
            entries: list[dict[str, Any]] = []
            children = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for child in children:
                if count >= MAX_TREE_ENTRIES:
                    break
                count += 1
                path = child.relative_to(root).as_posix()
                if child.is_dir():
                    hidden = child.name in _HIDDEN_DIRS
                    entries.append(
                        {
                            "name": child.name,
                            "path": path,
                            "type": "dir",
                            "children": [] if hidden else walk(child),
                            "collapsed": hidden,
                        }
                    )
                elif child.is_file():
                    entries.append(
                        {
                            "name": child.name,
                            "path": path,
                            "type": "file",
                            "size": child.stat().st_size,
                        }
                    )
            return entries

        return {"root": str(root), "entries": walk(root), "truncated": count >= MAX_TREE_ENTRIES}

    @app.get("/api/workspace/file")
    def workspace_file(path: str) -> dict[str, Any]:
        try:
            file_path = files.resolve(path)
        except ToolError as error:
            raise HTTPException(400, str(error)) from None
        if not file_path.is_file():
            raise HTTPException(404, "File not found.")
        size = file_path.stat().st_size
        with file_path.open("rb") as handle:
            data = handle.read(MAX_FILE_BYTES)
        truncated = size > MAX_FILE_BYTES
        try:
            # A cut at the size limit can split a multi-byte character.
            content = data.decode("utf-8", errors="ignore" if truncated else "strict")
        except UnicodeDecodeError:
            return {"path": path, "size": size, "binary": True, "content": None, "truncated": False}
        return {
            "path": path,
            "size": size,
            "binary": False,
            "content": content,
            "truncated": truncated,
        }

    return app


def local_hosts(host: str, port: int) -> set[str] | None:
    """Host header values to accept. None (no check) when listening publicly."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        return None
    return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}


def serve(
    settings: Settings, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True
) -> None:
    import threading
    import webbrowser

    import uvicorn

    app = create_app(settings, allowed_hosts=local_hosts(host, port))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/"
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    print(f"Hermes web UI: {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
