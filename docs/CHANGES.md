# What changed from the proof of concept

This document explains every change made on the `poc-improvement` branch: what was changed,
why, and where to look. Each section matches one idea from [IMPROVEMENTS.md](IMPROVEMENTS.md)
and one commit, so you can read a section and then run `git show <commit>` to see the exact
diff.

| # | Idea | Commit | Files | Lines (+/−) |
| --- | --- | --- | --- | --- |
| 1 | Bug fixes and memory hardening | `d184a4a` | 9 | +47 / −38 |
| 3 | Package and tool registry | `dd14bb8` | 29 | +1627 / −1143 |
| 2 | Tests, linting, type checking, CI | `3de323c` | 18 | +910 / −16 |
| 6 | Multiple providers and streaming | `39da8b3` | 13 | +1003 / −71 |
| 4 | Rich terminal UI | `559473b` | 9 | +624 / −48 |
| 5 | Approvals and diff previews | `261c7ac` | 15 | +623 / −9 |
| 7 | Sessions, tracing, cost | `3f8b2aa` | 11 | +651 / −10 |
| 11 | Web interface | `dc0914b` | 10 | +2201 / −0 |

The commits are in the order they were made. The restructure (3) came before the tests (2) so
that the tests were written once, against the final layout. Providers (6) came before the
terminal UI (4) because the UI needed streaming.

The proof of concept was about 1,100 lines of Python in 6 flat files, with no tests. The branch
ends with about 6,000 lines of Python (package and tests), 1,300 lines of web frontend, and 143
passing tests.

---

## 1. Bug fixes and memory hardening (`d184a4a`)

**Why:** a few bugs meant features that looked present didn't work, and one design choice let
the model rewrite its own memory with ordinary file tools. These were fixed first, in the original
files, so the fixes are easy to review on their own.

| File | Change | Why |
| --- | --- | --- |
| `prompts.py` | Added `build_system_prompt()`, which fills the `{SKILLS}` placeholder with `str.replace`. | The placeholder was never filled, so the model saw the literal text `{SKILLS}` and no skill was ever loaded. `replace` instead of `format` means braces inside a skill file (common in code) can't break the prompt. |
| `tools.py` | `execute_tool` now dispatches `read_memory` and `write_memory`. | Both tools were advertised to the model but answered "Unknown tool". |
| `config.py`, `context_manager.py`, `tools.py` | `MEMORY.md` and `CONTEXT_SUMMARY.md` moved from `workspace/` to a new `data/` folder. | Anything in `workspace/` can be changed by `write_file` and by the sandboxed shell. Memory and summaries are the assistant's private state and shouldn't be editable through those tools. |
| `config.py` | The API key is checked by `require_groq_api_key()` when the client is created, not at import time. | Importing the config without a key crashed, so nothing could be imported in tests. |
| `requirements.txt` | Removed `flask`. | It was never used. |
| `skills/python-developement.md` | Renamed to `python-development.md`. | Typo. |
| `.dockerignore`, `.gitignore`, comments | Cleaned up. Hungarian section comments translated to English. | Consistency for an English-language portfolio. |

---

## 3. Package and tool registry (`dd14bb8`)

**Why:** the flat scripts used module-level globals (a shared `messages` list and a client
created at import time), hand-written JSON schemas, and an `if/elif` chain for dispatching tools.
Every later feature (tests, providers, a second UI) needed clear seams, so this is the largest
change.

### Packaging

| File | Change |
| --- | --- |
| `pyproject.toml` (new, replaces `requirements.txt`) | The project is an installable package. `pip install -e .` adds a `hermes` command. Dependencies and tool configuration live here. |
| `hermes/__init__.py`, `hermes/__main__.py` | Version number. `python -m hermes` works. |
| `hermes/cli.py` | The command-line entry point. Parses flags, builds `Settings`, starts the app. |

### Configuration: `hermes/config.py`

`Settings` is a **frozen dataclass**. `Settings.from_env()` reads the environment once and
validates it, and the resulting object is passed explicitly to whatever needs it. Nothing reads
`os.environ` or creates directories at import time. Tests build a `Settings` pointing at a
temporary folder, and nothing global needs to be patched.

### The tool registry: `hermes/tools/`

| File | What it does |
| --- | --- |
| `registry.py` | `@tool()` marks a function as a tool. `ToolRegistry` collects the tools and **generates the JSON schema from the type hints and the docstring**. Before a tool runs, the registry validates the model's arguments: required keys present, no unknown keys, correct types. `execute()` never raises. Every failure becomes `ToolResult(ok=False, ...)`, which the model can read and react to. |
| `context.py` | `ToolContext` carries the workspace, memory file and sandbox. `resolve()` enforces the workspace boundary: it resolves the real path, symlinks included, and refuses anything outside. `ToolError` is the exception for errors the model should see. |
| `files.py` | `list_files`, `read_file`, `write_file`, `edit_file`, rewritten as typed functions. `edit_file` requires the snippet to match exactly once, so an ambiguous edit can't change the wrong place. |
| `shell.py` | `execute_shell`, a thin wrapper over the sandbox. |
| `memory.py` | `read_memory`, `write_memory`, using the file in `data/`. |
| `__init__.py` | `build_default_registry()`. |

Before, adding a tool meant editing three places: the function, a hand-written schema, and the
dispatcher. Now it's one decorated function.

### The agent: `hermes/agent.py`, `hermes/events.py`, `hermes/app.py`

- `Agent` replaces the global `messages` list and the `while` loop. It holds one conversation
  and **emits events** (`TurnStarted`, `ToolCallStarted`, `ToolCallFinished`, …) instead of
  calling `print`. An interface subscribes to the events and decides how to show them, which is
  what later made a second interface possible.
- `_repair_history()`: if a turn was interrupted after the model asked for a tool but before
  the result was stored, the API rejects every later request. The agent now inserts a
  placeholder result, so the conversation stays usable.
- `app.py` holds the wiring: it builds the LLM client, registry, sandbox and agent from `Settings`.

### Other moves

| File | Change |
| --- | --- |
| `hermes/llm/base.py`, `chat_completions.py` | The model call is hidden behind an `LLMClient` protocol, so the agent doesn't import `groq`. This is the seam idea 6 builds on. |
| `hermes/context.py` (was `context_manager.py`) | `ContextCompressor` summarises old messages **only at the start of a turn**, and cuts only on a user message, so a tool call is never separated from its result. The summary lives inside the conversation as a system message instead of a single shared file. |
| `hermes/sandbox.py` | `Sandbox` class with `build_command()` (all isolation flags in one testable place), `run()` returning a structured `SandboxResult`, and `check()` to report whether Docker and the image are available. |
| `hermes/prompts.py` | Same prompt, plus an environment section, and an explicit rule not to retry an action the user declined. |

---

## 2. Tests, linting, type checking, CI (`3de323c`)

**Why:** the proof of concept had no tests. Automated checks are the quickest way to show a
reviewer the project is maintained seriously.

| File | Change |
| --- | --- |
| `tests/conftest.py` | **`ScriptedLLM`**, a fake model that returns pre-written replies. The agent can be tested without network or an API key. Also shared fixtures (settings, a temporary workspace). |
| `tests/test_registry.py` | Schema generation from type hints and docstrings, and argument validation. |
| `tests/test_file_tools.py` | Each file tool, plus **workspace-escape attempts**: `../`, absolute paths, symlinks pointing outside. |
| `tests/test_sandbox.py` | The exact Docker isolation flags, timeouts, missing Docker. A real-container test (marked `docker`) checks read-only root, non-root user, no network, and that the workspace is writable. |
| `tests/test_context.py` | Where the cut lands, summary folding, edge cases. |
| `tests/test_agent.py` | The loop: plain answers, tool calls, errors, step limit, history repair. |
| `tests/test_config.py` | Environment parsing and validation. |
| `pyproject.toml` | Ruff (lint and format), strict mypy (`disallow_untyped_defs`), pytest markers, coverage. |
| `.github/workflows/ci.yml` | Three jobs: **lint** (ruff format, ruff check, mypy); **test** (Python 3.10–3.13 on Ubuntu plus 3.13 on Windows); **sandbox** (builds the Docker image and runs the real-container tests). |
| `.gitattributes` | Normalises line endings to LF, so Windows and Linux checkouts match. |

Writing the tests turned up small fixes in the code under test, which are part of this commit.

---

## 6. Multiple providers and streaming (`39da8b3`)

**Why:** a single hard-coded provider is a limitation, and a clean adapter layer is a good
architecture example. Streaming is what makes the terminal UI feel alive.

| File | Change |
| --- | --- |
| `hermes/llm/chat_completions.py` | One adapter for Groq, OpenAI and any OpenAI-compatible server (Ollama, LM Studio, vLLM). It **always streams**. `StreamAssembler` rebuilds the text and tool calls from streamed fragments, and reads token usage from where OpenAI puts it and from where Groq puts it. It retries once when Groq reports that the model produced malformed tool-call JSON. |
| `hermes/llm/anthropic.py` (new) | The Claude adapter. It translates the conversation into Anthropic content blocks: system text moves to the `system` field, tool calls become `tool_use` blocks, and tool results are merged into one user message. It streams. It turns on prompt caching, effort control and eager tool-input streaming. On supported models it enables **server-side refusal fallback**, which retries a declined request on a fallback model. It **never runs tool calls from a refused or truncated response**, because they may be incomplete. Claude's thinking blocks are kept and replayed unchanged, as the API requires. Default model: `claude-opus-5-5`. |
| `hermes/llm/factory.py` (new) | Maps a provider name to its adapter and default model. |
| `hermes/config.py`, `hermes/cli.py`, `.env.example` | `HERMES_PROVIDER`, `HERMES_MODEL`, `HERMES_REASONING_EFFORT`, `OPENAI_BASE_URL`, and the `--provider` and `--model` flags. |
| `hermes/context.py` | Messages kept after compression drop their stored provider blocks, because Claude's thinking blocks are only valid with the exact history that came before them. |
| `tests/test_llm_*.py` | Message translation and stream reassembly, tested against fake streams. |

---

## 4. Rich terminal UI (`559473b`)

**Why:** the terminal is what a visitor sees first in a demo GIF.

| File | Change |
| --- | --- |
| `hermes/ui/render.py` (new) | `TerminalRenderer` listens to agent events. It shows a spinner while the model works, then **streams the answer as live Markdown**. Each tool call is one line (`● write_file  hello.py`) followed by a result line (`└ ✓ Created hello.py (3 lines) · 12 ms`) with a short indented preview. When output is redirected to a file, it prints plain text without animation. |
| `hermes/ui/repl.py` (new) | `ChatApp`, built on prompt_toolkit: persistent input history, Alt+Enter for a new line, and a bottom toolbar with provider, model, mode, tokens and cost. Startup banner. **Ctrl+C stops the current turn safely** without closing the app. Slash commands: `/help`, `/tools`, `/memory`, `/model`, `/reset`, `/clear`, `/exit` (later commits add `/mode`, `/cost`, `/sessions`). |
| `hermes/cli.py` | Subcommands, with `hermes chat` as the default. Output is forced to UTF-8 so the UI symbols can't crash older Windows consoles. |
| `hermes/tools/shell.py` | **Bug fix:** a command that failed (non-zero exit, timeout, Docker unavailable) used to be reported as a success. It's now a failed tool call, shown with ✗. |
| `tests/test_terminal_ui.py` | Renderer output, slash commands, banner. |

---

## 5. Approvals and diff previews (`261c7ac`)

**Why:** letting a model write files and run commands without asking is the biggest practical
weakness of agent demos. A visible approval step with a diff makes it safe and looks
professional.

| File | Change |
| --- | --- |
| `hermes/approval.py` (new) | `Mode` (`ask`, `auto`, `read-only`). `ApprovalPolicy` decides which tools the model may see and which calls need consent. The `Approver` protocol is the role an interface fills. **`DenyAll` is the default**, so a missing approver refuses instead of running unattended. |
| `hermes/tools/preview.py` (new) | `Preview` and `unified_diff()`. |
| `hermes/tools/registry.py`, `files.py`, `memory.py`, `shell.py` | Tools declare `mutating=True` and a `preview` function. `write_file`, `edit_file` and `write_memory` preview a **unified diff** against the current content. `execute_shell` previews the exact command. |
| `hermes/agent.py` | `_authorize()`: arguments are validated **before** asking, so you're never asked to approve a call that would fail. A denial, plus any feedback you typed, goes back to the model as the tool result. Emits `ApprovalRequested` and `ApprovalResolved` events. |
| `hermes/ui/approve.py` (new) | The terminal approver. It draws the diff with syntax highlighting and offers `[y]es / [n]o / [a]lways for this tool / [f]eedback`. |
| `hermes/ui/repl.py`, `cli.py`, `config.py` | `/mode`, `--mode` and `HERMES_MODE`. |
| `tests/test_approval.py` | Every mode, always-allow, feedback, invalid calls, read-only refusal. |

---

## 7. Sessions, tracing, cost (`3f8b2aa`)

**Why:** an agent you can't inspect is hard to trust or debug. Traces and cost figures show
engineering maturity, and resuming is useful in practice.

| File | Change |
| --- | --- |
| `hermes/sessions.py` (new) | `SessionStore` saves each conversation under `data/sessions/<id>/` (`session.json`, `messages.json`, `trace.jsonl`). Files are written **atomically**, so a crash can't leave a half-written file. Sessions are found by unique ID prefix or `latest`, and a damaged session is skipped instead of breaking the list. `SessionRecorder` listens to agent events, writes the trace, adds up tokens and cost, and saves after every turn. |
| `hermes/pricing.py` (new) | Default prices for the supported models, overridable with `data/prices.json`, plus formatting helpers. |
| `hermes/events.py`, `agent.py`, `context.py` | `LlmCallFinished` carries token counts, duration and stop reason for every model call, including the calls that create context summaries, so the cost total is complete. |
| `hermes/cli.py`, `app.py` | `hermes chat --resume [ID]` and `hermes sessions [--delete ID]`. |
| `hermes/ui/repl.py` | `/cost`, `/sessions`, and token and cost totals in the toolbar. On resume, the last few messages are printed. `/reset` starts a new recorded session and keeps the old one saved. |
| `tests/test_sessions.py` | Saving, resuming, prefixes, damaged files, cost totals. |

---

## 11. Web interface (`dc0914b`)

**Why:** a browser UI with a live view of what the agent is doing is the most visual way to show
the project. The terminal UI stays fully supported. Both are thin layers over the same `Agent`.

### Backend

| File | What it does |
| --- | --- |
| `hermes/web/server.py` | The FastAPI app. REST endpoints for sessions, messages, cancel, approvals, mode, trace and workspace files. **Server-Sent Events** (`/api/sessions/{id}/events`) push agent events to the browser as they happen, with a keep-alive every 15 seconds. A middleware enforces the security rules in the table below. |
| `hermes/web/manager.py` | `SessionManager` creates, lazily resumes, lists and deletes sessions. `WebSession` runs each turn in a **worker thread**, because the agent and Docker calls block, and passes events back to the async server with `loop.call_soon_threadsafe` into one queue per open browser tab. Only one turn runs at a time. A second request gets `409 Conflict`. `WebApprover` blocks the worker thread until the browser answers, the turn is cancelled, or the server shuts down, so an approval can't hang forever. |
| `hermes/cli.py` | `hermes web [--host] [--port] [--no-browser]`. Prints a warning if you bind to anything other than localhost. |
| `pyproject.toml` | Adds `fastapi` and `uvicorn`, and ships the static files inside the package. |

### Security

| Measure | Protects against |
| --- | --- |
| Binds to `127.0.0.1` by default | Other machines on the network |
| A random token on every `/api` request, generated at each launch | Other websites or local programs calling the API |
| `Host` header must be localhost | DNS rebinding (a malicious site resolving its own domain to 127.0.0.1) |
| Strict Content-Security-Policy, no inline scripts | Injected scripts |
| Markdown renderer escapes all HTML first; only `http(s)` links | Model output injecting HTML or `javascript:` links |
| File viewer stays inside the workspace, max 256 KB, text only | Reading arbitrary files |

### Frontend (`hermes/web/static/`)

It uses no framework and no build step, which keeps it easy to read and review.

| File | What it does |
| --- | --- |
| `index.html` | Three-column layout: sessions, chat, and activity/files. |
| `app.js` | API calls with the token, SSE connection with automatic reconnect, streaming text (batched per animation frame), tool-call chips, **approval cards** with coloured diffs and Approve / Always / Deny / feedback, mode selector, Stop button, session list, activity timeline with token and cost totals, and the workspace file browser. |
| `markdown.js` | A small Markdown renderer that escapes HTML before adding any formatting. |
| `style.css` | Dark theme, responsive down to phone width. |

### Tests: `tests/test_web.py`

The tests cover token and host checks, the CSP header, a full turn through the API, `409` on a
concurrent turn, approve and deny-with-feedback round trips, a stale approval returning `404`,
cancel releasing a pending approval, mode changes, resuming by prefix after a restart, the file
endpoints (including collapsed `node_modules` and binary detection), and the SSE stream itself.

---

## What was not done

Ideas 8 (better tools), 9 (skills on demand) and 10 (evaluation benchmark) from the plan were
out of scope for this branch. The registry and the event and trace system make them
straightforward to add: a benchmark, for example, can run `Agent` with a real provider and
read the trace.
