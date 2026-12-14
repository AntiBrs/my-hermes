# My Hermes

[![CI](https://github.com/AntiBrs/my-hermes/actions/workflows/ci.yml/badge.svg)](https://github.com/AntiBrs/my-hermes/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Checked with mypy](https://img.shields.io/badge/types-mypy-informational)
![Ruff](https://img.shields.io/badge/lint-ruff-informational)

My Hermes is an AI coding assistant that works on files in a dedicated workspace and runs
commands in an isolated Docker sandbox. You can use it from the terminal or from a local
web interface. Every change it wants to make is shown to you as a diff first.

- **Two interfaces, one engine.** There is a terminal REPL with streaming Markdown, and a
  browser UI with a live activity timeline. Both drive the same `Agent` class.
- **Human in the loop.** In `ask` mode each file write, edit and shell command waits for your
  approval, with a unified diff or the exact command. You can approve, deny, always allow,
  or deny with feedback that is passed back to the model.
- **Sandboxed execution.** Shell commands run in a throwaway container with no network,
  no root, a read-only root filesystem, and CPU, memory and process limits.
- **Several providers.** Groq (the default), Anthropic Claude, OpenAI, or any
  OpenAI-compatible server such as Ollama for fully local use.
- **Observability.** Sessions are saved and can be resumed. Every model call and tool
  call is traced to JSONL, with token counts and estimated cost per session.
- **Long sessions.** Requests are kept within a token budget. Old tool output is trimmed first,
  and old turns are summarised only when that isn't enough. A request that still overflows is
  recovered automatically.
- **Tested.** 140+ tests, strict mypy, Ruff, and CI on Linux and Windows across Python
  3.10–3.13, plus a job that runs the real Docker sandbox.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -e .
cp .env.example .env               # then add an API key, see "Providers"
docker build -t my-hermes-sandbox:latest .   # optional, enables execute_shell
```

Start the terminal interface:

```bash
hermes                 # same as: hermes chat
hermes chat --resume   # continue the most recent session
```

Or start the web interface:

```bash
hermes web             # opens http://127.0.0.1:8765 in your browser
```

`python -m hermes` works too. `hermes --help` lists every option.

## Using the terminal interface

Type a request at the `❯` prompt. Press **Enter** to send and **Alt+Enter** for a new line.
The bottom bar shows the provider, model, permission mode, tokens used and estimated cost.

| Command | What it does |
| --- | --- |
| `/help` | List the commands. |
| `/tools` | List the tools Hermes can use in the current mode. |
| `/memory` | Show the persistent memory file. |
| `/model [name]` | Show or switch the model. |
| `/mode [ask\|auto\|read-only]` | Show or change the permission mode. |
| `/cost` | Token usage and estimated cost of this session. |
| `/sessions` | List saved sessions. |
| `/reset` | Start a new conversation (the old one stays saved). |
| `/clear`, `/exit` | Clear the screen, quit. |

Press **Ctrl+C** while Hermes is working to stop the current turn.

## Using the web interface

`hermes web` starts a local server and opens the page in your browser. The page has three
columns:

- **Sessions** on the left: start, open or delete conversations, including ones made in the terminal.
- **Chat** in the middle: streaming replies, tool calls as compact chips, and approval cards
  with coloured diffs. You can switch the permission mode or stop a turn from the top bar.
- **Activity and Files** on the right: a timeline of model and tool calls with durations,
  token and cost totals, and a read-only browser for the workspace.

The server listens on `127.0.0.1` only and generates a random access token each time it
starts. See [Security model](#security-model).

## Permission modes

| Mode | Reading files | Writing, editing, shell |
| --- | --- | --- |
| `ask` (default) | allowed | needs your approval for each call |
| `auto` | allowed | allowed without asking |
| `read-only` | allowed | tools are hidden from the model and refused if called |

Set the mode with `--mode`, `HERMES_MODE`, `/mode` in the terminal, or the selector in the web UI.

## Providers

| Provider | Setting | Default model | Credentials |
| --- | --- | --- | --- |
| Groq | `HERMES_PROVIDER=groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` |
| Anthropic | `HERMES_PROVIDER=anthropic` | `claude-opus-5-5` | `ant auth login`, or `ANTHROPIC_API_KEY` |
| OpenAI | `HERMES_PROVIDER=openai` | none, set `HERMES_MODEL` | `OPENAI_API_KEY` |
| Ollama / local | `HERMES_PROVIDER=openai` and `OPENAI_BASE_URL=http://localhost:11434/v1` | none, set `HERMES_MODEL` | not needed |

Command-line flags override the environment, for example:

```bash
hermes --provider anthropic --model claude-sonnet-5-5
```

Responses stream from every provider. On Claude models that support it, Hermes turns on
Anthropic's server-side refusal fallback, so that a declined request is retried on a fallback
model instead of failing. Remove `fallbacks` in
[hermes/llm/anthropic.py](hermes/llm/anthropic.py) if you don't want it.

Cost estimates use the prices in [hermes/pricing.py](hermes/pricing.py). To override them,
create `data/prices.json`:

```json
{ "openai/gpt-oss-120b": { "input": 0.33, "output": 0.71 } }
```

Prices are in US dollars per million tokens.

## Configuration

All settings are optional environment variables, read from `.env`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `HERMES_PROVIDER` | `groq` | `groq`, `openai` or `anthropic` |
| `HERMES_MODEL` | provider default | model name |
| `HERMES_REASONING_EFFORT` | `medium` | `low`, `medium`, `high` (Claude also accepts `xhigh`, `max`) |
| `HERMES_MODE` | `ask` | permission mode |
| `HERMES_WORKSPACE` | `./workspace` | the only folder the assistant can touch |
| `HERMES_DATA_DIR` | `./data` | memory, sessions, history, prices |
| `HERMES_MAX_STEPS` | `20` | maximum model calls per turn |
| `HERMES_CONTEXT_WINDOW` | looked up per model | the model's context window in tokens; set it for local servers |
| `HERMES_CONTEXT_BUDGET` | 70% of the window, max 200k | request size at which old tool output is trimmed and old turns summarised |
| `SANDBOX_IMAGE` | `my-hermes-sandbox:latest` | Docker image for `execute_shell` |
| `SANDBOX_TIMEOUT_SECONDS` | `30` | timeout for each shell command |

## Sessions and tracing

Every conversation is saved under `data/sessions/<id>/`:

| File | Contents |
| --- | --- |
| `session.json` | title, provider, model, timestamps, token totals, estimated cost |
| `messages.json` | the full conversation, used to resume |
| `trace.jsonl` | one line per event: model calls with tokens and duration, tool calls and results, approvals |

```bash
hermes sessions                 # list saved sessions
hermes chat --resume 3f2a       # resume by ID prefix
hermes sessions --delete 3f2a   # delete one
```

## Tools

| Tool | Changes things? | Description |
| --- | --- | --- |
| `list_files` | no | List files in the workspace. |
| `read_file` | no | Read a UTF-8 text file. |
| `write_file` | yes | Create or overwrite a file (approval shows a diff). |
| `edit_file` | yes | Replace one exact snippet in a file (approval shows a diff). |
| `execute_shell` | yes | Run a command in the Docker sandbox. |
| `read_memory` | no | Read notes kept across sessions. |
| `write_memory` | yes | Update those notes. |

Each tool is a typed Python function with a `@tool` decorator. Its JSON schema is generated
from the type hints and docstring, and arguments are validated before the function runs.
Adding a tool is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#adding-a-tool).

## The shell sandbox

`execute_shell` runs each command in a new container started with:

- `--network none`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges`
- a non-root user (uid 10001)
- `--memory 512m`, `--cpus 1.0`, `--pids-limit 64`
- only `workspace/` mounted, at `/workspace`
- a timeout, after which the container is force-removed

The image includes Python, GCC/G++, Node.js, Java, Go, Rust, Ruby, PHP, Perl, make and CMake.
If Docker isn't running, Hermes still works. The shell tool just reports the problem, and
both interfaces show a warning when they start.

## Security model

- **Workspace boundary.** File tools resolve every path and refuse anything outside the
  workspace, including `..` tricks and symlinks that point out.
- **Private state stays out of the workspace.** Memory, sessions and history live in
  `data/`, so the model can't read or rewrite them with file tools.
- **Approvals.** In `ask` mode nothing changes without your consent.
- **Web server.** It binds to `127.0.0.1` by default. Every `/api` request needs a random
  per-launch token. Requests whose `Host` header isn't localhost are rejected, which blocks
  DNS rebinding. The page is served with a strict Content-Security-Policy and no inline
  scripts. Model output is rendered by a Markdown renderer that escapes all HTML first.

## Development

```bash
pip install -e ".[dev]"
ruff format --check . && ruff check .
mypy
pytest -m "not docker" --cov     # unit and API tests
pytest -m docker                 # real sandbox tests, needs Docker and the image
```

## Project layout

```text
hermes/
  cli.py            command-line entry point (chat, web, sessions)
  config.py         Settings, loaded from the environment
  app.py            wiring: builds the LLM client, agent and session
  agent.py          the agent loop, which emits events
  events.py         the event types both interfaces consume
  approval.py       permission modes and the approval policy
  context.py        summarises old messages when the conversation grows
  sessions.py       saving, resuming and tracing sessions
  pricing.py        token prices and cost estimates
  prompts.py        system prompt and skills
  sandbox.py        Docker sandbox
  llm/              provider adapters: chat-completions (Groq, OpenAI) and Anthropic
  tools/            tool registry and the built-in tools
  ui/               terminal renderer, approver and REPL
  web/              FastAPI server, session manager and static frontend
tests/              pytest suite
docs/               improvement plan, architecture and change log
skills/             extra instructions added to the system prompt
Dockerfile          the sandbox image
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the pieces fit together
- [docs/CHANGES.md](docs/CHANGES.md): what changed from the proof of concept, and why
- [docs/IMPROVEMENTS.md](docs/IMPROVEMENTS.md): the improvement plan and its status
