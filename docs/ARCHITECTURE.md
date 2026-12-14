# Architecture

This document explains how My Hermes is put together. It covers the main components, how
one turn flows through them, and the design decisions behind them. For what changed compared with
the original proof of concept, see [CHANGES.md](CHANGES.md).

## Overview

```mermaid
flowchart LR
    subgraph Interfaces
        CLI["Terminal REPL<br/>hermes/ui"]
        WEB["Web UI<br/>hermes/web"]
    end

    subgraph Core["Core (hermes/)"]
        APP["app.py<br/>wiring"]
        AGENT["agent.py<br/>Agent loop"]
        POLICY["approval.py<br/>ApprovalPolicy"]
        CTX["context.py<br/>ContextCompressor"]
        REC["sessions.py<br/>SessionRecorder"]
    end

    subgraph Providers["hermes/llm"]
        CC["ChatCompletionsClient<br/>Groq · OpenAI · Ollama"]
        AN["AnthropicClient<br/>Claude"]
    end

    subgraph Tools["hermes/tools"]
        REG["ToolRegistry"]
        FILES["files"]
        SHELL["shell"]
        MEM["memory"]
    end

    SANDBOX["sandbox.py<br/>Docker"]
    DISK[("data/<br/>sessions · memory")]
    WS[("workspace/")]

    CLI --> APP
    WEB --> APP
    APP --> AGENT
    AGENT -- "LLMClient protocol" --> CC
    AGENT -- "LLMClient protocol" --> AN
    AGENT --> POLICY
    AGENT --> CTX
    AGENT --> REG
    REG --> FILES --> WS
    REG --> SHELL --> SANDBOX --> WS
    REG --> MEM --> DISK
    AGENT -. events .-> CLI
    AGENT -. events .-> WEB
    AGENT -. events .-> REC --> DISK
```

There are three rules behind this layout:

1. **The agent knows nothing about its interfaces.** `Agent` emits typed events and asks an
   `Approver` for consent. The terminal and the web UI are two implementations of the same two
   roles: an event listener and an approver.
2. **The agent knows nothing about providers.** It speaks one internal message format and one
   `LLMClient` protocol. Each provider adapter translates to and from its own API.
3. **No hidden global state.** Configuration is a frozen `Settings` object built once and passed
   down explicitly. Nothing reads the environment or creates a client at import time, which makes
   every component easy to build in tests.

## One turn, step by step

```mermaid
sequenceDiagram
    participant U as User
    participant I as Interface (REPL or web)
    participant A as Agent
    participant L as LLMClient
    participant P as ApprovalPolicy
    participant T as ToolRegistry

    U->>I: request
    I->>A: run(text)
    A-->>I: TurnStarted
    A->>A: repair history, compress context if long
    loop up to max_steps
        A-->>I: LlmCallStarted
        A->>L: complete(messages, tools, on_text)
        L-->>I: TextDelta (streamed)
        L->>A: Completion(message, usage, stop_reason)
        A-->>I: LlmCallFinished (tokens, duration)
        alt no tool calls
            A-->>I: AssistantMessage, TurnFinished
        else tool calls
            loop each call
                A-->>I: ToolCallStarted
                A->>T: check(arguments)
                A->>P: review(request)
                P-->>I: ApprovalRequested (diff or command)
                U->>I: approve / deny / always / feedback
                I->>P: decision
                A-->>I: ApprovalResolved
                A->>T: execute (if approved)
                A-->>I: ToolCallFinished (ok, result, duration)
            end
        end
    end
```

Things to note:

- **Arguments are validated before approval.** If the model sends invalid arguments, the error
  goes back to it immediately, so you're never asked to approve a call that would fail anyway.
- **A denial is an ordinary tool result.** The model is told the user declined, plus any
  feedback you typed. The system prompt tells it not to retry the same action.
- **Tools never raise into the loop.** `ToolRegistry.execute` turns every exception into a
  `ToolResult(ok=False, ...)`, so one bad tool can't crash a session.
- **Interrupted history is repaired.** If a turn was stopped between a tool call and its result
  (Ctrl+C, a crash, a cancelled web turn), `_repair_history` adds a placeholder result. Without it,
  every later request would be rejected by the provider.
- **The context is kept within a token budget.** See [Context management](#context-management).

## Context management

[hermes/context.py](../hermes/context.py) keeps every request within a **token budget**: by
default 70% of the model's context window, capped at 200,000 tokens
([hermes/llm/limits.py](../hermes/llm/limits.py)). The size of the next request is estimated from
its character count. After every model call, the estimate is calibrated against the token count
the provider reported, so it adapts to each model's tokenizer.

When a request would be over budget, the conversation is shortened in two stages:

| Stage | What it does | When it runs |
| --- | --- | --- |
| 1. Trim | Replaces the oldest large tool results with a one-line note, keeping the 3 newest, until the request is down to 75% of the budget | At the start of a turn and between the steps of a tool loop |
| 2. Summarise | Replaces the oldest whole turns with a model-written summary, keeping the newest ~30% of the budget word for word | At the start of a turn; mid-turn only when the request would not fit in the window |

Trimming comes first because tool output is usually most of the history, and trimming costs no
model call. Trimming down to 75% means it happens in occasional batches rather than on every
request. Each edit resets the provider's prompt cache from that point on.

If the provider still rejects a request as too long (`ContextWindowExceeded`), the agent raises
its estimate, trims every result except the newest, or summarises everything before the current
turn, and retries, at most twice. Failures never block the conversation. If a summary request
fails, the turn goes on with trimming only, and a `ContextWarning` event is shown.

Details that keep this correct:

- **Summaries never split a tool call from its result.** The cut always lands on a user message.
- **The summariser's input is bounded.** Tool output and arguments are clipped to 1,500
  characters, and long histories are read in chunks that are folded into one summary.
- **Claude's thinking blocks stay valid.** Editing a message invalidates the thinking blocks after
  it, so those, and only those, are dropped. The Anthropic adapter puts a cache breakpoint on the
  fixed system prompt, so a new summary doesn't invalidate the cached tools and prompt. It detects
  overflow with the token-counting endpoint and the `model_context_window_exceeded` stop reason
  instead of parsing error messages.

## Events

[hermes/events.py](../hermes/events.py) defines one dataclass per event. Each has a `type`
(for example `tool_call_finished`) and a `to_dict()` method, so the same object can be:

- rendered by the terminal ([hermes/ui/render.py](../hermes/ui/render.py)),
- serialised to JSON and streamed to the browser over Server-Sent Events,
- appended to `trace.jsonl` by the `SessionRecorder`.

`TextDelta` is the exception: it's streamed to the interfaces but not written to the trace, because
the full text is already recorded in `AssistantMessage`.

## Providers

The internal message format is the OpenAI chat-completions format: `role`, `content`,
`tool_calls`, `tool_call_id`. Keys starting with `_` are internal and are never sent to a
provider:

| Key | Purpose |
| --- | --- |
| `_meta` | marks special messages, such as the context summary |
| `_error` | marks a tool result as an error (Anthropic's `is_error`) |
| `_provider_content` | the provider's original content blocks, replayed unchanged |

**`ChatCompletionsClient`** ([chat_completions.py](../hermes/llm/chat_completions.py)) serves Groq,
OpenAI and any compatible server. It always streams. `StreamAssembler` rebuilds the text and the
tool calls from the streamed fragments. Groq reports usage in a different place from OpenAI, and
the assembler reads both.

**`AnthropicClient`** ([anthropic.py](../hermes/llm/anthropic.py)) converts messages to the
Messages API:

- system messages are moved to the top-level `system` field
- consecutive tool results are merged into one user message
- assistant tool calls become `tool_use` blocks

It streams the response and turns on prompt caching, effort control and eager tool-input
streaming. On models that support it, it also enables server-side refusal fallback. Claude's
thinking blocks have to be replayed exactly as they arrived, so the original blocks are kept in
`_provider_content`. A `refusal` or `max_tokens` stop never runs the tool calls in that response,
because those calls may be incomplete.

## Approvals

[hermes/approval.py](../hermes/approval.py) separates the **policy** (what needs approval) from
the **approver** (who is asked):

| Mode | `is_available(tool)` | `needs_approval(tool)` |
| --- | --- | --- |
| `ask` | every tool | mutating tools not yet "always allowed" |
| `auto` | every tool | never |
| `read-only` | read-only tools only | never |

In read-only mode, mutating tools are left out of the tool list sent to the model. If the model
calls one anyway, the call is refused.

The `Approver` protocol has one method, `request(ApprovalRequest) -> ApprovalResponse`. The
implementations are:

- `DenyAll`: the safe default when nothing interactive is attached
- `TerminalApprover`: draws the preview with Rich and reads a key
- `WebApprover`: publishes the request to the browser and blocks the agent's worker thread on a
  `threading.Event` until the browser answers, the turn is cancelled, or the session closes

A tool's preview is produced by the tool itself (`@tool(preview=...)`). File tools return a
unified diff of the change. The shell tool returns the command.

## The web server

[hermes/web/server.py](../hermes/web/server.py) is a FastAPI app. The agent is synchronous, and
model calls and Docker commands block, so each turn runs in its own worker thread:

```text
browser ──POST /messages──▶ FastAPI ──start_turn──▶ worker thread: agent.run()
   ▲                                                       │ events
   └──── SSE /events ◀── asyncio.Queue ◀── call_soon_threadsafe
```

`WebSession` ([manager.py](../hermes/web/manager.py)) holds one agent, its recorder and its
approver. It fans events out to every open browser tab through one `asyncio.Queue` per
subscriber. A session allows one turn at a time, and a second request gets `409 Conflict`.

Security measures:

| Measure | Protects against |
| --- | --- |
| bind to `127.0.0.1` by default | other machines on the network |
| random per-launch token on every `/api` call | other local websites and processes calling the API |
| `Host` header allowlist | DNS-rebinding attacks |
| strict CSP, no inline scripts, `nosniff`, `no-referrer` | script injection |
| Markdown renderer that escapes HTML first; only `http(s)` links | model output injecting HTML |
| file viewer limited to the workspace, 256 KB, text only | reading arbitrary files |

The token is put into the page in a `<meta>` tag. JavaScript sends it as `X-Hermes-Token`.
`EventSource` can't set headers, so the SSE endpoint takes it as `?token=`.

## Sessions

`SessionRecorder` listens to agent events:

- it appends each event to `trace.jsonl`
- it adds up token usage and estimated cost
- it saves `messages.json` and `session.json` at the end of every turn

The JSON files are written atomically (a temporary file, then `os.replace`), so a crash can't leave
a half-written session. Resuming loads `messages.json` into a new agent. Sessions made in the
terminal can be opened in the web UI, and the other way round.

## Adding a tool

1. Write a typed function whose first parameter is the `ToolContext`, and decorate it:

   ```python
   from hermes.tools import ToolContext, ToolError, tool

   @tool()
   def count_lines(ctx: ToolContext, path: str) -> str:
       """Count the lines of a text file in the workspace.

       Args:
           path: File path relative to the workspace root.
       """
       file_path = ctx.resolve(path)          # enforces the workspace boundary
       if not file_path.is_file():
           raise ToolError(f"Not a file: {path}")
       return str(len(file_path.read_text(encoding="utf-8").splitlines()))
   ```

   The docstring summary becomes the tool's description, and the `Args:` lines become the parameter
   descriptions. Type hints become JSON-schema types. Parameters without defaults are required.

2. If the tool changes anything, use `@tool(mutating=True, preview=my_preview)`, so that `ask` mode
   asks for approval and `read-only` mode hides it.
3. Add its module to `build_default_registry()` in
   [hermes/tools/\_\_init\_\_.py](../hermes/tools/__init__.py).
4. Add tests next to the existing ones in `tests/test_file_tools.py`.

Raise `ToolError` for problems the model should see and fix (bad path, missing file). Any other
exception is also caught and reported, but it is treated as a bug.

## Testing strategy

- **`ScriptedLLM`** ([tests/conftest.py](../tests/conftest.py)) is a fake `LLMClient` that returns
  pre-written completions. Agent, approval, session, terminal and web tests use it, so they run with
  no network and no API key.
- **Provider adapters** are tested against recorded stream shapes, without network access.
- **The web API** is tested end to end with FastAPI's `TestClient`, including SSE streaming and the
  approval round trip.
- **Docker tests** are marked `@pytest.mark.docker`, skipped locally when Docker isn't running, and
  run in a dedicated CI job that builds the real image.
