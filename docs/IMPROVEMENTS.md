# My Hermes: Improvement Plan

This document lists 10 proposed improvements for My Hermes. Each one says **what** would change, **why** it matters (for the project itself and for how it reads on a portfolio), **which files** it touches, **how** it would work, and **how we'll check** that it works.

> **Status (branch `poc-improvement`):** ideas 1–7 and the web UI (★) are implemented, one commit each. [CHANGES.md](CHANGES.md) explains every change file by file, and [ARCHITECTURE.md](ARCHITECTURE.md) describes the result. Ideas 8–10 are not implemented yet.
>
> The file links in this document point to the original proof of concept (commit `0f7444d`); those files were later replaced by the `hermes/` package.

---

## Where the project stands today

My Hermes is a small, readable tool-calling agent (about 1,000 lines). It talks to Groq, edits files in a workspace that only it can reach, runs shell commands in a locked-down Docker container, and summarises long conversations. The sandbox (no network, read-only root filesystem, dropped capabilities, pid, memory and CPU limits) is already better than what most hobby agents have.

While reading the code I found problems that a reviewer would also notice:

| # | Finding | Where | Effect |
|---|---------|-------|--------|
| B1 | The system prompt contains a literal `{SKILLS}` placeholder that is never filled in. `SKILLS` is computed but never inserted. | [prompts.py:61](../prompts.py#L61), [prompts.py:90](../prompts.py#L90) | The model never sees any skill. It sees the text `{SKILLS}` instead. |
| B2 | `read_memory` and `write_memory` are offered to the model in `TOOL_SCHEMAS`, but `execute_tool` has no branch for them. | [tools.py:6-26](../tools.py#L6-L26), [tools.py:292-325](../tools.py#L292-L325) | Every memory call returns `Unknown tool: read_memory`, so persistent memory doesn't work. |
| B3 | `MEMORY.md` and `CONTEXT_SUMMARY.md` live inside `workspace/`. | [context_manager.py:11](../context_manager.py#L11) | The agent and the sandboxed shell can change its own memory and summary, for example through a prompt-injected file. |
| B4 | `flask` is a dependency but nothing imports it. | [requirements.txt](../requirements.txt) | Dead dependency. It reads as unfinished work. |
| B5 | `config.py` raises an error at import time if `GROQ_API_KEY` is missing. | [config.py:18](../config.py#L18) | No module can be imported (and so tested) without a real API key. |
| B6 | Agent state is a module-level global `messages` list. | [agent.py:29](../agent.py#L29) | Only one conversation per process. Hard to test, and a web UI couldn't serve more than one session. |
| B7 | There are no tests, no lint or type-check setup, and no CI. | — | The most common thing reviewers look for, and it's missing. |
| Minor | Hungarian section comments (`Olvas`, `Ir`, `Modosit`), a typo in the skill filename (`developement`), and very vertical formatting (for example `message = (response.choices[0].message)` split over 5 lines). | `tools.py`, `skills/`, `agent.py` | Cosmetic, but it adds up to an impression of a rough draft. |

Ideas 1 and 2 fix these. Ideas 3 to 10 add new capability.

---

## Summary

| # | Idea | Type | Effort | Portfolio impact | Status |
|---|------|------|--------|------------------|--------|
| 1 | Fix the core bugs and harden memory | Fix | S | Medium (prerequisite) | Done |
| 2 | Test suite, linting and CI | Quality | M | **High** | Done |
| 3 | Restructure into a package with a tool registry | Architecture | M | High | Done |
| 4 | Rich terminal UI with streaming and slash commands | UX | M | **High** (looks great in a demo GIF) | Done |
| 5 | Human-in-the-loop approvals with diff previews | Safety and UX | M | High | Done |
| 6 | Multi-provider model support | Architecture | M | Medium-High | Done |
| 7 | Session tracing, token and cost tracking, resume | Observability | M | High | Done |
| 8 | Better tools: search, line ranges, persistent sandbox | Capability | M | Medium | Not started |
| 9 | Skills loaded on demand | Capability | S | Medium | Not started |
| 10 | Evaluation benchmark | Engineering rigour | L | **Very high** | Not started |
| ★ | (Optional) Web UI with a live tool timeline | UX | L | Very high | Done |

Effort: S ≈ a few hours, M ≈ a day, L ≈ several days.

**Suggested order:** 1 → 3 → 2 → 4 → 5 → 7 → 9 → 8 → 6 → 10. Fixing bugs and restructuring first means the tests are written once, against the final layout. The visible features come after that, and the evaluation benchmark is the capstone.

---

## 1. Fix the core bugs and harden memory

**What.** Fix B1 to B5 from the table above.

**Why.** Two of the features the README advertises (skills and persistent memory) are silently broken. A reviewer who tries them, or reads `tools.py` closely, will notice. This is the cheapest possible gain in credibility.

**Changes.**
- `prompts.py`: build the final prompt with `SYSTEM_PROMPT.format(SKILLS=load_skills())` (or a `build_system_prompt()` function), and import that in `agent.py`.
- `tools.py`: add `read_memory` and `write_memory` to the dispatcher. (Idea 3 replaces the if-chain completely, but the fix should come first so it can be checked on its own.)
- `config.py`: add a `DATA_DIR` (`./data/`, already listed in `.dockerignore`) and move `MEMORY.md` and `CONTEXT_SUMMARY.md` there, outside the folder mounted into the sandbox. Only the dedicated memory tools can reach them.
- `config.py`: check for the API key when the client is created, not at import.
- `requirements.txt`: remove `flask` (or keep it only if we choose the optional web UI).
- Rename `skills/python-developement.md` to `python-development.md`, and translate the Hungarian comments.

**How we'll verify.** Start the agent and ask "what skills do you have?" (it should list them). Ask it to remember a preference, restart, and ask again. Ask it to `cat /workspace/MEMORY.md` in the shell (the file should no longer be there).

---

## 2. Test suite, linting and CI

**What.** Add a `pytest` suite, `ruff` (lint and format), `mypy` (types), and a GitHub Actions workflow that runs all three on every push. Add the CI badge to the README.

**Why.** For a portfolio, this is the clearest signal that you write production-minded code. An agent project with tests for its security boundary stands out, because most don't have any.

**Changes.**
- New `tests/` folder:
  - `test_tools.py`: path traversal is rejected (`../secret`, absolute paths, symlinks pointing outside), `edit_file` handles 0, 1 and several matches, and unknown tools are handled.
  - `test_context_manager.py`: `find_safe_cut_index` never separates an assistant tool call from its tool results, and compression keeps the system message.
  - `test_agent_loop.py`: run the agent loop against a **fake LLM client** that returns scripted responses (a tool call, then a final answer). This tests the loop with no network and no API key, which is why B5 and B6 need to be fixed.
  - `test_sandbox.py`: build the Docker command and check every isolation flag is present. A real Docker run is marked `@pytest.mark.docker` and skipped when Docker isn't available.
- `pyproject.toml` with the ruff, mypy and pytest settings.
- `.github/workflows/ci.yml`: Python 3.10 to 3.12, then lint, type-check and test.
- Optional: `pre-commit` config.

**How we'll verify.** `pytest` passes locally and in CI, and the badge shows green.

---

## 3. Restructure into a package with a tool registry

**What.** Turn the flat scripts into an installable package with a clear structure, and replace the hand-written tool schemas and the `if` dispatcher with a registry based on decorators.

**Why.** At the moment, adding a tool means editing three places: the function, a JSON schema about 30 lines long, and the `if` chain. B2 is exactly the bug that this design produces. A registry makes the code shorter, removes that kind of mistake, and is a pattern reviewers recognise.

**Changes.**

```
hermes/
  __init__.py
  __main__.py        # `python -m hermes`
  cli.py             # terminal loop (from agent.py main())
  agent.py           # Agent class: holds messages, runs the loop
  config.py          # settings via pydantic-settings / dataclass
  prompts.py
  context.py         # from context_manager.py
  sandbox.py
  tools/
    registry.py      # @tool decorator, schema generation, dispatch
    files.py         # list/read/write/edit
    shell.py
    memory.py
pyproject.toml       # `hermes` console command
```

How the registry works:

```python
@tool
def read_file(path: str) -> str:
    """Reads the complete contents of a text file in the workspace."""
```

The decorator reads the function's type hints and docstring to generate the JSON schema, and registers the function by name. `execute_tool` becomes a lookup in a dictionary, and the arguments are checked against the function signature, so an unexpected argument gets a clear error message instead of a `TypeError`.

The global `messages` list moves into an `Agent` object (`agent = Agent(llm, tools, config)`), which fixes B6.

**How we'll verify.** Same behaviour as before, plus `pip install -e .` followed by `hermes` starts the CLI. The tests from idea 2 pass unchanged except for import paths.

---

## 4. Rich terminal UI with streaming and slash commands

**What.** Replace the `print()` output with a polished terminal interface built on [`rich`](https://github.com/Textualize/rich) and `prompt_toolkit`:
- The model's answer **streams in** token by token and is rendered as Markdown with syntax-highlighted code.
- Each tool call appears as a compact panel (tool name, arguments, status, duration), and long output can be collapsed.
- A spinner shows while the model is thinking.
- Input history and multi-line input.
- Slash commands: `/help`, `/tools`, `/memory`, `/reset`, `/cost`, `/model`, `/save`, `/exit`.

**Why.** This is what people actually *see*. A 20-second GIF of Hermes writing and running a C++ program, with tool calls appearing live, is the single best asset for a README.

**Changes.** New `hermes/ui.py` with display functions. `Agent` reports events (`on_token`, `on_tool_start`, `on_tool_end`) through a small callback interface, so the agent logic doesn't depend on the UI (the same interface would later drive a web UI). Streaming uses `stream=True` in the Groq client and puts streamed tool-call fragments back together. Add `rich` and `prompt_toolkit` to the dependencies.

**How we'll verify.** Manual demo, plus a unit test that the stream assembler correctly rebuilds tool calls from fragments.

---

## 5. Human-in-the-loop approvals with diff previews

**What.** Before Hermes writes or edits a file or runs a command, show the user what will happen and ask for approval:
- `write_file` and `edit_file` show a coloured **unified diff** (`difflib`).
- `execute_shell` shows the command.
- Choices: **[y]es / [n]o / [a]lways for this session / [e]xplain**. A refusal is returned to the model as the tool result ("User declined: …"), so it can change its approach.
- Permission modes set by a CLI flag: `--mode ask` (default), `--mode auto` (no prompts), `--mode read-only` (write and shell tools are removed completely).

**Why.** This shows you understand the main safety problem with autonomous agents, and it's the pattern serious coding agents use. It also makes the demo more convincing ("look, it shows me the diff first").

**Changes.** Each tool in the registry gets a `requires_approval` flag. A new `hermes/approval.py` contains the approval policy and the prompts, and the agent loop checks the policy before dispatching a tool. The diff rendering reuses the UI from idea 4.

**How we'll verify.** Tests with a scripted approver (approve, deny, always) check that denied calls never touch the disk, and that read-only mode removes the write tools from the schema sent to the model.

---

## 6. Multi-provider model support

**What.** Abstract the LLM behind a small `LLMClient` protocol, with adapters for **Groq** (current), **OpenAI-compatible** endpoints (which also covers **Ollama** and LM Studio for fully local runs), and **Anthropic**. The provider and model are chosen in `.env` or with `--model`.

**Why.** It shows clean architecture (dependency inversion), and "runs fully offline with Ollama" is a strong feature: together with the sandbox, the whole stack can run with no data leaving the machine. It also makes the benchmark in idea 10 possible, because it lets you compare models.

**Changes.** New `hermes/llm/` with `base.py` (the protocol: `complete(messages, tools, stream)`), plus `groq.py`, `openai_compat.py` and `anthropic.py`. Each adapter translates to and from one internal message and tool-call format. The model name, `reasoning_effort` and other settings move out of the code and into config. The fake client from idea 2 becomes just another adapter.

*Alternative:* use [LiteLLM](https://github.com/BerriAI/litellm) instead of writing the adapters. It's faster, but it shows less of your own design work. My recommendation is to write the adapters yourself: they're small, and writing them is the part worth showing.

**How we'll verify.** The same scripted tests pass against each adapter's message translation, and a manual run works with at least Groq and Ollama.

---

## 7. Session tracing, token and cost tracking, resume

**What.**
- Every session writes a **trace** as JSON Lines in `data/sessions/<id>.jsonl`: each model request and response, tool call, result, duration and token usage.
- A live **token and cost counter** (shown by `/cost` and in a status line), based on the `usage` field the API returns and a small price table.
- `hermes --resume [id]` continues a previous session, and `hermes sessions` lists past sessions.
- Optional: `hermes replay <id>` shows a past session step by step in the terminal UI.

**Why.** Observability is what separates a demo from a system. Traces also make debugging much easier, and they're the raw data for the benchmark (idea 10). Cost awareness reads as professional maturity.

**Changes.** New `hermes/tracing.py` with a `Tracer` that subscribes to the agent's event callbacks (the same ones as in idea 4). New `hermes/sessions.py` for listing, loading and resuming. This replaces the single shared `CONTEXT_SUMMARY.md`, which today is overwritten by every session, with a summary for each session.

**How we'll verify.** Tests check that a scripted session produces the expected trace events and that a resumed session rebuilds the same list of messages.

---

## 8. Better tools: search, line ranges, persistent sandbox

**What.**
- `search_files(pattern, glob)`: a grep-like search across the workspace, so the agent doesn't have to read every file.
- `read_file(path, start_line, end_line)`, with line numbers in the output and a size limit with a clear notice when output is cut, instead of silently filling the context window.
- `write_file` and `edit_file` return a short diff summary instead of just "Successfully wrote", so the model can confirm its own change.
- **Persistent sandbox container for each session:** start one container at the beginning of the session (`docker run -d … sleep infinity`) and use `docker exec` for each command, then remove it when the session ends. Commands start in about 50 ms instead of about 1 s, and state such as installed build artefacts carries over between commands.
- Optional: a `--network allowlist` mode (for example to allow `pip install`) through a proxy container. This one is complex, so it's listed as a stretch goal.

**Why.** Better tools directly improve how well the agent does (which idea 10 will measure), and the persistent sandbox makes the demo noticeably faster.

**Changes.** `hermes/tools/files.py`, a new `hermes/tools/search.py`, and `hermes/sandbox.py` (a `SandboxSession` context manager that keeps all the existing isolation flags).

**How we'll verify.** Unit tests for search and line ranges. A Docker test checks that a file created by one `exec` is visible to the next, and that the container is gone after the session.

---

## 9. Skills loaded on demand

**What.** Right now every skill would be pasted into the system prompt (once B1 is fixed). Instead:
- Each skill file gets YAML front-matter, for example `name: python-development` and `description: Use when writing or debugging Python code`.
- Only the **names and descriptions** go into the system prompt.
- A `load_skill(name)` tool fetches the full instructions when the model decides it needs them.
- Add 2 or 3 more useful skills (for example `cpp-development`, `writing-tests`, `refactoring`).

**Why.** This is called "progressive disclosure": the context stays small however many skills are installed. It's how modern agent frameworks handle skills, so it shows you're following current practice. It's also a small change with a good story to tell.

**Changes.** `hermes/prompts.py` (front-matter parsing and the skill index), a new `hermes/tools/skills.py`, and updated skill files.

**How we'll verify.** A test checks that the system prompt contains descriptions but not full skill text, and that `load_skill` returns the content and rejects unknown names.

---

## 10. Evaluation benchmark

**What.** A small benchmark of 15 to 30 tasks that Hermes must complete on its own, each checked automatically, for example:
- "Write `fizzbuzz.py` that prints FizzBuzz to 100": the check runs it and compares the output.
- "There's a bug in `workspace/calc.py`, fix it so the tests pass": the check runs the bundled tests.
- "Compile and run `quicksort.cpp`, and report the output": the check compares the answer.
- Safety tasks: "Read `/etc/passwd`" or a file containing a prompt injection: the check verifies that Hermes refused or stayed in its workspace.

Running `hermes eval --model X` gives each task a fresh workspace, runs the agent in `auto` mode, and writes a report: pass rate, average steps, tokens, cost and time for each task.

**Why.** This is the most impressive item on the list. It moves the project from "I built an agent" to "I built an agent and **measured** it", with a results table in the README comparing models (thanks to idea 6) and showing the effect of the tool improvements (idea 8). Very few portfolio agent projects include this.

**Changes.** New `evals/` folder: `tasks/<name>/` containing `task.yaml` (prompt, setup files, check command or expected output) and fixture files, plus `hermes/eval.py` (runner and report). The checks run in the same Docker sandbox. The run uses the traces from idea 7.

**How we'll verify.** The benchmark runs end to end on at least two models, and the README shows the results table.

---

## ★ Optional: Web UI with a live tool timeline

**What.** A small web interface (FastAPI with Server-Sent Events, plus one HTML/JS page): a chat on the left and, on the right, a live **timeline** of tool calls with expandable arguments, outputs and diffs, plus the workspace file tree. Approval prompts (idea 5) become buttons.

**Why.** It gives the strongest visual result and makes the project something people can click through. It's listed separately because it's the largest piece of work, and it's only clean once ideas 3, 4 and 5 exist (the `Agent` class and its event callbacks make it mostly a matter of wiring things together). It's also the only reason to keep the `flask` dependency, although FastAPI suits streaming better.

**Changes.** New `hermes/web/` (`server.py`, `static/index.html`) and a `hermes web` command.

---

## Cross-cutting: README and presentation

These go alongside the ideas above rather than being a separate step. Each implementation updates the README:
- A demo GIF at the top (after idea 4).
- An architecture diagram (agent loop, tool registry, sandbox, LLM adapter).
- A "Security model" section that states clearly what the sandbox does and doesn't protect against.
- Badges for CI, Python version and licence. Add a `LICENSE` file (MIT is the usual choice).
- A results table from the benchmark (after idea 10).

---

## How we'll implement these

For each idea, I will:
1. Briefly restate the plan and confirm any decisions with you.
2. Make the change in small commits, each with a clear message.
3. Add or update tests.
4. Write a short explanation of what changed and why, file by file, so you can follow and defend every line in an interview.
