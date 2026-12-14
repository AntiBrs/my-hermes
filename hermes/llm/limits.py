"""Context window sizes, used to decide when the conversation must be shortened.

The table only lists models whose window is known. Anything else gets a
conservative default, and ``HERMES_CONTEXT_WINDOW`` overrides the lookup.
Local servers such as Ollama often run a model with a much smaller window
than the model supports, so set it explicitly there.
"""

from __future__ import annotations

DEFAULT_CONTEXT_WINDOW = 32_768

# The budget is the request size Hermes tries to stay under. A margin below
# the window leaves room for the reply and for estimation error. The cap
# keeps requests on 1M-token models affordable: every request re-sends the
# whole conversation, and coding sessions rarely need more than this.
BUDGET_SHARE = 0.7
BUDGET_CAP = 200_000

_CLAUDE_1M = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-haiku-5",
)

# (model name prefix, window in tokens); the first match wins.
_WINDOWS: tuple[tuple[str, int], ...] = (
    *((prefix, 1_000_000) for prefix in _CLAUDE_1M),
    ("claude-", 200_000),
    ("openai/gpt-oss-", 131_072),
    ("llama-3.3-70b", 131_072),
    ("llama-3.1-8b", 131_072),
)


def context_window_for(model: str) -> int:
    """Return the model's context window in tokens."""
    for prefix, window in _WINDOWS:
        if model.startswith(prefix):
            return window
    return DEFAULT_CONTEXT_WINDOW


def default_budget(window: int) -> int:
    """Return the default request budget for a context window."""
    return min(int(window * BUDGET_SHARE), BUDGET_CAP)
