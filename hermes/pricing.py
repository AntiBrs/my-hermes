"""Cost estimates from token usage.

Prices are US dollars per million tokens, as published by each provider in
December 2026. They change over time, so treat every figure as an estimate
and override any of them in ``data/prices.json``::

    {"openai/gpt-oss-120b": {"input": 0.33, "output": 0.71}}

Estimates count every input token at the normal input rate. Providers that
discount cached input (Anthropic, for example) will cost somewhat less.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .llm.base import Usage


@dataclass(frozen=True)
class Price:
    input: float  # USD per million input tokens
    output: float  # USD per million output tokens


DEFAULT_PRICES: dict[str, Price] = {
    # Groq
    "openai/gpt-oss-120b": Price(0.33, 0.71),
    # Anthropic
    "claude-fable-5-2": Price(8.00, 40.00),
    "claude-opus-5-5": Price(4.00, 20.00),
    "claude-opus-5": Price(5.00, 25.00),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "claude-sonnet-5": Price(2.00, 10.00),
    "claude-haiku-5-5": Price(0.10, 0.50),
}


class PriceTable:
    def __init__(self, prices: dict[str, Price] | None = None, *, local: bool = False) -> None:
        self.prices = dict(DEFAULT_PRICES if prices is None else prices)
        # A model served from this machine costs nothing unless a price is set.
        self.local = local

    @classmethod
    def load(cls, override_file: Path | None, *, local: bool = False) -> PriceTable:
        table = cls(local=local)
        if override_file and override_file.is_file():
            raw = json.loads(override_file.read_text(encoding="utf-8"))
            for model, price in raw.items():
                table.prices[model] = Price(float(price["input"]), float(price["output"]))
        return table

    def estimate(self, model: str, usage: Usage) -> float | None:
        """Return the estimated cost in USD, or None if the model's price is unknown."""
        price = self.prices.get(model)
        if price is None:
            return 0.0 if self.local else None
        return (usage.input_tokens * price.input + usage.output_tokens * price.output) / 1_000_000


def format_cost(cost: float) -> str:
    return f"${cost:.4f}" if cost < 1 else f"${cost:.2f}"


def format_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)
