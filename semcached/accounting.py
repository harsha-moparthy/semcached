"""Cost-savings accounting.

A cache hit saves what the upstream call WOULD have cost. We do not estimate
tokens with heuristics: every cached entry stores the upstream-reported
`usage` from the moment it was created, and a hit is credited with exactly
that usage priced at the current table. Prompt tokens differ slightly between
a stored paraphrase and the incoming one; that error is bounded by paraphrase
length differences and is reported as-is rather than hidden.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

# USD per 1M tokens (input, output). Editable via config; defaults mirror
# common mid-2026 list prices so the replay report is in believable units.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-sonnet": (3.00, 15.00),
    "default": (1.00, 4.00),
}


def price_usage(model: str, usage: dict) -> float:
    inp, out = PRICE_TABLE.get(model, PRICE_TABLE["default"])
    return (
        usage.get("prompt_tokens", 0) * inp
        + usage.get("completion_tokens", 0) * out
    ) / 1_000_000


@dataclass
class Ledger:
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    requests: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    upstream_errors: int = 0
    tokens_saved: int = 0
    usd_saved: float = 0.0
    usd_spent: float = 0.0

    def record_hit(self, tier: str, model: str, usage: dict) -> None:
        with self.lock:
            self.requests += 1
            if tier == "exact":
                self.exact_hits += 1
            else:
                self.semantic_hits += 1
            self.tokens_saved += usage.get("total_tokens", 0)
            self.usd_saved += price_usage(model, usage)

    def record_miss(self, model: str, usage: dict) -> None:
        with self.lock:
            self.requests += 1
            self.misses += 1
            self.usd_spent += price_usage(model, usage)

    def record_error(self) -> None:
        with self.lock:
            self.requests += 1
            self.upstream_errors += 1

    def snapshot(self) -> dict:
        with self.lock:
            hits = self.exact_hits + self.semantic_hits
            return {
                "requests": self.requests,
                "exact_hits": self.exact_hits,
                "semantic_hits": self.semantic_hits,
                "misses": self.misses,
                "upstream_errors": self.upstream_errors,
                "hit_rate": hits / self.requests if self.requests else 0.0,
                "tokens_saved": self.tokens_saved,
                "usd_saved": self.usd_saved,
                "usd_spent": self.usd_spent,
            }
