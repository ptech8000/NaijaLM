"""Lightweight observability and cost-per-query metrics tracker (Section 7)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# Illustrative relative cost per query (USD) by routed model tier
TIER_COST_USD: dict[str, float] = {
    "small": 0.0002,
    "base": 0.0008,
    "large": 0.0030,
    "blocked": 0.0,
}


@dataclass
class MetricsCollector:
    """In-memory request, routing, guardrail, and estimated cost-savings tracker."""

    total_requests: int = 0
    blocked_requests: int = 0
    rag_hits: int = 0
    by_language: Counter[str] = field(default_factory=Counter)
    by_tier: Counter[str] = field(default_factory=Counter)
    by_channel: Counter[str] = field(default_factory=Counter)
    estimated_cost_usd: float = 0.0
    baseline_large_cost_usd: float = 0.0

    def record(
        self,
        *,
        channel: str,
        language: str,
        routed_tier: str,
        blocked: bool = False,
        rag_used: bool = False,
    ) -> None:
        self.total_requests += 1
        self.by_channel[channel] += 1
        self.by_language[language] += 1
        self.by_tier[routed_tier] += 1
        if blocked:
            self.blocked_requests += 1
        if rag_used:
            self.rag_hits += 1
        self.estimated_cost_usd += TIER_COST_USD.get(routed_tier, 0.0008)
        if not blocked:
            self.baseline_large_cost_usd += TIER_COST_USD["large"]

    def snapshot(self) -> dict[str, Any]:
        savings_pct = 0.0
        if self.baseline_large_cost_usd > 0:
            savings_pct = round(
                (1.0 - (self.estimated_cost_usd / self.baseline_large_cost_usd)) * 100.0,
                2,
            )
        return {
            "total_requests": self.total_requests,
            "blocked_requests": self.blocked_requests,
            "rag_hits": self.rag_hits,
            "by_channel": dict(self.by_channel),
            "by_language": dict(self.by_language),
            "by_tier": dict(self.by_tier),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "routing_cost_savings_pct": savings_pct,
        }
