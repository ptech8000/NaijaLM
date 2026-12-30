"""Schemas for NaijaBench questions and evaluation reports."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    language: str
    category: str  # language | culture | civic | health | agriculture | safety
    prompt: str
    reference: str


@dataclass
class EvalReport:
    total: int
    exact_match: float
    diacritic_insensitive_em: float
    token_f1: float
    by_language: dict[str, dict[str, float]] = field(default_factory=dict)
    by_category: dict[str, dict[str, float]] = field(default_factory=dict)
