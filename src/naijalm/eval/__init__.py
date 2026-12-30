"""NaijaBench evaluation harness (language, culture, civic, health, agriculture, safety)."""

from naijalm.eval.metrics import (
    diacritic_insensitive_exact_match,
    exact_match,
    token_f1,
    word_error_rate,
)
from naijalm.eval.runner import evaluate_jsonl
from naijalm.eval.schema import BenchmarkItem, EvalReport

__all__ = [
    "BenchmarkItem",
    "EvalReport",
    "diacritic_insensitive_exact_match",
    "evaluate_jsonl",
    "exact_match",
    "token_f1",
    "word_error_rate",
]
