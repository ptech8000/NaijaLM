"""Tokenizer fertility (tokens per word) evaluation for Tier-1 Nigerian languages.

Architecture target: fertility < 1.8 tokens/word across Yoruba, Hausa, Igbo, and Pidgin.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class FertilityReport:
    language: str
    total_words: int
    total_tokens: int
    fertility: float
    meets_target: bool


def compute_fertility(
    texts: list[str],
    tokenize_fn: Callable[[str], list[int] | list[str]],
    *,
    language: str = "yo",
    target_max_fertility: float = 1.8,
) -> FertilityReport:
    """Compute average tokens-per-word fertility using any tokenizer callable."""
    total_words = 0
    total_tokens = 0
    for text in texts:
        words = text.split()
        if not words:
            continue
        total_words += len(words)
        total_tokens += len(tokenize_fn(text))

    fertility = round(total_tokens / total_words, 4) if total_words > 0 else 0.0
    return FertilityReport(
        language=language,
        total_words=total_words,
        total_tokens=total_tokens,
        fertility=fertility,
        meets_target=fertility <= target_max_fertility if total_words > 0 else False,
    )
