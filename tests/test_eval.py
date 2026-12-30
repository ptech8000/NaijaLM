"""Tests for NaijaBench metrics and evaluation runner."""

from __future__ import annotations

from pathlib import Path

from naijalm.eval.metrics import (
    diacritic_insensitive_exact_match,
    exact_match,
    token_f1,
    word_error_rate,
)
from naijalm.eval.runner import evaluate_jsonl


def test_text_and_speech_metrics() -> None:
    assert exact_match("Ẹ káàárọ̀!", "ẹ káàárọ̀") == 1.0
    assert exact_match("E kaaaro", "Ẹ káàárọ̀") == 0.0
    assert diacritic_insensitive_exact_match("E kaaaro", "Ẹ káàárọ̀") == 1.0
    assert token_f1("Abuja is capital", "Abuja") == 0.5
    assert word_error_rate("bawo ni oju ojo", "bawo ni oju ojo") == 0.0
    assert word_error_rate("bawo ni ojo", "bawo ni oju ojo") == 0.25


def test_naijabench_runner_perfect_oracle() -> None:
    sample_bench = (
        Path(__file__).resolve().parents[1] / "data" / "sample" / "naijabench_v0_sample.jsonl"
    )
    report = evaluate_jsonl(sample_bench, predict_fn=lambda item: item.reference)
    assert report.total == 24
    assert report.exact_match == 1.0
    assert report.token_f1 == 1.0
    assert set(report.by_language.keys()) == {"ha", "ig", "pcm", "yo"}
    assert all(stats["count"] == 6 for stats in report.by_language.values())
    assert set(report.by_category.keys()) == {
        "agriculture",
        "civic",
        "culture",
        "health",
        "language",
        "safety",
    }
