"""Tests for SFT formatters, tokenizer fertility, and LoRA config validation."""

from __future__ import annotations

from naijalm.training.formatters import (
    build_diacritic_restoration_example,
    format_sft_messages,
)
from naijalm.training.lora_sft import run_lora_sft
from naijalm.training.tokenizer_metrics import compute_fertility


def test_format_sft_messages() -> None:
    ex = format_sft_messages(
        instruction="Túmọ̀ gbólóhùn yìí sí èdè Yorùbá.",
        input_context="Good morning.",
        response="Ẹ káàárọ̀.",
        language="yo",
    )
    assert ex["language"] == "yo"
    assert len(ex["messages"]) == 3
    assert ex["messages"][1]["role"] == "user"
    assert "Good morning." in ex["messages"][1]["content"]


def test_diacritic_restoration_pair() -> None:
    ex = build_diacritic_restoration_example("Ẹ káàárọ̀, báwo ni?", language="yo")
    assert "E kaaaro, bawo ni?" in ex["messages"][1]["content"]
    assert ex["messages"][2]["content"] == "Ẹ káàárọ̀, báwo ni?"


def test_tokenizer_fertility() -> None:
    # Whitespace tokenizer has fertility 1.0 (ideal)
    report = compute_fertility(
        ["Ẹ káàárọ̀ báwo ni", "Sannu da zuwa Najeriya"],
        tokenize_fn=lambda s: s.split(),
        language="yo",
    )
    assert report.fertility == 1.0
    assert report.meets_target is True


def test_lora_sft_dry_run() -> None:
    result = run_lora_sft("lora_sft.yaml", dry_run=True)
    assert result["status"] == "dry_run_ok"
    assert result["summary"]["lora_r"] == 16
