"""Tests for Whisper ASR fine-tuning config validation and WER aggregation."""

from __future__ import annotations

from naijalm.speech.train_whisper import (
    compute_corpus_wer,
    run_whisper_finetune,
)


def test_whisper_finetune_dry_run() -> None:
    result = run_whisper_finetune("whisper_asr.yaml", language="yo", dry_run=True)
    assert result["status"] == "dry_run_ok"
    summary = result["summary"]
    assert summary["base_model_id"] == "openai/whisper-small"
    assert summary["whisper_language"] == "yoruba"
    assert summary["sampling_rate"] == 16000


def test_corpus_wer() -> None:
    wer = compute_corpus_wer(
        ["báwo ni ojú ọjọ́", "sannu da zuwa"],
        ["báwo ni ojú ọjọ́", "sannu da zuwa"],
    )
    assert wer == 0.0

    wer_partial = compute_corpus_wer(["báwo ni ọjọ́"], ["báwo ni ojú ọjọ́"])
    assert wer_partial == 0.25
