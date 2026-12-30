"""Tests for custom Nigerian tokenizer temperature sampling and dry-run CLI."""

from __future__ import annotations

import json
from pathlib import Path

from naijalm.training.train_tokenizer import (
    compute_temperature_weights,
    sample_balanced_corpus,
    train_nigerian_tokenizer,
)


def test_temperature_weights_upsample_low_resource() -> None:
    counts = {"en": 1000, "yo": 100, "ha": 100}
    # At T=1.0, English gets 1000/1200 = 83.3%
    t1 = compute_temperature_weights(counts, temperature=1.0)
    # At T=0.5, Yoruba and Hausa get upsampled significantly
    t05 = compute_temperature_weights(counts, temperature=0.5)
    assert t05["yo"] > t1["yo"]
    assert t05["ha"] > t1["ha"]
    assert t05["en"] < t1["en"]
    assert abs(sum(t05.values()) - 1.0) < 0.01


def test_sample_balanced_corpus_and_dry_run(tmp_path: Path) -> None:
    records = [
        {"language": "yo", "text": "Ẹ káàárọ̀! Báwo ni ojú ọjọ́ lónìí?"},
        {"language": "ha", "text": "Sannu da zuwa Najeriya."},
        {"language": "ig", "text": "Ndewo! Kedu ka ị mere taa?"},
        {"language": "pcm", "text": "Abeg how far today? No wahala."},
    ]
    sampled, weights = sample_balanced_corpus(records, temperature=0.5, total_samples=20, seed=42)
    assert len(sampled) == 20
    assert set(weights.keys()) == {"ha", "ig", "pcm", "yo"}

    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
    res = train_nigerian_tokenizer(corpus_file, tmp_path / "tok", vocab_size=8000, dry_run=True)
    assert res["status"] == "dry_run_ok"
    assert res["vocab_size"] == 8000
    assert res["input_records"] == 4
