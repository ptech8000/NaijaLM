"""Tests for HuggingFace dataset ingestion adapters and SFT dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

from naijalm.data.ingest import (
    DatasetIngestionPlan,
    build_ingestion_plans,
    ingest_datasets,
    normalize_hf_row,
)
from naijalm.data.pipeline import run_pipeline
from naijalm.training.build_sft import build_sft_dataset, records_to_sft_examples


def test_build_ingestion_plans_and_dry_run(tmp_path: Path) -> None:
    plans = build_ingestion_plans(["flores200", "afriqa", "naijasenti"], ["yo", "pcm"])
    keys_langs = {(p.key, p.language) for p in plans}
    assert ("flores200", "yo") in keys_langs
    assert ("afriqa", "yo") in keys_langs
    assert ("naijasenti", "pcm") in keys_langs
    assert ("afriqa", "pcm") not in keys_langs  # AfriQA does not cover pcm

    dry = ingest_datasets(["flores200"], ["yo", "ha"], tmp_path / "out.jsonl", dry_run=True)
    assert dry["status"] == "dry_run_ok"
    assert len(dry["plans"]) == 2


def test_normalize_hf_rows() -> None:
    afriqa_plan = DatasetIngestionPlan("afriqa", "masakhane/afriqa", "yor", "train", "yo", "Apache-2.0", "qa")
    row = normalize_hf_row(afriqa_plan, {"question": "Kí ni olú-ìlú Nàìjíríà?", "answers": ["Abuja"]}, 0)
    assert row is not None
    assert row["instruction"] == "Kí ni olú-ìlú Nàìjíríà?"
    assert row["response"] == "Abuja"
    assert row["source"] == "hf:masakhane/afriqa/yor"

    senti_plan = DatasetIngestionPlan("naijasenti", "HausaNLP/AfriSenti-Twitter", "pcm", "train", "pcm", "CC-BY-4.0", "sentiment")
    srow = normalize_hf_row(senti_plan, {"tweet": "This food sweet die!", "label": 0}, 1)
    assert srow is not None
    assert srow["response"] == "positive"
    assert "Nigerian Pidgin" in srow["instruction"]


def test_ingest_clean_and_build_sft_end_to_end(tmp_path: Path) -> None:
    raw_file = tmp_path / "ingested.jsonl"
    cleaned_file = tmp_path / "cleaned.jsonl"
    out_dir = tmp_path / "sft"

    sample_rows = [
        {
            "id": "afriqa-yo-1",
            "language": "yo",
            "task": "qa",
            "text": "Kí ni olú-ìlú Nàìjíríà? Abuja ni olú-ìlú Nàìjíríà.",
            "instruction": "Kí ni olú-ìlú Nàìjíríà?",
            "response": "Abuja ni olú-ìlú Nàìjíríà.",
            "source": "hf:masakhane/afriqa/yor",
            "license": "Apache-2.0",
            "consent_status": "public-open-dataset",
        },
        {
            "id": "afriqa-yo-2",
            "language": "yo",
            "task": "qa",
            "text": "Ẹ káàárọ̀! Báwo ni ojú ọjọ́ lónìí ní ìlú Èkó?",
            "instruction": "Báwo ni a ṣe ń kí ènìyàn ní òwúrọ̀?",
            "response": "Ẹ káàárọ̀.",
            "source": "hf:masakhane/afriqa/yor",
            "license": "Apache-2.0",
            "consent_status": "public-open-dataset",
        },
        {
            "id": "senti-pcm-1",
            "language": "pcm",
            "task": "sentiment",
            "text": "Abeg this food sweet well well, no wahala at all!",
            "instruction": "Classify the sentiment of this Nigerian Pidgin text.",
            "input_context": "Abeg this food sweet well well, no wahala at all!",
            "response": "positive",
            "source": "hf:HausaNLP/AfriSenti-Twitter/pcm",
            "license": "CC-BY-4.0",
            "consent_status": "public-open-dataset",
        },
    ]
    raw_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows), encoding="utf-8")

    stats = run_pipeline(raw_file, cleaned_file)
    assert stats.kept == 3

    sft_summary = build_sft_dataset([cleaned_file], out_dir, eval_ratio=0.25, seed=42)
    # 3 direct QA/sentiment examples + 2 Yoruba diacritic-restoration examples = 5 total
    assert sft_summary["total_examples"] == 5
    assert sft_summary["by_task_type"]["diacritic_restoration"] == 2
    assert (out_dir / "sft_train.jsonl").exists()
    assert (out_dir / "sft_eval.jsonl").exists()
    assert sft_summary["train_examples"] + sft_summary["eval_examples"] == 5

    # Verify records_to_sft_examples respects include_diacritic_tasks=False
    cleaned_records = [json.loads(line) for line in cleaned_file.read_text(encoding="utf-8").splitlines()]
    no_diac = records_to_sft_examples(cleaned_records, include_diacritic_tasks=False)
    assert len(no_diac) == 3
