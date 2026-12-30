"""HuggingFace open dataset ingester for Tier-1 Nigerian languages (yo, ha, ig, pcm).

Converts heterogeneous open datasets (FLORES-200, MasakhaNER 2.0, NaijaSenti, AfriQA)
into unified NaijaLM raw JSONL records with full lineage metadata ready for
`naijalm-data` cleaning and `naijalm-build-sft` instruction formatting.

Usage:
    naijalm-ingest --list
    naijalm-ingest --datasets flores200 afriqa --languages yo ha --dry-run
    naijalm-ingest --datasets flores200 --languages yo --max-samples 500 --output data/raw/ingested.jsonl
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetIngestionPlan:
    key: str
    hf_id: str
    hf_config: str
    split: str
    language: str
    license: str
    task: str


# Mapping of dataset key -> per-language HuggingFace config & split metadata
INGESTION_REGISTRY: dict[str, dict[str, Any]] = {
    "flores200": {
        "hf_id": "facebook/flores",
        "license": "CC-BY-SA-4.0",
        "task": "translation",
        "split": "devtest",
        "configs": {
            "yo": "yor_Latn",
            "ha": "hau_Latn",
            "ig": "ibo_Latn",
            "en": "eng_Latn",
        },
    },
    "masakhaner2": {
        "hf_id": "masakhane/masakhaner2",
        "license": "Apache-2.0",
        "task": "ner",
        "split": "train",
        "configs": {
            "yo": "yor",
            "ha": "hau",
            "ig": "ibo",
            "pcm": "pcm",
        },
    },
    "naijasenti": {
        "hf_id": "HausaNLP/AfriSenti-Twitter",
        "license": "CC-BY-4.0",
        "task": "sentiment",
        "split": "train",
        "configs": {
            "yo": "yor",
            "ha": "hau",
            "ig": "ibo",
            "pcm": "pcm",
        },
    },
    "afriqa": {
        "hf_id": "masakhane/afriqa",
        "license": "Apache-2.0",
        "task": "qa",
        "split": "train",
        "configs": {
            "yo": "yor",
            "ha": "hau",
            "ig": "ibo",
        },
    },
}

_SENTIMENT_LABELS = {0: "positive", 1: "neutral", 2: "negative"}
_LANG_NAMES = {
    "yo": "Yoruba",
    "ha": "Hausa",
    "ig": "Igbo",
    "pcm": "Nigerian Pidgin",
    "en": "English",
}


def build_ingestion_plans(
    dataset_keys: list[str],
    languages: list[str],
) -> list[DatasetIngestionPlan]:
    """Resolve requested dataset keys and languages into concrete HF download plans."""
    plans: list[DatasetIngestionPlan] = []
    for key in dataset_keys:
        if key not in INGESTION_REGISTRY:
            raise ValueError(
                f"Unknown dataset '{key}'. Available: {', '.join(sorted(INGESTION_REGISTRY))}"
            )
        meta = INGESTION_REGISTRY[key]
        for lang in languages:
            hf_config = meta["configs"].get(lang)
            if not hf_config:
                continue
            plans.append(
                DatasetIngestionPlan(
                    key=key,
                    hf_id=meta["hf_id"],
                    hf_config=hf_config,
                    split=meta["split"],
                    language=lang,
                    license=meta["license"],
                    task=meta["task"],
                )
            )
    return plans


def normalize_hf_row(plan: DatasetIngestionPlan, row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Convert a single HuggingFace dataset row into a unified NaijaLM raw record."""
    lang_name = _LANG_NAMES.get(plan.language, plan.language)
    base: dict[str, Any] = {
        "id": f"{plan.key}-{plan.language}-{idx:06d}",
        "language": plan.language,
        "task": plan.task,
        "source": f"hf:{plan.hf_id}/{plan.hf_config}",
        "license": plan.license,
        "consent_status": "public-open-dataset",
    }

    if plan.key == "flores200":
        text = str(row.get("sentence", "")).strip()
        if not text:
            return None
        return {**base, "text": text}

    if plan.key == "masakhaner2":
        tokens = row.get("tokens") or []
        if not tokens:
            return None
        sentence = " ".join(str(t) for t in tokens).strip()
        return {**base, "text": sentence}

    if plan.key == "naijasenti":
        tweet = str(row.get("tweet", row.get("text", ""))).strip()
        if not tweet:
            return None
        label_val = row.get("label")
        label = _SENTIMENT_LABELS.get(label_val, str(label_val)) if label_val is not None else ""
        rec = {**base, "text": tweet}
        if label:
            rec["instruction"] = f"Classify the sentiment of this {lang_name} text as positive, neutral, or negative."
            rec["input_context"] = tweet
            rec["response"] = label
        return rec

    if plan.key == "afriqa":
        question = str(row.get("question", "")).strip()
        answers = row.get("answers") or row.get("answer_pivot") or []
        answer = ""
        if isinstance(answers, list) and answers:
            answer = str(answers[0]).strip()
        elif isinstance(answers, str):
            answer = answers.strip()
        if not question:
            return None
        rec = {**base, "text": f"{question} {answer}".strip()}
        if answer:
            rec["instruction"] = question
            rec["input_context"] = ""
            rec["response"] = answer
        return rec

    return None


def ingest_datasets(
    dataset_keys: list[str],
    languages: list[str],
    output_path: str | Path,
    *,
    max_samples_per_split: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download and normalize requested open datasets into a unified JSONL file."""
    plans = build_ingestion_plans(dataset_keys, languages)
    if dry_run:
        return {
            "status": "dry_run_ok",
            "plans": [asdict(p) for p in plans],
            "output_path": str(output_path),
            "max_samples_per_split": max_samples_per_split,
        }

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` is not installed. Run: pip install -e \".[train]\""
        ) from exc

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    written_by_plan: dict[str, int] = {}
    total_written = 0

    with out_file.open("w", encoding="utf-8") as fout:
        for plan in plans:
            ds = load_dataset(plan.hf_id, plan.hf_config, split=plan.split)
            count = 0
            for idx, row in enumerate(ds):
                if max_samples_per_split is not None and count >= max_samples_per_split:
                    break
                normalized = normalize_hf_row(plan, dict(row), idx)
                if normalized is None:
                    continue
                fout.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                count += 1
                total_written += 1
            written_by_plan[f"{plan.key}:{plan.language}"] = count

    return {
        "status": "completed",
        "output_path": str(out_file),
        "total_written": total_written,
        "by_plan": written_by_plan,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest open Nigerian datasets from HuggingFace.")
    parser.add_argument("--list", action="store_true", help="List available dataset keys and languages.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["flores200", "afriqa", "naijasenti"],
        help="Dataset keys to ingest.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["yo", "ha", "ig", "pcm"],
        help="Tier-1 language codes to include.",
    )
    parser.add_argument(
        "--output",
        default="data/raw/ingested.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on samples per (dataset, language) split.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved HF download plan without downloading.",
    )
    args = parser.parse_args(argv)

    if args.list:
        summary = {
            key: {
                "hf_id": meta["hf_id"],
                "task": meta["task"],
                "license": meta["license"],
                "languages": sorted(meta["configs"].keys()),
            }
            for key, meta in INGESTION_REGISTRY.items()
        }
        print(json.dumps(summary, indent=2))
        return 0

    result = ingest_datasets(
        args.datasets,
        args.languages,
        args.output,
        max_samples_per_split=args.max_samples,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
