"""Build SFT train/eval JSONL files from cleaned/ingested Nigerian corpora.

Generates:
1. Direct instruction-following examples (from records containing `instruction` + `response`)
2. Diacritic-restoration examples (from diacritized Yoruba/Igbo/Hausa records)
3. Stratified deterministic train/eval split per language (`sft_train.jsonl`, `sft_eval.jsonl`)

Usage:
    naijalm-build-sft --input data/processed/clean.jsonl --output-dir data/processed
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from naijalm.data.normalize import has_nigerian_diacritics
from naijalm.training.formatters import (
    build_diacritic_restoration_example,
    format_sft_messages,
)


def records_to_sft_examples(
    records: list[dict[str, Any]],
    *,
    include_diacritic_tasks: bool = True,
) -> list[dict[str, Any]]:
    """Convert cleaned/ingested records into chat-formatted SFT examples."""
    examples: list[dict[str, Any]] = []

    for rec in records:
        lang = str(rec.get("language", "yo"))
        instruction = str(rec.get("instruction", "")).strip()
        response = str(rec.get("response", "")).strip()
        input_context = str(rec.get("input_context", "")).strip()
        text = str(rec.get("text", "")).strip()

        if instruction and response:
            ex = format_sft_messages(
                instruction=instruction,
                input_context=input_context,
                response=response,
                language=lang,
            )
            ex["task_type"] = str(rec.get("task", "instruction"))
            examples.append(ex)

        if (
            include_diacritic_tasks
            and text
            and lang in {"yo", "ig", "ha"}
            and has_nigerian_diacritics(text)
        ):
            ex = build_diacritic_restoration_example(text, language=lang)
            ex["task_type"] = "diacritic_restoration"
            examples.append(ex)

    return examples


def stratified_split(
    examples: list[dict[str, Any]],
    *,
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split examples into train/eval, stratified by language."""
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_lang[str(ex.get("language", "unknown"))].append(ex)

    train: list[dict[str, Any]] = []
    eval_set: list[dict[str, Any]] = []

    for lang in sorted(by_lang):
        bucket = list(by_lang[lang])
        rng.shuffle(bucket)
        if len(bucket) <= 1 or eval_ratio <= 0.0:
            train.extend(bucket)
            continue
        n_eval = max(1, int(round(len(bucket) * eval_ratio)))
        n_eval = min(n_eval, len(bucket) - 1)
        eval_set.extend(bucket[:n_eval])
        train.extend(bucket[n_eval:])

    rng.shuffle(train)
    rng.shuffle(eval_set)
    return train, eval_set


def build_sft_dataset(
    input_paths: list[str | Path],
    output_dir: str | Path,
    *,
    eval_ratio: float = 0.1,
    seed: int = 42,
    include_diacritic_tasks: bool = True,
) -> dict[str, Any]:
    """Load one or more JSONL files, build SFT examples, and write train/eval JSONL."""
    records: list[dict[str, Any]] = []
    for path in input_paths:
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    examples = records_to_sft_examples(
        records,
        include_diacritic_tasks=include_diacritic_tasks,
    )
    train, eval_set = stratified_split(examples, eval_ratio=eval_ratio, seed=seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "sft_train.jsonl"
    eval_path = out_dir / "sft_eval.jsonl"

    with train_path.open("w", encoding="utf-8") as ftrain:
        for ex in train:
            ftrain.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as feval:
        for ex in eval_set:
            feval.write(json.dumps(ex, ensure_ascii=False) + "\n")

    return {
        "input_records": len(records),
        "total_examples": len(examples),
        "train_examples": len(train),
        "eval_examples": len(eval_set),
        "by_language": dict(Counter(ex["language"] for ex in examples)),
        "by_task_type": dict(Counter(ex["task_type"] for ex in examples)),
        "train_path": str(train_path),
        "eval_path": str(eval_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build NaijaLM SFT train/eval JSONL datasets.")
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more cleaned/ingested JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Directory for sft_train.jsonl and sft_eval.jsonl.",
    )
    parser.add_argument("--eval-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--no-diacritic-tasks",
        action="store_true",
        help="Disable automatic diacritic restoration pair generation.",
    )
    args = parser.parse_args(argv)
    summary = build_sft_dataset(
        args.input,
        args.output_dir,
        eval_ratio=args.eval_ratio,
        seed=args.seed,
        include_diacritic_tasks=not args.no_diacritic_tasks,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
