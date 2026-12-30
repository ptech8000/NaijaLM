"""NaijaBench evaluation runner and CLI."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from naijalm.app.llm_client import LLMClient
from naijalm.eval.metrics import (
    diacritic_insensitive_exact_match,
    exact_match,
    token_f1,
)
from naijalm.eval.schema import BenchmarkItem, EvalReport


def load_benchmark_jsonl(path: str | Path) -> list[BenchmarkItem]:
    items: list[BenchmarkItem] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            items.append(
                BenchmarkItem(
                    id=str(raw["id"]),
                    language=str(raw["language"]),
                    category=str(raw["category"]),
                    prompt=str(raw["prompt"]),
                    reference=str(raw["reference"]),
                )
            )
    return items


def _aggregate(scores: list[tuple[float, float, float]]) -> dict[str, float]:
    n = len(scores)
    if n == 0:
        return {"count": 0, "exact_match": 0.0, "diacritic_insensitive_em": 0.0, "token_f1": 0.0}
    return {
        "count": n,
        "exact_match": round(sum(s[0] for s in scores) / n, 4),
        "diacritic_insensitive_em": round(sum(s[1] for s in scores) / n, 4),
        "token_f1": round(sum(s[2] for s in scores) / n, 4),
    }


def evaluate_jsonl(
    benchmark_path: str | Path,
    predict_fn: Callable[[BenchmarkItem], str],
) -> EvalReport:
    """Evaluate a model prediction callable on a NaijaBench JSONL file."""
    items = load_benchmark_jsonl(benchmark_path)
    all_scores: list[tuple[float, float, float]] = []
    by_lang: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    by_cat: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    for item in items:
        pred = predict_fn(item)
        triple = (
            exact_match(pred, item.reference),
            diacritic_insensitive_exact_match(pred, item.reference),
            token_f1(pred, item.reference),
        )
        all_scores.append(triple)
        by_lang[item.language].append(triple)
        by_cat[item.category].append(triple)

    overall = _aggregate(all_scores)
    return EvalReport(
        total=int(overall["count"]),
        exact_match=overall["exact_match"],
        diacritic_insensitive_em=overall["diacritic_insensitive_em"],
        token_f1=overall["token_f1"],
        by_language={lang: _aggregate(vals) for lang, vals in sorted(by_lang.items())},
        by_category={cat: _aggregate(vals) for cat, vals in sorted(by_cat.items())},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NaijaBench evaluation.")
    parser.add_argument(
        "--dataset",
        default="data/sample/naijabench_v0_sample.jsonl",
        help="Path to NaijaBench JSONL dataset.",
    )
    parser.add_argument(
        "--backend",
        default="mock",
        help="LLM backend to evaluate (mock | openai | vllm).",
    )
    args = parser.parse_args(argv)
    client = LLMClient(backend=args.backend)
    report = evaluate_jsonl(args.dataset, lambda item: client.generate(item.prompt, language=item.language))
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
