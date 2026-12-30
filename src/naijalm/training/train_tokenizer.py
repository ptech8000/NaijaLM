"""Custom Nigerian BPE tokenizer trainer with temperature-balanced language sampling.

Implements Section 4.2 of `naija_foundation_model_architecture.md`:
- Balanced sampling across Tier-1 Nigerian languages (yo, ha, ig, pcm, en)
- Target fertility < 1.8 tokens/word across all Tier-1 languages

Usage:
    naijalm-train-tokenizer --input data/sample/raw_sample.jsonl --dry-run
    naijalm-train-tokenizer --input data/processed/clean.jsonl --vocab-size 64000 --output-dir checkpoints/tokenizer
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from naijalm.training.tokenizer_metrics import compute_fertility


def compute_temperature_weights(
    lang_counts: dict[str, int],
    *,
    temperature: float = 0.5,
) -> dict[str, float]:
    """Compute temperature-smoothed sampling probabilities p_i^(T) / sum(p_j^(T)).

    Lower temperature (e.g., 0.3–0.5) upsamples lower-resource Nigerian languages
    so they receive sufficient vocabulary allocation alongside English.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    total = sum(c for c in lang_counts.values() if c > 0)
    if total == 0:
        return {}
    raw = {
        lang: math.pow(count / total, temperature)
        for lang, count in lang_counts.items()
        if count > 0
    }
    norm = sum(raw.values())
    return {lang: round(val / norm, 4) for lang, val in sorted(raw.items())}


def sample_balanced_corpus(
    records: list[dict[str, Any]],
    *,
    temperature: float = 0.5,
    total_samples: int | None = None,
    seed: int = 42,
) -> tuple[list[str], dict[str, float]]:
    """Draw a temperature-balanced list of texts across languages."""
    by_lang: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        text = str(rec.get("text", "")).strip()
        lang = str(rec.get("language", "unknown"))
        if text:
            by_lang[lang].append(text)

    counts = {lang: len(texts) for lang, texts in by_lang.items()}
    weights = compute_temperature_weights(counts, temperature=temperature)
    if not weights:
        return [], {}

    target_total = total_samples or sum(counts.values())
    rng = random.Random(seed)
    langs = list(weights.keys())
    probs = [weights[lang] for lang in langs]

    sampled: list[str] = []
    for _ in range(target_total):
        chosen_lang = rng.choices(langs, weights=probs, k=1)[0]
        sampled.append(rng.choice(by_lang[chosen_lang]))
    return sampled, weights


def train_nigerian_tokenizer(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    vocab_size: int = 64000,
    temperature: float = 0.5,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Train a byte-level BPE tokenizer on a temperature-balanced Nigerian JSONL corpus."""
    records: list[dict[str, Any]] = []
    with Path(input_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    sampled_texts, weights = sample_balanced_corpus(records, temperature=temperature)
    if dry_run:
        return {
            "status": "dry_run_ok",
            "input_records": len(records),
            "vocab_size": vocab_size,
            "temperature": temperature,
            "sampling_weights": weights,
            "output_dir": str(output_dir),
        }

    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `tokenizers` is not installed. Run: pip install -e \".[train]\""
        ) from exc

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    special_tokens = ["<unk>", "<s>", "</s>", "<pad>", "<|system|>", "<|user|>", "<|assistant|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=special_tokens,
    )
    tokenizer.train_from_iterator(sampled_texts, trainer=trainer)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    tokenizer.save(str(tok_path))

    # Measure fertility per language on the input records
    by_lang: dict[str, list[str]] = defaultdict(list)
    for rec in records:
        text = str(rec.get("text", "")).strip()
        lang = str(rec.get("language", "unknown"))
        if text:
            by_lang[lang].append(text)

    fertility_by_lang = {
        lang: asdict(
            compute_fertility(
                texts,
                tokenize_fn=lambda s: tokenizer.encode(s).tokens,
                language=lang,
            )
        )
        for lang, texts in sorted(by_lang.items())
    }

    return {
        "status": "completed",
        "tokenizer_path": str(tok_path),
        "vocab_size": tokenizer.get_vocab_size(),
        "sampling_weights": weights,
        "fertility_by_language": fertility_by_lang,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a balanced Nigerian BPE tokenizer.")
    parser.add_argument("--input", required=True, help="Path to cleaned JSONL corpus.")
    parser.add_argument(
        "--output-dir",
        default="checkpoints/naijalm-tokenizer-v0",
        help="Directory to save tokenizer.json.",
    )
    parser.add_argument("--vocab-size", type=int, default=64000, help="Target vocabulary size.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.5,
        help="Temperature for language upsampling (0 < T <= 1).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Compute sampling weights without training.")
    args = parser.parse_args(argv)
    result = train_nigerian_tokenizer(
        args.input,
        args.output_dir,
        vocab_size=args.vocab_size,
        temperature=args.temperature,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
