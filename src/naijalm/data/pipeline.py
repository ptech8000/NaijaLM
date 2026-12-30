"""End-to-end JSONL cleaning pipeline with lineage tracking for NaijaLM."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from naijalm.config import load_yaml_config
from naijalm.data.dedup import Deduplicator
from naijalm.data.language_id import detect_language
from naijalm.data.normalize import has_nigerian_diacritics, normalize_text, strip_diacritics
from naijalm.data.pii import redact_pii


@dataclass
class PipelineStats:
    total_input: int = 0
    kept: int = 0
    dropped_short_or_long: int = 0
    dropped_duplicate: int = 0
    dropped_language: int = 0
    pii_redactions: int = 0
    code_switched: int = 0


def clean_record(
    record: dict[str, Any],
    cfg: dict[str, Any],
    dedup: Deduplicator,
) -> tuple[dict[str, Any] | None, str | None, int]:
    """Clean a single raw record. Returns (cleaned_record, drop_reason, pii_hits)."""
    raw_text = str(record.get("text", ""))
    norm_cfg = cfg.get("normalization", {})
    pii_cfg = cfg.get("pii", {})
    qual_cfg = cfg.get("quality", {})
    lineage_cfg = cfg.get("lineage", {})
    allowed_langs = set(cfg.get("languages", ["yo", "ha", "ig", "pcm", "en"]))

    text = normalize_text(
        raw_text,
        unicode_form=norm_cfg.get("unicode_form", "NFC"),
        strip_urls=bool(norm_cfg.get("strip_urls", False)),
    )

    min_chars = int(qual_cfg.get("min_chars", 15))
    max_chars = int(qual_cfg.get("max_chars", 32000))
    if len(text) < min_chars or len(text) > max_chars:
        return None, "length", 0

    pii_res = redact_pii(
        text,
        redact_nin=bool(pii_cfg.get("redact_nin", True)),
        redact_bvn=bool(pii_cfg.get("redact_bvn", True)),
        redact_phone=bool(pii_cfg.get("redact_phone", True)),
        redact_email=bool(pii_cfg.get("redact_email", True)),
    )
    text = pii_res.text
    pii_hits = sum(pii_res.counts.values())

    if dedup.is_duplicate(text):
        return None, "duplicate", pii_hits

    lang_info = detect_language(text)
    declared_lang = record.get("language")
    final_lang = declared_lang if declared_lang in allowed_langs else lang_info.language
    if final_lang not in allowed_langs:
        return None, "language", pii_hits

    cleaned: dict[str, Any] = {
        "id": record.get("id"),
        "text": text,
        "language": final_lang,
        "detected_language": lang_info.language,
        "is_code_switched": lang_info.is_code_switched,
        "secondary_language": lang_info.secondary_language,
        "has_diacritics": has_nigerian_diacritics(text),
        "lineage": {
            "source": record.get("source", "unknown"),
            "license": record.get("license", lineage_cfg.get("default_license", "unknown")),
            "consent_status": record.get(
                "consent_status",
                lineage_cfg.get("default_consent_status", "unknown"),
            ),
        },
        "pii_redacted": pii_res.counts,
    }

    if norm_cfg.get("emit_undiacritized_copy", True):
        cleaned["text_undiacritized"] = strip_diacritics(text)

    for opt_field in ("task", "instruction", "input_context", "response"):
        if opt_field in record and record[opt_field] not in (None, ""):
            val = normalize_text(str(record[opt_field]), unicode_form=norm_cfg.get("unicode_form", "NFC"))
            if opt_field != "task":
                val = redact_pii(
                    val,
                    redact_nin=bool(pii_cfg.get("redact_nin", True)),
                    redact_bvn=bool(pii_cfg.get("redact_bvn", True)),
                    redact_phone=bool(pii_cfg.get("redact_phone", True)),
                    redact_email=bool(pii_cfg.get("redact_email", True)),
                ).text
            cleaned[opt_field] = val

    return cleaned, None, pii_hits


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    config_path: str | Path = "data_pipeline.yaml",
) -> PipelineStats:
    """Run the full cleaning pipeline on a JSONL file and write cleaned JSONL."""
    cfg = load_yaml_config(config_path)
    dedup_cfg = cfg.get("deduplication", {})
    dedup = Deduplicator(
        exact=bool(dedup_cfg.get("exact", True)),
        near_dedup=bool(dedup_cfg.get("near_dedup", True)),
        shingle_size=int(dedup_cfg.get("shingle_size", 5)),
        jaccard_threshold=float(dedup_cfg.get("jaccard_threshold", 0.85)),
    )

    stats = PipelineStats()
    in_file = Path(input_path)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with in_file.open("r", encoding="utf-8") as fin, out_file.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            stats.total_input += 1
            record = json.loads(line)
            cleaned, drop_reason, pii_hits = clean_record(record, cfg, dedup)
            stats.pii_redactions += pii_hits

            if cleaned is None:
                if drop_reason == "length":
                    stats.dropped_short_or_long += 1
                elif drop_reason == "duplicate":
                    stats.dropped_duplicate += 1
                elif drop_reason == "language":
                    stats.dropped_language += 1
                continue

            stats.kept += 1
            if cleaned["is_code_switched"]:
                stats.code_switched += 1
            fout.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the NaijaLM MVP data cleaning pipeline.")
    parser.add_argument("--input", required=True, help="Path to raw JSONL file.")
    parser.add_argument("--output", required=True, help="Path to cleaned JSONL output.")
    parser.add_argument(
        "--config",
        default="data_pipeline.yaml",
        help="Path or filename in configs/ (default: data_pipeline.yaml).",
    )
    args = parser.parse_args(argv)
    stats = run_pipeline(args.input, args.output, args.config)
    print(json.dumps(stats.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
