"""Tests for the NaijaLM data normalization, PII, dedup, LID, and pipeline modules."""

from __future__ import annotations

import json
from pathlib import Path

from naijalm.data.datasets_manifest import get_datasets_by_language
from naijalm.data.dedup import Deduplicator
from naijalm.data.language_id import detect_language
from naijalm.data.normalize import has_nigerian_diacritics, normalize_text, strip_diacritics
from naijalm.data.pii import redact_pii
from naijalm.data.pipeline import run_pipeline


def test_normalize_and_diacritics() -> None:
    raw = "  Ẹ   káàárọ̀!\u200b  Báwo ni?\r\n\r\n\r\nDáadáa ni.  "
    norm = normalize_text(raw)
    assert norm == "Ẹ káàárọ̀! Báwo ni?\n\nDáadáa ni."
    assert has_nigerian_diacritics(norm)
    assert strip_diacritics(norm) == "E kaaaro! Bawo ni?\n\nDaadaa ni."


def test_nigerian_pii_redaction() -> None:
    text = "Call 08031234567 or +234 812-345-6789. NIN: 12345678901, BVN 22113344556, test@naija.ng"
    res = redact_pii(text)
    assert "[REDACTED_PHONE]" in res.text
    assert "[REDACTED_NIN]" in res.text
    assert "[REDACTED_BVN]" in res.text
    assert "[REDACTED_EMAIL]" in res.text
    assert res.counts == {"nin": 1, "bvn": 1, "phone": 2, "email": 1}


def test_deduplicator_exact_and_near() -> None:
    dedup = Deduplicator(exact=True, near_dedup=True, shingle_size=3, jaccard_threshold=0.75)
    doc1 = "Báwo ni ojú ọjọ́ lónìí ní ìlú Èkó àti Àbújá"
    assert not dedup.is_duplicate(doc1)
    assert dedup.is_duplicate(doc1)
    # Near duplicate differing by a single trailing word in a longer sentence
    long1 = "Báwo ni ojú ọjọ́ lónìí ní ìlú Èkó àti Àbújá pẹ̀lú àwọn ènìyàn rere"
    long2 = "Báwo ni ojú ọjọ́ lónìí ní ìlú Èkó àti Àbújá pẹ̀lú àwọn ènìyàn mi"
    assert not dedup.is_duplicate(long1)
    assert dedup.is_duplicate(long2)


def test_language_id_and_code_switching() -> None:
    assert detect_language("Ẹ káàárọ̀! Báwo ni ojú ọjọ́ lónìí?").language == "yo"
    assert detect_language("Sannu da zuwa! Yaya aiki da lafiya?").language == "ha"
    assert detect_language("Ndewo! Kedu ka ị mere taa? Daalụ.").language == "ig"
    assert detect_language("Abeg how far? No wahala, we dey go market.").language == "pcm"

    cs = detect_language("Please abeg help me check this wahala for the school today")
    assert cs.is_code_switched is True


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    sample_in = Path(__file__).resolve().parents[1] / "data" / "sample" / "raw_sample.jsonl"
    out_file = tmp_path / "cleaned.jsonl"
    stats = run_pipeline(sample_in, out_file)

    assert stats.total_input == 7
    assert stats.dropped_duplicate == 1
    assert stats.dropped_short_or_long == 1
    assert stats.kept == 5
    assert stats.pii_redactions >= 4

    records = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 5
    assert all("lineage" in rec and "text_undiacritized" in rec for rec in records)


def test_datasets_manifest_lookup() -> None:
    yo_datasets = get_datasets_by_language("yo")
    names = {d.name for d in yo_datasets}
    assert {"AfriSpeech-200", "Common Voice", "FLORES-200", "MasakhaNER 2.0"} <= names
