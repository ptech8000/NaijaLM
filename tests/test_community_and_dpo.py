"""Tests for consent-first CommunityStore and DPO preference alignment runner."""

from __future__ import annotations

import json
from pathlib import Path

from naijalm.community.store import CommunityStore
from naijalm.training.dpo_align import run_dpo_alignment


def test_community_store_consent_stats_and_dpo_export(tmp_path: Path) -> None:
    store = CommunityStore(tmp_path / "submissions.jsonl")

    # Missing consent must be rejected (NDPA 2023)
    try:
        store.submit_translation(
            contributor_id="user-1",
            source_language="en",
            target_language="yo",
            source_text="Good morning",
            translated_text="Ẹ káàárọ̀",
            consent_given=False,
        )
        raise AssertionError("Expected ValueError when consent_given is False")
    except ValueError:
        pass

    tr = store.submit_translation(
        contributor_id="user-1",
        source_language="en",
        target_language="yo",
        source_text="Good morning",
        translated_text="Ẹ káàárọ̀",
        consent_given=True,
    )
    assert tr["consent_status"] == "explicit-consent"

    pref = store.submit_preference(
        contributor_id="user-1",
        language="yo",
        prompt="Báwo ni a ṣe ń kí ènìyàn ní òwúrọ̀?",
        chosen="Ẹ káàárọ̀.",
        rejected="E kaaro.",
        consent_given=True,
        notes="Proper diacritics",
    )
    assert pref["task"] == "preference"

    sp = store.submit_speech_metadata(
        contributor_id="user-2",
        language="ha",
        prompt_text="Sannu da zuwa.",
        audio_filename="ha_001.ogg",
        duration_sec=2.4,
        consent_given=True,
        voice_cloning_opt_in=False,
    )
    assert sp["voice_cloning_opt_in"] is False

    stats = store.contributor_stats("user-1")
    assert stats.total_submissions == 2
    assert stats.verified_units == 1
    assert stats.by_task == {"translation": 1, "preference": 1}

    summary = store.summary()
    assert summary["total_submissions"] == 3
    assert summary["unique_contributors"] == 2

    dpo_out = tmp_path / "dpo_pairs.jsonl"
    exported = store.export_dpo_jsonl(dpo_out)
    assert exported == 1
    row = json.loads(dpo_out.read_text(encoding="utf-8").strip())
    assert row["chosen"] == "Ẹ káàárọ̀."
    assert row["rejected"] == "E kaaro."


def test_dpo_alignment_dry_run() -> None:
    res = run_dpo_alignment("dpo_align.yaml", dry_run=True)
    assert res["status"] == "dry_run_ok"
    assert res["summary"]["beta"] == 0.1
