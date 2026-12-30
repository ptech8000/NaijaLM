"""Consent-first community data & preference store (Section 3.3 of architecture plan).

Supports three contributor workflows:
1. Read-aloud speech prompts (audio metadata + verified text)
2. Sentence translations / verifications (exports to SFT JSONL)
3. Model answer preference ratings (chosen vs rejected, exports to DPO JSONL)

Every submission requires explicit contributor consent (NDPA 2023) and tracks
verified units for contributor compensation.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ContributorStats:
    contributor_id: str
    total_submissions: int
    verified_units: int
    by_task: dict[str, int]


class CommunityStore:
    """Append-only JSONL store for community speech, translation, and DPO ratings."""

    def __init__(self, store_path: str | Path = "data/community/submissions.jsonl") -> None:
        self.store_path = Path(store_path)

    def _append(self, record: dict[str, Any]) -> dict[str, Any]:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self.store_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.store_path.exists():
            return []
        items: list[dict[str, Any]] = []
        with self.store_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    def _require_consent(self, consent_given: bool) -> None:
        if not consent_given:
            raise ValueError("Explicit contributor consent is required under NDPA 2023.")

    def submit_translation(
        self,
        *,
        contributor_id: str,
        source_language: str,
        target_language: str,
        source_text: str,
        translated_text: str,
        consent_given: bool,
    ) -> dict[str, Any]:
        self._require_consent(consent_given)
        rec = {
            "id": f"tr-{uuid.uuid4().hex[:10]}",
            "task": "translation",
            "contributor_id": contributor_id,
            "source_language": source_language,
            "target_language": target_language,
            "source_text": source_text.strip(),
            "translated_text": translated_text.strip(),
            "consent_status": "explicit-consent",
            "verified": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return self._append(rec)

    def submit_preference(
        self,
        *,
        contributor_id: str,
        language: str,
        prompt: str,
        chosen: str,
        rejected: str,
        consent_given: bool,
        notes: str = "",
    ) -> dict[str, Any]:
        self._require_consent(consent_given)
        rec = {
            "id": f"pref-{uuid.uuid4().hex[:10]}",
            "task": "preference",
            "contributor_id": contributor_id,
            "language": language,
            "prompt": prompt.strip(),
            "chosen": chosen.strip(),
            "rejected": rejected.strip(),
            "notes": notes.strip(),
            "consent_status": "explicit-consent",
            "verified": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return self._append(rec)

    def submit_speech_metadata(
        self,
        *,
        contributor_id: str,
        language: str,
        prompt_text: str,
        audio_filename: str,
        duration_sec: float,
        consent_given: bool,
        voice_cloning_opt_in: bool = False,
    ) -> dict[str, Any]:
        self._require_consent(consent_given)
        rec = {
            "id": f"sp-{uuid.uuid4().hex[:10]}",
            "task": "speech",
            "contributor_id": contributor_id,
            "language": language,
            "prompt_text": prompt_text.strip(),
            "audio_filename": audio_filename,
            "duration_sec": round(float(duration_sec), 2),
            "consent_status": "explicit-consent",
            "voice_cloning_opt_in": bool(voice_cloning_opt_in),
            "verified": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return self._append(rec)

    def contributor_stats(self, contributor_id: str) -> ContributorStats:
        rows = [r for r in self._read_all() if r.get("contributor_id") == contributor_id]
        by_task: dict[str, int] = {}
        verified = 0
        for r in rows:
            t = str(r.get("task", "unknown"))
            by_task[t] = by_task.get(t, 0) + 1
            if r.get("verified"):
                verified += 1
        return ContributorStats(
            contributor_id=contributor_id,
            total_submissions=len(rows),
            verified_units=verified,
            by_task=by_task,
        )

    def export_dpo_jsonl(self, output_path: str | Path) -> int:
        """Export preference submissions into TRL DPOTrainer JSONL format."""
        rows = [r for r in self._read_all() if r.get("task") == "preference"]
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as fout:
            for r in rows:
                dpo_row = {
                    "prompt": r["prompt"],
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                    "language": r["language"],
                }
                fout.write(json.dumps(dpo_row, ensure_ascii=False) + "\n")
        return len(rows)

    def summary(self) -> dict[str, Any]:
        rows = self._read_all()
        by_task: dict[str, int] = {}
        contributors: set[str] = set()
        for r in rows:
            t = str(r.get("task", "unknown"))
            by_task[t] = by_task.get(t, 0) + 1
            contributors.add(str(r.get("contributor_id", "")))
        return {
            "total_submissions": len(rows),
            "unique_contributors": len(contributors),
            "by_task": by_task,
        }


def stats_to_dict(stats: ContributorStats) -> dict[str, Any]:
    return asdict(stats)
