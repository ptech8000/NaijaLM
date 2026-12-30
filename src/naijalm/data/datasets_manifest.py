"""Manifest of open Nigerian text and speech datasets for Phase 1 MVP."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpenDatasetSpec:
    name: str
    hf_id: str
    modality: str  # "text" | "speech" | "mixed"
    languages: tuple[str, ...]
    use_case: str
    license_note: str


OPEN_DATASETS: tuple[OpenDatasetSpec, ...] = (
    OpenDatasetSpec(
        name="AfriSpeech-200",
        hf_id="intronhealth/afrispeech-200",
        modality="speech",
        languages=("en", "yo", "ha", "ig", "pcm"),
        use_case="ASR fine-tuning on Nigerian & clinical accents",
        license_note="CC-BY-NC-SA-4.0 (verify commercial rights before commercial deploy)",
    ),
    OpenDatasetSpec(
        name="Common Voice",
        hf_id="mozilla-foundation/common_voice_17_0",
        modality="speech",
        languages=("yo", "ha", "ig"),
        use_case="ASR fine-tuning & WER evaluation",
        license_note="CC0-1.0",
    ),
    OpenDatasetSpec(
        name="FLORES-200",
        hf_id="facebook/flores",
        modality="text",
        languages=("yo", "ha", "ig", "en"),
        use_case="Translation & language understanding evaluation",
        license_note="CC-BY-SA-4.0",
    ),
    OpenDatasetSpec(
        name="MasakhaNER 2.0",
        hf_id="masakhane/masakhaner2",
        modality="text",
        languages=("yo", "ha", "ig", "pcm"),
        use_case="Named entity recognition SFT & NaijaBench eval",
        license_note="Apache-2.0",
    ),
    OpenDatasetSpec(
        name="NaijaSenti",
        hf_id="HausaNLP/AfriSenti-Twitter",
        modality="text",
        languages=("yo", "ha", "ig", "pcm"),
        use_case="Sentiment analysis & social code-switching eval",
        license_note="CC-BY-4.0",
    ),
    OpenDatasetSpec(
        name="AfriQA",
        hf_id="masakhane/afriqa",
        modality="text",
        languages=("yo", "ha", "ig"),
        use_case="Cross-lingual QA SFT & NaijaBench eval",
        license_note="Apache-2.0",
    ),
    OpenDatasetSpec(
        name="IrokoBench / AfriMMLU",
        hf_id="masakhane/afrimmlu",
        modality="text",
        languages=("yo", "ha", "ig"),
        use_case="General knowledge benchmark evaluation",
        license_note="CC-BY-4.0",
    ),
)


def get_datasets_by_language(lang: str) -> list[OpenDatasetSpec]:
    """Return all registered open datasets covering a given ISO/BCP-47 code."""
    return [ds for ds in OPEN_DATASETS if lang in ds.languages]
