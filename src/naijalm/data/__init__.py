"""Data ingestion, normalization, PII redaction, deduplication, and lineage."""

from naijalm.data.datasets_manifest import OPEN_DATASETS, get_datasets_by_language
from naijalm.data.dedup import Deduplicator
from naijalm.data.language_id import detect_language
from naijalm.data.normalize import normalize_text, strip_diacritics
from naijalm.data.pii import redact_pii
from naijalm.data.pipeline import clean_record, run_pipeline

__all__ = [
    "OPEN_DATASETS",
    "Deduplicator",
    "clean_record",
    "detect_language",
    "get_datasets_by_language",
    "normalize_text",
    "redact_pii",
    "run_pipeline",
    "strip_diacritics",
]
