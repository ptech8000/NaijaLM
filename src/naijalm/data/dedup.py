"""Exact and near-duplicate text filtering for the MVP data pipeline."""

from __future__ import annotations

import hashlib
import re

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _shingles(text: str, k: int) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class Deduplicator:
    """Stateful exact + word-shingle Jaccard deduplicator for small/medium MVP corpora.

    For large-scale runs (millions+ docs), swap this for datatrove / Spark MinHash LSH.
    """

    def __init__(
        self,
        *,
        exact: bool = True,
        near_dedup: bool = True,
        shingle_size: int = 5,
        jaccard_threshold: float = 0.85,
    ) -> None:
        self.exact = exact
        self.near_dedup = near_dedup
        self.shingle_size = shingle_size
        self.jaccard_threshold = jaccard_threshold
        self._seen_hashes: set[str] = set()
        self._seen_shingles: list[set[str]] = []

    def is_duplicate(self, text: str) -> bool:
        """Return True if text is an exact or near duplicate of an earlier document."""
        normalized_key = " ".join(text.lower().split())
        digest = hashlib.sha256(normalized_key.encode("utf-8")).hexdigest()

        if self.exact and digest in self._seen_hashes:
            return True

        shingles = _shingles(normalized_key, self.shingle_size) if self.near_dedup else set()
        if self.near_dedup and shingles:
            for prev in self._seen_shingles:
                if jaccard_similarity(shingles, prev) >= self.jaccard_threshold:
                    return True

        if self.exact:
            self._seen_hashes.add(digest)
        if self.near_dedup and shingles:
            self._seen_shingles.append(shingles)
        return False
