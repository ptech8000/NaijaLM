"""Lightweight local domain RAG retriever for Nigerian knowledge packs.

Uses pure-Python token overlap + IDF scoring for zero-dependency MVP execution.
In production, swap the backing store for pgvector or Qdrant.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from naijalm.data.normalize import strip_diacritics

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(strip_diacritics(text).lower())


@dataclass(frozen=True)
class KnowledgeDoc:
    id: str
    domain: str  # health | civic | agriculture | education
    title: str
    content: str
    source: str
    languages: tuple[str, ...] = ("en", "yo", "ha", "ig", "pcm")


@dataclass(frozen=True)
class RetrievedChunk:
    doc: KnowledgeDoc
    score: float


class DomainRetriever:
    """TF-IDF cosine-like local retriever over Nigerian domain knowledge JSONL packs."""

    def __init__(self, docs: list[KnowledgeDoc]) -> None:
        self.docs = docs
        self._doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for doc in docs:
            tokens = _tokenize(f"{doc.title} {doc.content} {doc.domain}")
            tf = Counter(tokens)
            self._doc_tfs.append(tf)
            for term in tf:
                df[term] += 1
        n_docs = max(len(docs), 1)
        self._idf = {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    @classmethod
    def from_jsonl(cls, path: str | Path) -> DomainRetriever:
        docs: list[KnowledgeDoc] = []
        file_path = Path(path)
        if file_path.exists():
            with file_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    raw = json.loads(line)
                    docs.append(
                        KnowledgeDoc(
                            id=str(raw["id"]),
                            domain=str(raw["domain"]),
                            title=str(raw["title"]),
                            content=str(raw["content"]),
                            source=str(raw["source"]),
                            languages=tuple(raw.get("languages", ("en", "yo", "ha", "ig", "pcm"))),
                        )
                    )
        return cls(docs)

    def retrieve(self, query: str, *, top_k: int = 2, min_score: float = 0.5) -> list[RetrievedChunk]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.docs:
            return []

        q_tf = Counter(q_tokens)
        scored: list[RetrievedChunk] = []
        for doc, doc_tf in zip(self.docs, self._doc_tfs, strict=True):
            score = sum(
                q_tf[term] * doc_tf[term] * self._idf.get(term, 1.0)
                for term in q_tf
                if term in doc_tf
            )
            if score >= min_score:
                scored.append(RetrievedChunk(doc=doc, score=round(score, 4)))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def format_rag_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved Nigerian domain chunks into a grounded prompt prefix."""
    if not chunks:
        return ""
    lines = ["Use the following verified Nigerian reference notes if relevant:"]
    for idx, chunk in enumerate(chunks, start=1):
        lines.append(f"[{idx}] {chunk.doc.title} ({chunk.doc.source}): {chunk.doc.content}")
    return "\n".join(lines)
