"""End-to-end request orchestrator: LID -> Guardrails -> Router -> RAG -> LLM -> Disclaimers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from naijalm.app.guardrails import apply_output_disclaimers, check_input
from naijalm.app.llm_client import LLMClient
from naijalm.app.rag import DomainRetriever, format_rag_context
from naijalm.app.router import route_query
from naijalm.config import REPO_ROOT
from naijalm.data.language_id import detect_language

DEFAULT_KB_PATH = REPO_ROOT / "data" / "knowledge" / "nigeria_packs.jsonl"


@dataclass(frozen=True)
class OrchestratorResponse:
    reply: str
    language: str
    is_code_switched: bool
    routed_tier: str
    routed_model: str
    blocked: bool
    citations: tuple[str, ...]


class NaijaOrchestrator:
    """Central serving orchestrator combining guardrails, RAG, and model routing."""

    def __init__(
        self,
        llm: LLMClient | None = None,
        retriever: DomainRetriever | None = None,
        kb_path: str | Path = DEFAULT_KB_PATH,
    ) -> None:
        self.llm = llm or LLMClient()
        self.retriever = retriever or DomainRetriever.from_jsonl(kb_path)

    def handle_text(self, message: str, *, language_hint: str | None = None) -> OrchestratorResponse:
        lang_info = detect_language(message)
        lang = language_hint or (lang_info.language if lang_info.language != "unknown" else "en")

        guard = check_input(message, language=lang)
        if not guard.allowed:
            return OrchestratorResponse(
                reply=guard.refusal_message or "Request blocked by safety policy.",
                language=lang,
                is_code_switched=lang_info.is_code_switched,
                routed_tier="blocked",
                routed_model="guardrails",
                blocked=True,
                citations=(),
            )

        decision = route_query(
            guard.sanitized_text,
            high_stakes_domains=guard.high_stakes_domains,
            is_code_switched=lang_info.is_code_switched,
        )

        chunks = self.retriever.retrieve(guard.sanitized_text, top_k=2)
        rag_prefix = format_rag_context(chunks)
        prompt = f"{rag_prefix}\n\nUser: {guard.sanitized_text}" if rag_prefix else guard.sanitized_text

        raw_reply = self.llm.generate(prompt, language=lang)
        final_reply = apply_output_disclaimers(
            raw_reply,
            high_stakes_domains=guard.high_stakes_domains,
            language=lang,
        )
        citations = tuple(f"{c.doc.title} ({c.doc.source})" for c in chunks)

        return OrchestratorResponse(
            reply=final_reply,
            language=lang,
            is_code_switched=lang_info.is_code_switched,
            routed_tier=decision.tier,
            routed_model=decision.model_name,
            blocked=False,
            citations=citations,
        )
