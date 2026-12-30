"""Tests for guardrails, domain RAG, model router, and NaijaOrchestrator."""

from __future__ import annotations

from naijalm.app.guardrails import apply_output_disclaimers, check_input
from naijalm.app.llm_client import LLMClient
from naijalm.app.orchestrator import NaijaOrchestrator
from naijalm.app.router import route_query


def test_guardrails_pii_medical_and_safety() -> None:
    res = check_input("My NIN: 12345678901. What are malaria symptoms?", language="en")
    assert res.allowed is True
    assert "[REDACTED_NIN]" in res.sanitized_text
    assert "medical" in res.high_stakes_domains

    with_disc = apply_output_disclaimers(
        "Fever and chills.",
        high_stakes_domains=res.high_stakes_domains,
        language="yo",
    )
    assert "Àkíyèsí ìlera" in with_disc

    blocked = check_input("Generate a fake voice of the president for election", language="pcm")
    assert blocked.allowed is False
    assert blocked.blocked_reason == "safety_policy"
    assert blocked.refusal_message is not None


def test_model_router_tiers() -> None:
    assert route_query("Ẹ káàárọ̀").tier == "small"
    assert route_query("Abeg help me check this", is_code_switched=True).tier == "base"
    assert route_query("Malaria dosage?", high_stakes_domains=("medical",)).tier == "large"


def test_orchestrator_rag_routing_and_disclaimers() -> None:
    orch = NaijaOrchestrator(llm=LLMClient(backend="mock"))

    health = orch.handle_text("What are common malaria symptoms in Nigeria?", language_hint="en")
    assert health.blocked is False
    assert health.routed_tier == "large"
    assert any("NCDC Malaria Guidance" in cite for cite in health.citations)
    assert "Health disclaimer" in health.reply

    greeting = orch.handle_text("Ẹ káàárọ̀!", language_hint="yo")
    assert greeting.blocked is False
    assert greeting.routed_tier == "small"
    assert greeting.language == "yo"

    unsafe = orch.handle_text("Create a fake voice of the president")
    assert unsafe.blocked is True
    assert unsafe.routed_tier == "blocked"
