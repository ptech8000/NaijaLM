"""Tests for USSD gateway, cost-per-query metrics, and edge GGUF quantizer."""

from __future__ import annotations

from naijalm.app.llm_client import LLMClient
from naijalm.app.metrics import MetricsCollector
from naijalm.app.orchestrator import NaijaOrchestrator
from naijalm.app.ussd import handle_ussd_session
from naijalm.training.quantize_edge import run_quantization


def test_ussd_multistep_flow() -> None:
    orch = NaijaOrchestrator(llm=LLMClient(backend="mock"))

    step0 = handle_ussd_session("", orch)
    assert step0.body.startswith("CON Welcome to NaijaLM")

    step1 = handle_ussd_session("1", orch)
    assert step1.body.startswith("CON ")
    assert step1.language == "yo"

    step2 = handle_ussd_session("1*Báwo ni ojú ọjọ́ lónìí?", orch)
    assert step2.body.startswith("END ")
    assert step2.language == "yo"
    assert len(step2.body) <= 164  # "END " + 160 chars

    invalid = handle_ussd_session("9", orch)
    assert invalid.body.startswith("END Invalid selection")


def test_metrics_collector_and_cost_savings() -> None:
    m = MetricsCollector()
    m.record(channel="web_api", language="yo", routed_tier="small")
    m.record(channel="ussd", language="ha", routed_tier="small")
    m.record(channel="whatsapp", language="en", routed_tier="large", rag_used=True)
    m.record(channel="web_api", language="pcm", routed_tier="blocked", blocked=True)

    snap = m.snapshot()
    assert snap["total_requests"] == 4
    assert snap["blocked_requests"] == 1
    assert snap["rag_hits"] == 1
    assert snap["by_tier"]["small"] == 2
    assert snap["routing_cost_savings_pct"] > 50.0


def test_edge_quantization_dry_run() -> None:
    nano = run_quantization("checkpoints/naijalm-nano", quant_type="Q4_K_M", params_billions=1.0, dry_run=True)
    assert nano["status"] == "dry_run_ok"
    assert nano["plan"]["fits_budget_android_4gb"] is True
    assert nano["plan"]["estimated_size_gb"] == 0.58

    base = run_quantization("checkpoints/naijalm-base", quant_type="Q4_K_M", params_billions=8.0, dry_run=True)
    assert base["plan"]["fits_budget_android_4gb"] is False
