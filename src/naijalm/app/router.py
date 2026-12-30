"""Cost-aware model router (Section 7: cheap vs smart model routing)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoutingDecision:
    tier: str  # "small" | "base" | "large"
    model_name: str
    reason: str


def route_query(
    prompt: str,
    *,
    high_stakes_domains: tuple[str, ...] = (),
    is_code_switched: bool = False,
) -> RoutingDecision:
    """Route queries to NaijaLM-Small, Base, or Large to cut serving cost 5–10x."""
    word_count = len(prompt.split())

    if high_stakes_domains:
        return RoutingDecision(
            tier="large",
            model_name="naijalm-large-v0",
            reason=f"high_stakes:{','.join(high_stakes_domains)}",
        )

    if word_count >= 40 or is_code_switched:
        return RoutingDecision(
            tier="base",
            model_name="naijalm-8b-lora-v0",
            reason="complex_or_code_switched",
        )

    return RoutingDecision(
        tier="small",
        model_name="naijalm-small-v0",
        reason="short_general_query",
    )
