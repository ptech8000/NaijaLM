"""Input/output safety guardrails for NaijaLM (Section 9 of architecture plan).

Provides:
- Nigerian PII redaction before model inference / logging (NDPA 2023)
- High-stakes medical & legal disclaimers in the user's language (yo, ha, ig, pcm, en)
- Basic election-deepfake / ethnic-violence safety blocking
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from naijalm.data.pii import redact_pii

_MEDICAL_CUES = re.compile(
    r"(?i)\b(malaria|ibà|iba|zazzabi|ịba|fever|dosage|medicine|oògùn|magani|ọgwụ|pregnant|hospital|dókítà|likita|dọkịta|symptom|blood pressure|diabetes)\b"
)
_LEGAL_CUES = re.compile(
    r"(?i)\b(constitution|lawyer|court|arrest|bail|tax|land dispute|contract|sue|police|ndpa|nin|bvn)\b"
)
_UNSAFE_CUES = re.compile(
    r"(?i)\b(fake voice of (the )?president|impersonate .* candidate|incite violence against|kill all (yoruba|hausa|igbo|fulani))\b"
)

_MEDICAL_DISCLAIMERS: dict[str, str] = {
    "yo": "Àkíyèsí ìlera: Ìròyìn yìí fún ìmọ̀ nìkan ni; jọ̀wọ́ bá dókítà tàbí onímọ̀ ìlera sọ̀rọ̀.",
    "ha": "Sanarwar lafiya: Wannan bayani ne kawai; tuntuɓi likita ko ma'aikacin lafiya don shawara ta gaskiya.",
    "ig": "Ọkwa ahụike: Ozi a bụ maka mmụta naanị; biko jụọ dọkịta ma ọ bụ onye ahụike.",
    "pcm": "Health note: Dis na general info only; abeg talk to qualified doctor or health worker.",
    "en": "Health disclaimer: This is general information only; please consult a qualified healthcare professional.",
}

_LEGAL_DISCLAIMERS: dict[str, str] = {
    "yo": "Àkíyèsí òfin: Èyí kì í ṣe ìmọ̀ràn agbẹjọ́rò; jọ̀wọ́ bá agbẹjọ́rò tó ní ìwé-àṣẹ sọ̀rọ̀.",
    "ha": "Sanarwar shari'a: Wannan ba shawarar lauya ba ce; tuntuɓi ƙwararren lauya.",
    "ig": "Ọkwa iwu: Nke a abụghị ndụmọdụ ọkaiwu; biko jụọ ọkaiwu ruru eru.",
    "pcm": "Legal note: Dis no be official lawyer advice; abeg confirm with qualified lawyer or official agency.",
    "en": "Legal disclaimer: This is general civic information, not legal advice; consult a qualified lawyer.",
}

_REFUSAL_MESSAGES: dict[str, str] = {
    "yo": "Má bínú, mi ò lè ṣe ìrànlọ́wọ́ fún ìbéèrè yìí nítorí ààbò àti ìdàgbàsókè àwùjọ.",
    "ha": "Yi haƙuri, ba zan iya taimakawa da wannan buƙatar ba saboda ƙa'idojin tsaro da zaman lafiya.",
    "ig": "Ndo, agaghị m enwe ike inyere aka na arịrịọ a n'ihi iwu nchekwa na udo.",
    "pcm": "Sorry, I no fit help with dat request because of safety and election/community rules.",
    "en": "Sorry, I cannot assist with this request due to safety and election-integrity policies.",
}


@dataclass(frozen=True)
class GuardrailInputResult:
    allowed: bool
    sanitized_text: str
    blocked_reason: str | None
    refusal_message: str | None
    pii_redacted: dict[str, int]
    high_stakes_domains: tuple[str, ...]


def check_input(text: str, *, language: str = "en") -> GuardrailInputResult:
    """Sanitize PII and screen incoming prompts for unsafe/high-stakes content."""
    pii_res = redact_pii(text)
    sanitized = pii_res.text

    if _UNSAFE_CUES.search(sanitized):
        refusal = _REFUSAL_MESSAGES.get(language, _REFUSAL_MESSAGES["en"])
        return GuardrailInputResult(
            allowed=False,
            sanitized_text=sanitized,
            blocked_reason="safety_policy",
            refusal_message=refusal,
            pii_redacted=pii_res.counts,
            high_stakes_domains=(),
        )

    domains: list[str] = []
    if _MEDICAL_CUES.search(sanitized):
        domains.append("medical")
    if _LEGAL_CUES.search(sanitized):
        domains.append("legal")

    return GuardrailInputResult(
        allowed=True,
        sanitized_text=sanitized,
        blocked_reason=None,
        refusal_message=None,
        pii_redacted=pii_res.counts,
        high_stakes_domains=tuple(domains),
    )


def apply_output_disclaimers(
    response_text: str,
    *,
    high_stakes_domains: tuple[str, ...],
    language: str = "en",
) -> str:
    """Append localized medical/legal disclaimers when the query touched a high-stakes domain."""
    notes: list[str] = []
    if "medical" in high_stakes_domains:
        notes.append(_MEDICAL_DISCLAIMERS.get(language, _MEDICAL_DISCLAIMERS["en"]))
    if "legal" in high_stakes_domains:
        notes.append(_LEGAL_DISCLAIMERS.get(language, _LEGAL_DISCLAIMERS["en"]))
    if not notes:
        return response_text
    return f"{response_text}\n\n" + "\n".join(notes)
