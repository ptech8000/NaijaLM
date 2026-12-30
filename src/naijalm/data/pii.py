"""Nigerian-aware PII redaction for NDPA 2023 compliance.

Redacts:
- Nigerian National Identification Numbers (NIN, 11 digits with NIN cue)
- Bank Verification Numbers (BVN, 11 digits with BVN cue)
- Nigerian phone numbers (+234 / 234 / 070 / 080 / 081 / 090 / 091)
- Email addresses
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_NG_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?234[\s-]?[789][01]\d[\s-]?\d{3}[\s-]?\d{4}|0[789][01]\d[\s-]?\d{3}[\s-]?\d{4})(?!\d)"
)
_NIN_RE = re.compile(r"(?i)\b(NIN\s*[:#-]?\s*)(\d{11})\b")
_BVN_RE = re.compile(r"(?i)\b(BVN\s*[:#-]?\s*)(\d{11})\b")


@dataclass(frozen=True)
class PiiRedactionResult:
    text: str
    counts: dict[str, int]


def redact_pii(
    text: str,
    *,
    redact_nin: bool = True,
    redact_bvn: bool = True,
    redact_phone: bool = True,
    redact_email: bool = True,
) -> PiiRedactionResult:
    """Redact Nigerian PII patterns and return redacted text plus hit counts."""
    counts = {"nin": 0, "bvn": 0, "phone": 0, "email": 0}
    out = text

    if redact_nin:
        out, n = _NIN_RE.subn(r"\1[REDACTED_NIN]", out)
        counts["nin"] = n

    if redact_bvn:
        out, n = _BVN_RE.subn(r"\1[REDACTED_BVN]", out)
        counts["bvn"] = n

    if redact_phone:
        out, n = _NG_PHONE_RE.subn("[REDACTED_PHONE]", out)
        counts["phone"] = n

    if redact_email:
        out, n = _EMAIL_RE.subn("[REDACTED_EMAIL]", out)
        counts["email"] = n

    return PiiRedactionResult(text=out, counts=counts)
