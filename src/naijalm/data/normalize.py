"""Unicode and Nigerian orthography normalization utilities.

Yoruba and Igbo text online frequently appears both with and without tone marks
and underdots (e.g., ẹ/e, ọ/o, ṣ/s, ị/i, ụ/u, ṅ/n). We normalize to NFC so
combining marks are canonical, and optionally produce an undiacritized mirror
for training diacritic restoration and robust understanding.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_URL_RE = re.compile(r"https?://\S+")


def normalize_text(
    text: str,
    *,
    unicode_form: str = "NFC",
    strip_urls: bool = False,
) -> str:
    """Normalize Unicode representation, quotes, and whitespace while keeping tone marks."""
    if not text:
        return ""

    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = unicodedata.normalize(unicode_form, cleaned)

    if strip_urls:
        cleaned = _URL_RE.sub("", cleaned)

    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def strip_diacritics(text: str) -> str:
    """Return a copy of text with tone marks and underdots removed.

    Useful for creating paired (undiacritized -> diacritized) training samples
    for Yoruba and Igbo diacritic restoration models.
    """
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def has_nigerian_diacritics(text: str) -> bool:
    """Return True if the text contains common Yoruba/Igbo/Hausa diacritic characters."""
    nfd = unicodedata.normalize("NFD", text)
    return any(unicodedata.category(ch) == "Mn" for ch in nfd) or any(
        ch in text for ch in "ɓɗƙƴƁƊƘƳ"
    )
