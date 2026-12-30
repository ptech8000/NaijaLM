"""Lightweight Tier-1 Nigerian language and code-switching detector.

Supports Yoruba (yo), Hausa (ha), Igbo (ig), Nigerian Pidgin (pcm), and English (en).
In production, pair this with GlotLID / fastText and a custom Nigerian classifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-zA-ZÀ-ÿẹọṣịụṅɓɗƙƴẸỌṢỊỤṄƁƊƘƳ']+")

_LEXICONS: dict[str, set[str]] = {
    "yo": {
        "bawo", "báwo", "ẹ", "káàárọ̀", "káàsán", "ọjọ́", "ni", "ṣe", "mo", "fẹ́",
        "wà", "ní", "àti", "fún", "pẹ̀lú", "àwọn", "ilẹ̀", "orílẹ̀", "èdè", "yorùbá",
        "dáadáa", "ṣé", "jọ̀wọ́", "ẹ ṣé", "alafia", "àlàáfíà", "kí", "lọ", "wá",
    },
    "ha": {
        "sannu", "ina", "kwana", "yaya", "aiki", "lafiya", "da", "ne", "ce", "su",
        "mu", "ku", "ya", "ta", "wannan", "wancan", "cikin", "domin", "saboda",
        "hausa", "najeriya", "gida", "ruwa", "abinci", "magana", "gode", "nagode",
    },
    "ig": {
        "ndewo", "kedu", "ọ", "dị", "mma", "biko", "daalụ", "imela", "nke", "na",
        "maka", "ụlọ", "ndị", "igbo", "anyị", "gị", "ya", "ha", "nwere", "chọrọ",
        "ahụ", "ụbọchị", "omenala", "asụsụ", "nnọọ", "ị", "ụ",
    },
    "pcm": {
        "abeg", "wahala", "dey", "wetin", "howfar", "na", "wey", "don", "go",
        "make", "una", "pikin", "sabi", "kuku", "oga", "chop", "beta", "palava",
        "no", "wahala", "gist", "yarn", "comot", "waka", "japa", "naija",
    },
    "en": {
        "the", "and", "is", "are", "for", "with", "that", "this", "from", "have",
        "please", "hello", "good", "morning", "nigeria", "health", "school",
        "government", "what", "how", "where", "when", "can", "you", "help",
    },
}

_CHAR_SIGNALS: dict[str, set[str]] = {
    "yo": set("ẹọṣẸỌṢ"),
    "ha": set("ɓɗƙƴƁƊƘƳ"),
    "ig": set("ịụṅỊỤṄ"),
}


@dataclass(frozen=True)
class LanguageDetection:
    language: str
    scores: dict[str, float]
    is_code_switched: bool
    secondary_language: str | None


def detect_language(text: str) -> LanguageDetection:
    """Detect the primary Nigerian language and flag code-switching."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return LanguageDetection("unknown", {}, False, None)

    raw_scores: dict[str, float] = {lang: 0.0 for lang in _LEXICONS}

    for word in words:
        for lang, vocab in _LEXICONS.items():
            if word in vocab:
                raw_scores[lang] += 1.0

    for lang, chars in _CHAR_SIGNALS.items():
        char_hits = sum(1 for ch in text if ch in chars)
        raw_scores[lang] += char_hits * 1.5

    total = sum(raw_scores.values())
    if total == 0.0:
        return LanguageDetection("unknown", raw_scores, False, None)

    norm_scores = {lang: round(score / total, 4) for lang, score in raw_scores.items()}
    ranked = sorted(norm_scores.items(), key=lambda item: item[1], reverse=True)
    primary_lang, primary_score = ranked[0]
    secondary_lang, secondary_score = ranked[1]

    # Code-switching: second language accounts for at least 25% of detected signals
    is_code_switched = secondary_score >= 0.25 and primary_score <= 0.75
    return LanguageDetection(
        language=primary_lang,
        scores=norm_scores,
        is_code_switched=is_code_switched,
        secondary_language=secondary_lang if is_code_switched else None,
    )
