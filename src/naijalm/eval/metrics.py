"""Evaluation metrics for NaijaBench (text + speech WER)."""

from __future__ import annotations

import re
from collections import Counter

from naijalm.data.normalize import normalize_text, strip_diacritics

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _norm_for_eval(text: str, *, keep_diacritics: bool = True) -> str:
    cleaned = normalize_text(text).lower()
    if not keep_diacritics:
        cleaned = strip_diacritics(cleaned)
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if _norm_for_eval(prediction, keep_diacritics=True) == _norm_for_eval(reference, keep_diacritics=True) else 0.0


def diacritic_insensitive_exact_match(prediction: str, reference: str) -> float:
    return 1.0 if _norm_for_eval(prediction, keep_diacritics=False) == _norm_for_eval(reference, keep_diacritics=False) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _norm_for_eval(prediction, keep_diacritics=False).split()
    ref_tokens = _norm_for_eval(reference, keep_diacritics=False).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def word_error_rate(hypothesis: str, reference: str) -> float:
    """Compute Word Error Rate (WER) via Levenshtein distance over words."""
    ref_words = _norm_for_eval(reference, keep_diacritics=True).split()
    hyp_words = _norm_for_eval(hypothesis, keep_diacritics=True).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dp = list(range(len(hyp_words) + 1))
    for i, r_word in enumerate(ref_words, start=1):
        prev = dp[0]
        dp[0] = i
        for j, h_word in enumerate(hyp_words, start=1):
            temp = dp[j]
            cost = 0 if r_word == h_word else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return round(dp[-1] / len(ref_words), 4)
