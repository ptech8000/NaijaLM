"""USSD session handler (Africa's Talking / Nigerian telco format) for feature phones.

Supports offline/low-bandwidth access without smartphones or mobile data:
- Empty `text` -> language selection menu (`CON ...`)
- `1`..`5` -> prompt for question in chosen language (`CON ...`)
- `1*<question>` -> routes through `NaijaOrchestrator` and returns concise `END ...` reply.
"""

from __future__ import annotations

from dataclasses import dataclass

from naijalm.app.orchestrator import NaijaOrchestrator

_LANG_MENU: dict[str, tuple[str, str]] = {
    "1": ("yo", "Yorùbá"),
    "2": ("ha", "Hausa"),
    "3": ("ig", "Igbo"),
    "4": ("pcm", "Pidgin"),
    "5": ("en", "English"),
}

_PROMPTS: dict[str, str] = {
    "yo": "Kọ ìbéèrè rẹ ní Yorùbá:",
    "ha": "Rubuta tambayarka a Hausa:",
    "ig": "Dee ajụjụ gị n'Igbo:",
    "pcm": "Type your question for Pidgin:",
    "en": "Enter your question:",
}

WELCOME_MENU = (
    "CON Welcome to NaijaLM\n"
    "1. Yorùbá\n"
    "2. Hausa\n"
    "3. Igbo\n"
    "4. Pidgin\n"
    "5. English"
)


@dataclass(frozen=True)
class UssdResponse:
    body: str  # Starts with "CON " (continue) or "END " (terminate)
    language: str | None = None


def _truncate_ussd(text: str, max_chars: int = 160) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def handle_ussd_session(
    text: str,
    orchestrator: NaijaOrchestrator,
    *,
    max_reply_chars: int = 160,
) -> UssdResponse:
    """Process an Africa's Talking-style USSD `text` path (star-separated steps)."""
    raw = text.strip()
    if not raw:
        return UssdResponse(body=WELCOME_MENU)

    parts = [p.strip() for p in raw.split("*") if p.strip() != ""]
    choice = parts[0]
    if choice not in _LANG_MENU:
        return UssdResponse(body="END Invalid selection. Dial again and choose 1-5.")

    lang_code, _ = _LANG_MENU[choice]
    if len(parts) == 1:
        return UssdResponse(body=f"CON {_PROMPTS[lang_code]}", language=lang_code)

    question = " ".join(parts[1:])
    result = orchestrator.handle_text(question, language_hint=lang_code)
    short_reply = _truncate_ussd(result.reply, max_chars=max_reply_chars)
    return UssdResponse(body=f"END {short_reply}", language=lang_code)
