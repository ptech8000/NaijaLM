"""Instruction dataset formatters for NaijaLM SFT."""

from __future__ import annotations

from typing import Any

from naijalm.data.normalize import strip_diacritics

DEFAULT_SYSTEM_PROMPT = (
    "You are NaijaLM, a helpful, culturally grounded AI assistant for Nigeria. "
    "Respond clearly and respectfully in the user's language (Yoruba, Hausa, Igbo, "
    "Nigerian Pidgin, or Nigerian English), preserving proper diacritics."
)


def format_sft_messages(
    instruction: str,
    response: str,
    *,
    input_context: str = "",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    language: str = "yo",
) -> dict[str, Any]:
    """Convert an instruction/response pair into standard chat-messages format."""
    user_content = instruction.strip()
    if input_context.strip():
        user_content = f"{user_content}\n\n{input_context.strip()}"

    return {
        "language": language,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": response.strip()},
        ],
    }


def build_diacritic_restoration_example(
    diacritized_text: str,
    *,
    language: str = "yo",
) -> dict[str, Any]:
    """Create a paired SFT example that teaches tone-mark / diacritic restoration."""
    stripped = strip_diacritics(diacritized_text)
    lang_label = {"yo": "Yoruba", "ig": "Igbo", "ha": "Hausa"}.get(language, language)
    return format_sft_messages(
        instruction=f"Restore the proper {lang_label} diacritics and tone marks in the text below.",
        input_context=stripped,
        response=diacritized_text,
        language=language,
    )
