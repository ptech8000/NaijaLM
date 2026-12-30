"""FastAPI serving layer for NaijaLM MVP (Chat, Voice, and WhatsApp webhook).

Run locally:
    uvicorn naijalm.app.main:app --reload --port 8080
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, UploadFile
from pydantic import BaseModel

from naijalm.app.llm_client import LLMClient
from naijalm.app.whatsapp import build_text_reply_payload, parse_whatsapp_webhook
from naijalm.config import env_or_default
from naijalm.data.language_id import detect_language
from naijalm.speech.pipeline import VoicePipeline

app = FastAPI(title="NaijaLM MVP API", version="0.1.0")

_llm_client = LLMClient()
_voice_pipeline = VoicePipeline(llm=_llm_client)


class ChatRequest(BaseModel):
    message: str
    language: str | None = None


class ChatResponse(BaseModel):
    reply: str
    language: str
    is_code_switched: bool


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "llm_backend": _llm_client.backend}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    lang_info = detect_language(req.message)
    lang = req.language or (lang_info.language if lang_info.language != "unknown" else "en")
    reply = _llm_client.generate(req.message, language=lang)
    return ChatResponse(
        reply=reply,
        language=lang,
        is_code_switched=lang_info.is_code_switched,
    )


@app.post("/voice")
async def voice_chat(file: UploadFile, language_hint: str = "yo") -> dict[str, Any]:
    """Accept an audio upload (e.g., Yoruba voice note) and return transcript + spoken audio."""
    suffix = Path(file.filename or "voice.ogg").suffix or ".ogg"
    data = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        result = _voice_pipeline.handle_voice_file(tmp_path, language_hint=language_hint)
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "transcript": result.transcript,
        "response_text": result.response_text,
        "language": result.language,
        "audio_mime_type": result.audio_mime_type,
        "audio_base64": base64.b64encode(result.audio_bytes).decode("ascii"),
    }


@app.get("/webhook/whatsapp")
def verify_whatsapp_webhook(
    hub_mode: str = Query(alias="hub.mode"),
    hub_verify_token: str = Query(alias="hub.verify_token"),
    hub_challenge: str = Query(alias="hub.challenge"),
) -> int | str:
    """Meta WhatsApp webhook verification handshake."""
    expected = env_or_default("WHATSAPP_VERIFY_TOKEN", "change-this-verify-token")
    if hub_mode == "subscribe" and hub_verify_token == expected:
        return int(hub_challenge) if hub_challenge.isdigit() else hub_challenge
    raise HTTPException(status_code=403, detail="Invalid WhatsApp verify token")


@app.post("/webhook/whatsapp")
def receive_whatsapp_webhook(payload: dict[str, Any]) -> dict[str, Any]:
    """Handle incoming WhatsApp text and voice-note webhook events."""
    incoming = parse_whatsapp_webhook(payload)
    outbound: list[dict[str, Any]] = []

    for msg in incoming:
        if msg.message_type == "text" and msg.text_body:
            lang_info = detect_language(msg.text_body)
            lang = lang_info.language if lang_info.language != "unknown" else "en"
            reply = _llm_client.generate(msg.text_body, language=lang)
            outbound.append(build_text_reply_payload(msg.sender_phone, reply))
        elif msg.message_type == "audio" and msg.audio_media_id:
            # In production, download the media_id via Graph API and run _voice_pipeline.
            outbound.append(
                {
                    "status": "queued_voice_note",
                    "to": msg.sender_phone,
                    "audio_media_id": msg.audio_media_id,
                }
            )

    return {"processed": len(outbound), "outbound": outbound}
