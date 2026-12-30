"""FastAPI serving layer for NaijaLM MVP (Web Demo UI, Chat, Voice, and WhatsApp webhook).

Run locally:
    uvicorn naijalm.app.main:app --reload --port 8080
"""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from naijalm.app.llm_client import LLMClient
from naijalm.app.metrics import MetricsCollector
from naijalm.app.orchestrator import NaijaOrchestrator
from naijalm.app.ui import DEMO_UI_HTML
from naijalm.app.ussd import handle_ussd_session
from naijalm.app.whatsapp import (
    WhatsAppCloudClient,
    build_audio_reply_payload,
    build_text_reply_payload,
    parse_whatsapp_webhook,
)
from naijalm.community.store import CommunityStore, stats_to_dict
from naijalm.config import env_or_default
from naijalm.speech.pipeline import VoicePipeline

app = FastAPI(title="NaijaLM MVP API", version="0.1.0")

_llm_client = LLMClient()
_orchestrator = NaijaOrchestrator(llm=_llm_client)
_voice_pipeline = VoicePipeline(llm=_llm_client)
_whatsapp_client = WhatsAppCloudClient()
_community_store = CommunityStore()
_metrics = MetricsCollector()


class ChatRequest(BaseModel):
    message: str
    language: str | None = None


class ChatResponse(BaseModel):
    reply: str
    language: str
    is_code_switched: bool
    routed_tier: str
    blocked: bool = False
    citations: list[str] = []


@app.get("/", response_class=HTMLResponse)
def demo_ui() -> HTMLResponse:
    """Serve the interactive NaijaLM multilingual text & voice web demo."""
    return HTMLResponse(content=DEMO_UI_HTML)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_backend": _llm_client.backend,
        "whatsapp_live": _whatsapp_client.is_live,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    res = _orchestrator.handle_text(req.message, language_hint=req.language)
    _metrics.record(
        channel="web_api",
        language=res.language,
        routed_tier=res.routed_tier,
        blocked=res.blocked,
        rag_used=bool(res.citations),
    )
    return ChatResponse(
        reply=res.reply,
        language=res.language,
        is_code_switched=res.is_code_switched,
        routed_tier=res.routed_tier,
        blocked=res.blocked,
        citations=list(res.citations),
    )


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Return request counts, routing breakdown, and estimated cost savings."""
    return _metrics.snapshot()


@app.post("/webhook/ussd", response_class=PlainTextResponse)
def ussd_webhook(
    sessionId: str = Form(default=""),
    phoneNumber: str = Form(default=""),
    text: str = Form(default=""),
) -> PlainTextResponse:
    """Africa's Talking-compatible USSD webhook for feature phones without internet."""
    _ = (sessionId, phoneNumber)  # Accepted per telco spec; avoid storing raw phone PII
    ussd_res = handle_ussd_session(text, _orchestrator)
    if ussd_res.body.startswith("END ") and ussd_res.language:
        _metrics.record(channel="ussd", language=ussd_res.language, routed_tier="small")
    return PlainTextResponse(content=ussd_res.body)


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
    """Handle incoming WhatsApp text and voice-note webhook events end-to-end."""
    incoming = parse_whatsapp_webhook(payload)
    outbound: list[dict[str, Any]] = []

    for msg in incoming:
        if msg.message_type == "text" and msg.text_body:
            res = _orchestrator.handle_text(msg.text_body)
            wa_payload = build_text_reply_payload(msg.sender_phone, res.reply)
            outbound.append(_whatsapp_client.send_payload(wa_payload))
        elif msg.message_type == "audio" and msg.audio_media_id:
            audio_bytes = _whatsapp_client.download_media(msg.audio_media_id)
            with tempfile.NamedTemporaryFile(delete=False, suffix=".ogg") as tmp:
                tmp.write(audio_bytes)
                tmp_path = Path(tmp.name)
            try:
                voice_reply = _voice_pipeline.handle_voice_file(tmp_path, language_hint="yo")
            finally:
                tmp_path.unlink(missing_ok=True)

            reply_media_id = _whatsapp_client.upload_media(
                voice_reply.audio_bytes,
                mime_type=voice_reply.audio_mime_type,
            )
            wa_payload = build_audio_reply_payload(msg.sender_phone, reply_media_id)
            outbound.append(
                {
                    "transcript": voice_reply.transcript,
                    "response_text": voice_reply.response_text,
                    "language": voice_reply.language,
                    "delivery": _whatsapp_client.send_payload(wa_payload),
                }
            )

    return {"processed": len(outbound), "outbound": outbound}


class TranslationSubmission(BaseModel):
    contributor_id: str
    source_language: str
    target_language: str
    source_text: str
    translated_text: str
    consent_given: bool


class PreferenceSubmission(BaseModel):
    contributor_id: str
    language: str
    prompt: str
    chosen: str
    rejected: str
    consent_given: bool
    notes: str = ""


@app.post("/community/translation")
def submit_community_translation(req: TranslationSubmission) -> dict[str, Any]:
    try:
        return _community_store.submit_translation(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/community/preference")
def submit_community_preference(req: PreferenceSubmission) -> dict[str, Any]:
    try:
        return _community_store.submit_preference(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/community/stats/{contributor_id}")
def community_contributor_stats(contributor_id: str) -> dict[str, Any]:
    return stats_to_dict(_community_store.contributor_stats(contributor_id))


@app.get("/community/summary")
def community_summary() -> dict[str, Any]:
    return _community_store.summary()
