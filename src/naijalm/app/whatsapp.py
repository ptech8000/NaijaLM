"""WhatsApp Cloud API webhook helpers for text and voice-note messages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IncomingWhatsAppMessage:
    sender_phone: str
    message_id: str
    message_type: str  # "text" | "audio" | other
    text_body: str | None = None
    audio_media_id: str | None = None


def parse_whatsapp_webhook(payload: dict[str, Any]) -> list[IncomingWhatsAppMessage]:
    """Extract incoming text and audio (voice note) messages from a Meta webhook payload."""
    messages: list[IncomingWhatsAppMessage] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                msg_type = msg.get("type", "unknown")
                sender = str(msg.get("from", ""))
                msg_id = str(msg.get("id", ""))
                if msg_type == "text":
                    messages.append(
                        IncomingWhatsAppMessage(
                            sender_phone=sender,
                            message_id=msg_id,
                            message_type="text",
                            text_body=str(msg.get("text", {}).get("body", "")),
                        )
                    )
                elif msg_type == "audio":
                    messages.append(
                        IncomingWhatsAppMessage(
                            sender_phone=sender,
                            message_id=msg_id,
                            message_type="audio",
                            audio_media_id=str(msg.get("audio", {}).get("id", "")),
                        )
                    )
    return messages


def build_text_reply_payload(recipient_phone: str, body: str) -> dict[str, Any]:
    """Build the JSON payload for sending a WhatsApp Cloud API text reply."""
    return {
        "messaging_product": "whatsapp",
        "to": recipient_phone,
        "type": "text",
        "text": {"body": body},
    }
