"""WhatsApp Cloud API webhook helpers and Graph API media/message client."""

from __future__ import annotations

import json
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any

from naijalm.config import env_or_default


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


def build_audio_reply_payload(recipient_phone: str, media_id: str) -> dict[str, Any]:
    """Build the JSON payload for sending a WhatsApp Cloud API audio voice reply."""
    return {
        "messaging_product": "whatsapp",
        "to": recipient_phone,
        "type": "audio",
        "audio": {"id": media_id},
    }


class WhatsAppCloudClient:
    """Thin client for Meta WhatsApp Cloud API (media download/upload & message send).

    Runs in safe dry-run mode whenever `WHATSAPP_ACCESS_TOKEN` or
    `WHATSAPP_PHONE_NUMBER_ID` is not configured.
    """

    def __init__(
        self,
        *,
        access_token: str | None = None,
        phone_number_id: str | None = None,
        api_version: str | None = None,
    ) -> None:
        self.access_token = access_token if access_token is not None else env_or_default("WHATSAPP_ACCESS_TOKEN", "")
        self.phone_number_id = (
            phone_number_id if phone_number_id is not None else env_or_default("WHATSAPP_PHONE_NUMBER_ID", "")
        )
        self.api_version = api_version or env_or_default("WHATSAPP_API_VERSION", "v21.0")

    @property
    def is_live(self) -> bool:
        return bool(self.access_token and self.phone_number_id)

    @property
    def _graph_base(self) -> str:
        return f"https://graph.facebook.com/{self.api_version}"

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.access_token}"}

    def download_media(self, media_id: str) -> bytes:
        """Download incoming WhatsApp voice-note bytes by Graph API media ID."""
        if not self.is_live:
            return b"OggS-mock-whatsapp-voice-note"

        meta_req = urllib.request.Request(
            f"{self._graph_base}/{media_id}",
            headers=self._auth_headers(),
            method="GET",
        )
        with urllib.request.urlopen(meta_req, timeout=30) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        media_url = str(meta["url"])

        dl_req = urllib.request.Request(media_url, headers=self._auth_headers(), method="GET")
        with urllib.request.urlopen(dl_req, timeout=60) as resp:
            return resp.read()

    def upload_media(self, audio_bytes: bytes, mime_type: str = "audio/wav", filename: str = "reply.wav") -> str:
        """Upload synthesized audio bytes to Meta Graph API and return the new media ID."""
        if not self.is_live:
            return f"mock-media-{uuid.uuid4().hex[:8]}"

        boundary = f"----NaijaLM{uuid.uuid4().hex}"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="messaging_product"\r\n\r\n'
            f"whatsapp\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="type"\r\n\r\n'
            f"{mime_type}\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8") + audio_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = urllib.request.Request(
            f"{self._graph_base}/{self.phone_number_id}/media",
            data=body,
            headers={
                **self._auth_headers(),
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["id"])

    def send_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send a WhatsApp Cloud API message payload, or return dry-run envelope if unconfigured."""
        if not self.is_live:
            return {"mode": "dry_run", "payload": payload}

        req = urllib.request.Request(
            f"{self._graph_base}/{self.phone_number_id}/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                **self._auth_headers(),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
