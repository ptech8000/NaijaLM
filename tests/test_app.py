"""Tests for LLMClient, VoicePipeline, and WhatsApp webhook helpers."""

from __future__ import annotations

from pathlib import Path

from naijalm.app.llm_client import LLMClient
from naijalm.app.whatsapp import build_text_reply_payload, parse_whatsapp_webhook
from naijalm.speech.pipeline import VoicePipeline


def test_mock_llm_and_voice_pipeline(tmp_path: Path) -> None:
    fake_audio = tmp_path / "yoruba_note.ogg"
    fake_audio.write_bytes(b"OggS-mock")

    llm = LLMClient(backend="mock")
    pipeline = VoicePipeline(llm=llm)
    reply = pipeline.handle_voice_file(fake_audio, language_hint="yo")

    assert reply.language == "yo"
    assert "Ẹ káàbọ̀" in reply.response_text
    assert reply.audio_mime_type == "audio/wav"
    assert reply.audio_bytes.startswith(b"RIFF")


def test_whatsapp_webhook_parser_and_reply() -> None:
    payload = {
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "from": "2348031234567",
                                    "id": "wamid.1",
                                    "type": "text",
                                    "text": {"body": "Ẹ káàárọ̀!"},
                                },
                                {
                                    "from": "2348031234567",
                                    "id": "wamid.2",
                                    "type": "audio",
                                    "audio": {"id": "media-999"},
                                },
                            ]
                        }
                    }
                ]
            }
        ]
    }
    msgs = parse_whatsapp_webhook(payload)
    assert len(msgs) == 2
    assert msgs[0].message_type == "text"
    assert msgs[0].text_body == "Ẹ káàárọ̀!"
    assert msgs[1].message_type == "audio"
    assert msgs[1].audio_media_id == "media-999"

    reply = build_text_reply_payload("2348031234567", "Ẹ káàbọ̀!")
    assert reply["to"] == "2348031234567"
    assert reply["text"]["body"] == "Ẹ káàbọ̀!"
