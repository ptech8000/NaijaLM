"""Voice-to-voice pipeline: Audio -> Whisper ASR -> NaijaLM -> OpenTTS."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from naijalm.data.language_id import detect_language
from naijalm.speech.asr import WhisperASR
from naijalm.speech.tts import OpenTTS


class ChatBackend(Protocol):
    def generate(self, prompt: str, *, language: str = "yo") -> str: ...


@dataclass(frozen=True)
class VoiceReply:
    transcript: str
    response_text: str
    language: str
    audio_bytes: bytes
    audio_mime_type: str


class VoicePipeline:
    """End-to-end spoken assistant flow for WhatsApp voice notes and IVR."""

    def __init__(
        self,
        llm: ChatBackend,
        asr: WhisperASR | None = None,
        tts: OpenTTS | None = None,
    ) -> None:
        self.llm = llm
        self.asr = asr or WhisperASR()
        self.tts = tts or OpenTTS()

    def handle_voice_file(self, audio_path: str | Path, language_hint: str = "yo") -> VoiceReply:
        asr_res = self.asr.transcribe_file(audio_path, language=language_hint)
        detected = detect_language(asr_res.text)
        reply_lang = detected.language if detected.language != "unknown" else language_hint
        response_text = self.llm.generate(asr_res.text, language=reply_lang)
        tts_res = self.tts.synthesize(response_text, language=reply_lang)
        return VoiceReply(
            transcript=asr_res.text,
            response_text=response_text,
            language=reply_lang,
            audio_bytes=tts_res.audio_bytes,
            audio_mime_type=tts_res.mime_type,
        )
