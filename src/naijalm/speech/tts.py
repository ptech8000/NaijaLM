"""Open TTS wrapper (Meta MMS-TTS per Tier-1 language) with local mock backend."""

from __future__ import annotations

import io
import struct
import wave
from dataclasses import dataclass

from naijalm.config import env_or_default

DEFAULT_TTS_MODELS: dict[str, str] = {
    "yo": "facebook/mms-tts-yor",
    "ha": "facebook/mms-tts-hau",
    "ig": "facebook/mms-tts-ibo",
    "pcm": "facebook/mms-tts-eng",
    "en": "facebook/mms-tts-eng",
}


@dataclass(frozen=True)
class TTSResult:
    audio_bytes: bytes
    mime_type: str
    language: str
    backend: str


def _silent_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Generate a valid minimal WAV buffer for mock/offline testing."""
    num_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * num_samples, *([0] * num_samples)))
    return buf.getvalue()


class OpenTTS:
    """Text-to-speech wrapper supporting Meta MMS-TTS (HuggingFace VITS) or mock."""

    def __init__(self, backend: str | None = None) -> None:
        self.backend = backend or env_or_default("NAIJALM_SPEECH_BACKEND", "mock")
        self._models: dict[str, tuple[object, object]] = {}

    def synthesize(self, text: str, language: str = "yo") -> TTSResult:
        """Synthesize spoken audio bytes in the requested Nigerian language."""
        if self.backend == "mock":
            return TTSResult(
                audio_bytes=_silent_wav_bytes(),
                mime_type="audio/wav",
                language=language,
                backend="mock",
            )

        try:
            import soundfile as sf
            import torch
            from transformers import AutoTokenizer, VitsModel
        except ImportError as exc:
            raise RuntimeError(
                "Speech dependencies are not installed. Run: pip install -e \".[speech]\""
            ) from exc

        model_id = DEFAULT_TTS_MODELS.get(language, DEFAULT_TTS_MODELS["en"])
        if model_id not in self._models:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = VitsModel.from_pretrained(model_id)
            self._models[model_id] = (tokenizer, model)

        tokenizer, model = self._models[model_id]
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = model(**inputs).waveform.squeeze().cpu().numpy()

        buf = io.BytesIO()
        sf.write(buf, waveform, model.config.sampling_rate, format="WAV")
        return TTSResult(
            audio_bytes=buf.getvalue(),
            mime_type="audio/wav",
            language=language,
            backend="hf",
        )
