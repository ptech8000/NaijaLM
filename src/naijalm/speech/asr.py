"""Whisper ASR wrapper for Nigerian languages (Yoruba, Hausa, Igbo, Pidgin, English)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from naijalm.config import env_or_default


@dataclass(frozen=True)
class ASRResult:
    text: str
    language: str
    backend: str


class WhisperASR:
    """Automatic Speech Recognition service backed by Whisper or a mock for local tests."""

    def __init__(
        self,
        model_id: str | None = None,
        backend: str | None = None,
    ) -> None:
        self.model_id = model_id or env_or_default("NAIJALM_ASR_MODEL", "openai/whisper-small")
        self.backend = backend or env_or_default("NAIJALM_SPEECH_BACKEND", "mock")
        self._pipe = None

    def _ensure_hf_pipeline(self) -> None:
        if self._pipe is not None:
            return
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Speech dependencies are not installed. Run: pip install -e \".[speech]\""
            ) from exc
        self._pipe = pipeline("automatic-speech-recognition", model=self.model_id)

    def transcribe_file(self, audio_path: str | Path, language: str = "yo") -> ASRResult:
        """Transcribe an audio file path to text."""
        path = Path(audio_path)
        if self.backend == "mock":
            # Deterministic local mock for testing the WhatsApp voice flow without GPUs.
            return ASRResult(
                text=f"Báwo ni ojú ọjọ́ lónìí? ({path.name})",
                language=language,
                backend="mock",
            )

        self._ensure_hf_pipeline()
        assert self._pipe is not None
        generate_kwargs = {"task": "transcribe"}
        if language in {"yo", "ha", "en"}:
            generate_kwargs["language"] = language
        output = self._pipe(str(path), generate_kwargs=generate_kwargs)
        return ASRResult(
            text=str(output.get("text", "")).strip(),
            language=language,
            backend="hf",
        )
