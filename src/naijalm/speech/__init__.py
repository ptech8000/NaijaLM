"""NaijaVoice speech modules: Whisper ASR, MMS-TTS, and voice-to-voice pipeline."""

from naijalm.speech.asr import ASRResult, WhisperASR
from naijalm.speech.pipeline import VoicePipeline, VoiceReply
from naijalm.speech.tts import OpenTTS, TTSResult

__all__ = [
    "ASRResult",
    "OpenTTS",
    "TTSResult",
    "VoicePipeline",
    "VoiceReply",
    "WhisperASR",
]
