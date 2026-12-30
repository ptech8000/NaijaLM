"""LLM client supporting local mock, vLLM, and OpenAI-compatible endpoints."""

from __future__ import annotations

import json
import urllib.request

from naijalm.config import env_or_default

_MOCK_GREETINGS: dict[str, str] = {
    "yo": "Ẹ káàbọ̀! Mo gbọ́ ohun tí ẹ sọ: ",
    "ha": "Barka da zuwa! Na ji abin da kuka ce: ",
    "ig": "Nnọọ! Anụrụ m ihe i kwuru: ",
    "pcm": "How far! I hear wetin you talk: ",
    "en": "Hello! I received your message: ",
}


class LLMClient:
    """Thin client for NaijaLM inference (mock or OpenAI-compatible vLLM server)."""

    def __init__(
        self,
        *,
        backend: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.backend = backend or env_or_default("NAIJALM_LLM_BACKEND", "mock")
        self.base_url = (base_url or env_or_default("NAIJALM_LLM_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.api_key = api_key or env_or_default("NAIJALM_LLM_API_KEY", "changeme")
        self.model = model or env_or_default("NAIJALM_LLM_MODEL", "naijalm-8b-lora-v0")
        self.system_prompt = system_prompt or (
            "You are NaijaLM, a helpful AI assistant fluent in Yoruba, Hausa, Igbo, "
            "Nigerian Pidgin, and Nigerian English. Reply in the user's language."
        )

    def generate(self, prompt: str, *, language: str = "yo", max_tokens: int = 512) -> str:
        """Generate a response from the configured LLM backend."""
        if self.backend == "mock":
            prefix = _MOCK_GREETINGS.get(language, _MOCK_GREETINGS["en"])
            return f"{prefix}{prompt}"

        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0.4,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"]).strip()
