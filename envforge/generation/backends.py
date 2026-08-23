"""Model-swappable generation backends (PRD §42, AGENTS.md §4).

No benchmark logic may hard-code a provider. The benchmark runs against
whatever backend the experiment config selects; credentials always come from
the environment, never the repo.
"""

from __future__ import annotations

import os
from typing import Protocol


class GeneratorBackend(Protocol):
    """Any LLM backend usable for environment generation."""

    name: str

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the raw generated text for a prompt."""
        ...


class OpenAICompatibleBackend:
    """Backend for any OpenAI-compatible chat endpoint (including the Kaggle
    Model Proxy, vLLM, llama.cpp servers, etc.)."""

    def __init__(self, model: str, base_url: str | None = None,
                 api_key: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 4096):
        from openai import OpenAI

        self.name = model
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(
            base_url=base_url or os.environ.get("MODEL_PROXY_URL"),
            api_key=api_key or os.environ.get("MODEL_PROXY_API_KEY", "none"),
        )

    def generate(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""


class EchoBackend:
    """Deterministic test backend: returns a pre-scripted response."""

    def __init__(self, responses: list[str]):
        self.name = "echo"
        self._responses = list(responses)
        self.calls: list[str] = []

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise RuntimeError("EchoBackend ran out of scripted responses")
        return self._responses.pop(0)
