"""Model-swappable generation backends (PRD §42, AGENTS.md §4).

No benchmark logic may hard-code a provider. The benchmark runs against
whatever backend the experiment config selects; credentials always come from
the environment, never the repo.
"""

from __future__ import annotations

import os
import time
from typing import Protocol


class GeneratorBackend(Protocol):
    """Any LLM backend usable for environment generation."""

    name: str

    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the raw generated text for a prompt."""
        ...


class OpenAICompatibleBackend:
    """Backend for any OpenAI-compatible chat endpoint (including the Kaggle
    Model Proxy, vLLM, llama.cpp servers, etc.).

    When falling back to ``MODEL_PROXY_URL`` (the Kaggle Model Proxy), the
    proxy's OpenAI surface lives at ``{url}/openapi`` — the suffix is added
    automatically, mirroring the kaggle-benchmarks SDK. Explicit ``base_url``
    arguments are used verbatim. Sampling parameters are omitted: the proxy
    rejects ``temperature`` and defaults are acceptable for generation arms.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        max_tokens: int | None = None,
    ):
        from openai import OpenAI

        self.name = model
        self.model = model
        self.max_tokens = max_tokens
        self.last_call_metadata: dict[str, int | float | None] = {}
        resolved_base = base_url or os.environ.get("MODEL_PROXY_URL")
        if not base_url and resolved_base and not resolved_base.endswith(("/openapi", "/genai")):
            resolved_base = resolved_base.rstrip("/") + "/openapi"
        self._client = OpenAI(
            base_url=resolved_base,
            api_key=api_key or os.environ.get("MODEL_PROXY_API_KEY", "none"),
        )

    def generate(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        started = time.perf_counter()
        request: dict[str, object] = {"model": self.model, "messages": messages}
        if self.max_tokens is not None:
            request["max_tokens"] = self.max_tokens
        response = self._client.chat.completions.create(**request)
        usage = response.usage
        self.last_call_metadata = {
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "latency_seconds": round(time.perf_counter() - started, 4),
        }
        return response.choices[0].message.content or ""


class EchoBackend:
    """Deterministic test backend: returns a pre-scripted response."""

    def __init__(self, responses: list[str]):
        self.name = "echo"
        self._responses = list(responses)
        self.calls: list[str] = []
        self.last_call_metadata: dict[str, int | float | None] = {}

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise RuntimeError("EchoBackend ran out of scripted responses")
        response = self._responses.pop(0)
        self.last_call_metadata = {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "latency_seconds": 0.0,
        }
        return response
