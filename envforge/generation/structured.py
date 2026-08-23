"""Arm B — Structured DSL generation (PRD §16 B1).

Prompt + schema description + frozen few-shot -> LLM -> JSON -> DSL parse.
On a schema failure, the failure is RECORDED and NOT retried here — retry
behavior belongs to Arm C (repair), and blurring the two invalidates RQ7.
"""

from __future__ import annotations

import json
from typing import Any

from envforge.generation.backends import GeneratorBackend
from envforge.generation.prompt_templates import (
    PROMPT_TEMPLATE_VERSION,
    structured_prompt,
)


def extract_json(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of the first JSON object in a response."""
    text = text.strip()
    if text.startswith("```"):
        # strip a code fence
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def generate_dsl(
    backend: GeneratorBackend, task_prompt: str
) -> tuple[dict[str, Any] | None, str]:
    """Generate a raw DSL dict from a task prompt.

    Returns:
        (dsl_dict or None, raw_response) — the dict is unvalidated; schema
        validation happens in the benchmark runner so failures become data.
    """
    response = backend.generate(structured_prompt(task_prompt))
    return extract_json(response), response


__all__ = ["generate_dsl", "extract_json", "PROMPT_TEMPLATE_VERSION"]
