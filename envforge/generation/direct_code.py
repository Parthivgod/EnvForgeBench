"""Arm A — Direct code generation (PRD §16 B0).

Raw prompt -> LLM -> Gymnasium Python. The naive baseline: no DSL, no
schema validation by design. Generated code first runs in the sandbox
subprocess; only sandbox-approved code is imported for the shared
validators and RL evaluation (see envforge/generation/sandbox.py).
"""

from __future__ import annotations

import re
from typing import Any

from envforge.generation.backends import GeneratorBackend
from envforge.generation.prompt_templates import (
    DIRECT_CODE_SYSTEM,
    direct_code_prompt,
)
from envforge.generation.sandbox import import_generated_env, run_code_in_sandbox


def extract_code_block(text: str) -> str | None:
    """Extract the first Python code block (or bare code) from a response."""
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    if "class" in text and "def " in text:
        return text  # unfenced but plausibly code
    return None


def generate_and_check(
    backend: GeneratorBackend, task_prompt: str
) -> dict[str, Any]:
    """Generate raw code and run the sandbox gate.

    Returns a record with structural validity, the sandbox report, and —
    when the gate passes — an in-process env class for the shared pipeline.
    """
    record: dict[str, Any] = {
        "structural_valid": False,
        "sandbox": None,
        "env_class": None,
        "error": None,
        "code": None,
    }
    response = backend.generate(direct_code_prompt(task_prompt),
                                system=DIRECT_CODE_SYSTEM)
    code = extract_code_block(response)
    record["code"] = code
    if code is None:
        record["error"] = "no code block in response"
        return record
    # loose structural check (Arm A skips DSL-level validation by design)
    if not (re.search(r"class\s+\w+", code) and "def step" in code
            and "def reset" in code
            and ("action_space" in code and "observation_space" in code)):
        record["error"] = "code lacks Env structure (class/reset/step/spaces)"
        return record
    record["structural_valid"] = True

    sandbox_report = run_code_in_sandbox(code)
    record["sandbox"] = sandbox_report
    if not sandbox_report.get("ok"):
        record["error"] = (
            f"sandbox {sandbox_report.get('stage')}: "
            f"{str(sandbox_report.get('error'))[:200]}"
        )
        return record
    try:
        record["env_class"] = import_generated_env(code)
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"post-sandbox import failed: {exc}"
    return record
