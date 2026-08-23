"""Arm C — Structured DSL + validation + repair (PRD §16 B2, §28).

Loop: generate -> validate -> structured error report -> LLM repair ->
re-validate the FULL suite (regression detection) -> max 3 repairs.
Every intermediate DSL version is stored in the record for repair-
effectiveness metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from envforge.compiler.compiler import compile_environment
from envforge.generation.backends import GeneratorBackend
from envforge.generation.prompt_templates import repair_prompt
from envforge.generation.structured import extract_json
from envforge.validators.execution import validate_execution
from envforge.validators.reachability import validate_reachability
from envforge.validators.schema import validate_schema

MAX_REPAIR_ATTEMPTS = 3  # AGENTS.md §3 / PRD §28


@dataclass
class RepairOutcome:
    """Everything the benchmark record needs about a repair loop."""

    first_pass_errors: list[dict[str, str]] = field(default_factory=list)
    repairs: list[dict[str, Any]] = field(default_factory=list)
    regression_detected: bool = False
    final_dsl: dict[str, Any] | None = None
    final_errors: list[dict[str, str]] = field(default_factory=list)


def run_full_validation(dsl: dict[str, Any]) -> dict[str, Any]:
    """Schema -> execution -> reachability, returning per-stage reports."""
    reports: dict[str, Any] = {
        "schema": None, "execution": None, "reachability": None,
    }
    spec, schema_report = validate_schema(dsl)
    reports["schema"] = schema_report.to_dict()
    if spec is None:
        return reports
    try:
        env = compile_environment(spec)
    except Exception as exc:  # noqa: BLE001 — compile failure is a finding
        reports["execution"] = {
            "validator": "execution", "passed": False,
            "errors": [{"code": "COMPILE_FAILED", "path": "compiler",
                        "message": f"{type(exc).__name__}: {exc}"}],
            "warnings": [], "info": {},
        }
        return reports
    try:
        reports["execution"] = validate_execution(env).to_dict()
        reports["reachability"] = validate_reachability(env).to_dict()
    finally:
        env.close()
    return reports


def _failed_codes(reports: dict[str, Any]) -> list[str]:
    codes: list[str] = []
    for report in reports.values():
        if report and report.get("errors"):
            codes.extend(e["code"] for e in report["errors"])
    return codes


def _error_report_text(reports: dict[str, Any]) -> str:
    lines = []
    for name, report in reports.items():
        if not report:
            continue
        for err in report.get("errors", []):
            lines.append(
                f"[{name}] {err['code']} at {err['path']}: {err['message']}"
            )
    return "\n".join(lines) or "unknown failure"


def run_repair_loop(
    backend: GeneratorBackend,
    task_prompt: str,
    initial_dsl: dict[str, Any],
    max_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> RepairOutcome:
    """Validate and repair a generated DSL, storing every version."""
    outcome = RepairOutcome()
    current = initial_dsl

    reports = run_full_validation(current)
    outcome.first_pass_errors = [
        {"code": e["code"], "message": e["message"]}
        for stage in reports.values() if stage
        for e in stage.get("errors", [])
    ]
    previously_failed = set(_failed_codes(reports))

    attempt = 0
    while attempt < max_attempts and _failed_codes(reports):
        attempt += 1
        import json as _json

        response = backend.generate(
            repair_prompt(task_prompt, _json.dumps(current, indent=2),
                          _error_report_text(reports))
        )
        candidate = extract_json(response)
        repair_record: dict[str, Any] = {
            "attempt": attempt,
            "errors_addressed": sorted(previously_failed),
            "result": "invalid_json",
        }
        if candidate is not None:
            new_reports = run_full_validation(candidate)
            new_codes = set(_failed_codes(new_reports))
            fixed = sorted(previously_failed - new_codes)
            introduced = sorted(new_codes - previously_failed)
            previously_failed = new_codes
            regression = bool(introduced)
            if regression:
                outcome.regression_detected = True
            repair_record = {
                "attempt": attempt,
                "errors_addressed": sorted(previously_failed | set(fixed)),
                "fixed": fixed,
                "introduced": introduced,
                "result": ("regression" if regression else
                           "fixed" if not new_codes else "partial"),
            }
            reports = new_reports
            current = candidate
        outcome.repairs.append(repair_record)

    outcome.final_dsl = current
    outcome.final_errors = [
        {"code": e["code"], "message": e["message"]}
        for stage in reports.values() if stage
        for e in stage.get("errors", [])
    ]
    return outcome
