"""Structural (pre-execution) DSL validation (PRD §17)."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from envforge.dsl.versions.v1 import EnvironmentSpec
from envforge.validators.base import ValidationReport


def validate_schema(data: dict[str, Any]) -> tuple[EnvironmentSpec | None, ValidationReport]:
    """Validate a raw DSL document before any code execution.

    Returns:
        The parsed spec on success (None on failure) and a report whose error
        codes map onto the failure taxonomy (F1-adjacent).
    """
    report = ValidationReport(validator="schema")
    if not isinstance(data, dict):
        report.error("INVALID_DOCUMENT", "$", "DSL document must be a JSON object")
        return None, report
    version = data.get("version")
    if version != "1.0":
        report.error(
            "UNSUPPORTED_VERSION", "version",
            f"unsupported DSL version {version!r}; expected '1.0'",
        )
        return None, report
    try:
        spec = EnvironmentSpec.model_validate(data)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"]) or "$"
            code = _classify(err)
            report.error(code, loc, err["msg"])
        return None, report
    return spec, report


def _classify(err: dict[str, Any]) -> str:
    kind = err.get("type", "")
    if kind == "missing":
        return "MISSING_FIELD"
    if kind in ("extra_forbidden", "literal_error", "enum"):
        return "FORBIDDEN_FIELD" if kind == "extra_forbidden" else "INVALID_VALUE"
    if kind in ("greater_than_equal", "less_than_equal", "int_parsing",
                "float_parsing", "string_type", "int_type", "float_type"):
        return "INVALID_VALUE"
    return "FAMILY_INCONSISTENT" if "value_error" in kind else "INVALID_VALUE"
