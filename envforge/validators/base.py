"""Shared validation report types (PRD §17).

Every validator returns a :class:`ValidationReport` with structured,
error-code-carrying issues. Error codes feed the failure taxonomy and the
repair protocol; they are part of the frozen public interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ValidationIssue:
    """A single finding: hard error or advisory warning."""

    code: str
    path: str
    message: str


@dataclass
class ValidationReport:
    """Result of one validator: passed = no hard errors."""

    validator: str
    errors: list[ValidationIssue] = field(default_factory=list)
    warnings: list[ValidationIssue] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.errors

    def error(self, code: str, path: str, message: str) -> None:
        self.errors.append(ValidationIssue(code, path, message))

    def warn(self, code: str, path: str, message: str) -> None:
        self.warnings.append(ValidationIssue(code, path, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator": self.validator,
            "passed": self.passed,
            "errors": [
                {"code": e.code, "path": e.path, "message": e.message}
                for e in self.errors
            ],
            "warnings": [
                {"code": w.code, "path": w.path, "message": w.message}
                for w in self.warnings
            ],
            "info": self.info,
        }
