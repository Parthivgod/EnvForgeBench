"""Public DSL schema API.

Loads and validates JSON/YAML dicts against the versioned DSL schema selected by the
spec's own `version` field (PRD §14 "Versioned").
"""

from __future__ import annotations

from typing import Any

from envforge.dsl.versions.v1 import DSL_VERSION, EnvironmentSpec

__all__ = ["EnvironmentSpec", "DSL_VERSION", "load_spec"]


def load_spec(data: dict[str, Any]) -> EnvironmentSpec:
    """Parse and validate a raw mapping into an :class:`EnvironmentSpec`.

    Raises:
        pydantic.ValidationError: if the document does not conform to the DSL.
    """
    version = data.get("version")
    if version != DSL_VERSION:
        raise ValueError(
            f"unsupported DSL version {version!r}; this build supports {DSL_VERSION!r}"
        )
    return EnvironmentSpec.model_validate(data)
