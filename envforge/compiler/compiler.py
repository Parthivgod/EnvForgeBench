"""Deterministic DSL-to-Gymnasium compiler (PRD §15).

Parses a validated Pydantic model, selects a base environment template, and
instantiates it with typed parameters. A spec plus seed always compiles to the
same environment configuration. No string interpolation into executable source.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from envforge.dsl.versions.v1 import EnvironmentSpec, EnvironmentType
from envforge.templates.grid_navigation import GridNavigationEnv


class UnsupportedEnvironmentError(ValueError):
    """Raised when no template exists yet for the requested family."""


def compile_environment(spec: EnvironmentSpec, render_mode: str | None = None) -> gym.Env:
    """Compile a validated DSL spec into a Gymnasium environment."""
    if spec.environment_type == EnvironmentType.GRID_NAVIGATION:
        return GridNavigationEnv(spec, render_mode=render_mode)
    raise UnsupportedEnvironmentError(
        f"no template implemented yet for environment_type "
        f"'{spec.environment_type.value}' (planned for a later session)"
    )


def compile_from_dict(data: dict[str, Any], render_mode: str | None = None) -> gym.Env:
    """Convenience: parse a raw dict into a spec, then compile it."""
    from envforge.dsl.schema import load_spec

    return compile_environment(load_spec(data), render_mode=render_mode)
