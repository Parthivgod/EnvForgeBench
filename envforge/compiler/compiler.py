"""Deterministic DSL-to-Gymnasium compiler (PRD §15).

Parses a validated Pydantic model, selects a base environment template, and
instantiates it with typed parameters. A spec plus seed always compiles to the
same environment configuration. No string interpolation into executable source.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from envforge.dsl.versions.v1 import EnvironmentSpec, EnvironmentType
from envforge.templates.collection_delivery import build_collection_delivery_env
from envforge.templates.grid_navigation import GridNavigationEnv
from envforge.templates.resource_task import build_resource_task_env


class UnsupportedEnvironmentError(ValueError):
    """Raised when no template exists yet for the requested family."""


def compile_environment(spec: EnvironmentSpec, render_mode: str | None = None) -> gym.Env:
    """Compile a validated DSL spec into a Gymnasium environment."""
    if spec.environment_type == EnvironmentType.GRID_NAVIGATION:
        return GridNavigationEnv(spec, render_mode=render_mode)
    if spec.environment_type == EnvironmentType.COLLECTION_DELIVERY:
        return build_collection_delivery_env(spec, render_mode=render_mode)
    if spec.environment_type == EnvironmentType.RESOURCE_TASK:
        return build_resource_task_env(spec, render_mode=render_mode)
    raise UnsupportedEnvironmentError(
        f"no template implemented for environment_type "
        f"'{spec.environment_type.value}'"
    )


def compile_from_dict(data: dict[str, Any], render_mode: str | None = None) -> gym.Env:
    """Convenience: parse a raw dict into a spec, then compile it."""
    from envforge.dsl.schema import load_spec

    return compile_environment(load_spec(data), render_mode=render_mode)
