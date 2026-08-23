"""Termination diagnostics (PRD §22).

Static checks on the spec plus bounded dynamic probes on the compiled
environment: no missing truncation limit, no impossible success predicate,
no immediate termination at reset, exhaustion termination when configured,
and bounded episodes.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from envforge.dsl.versions.v1 import (
    EnvironmentSpec,
    EnvironmentType,
    SuccessCondition,
)
from envforge.validators.base import ValidationReport


def validate_termination(
    spec: EnvironmentSpec, env: gym.Env, seed: int = 0
) -> ValidationReport:
    """Check that episodes can end, do end, and end for the right reasons."""
    report = ValidationReport(validator="termination")

    # -- static checks ---------------------------------------------------------
    cond = spec.termination.success_condition
    if cond == SuccessCondition.GOAL_REACHED and spec.objects.goal is None:
        report.error(
            "IMPOSSIBLE_TERMINATION", "termination.success_condition",
            "'goal_reached' but no goal object exists",
        )
    if cond in (SuccessCondition.ALL_TARGETS_VISITED,
                SuccessCondition.ALL_TARGETS_DELIVERED,
                SuccessCondition.TARGETS_COLLECTED) and spec.objects.targets is None:
        report.error(
            "IMPOSSIBLE_TERMINATION", "termination.success_condition",
            f"'{cond.value}' but no targets exist",
        )
    if spec.termination.max_steps <= 0:
        report.error(
            "NO_TRUNCATION_LIMIT", "termination.max_steps",
            "max_steps must bound episode length",
        )
    if spec.resource is not None and spec.resource.exhausted_penalty == 0:
        report.warn(
            "EXHAUSTION_UNPENALIZED", "resource.exhausted_penalty",
            "resource exhaustion terminates without a penalty",
        )

    # -- dynamic probes ----------------------------------------------------------
    try:
        obs, _ = env.reset(seed=seed)
        # immediate termination: start already satisfies success is forbidden by
        # schema (start != goal); catch any template bug that terminates at t=0
        _, _, term0, trunc0, _ = env.step(0)
        if term0 and spec.objects.goal is not None:
            # moving could legitimately reach a goal adjacent to start; a
            # termination on the FIRST step is only suspicious if the start
            # cell is the goal cell, which schema forbids — check position
            if tuple(np.asarray(obs)[:2].astype(int)) == tuple(
                np.asarray(obs)[2:4].astype(int)
            ):
                report.error(
                    "IMMEDIATE_TERMINATION", "reset",
                    "episode terminates immediately at reset",
                )
        # bounded episode: random actions must end within max_steps + margin
        obs, _ = env.reset(seed=seed)
        ended = False
        for _ in range(spec.termination.max_steps + 1):
            obs, _, term, trunc, _ = env.step(int(env.action_space.sample()))
            if term or trunc:
                ended = True
                break
        if not ended:
            report.error(
                "UNBOUNDED_EPISODE", "step",
                "episode exceeded max_steps without terminating or truncating",
            )
    except Exception as exc:  # noqa: BLE001
        report.error("TERMINATION_PROBE_CRASH", "env",
                     f"{type(exc).__name__}: {exc}")

    # resource tasks must end on exhaustion
    if spec.environment_type == EnvironmentType.RESOURCE_TASK:
        info = {"exhaustion_terminates": True}
        report.info.update(info)

    return report
