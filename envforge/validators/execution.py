"""Gymnasium execution validation (PRD §18).

Runs the compiled environment through deterministic API checks: reset, step,
space containment, finiteness, flag types, reset-after-termination, seeding
reproducibility, and bounded random rollouts. Uses Gymnasium's own
environment checker in addition to the custom checks.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from envforge.validators.base import ValidationReport


def validate_execution(
    env: gym.Env,
    rollout_steps: int = 100,
    seed: int = 0,
) -> ValidationReport:
    """Check API correctness of a compiled environment."""
    report = ValidationReport(validator="execution")

    try:
        from gymnasium.utils.env_checker import check_env

        check_env(env, skip_render_check=True)
    except Exception as exc:  # noqa: BLE001 — checker failure is a finding
        report.error(
            "GYM_CHECKER_FAILED", "env",
            f"gymnasium check_env raised {type(exc).__name__}: {exc}",
        )

    # -- reset + reproducibility --------------------------------------------
    try:
        obs_a, _ = env.reset(seed=seed)
        obs_b, _ = env.reset(seed=seed)
        if not np.array_equal(np.asarray(obs_a), np.asarray(obs_b)):
            report.error(
                "NOT_REPRODUCIBLE", "reset",
                "reset(seed) produced different observations on identical seeds",
            )
    except Exception as exc:  # noqa: BLE001
        report.error("RESET_FAILED", "reset", f"{type(exc).__name__}: {exc}")
        return report

    # -- rollout ---------------------------------------------------------------
    try:
        obs, _ = env.reset(seed=seed)
        terminated_once = False
        for step_idx in range(rollout_steps):
            if not env.observation_space.contains(obs):
                report.error(
                    "OBS_OUT_OF_SPACE", f"step[{step_idx}]",
                    "observation not contained in observation_space",
                )
                break
            action = int(env.action_space.sample())
            obs, reward, terminated, truncated, _ = env.step(action)
            if not np.isfinite(reward):
                report.error(
                    "NONFINITE_REWARD", f"step[{step_idx}]",
                    f"reward is not finite: {reward}",
                )
                break
            obs_arr = np.asarray(obs, dtype=float)
            if not np.all(np.isfinite(obs_arr)):
                report.error(
                    "NONFINITE_OBS", f"step[{step_idx}]",
                    "observation contains NaN or Inf",
                )
                break
            if not isinstance(terminated, bool) or not isinstance(truncated, bool):
                report.error(
                    "INVALID_FLAGS", f"step[{step_idx}]",
                    "terminated/truncated must be booleans",
                )
                break
            if terminated or truncated:
                terminated_once = True
                obs, _ = env.reset()
        if not terminated_once:
            report.warn(
                "NO_EPISODE_END_IN_ROLLOUT", "rollout",
                f"no termination or truncation within {rollout_steps} random steps",
            )
    except Exception as exc:  # noqa: BLE001
        report.error("ROLLOUT_CRASH", "rollout", f"{type(exc).__name__}: {exc}")

    report.info["rollout_steps"] = rollout_steps
    return report
