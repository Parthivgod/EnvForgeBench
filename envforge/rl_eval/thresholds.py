"""Threshold loading for the RL evaluator.

Numeric learnability thresholds live ONLY in the versioned benchmark config
(`benchmark/v1/benchmark_config.yaml`). They are frozen before any final run
and never hand-tuned afterwards (AGENTS.md §3).
"""

from __future__ import annotations

import pathlib

from envforge.rl_eval.metrics import LearnabilityThresholds

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_PATH = _REPO_ROOT / "benchmark" / "v1" / "benchmark_config.yaml"

_FALLBACK: dict[str, float] = {
    "min_return_improvement": 1.0,
    "min_success_improvement": 0.2,
    "min_timesteps": 15_000,
    "max_timesteps": 30_000,
}


def default_thresholds() -> LearnabilityThresholds:
    """Load thresholds from the benchmark config; error clearly if absent."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"benchmark config not found at {CONFIG_PATH}; the frozen "
            "learnability thresholds must exist before RL evaluation runs"
        )
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    except ImportError as exc:  # pragma: no cover - pyyaml is a dependency
        raise ImportError(
            "pyyaml is required to load the benchmark config; "
            "pip install pyyaml"
        ) from exc
    section = data.get("learnability", {})
    missing = [k for k in _FALLBACK if k not in section]
    if missing:
        raise ValueError(
            f"benchmark config missing learnability keys: {missing}"
        )
    return LearnabilityThresholds.from_dict(section)


def thresholds_from_dict(data: dict) -> LearnabilityThresholds:
    """Build thresholds explicitly (used by tests and the config loader)."""
    return LearnabilityThresholds.from_dict({**_FALLBACK, **data})
