"""RL evaluation metrics and the learnability criterion (PRD §24).

The criterion's four-condition structure is FROZEN (docs/RESEARCH_FREEZE.md §4).
The numeric thresholds live in the versioned benchmark config and are never
hand-tuned after seeing results for a specific run. Language rule: results are
"measurable learning under a fixed budget" (smoke test), never "proof of
learnability" or "proof of convergence".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LearnabilityThresholds:
    """Numeric thresholds for the learnability criterion (frozen per version)."""

    min_return_improvement: float
    min_success_improvement: float
    min_timesteps: int
    max_timesteps: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LearnabilityThresholds":
        return cls(
            min_return_improvement=float(data["min_return_improvement"]),
            min_success_improvement=float(data["min_success_improvement"]),
            min_timesteps=int(data["min_timesteps"]),
            max_timesteps=int(data["max_timesteps"]),
        )


@dataclass
class RunMetrics:
    """Metrics from one smoke-test run (single algorithm, single seed)."""

    algorithm: str
    timesteps: int
    baseline_return: float
    trained_return: float
    baseline_success_rate: float
    trained_success_rate: float
    baseline_episode_length: float
    trained_episode_length: float
    learning_curve: list[dict[str, float]] = field(default_factory=list)
    learnable: bool = False
    learnability_reason: str = ""
    exploit_suspected: bool = False

    @property
    def return_improvement(self) -> float:
        return self.trained_return - self.baseline_return

    @property
    def success_improvement(self) -> float:
        return self.trained_success_rate - self.baseline_success_rate

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "timesteps": self.timesteps,
            "baseline_return": self.baseline_return,
            "trained_return": self.trained_return,
            "baseline_success_rate": self.baseline_success_rate,
            "trained_success_rate": self.trained_success_rate,
            "baseline_episode_length": self.baseline_episode_length,
            "trained_episode_length": self.trained_episode_length,
            "return_improvement": self.return_improvement,
            "success_improvement": self.success_improvement,
            "learning_curve": self.learning_curve,
            "learnable": self.learnable,
            "learnability_reason": self.learnability_reason,
            "exploit_suspected": self.exploit_suspected,
        }


def evaluate_learnability(
    metrics: RunMetrics,
    thresholds: LearnabilityThresholds,
    has_explicit_success: bool = True,
) -> RunMetrics:
    """Apply the four frozen conditions to a completed smoke test.

    Conditions (PRD §24): (1) structurally valid and solvable — checked
    upstream, asserted here only as a precondition flag; (2) return improvement
    over baseline meets the margin; (3) success rate improves where the task
    has an explicit success condition; (4) the result is not explained solely
    by a suspected reward exploit.
    """
    if not (thresholds.min_timesteps <= metrics.timesteps
            <= thresholds.max_timesteps):
        metrics.learnable = False
        metrics.learnability_reason = (
            f"timesteps {metrics.timesteps} outside frozen budget "
            f"[{thresholds.min_timesteps}, {thresholds.max_timesteps}]"
        )
        return metrics

    return_ok = metrics.return_improvement >= thresholds.min_return_improvement
    success_ok = (
        metrics.success_improvement >= thresholds.min_success_improvement
        if has_explicit_success
        else True
    )
    exploit = metrics.exploit_suspected

    if return_ok and success_ok and not exploit:
        metrics.learnable = True
        metrics.learnability_reason = (
            "measurable learning under the fixed budget (smoke test)"
        )
    else:
        reasons = []
        if not return_ok:
            reasons.append(
                f"return improvement {metrics.return_improvement:.3f} < "
                f"{thresholds.min_return_improvement}"
            )
        if not success_ok:
            reasons.append(
                f"success improvement {metrics.success_improvement:.3f} < "
                f"{thresholds.min_success_improvement}"
            )
        if exploit:
            reasons.append("result explained by a suspected reward exploit")
        metrics.learnable = False
        metrics.learnability_reason = "; ".join(reasons)
    return metrics
