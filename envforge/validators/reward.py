"""Reward quality analyzer — HEURISTIC DIAGNOSTIC SYSTEM (PRD §20).

The checks below are heuristics over reward parameters, not proofs of reward
hacking or Markov-property violations. Every output must be labeled a
"heuristic diagnostic" wherever it surfaces (reports, CLI, paper). Findings
carry severity; all are advisory warnings — this validator never hard-fails
except for non-finite values, which the schema already rejects.
"""

from __future__ import annotations

from envforge.dsl.versions.v1 import EnvironmentSpec
from envforge.validators.base import ValidationReport

HEURISTIC_BANNER = (
    "heuristic diagnostic — not a proof of reward hacking or mis-design"
)


def validate_reward(spec: EnvironmentSpec, goal_distance: int | None = None) -> ValidationReport:
    """Run heuristic reward checks R1–R6 (R7 lives in constraint matching)."""
    report = ValidationReport(validator="reward")
    report.info["heuristic"] = True
    report.info["banner"] = HEURISTIC_BANNER
    r = spec.reward

    # terminal objective is family-relevant; other terminal terms (e.g. a
    # collection reward in a navigation task) don't define task completion
    if spec.environment_type.value == "collection_delivery":
        terminal = r.successful_delivery
    else:
        terminal = r.goal_reached
    per_step = [r.step_cost, r.invalid_move, r.hazard_penalty]

    # R1 — constant / near-constant reward
    if all(abs(v) < 1e-9 for v in [terminal, *per_step]):
        report.warn("R1_CONSTANT_REWARD", "reward",
                    "all reward terms are zero; the signal cannot distinguish "
                    "behavior")

    # R2 — reward scale imbalance (shaping dominates the terminal objective)
    worst_step = max(abs(v) for v in per_step)
    if terminal > 0 and worst_step > 0 and worst_step > terminal:
        report.warn("R2_SCALE_IMBALANCE", "reward",
                    f"a per-step term ({worst_step:.2f}) dominates the terminal "
                    f"objective ({terminal:.2f})")

    # R3 — positive-loop risk
    if r.step_cost > 0:
        report.warn("R3_POSITIVE_LOOP_RISK", "reward.step_cost",
                    "positive per-step reward with truncation allows farming by "
                    "delaying termination")

    # R4 — goal-avoidance incentive
    if r.step_cost >= 0 and spec.termination.max_steps * max(r.step_cost, 0) > terminal:
        report.warn("R4_GOAL_AVOIDANCE_INCENTIVE", "reward",
                    f"delaying to truncation ({spec.termination.max_steps} steps x "
                    f"{r.step_cost:.2f}) can out-earn completing the task "
                    f"({terminal:.2f})")

    # R5 — excessive step penalty relative to a feasible completion
    horizon = goal_distance if goal_distance is not None else spec.termination.max_steps
    if r.step_cost < 0 and abs(r.step_cost) * horizon > terminal:
        report.warn("R5_EXCESSIVE_STEP_PENALTY", "reward.step_cost",
                    f"step penalty over a {horizon}-step horizon "
                    f"({abs(r.step_cost) * horizon:.2f}) exceeds the terminal "
                    f"reward ({terminal:.2f})")

    # R6 — sparse reward indicator (difficulty characteristic, not a failure)
    if terminal > 0 and all(abs(v) < 1e-9 for v in per_step):
        report.warn("R6_SPARSE_REWARD", "reward",
                    "only terminal rewards are nonzero; learning signal is sparse "
                    "(difficulty characteristic, not an automatic failure)")

    report.info["terminal_reward"] = terminal
    return report
