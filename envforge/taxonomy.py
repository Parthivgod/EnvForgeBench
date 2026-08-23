"""Failure taxonomy labeling (PRD §26, F1–F16).

Deterministic mapping from validator outcomes to taxonomy labels. Labels
attach to failed (or partially failed) benchmark examples; a fully passing
example gets an empty list.
"""

from __future__ import annotations

from typing import Any

SCHEMA_ACTION_PATHS = ("action_space",)
SCHEMA_OBS_PATHS = ("observation",)

_F6_CODES = {
    "UNREACHABLE_GOAL", "UNREACHABLE_TARGET", "BROKEN_DELIVERY_CHAIN",
    "INFEASIBLE_RESOURCE_BUDGET",
}
_F7_CODES = {
    "NO_TRUNCATION_LIMIT", "IMPOSSIBLE_TERMINATION", "IMMEDIATE_TERMINATION",
    "UNBOUNDED_EPISODE", "EXHAUSTION_NOT_TERMINATING",
}
_F5_CODES = {"ROLLOUT_CRASH", "STEP_FAILED", "RESET_FAILED", "GYM_CHECKER_FAILED",
             "OBS_OUT_OF_SPACE", "NONFINITE_REWARD", "NONFINITE_OBS",
             "COMPILE_FAILED"}
_F9_WARNINGS = {"R2_SCALE_IMBALANCE", "R5_EXCESSIVE_STEP_PENALTY"}
_F10_WARNINGS = {"R3_POSITIVE_LOOP_RISK", "R4_GOAL_AVOIDANCE_INCENTIVE"}


def label_failures(example: dict[str, Any]) -> list[str]:
    """Derive taxonomy labels for one benchmark record.

    Expected keys (all optional): schema_valid, execution_valid, solvable,
    learnable, constraint_match, validator_errors (codes), reward_warnings
    (codes), repairs (list with 'introduced'), goal_distance.
    """
    labels: list[str] = []

    def has_error(code: str) -> bool:
        return any(e.get("code") == code for e in example.get("validator_errors", []))

    def error_codes() -> set[str]:
        return {e.get("code") for e in example.get("validator_errors", [])}

    def warning_codes() -> set[str]:
        return {w.get("code") for w in example.get("reward_warnings", [])}

    codes = error_codes()

    if not example.get("schema_valid", True):
        labels.append("F1_SCHEMA_SYNTAX")

    # action / observation space specifics from error paths
    for e in example.get("validator_errors", []):
        path = str(e.get("path", ""))
        if any(p in path for p in SCHEMA_ACTION_PATHS) and "F3_ACTION_SPACE" not in labels:
            labels.append("F3_ACTION_SPACE")
        if any(p in path for p in SCHEMA_OBS_PATHS) and "F4_OBSERVATION_SPACE" not in labels:
            labels.append("F4_OBSERVATION_SPACE")

    if codes & _F5_CODES:
        labels.append("F5_TRANSITION")
    if codes & _F6_CODES:
        labels.append("F6_UNREACHABLE")
    if codes & _F7_CODES:
        labels.append("F7_BROKEN_TERMINATION")

    warnings = warning_codes()
    if warnings & _F9_WARNINGS:
        labels.append("F9_REWARD_SCALE")
    if warnings & _F10_WARNINGS:
        labels.append("F10_REWARD_EXPLOIT")
    if example.get("exploit_suspected"):
        labels.append("F10_REWARD_EXPLOIT")

    match = example.get("constraint_match")
    if match is not None and match < 1.0:
        labels.append("F12_MISSING_CONSTRAINT")
        if match == 0.0 and len(labels) == 1:
            labels.append("F11_OBJECTIVE_MISALIGNMENT")

    if (example.get("execution_valid") and example.get("solvable")
            and example.get("learnable") is False):
        labels.append("F15_UNLEARNABLE_IN_BUDGET")
        if "R6_SPARSE_REWARD" in warnings:
            labels.append("F8_REWARD_SPARSENESS")

    if (example.get("solvable") and example.get("learnable")
            and example.get("goal_distance") is not None
            and example["goal_distance"] <= 2):
        labels.append("F13_TRIVIALIZATION")

    if any(r.get("introduced") for r in example.get("repairs", [])):
        labels.append("F16_REPAIR_REGRESSION")

    # dedupe, preserve order
    return list(dict.fromkeys(labels))
