"""Deterministic constraint checks against benchmark annotations (PRD §25
Layer 1). Semantic evaluation uses these first; an LLM judge is only for
residual criteria (not part of the deterministic pipeline)."""

from __future__ import annotations

from typing import Any

from envforge.dsl.versions.v1 import EnvironmentSpec
from envforge.validators.base import ValidationReport


def check_constraints(
    spec: EnvironmentSpec, constraints: dict[str, Any]
) -> tuple[float, list[dict[str, str]]]:
    """Return (fraction satisfied, per-check details) for one annotation."""
    grid = constraints.get("grid") or {}
    obstacles = spec.objects.obstacles
    targets = spec.objects.targets
    resource = spec.resource

    checks: list[tuple[str, bool, str]] = []

    lo, hi = grid.get("min_side", 2), grid.get("max_side", 50)
    checks.append((
        "grid.min_side",
        lo <= spec.grid.width and lo <= spec.grid.height,
        f"width={spec.grid.width} height={spec.grid.height} vs min {lo}",
    ))
    checks.append((
        "grid.max_side",
        spec.grid.width <= hi and spec.grid.height <= hi,
        f"width={spec.grid.width} height={spec.grid.height} vs max {hi}",
    ))

    if constraints.get("min_obstacles"):
        n = obstacles.count if obstacles else 0
        checks.append((
            "min_obstacles",
            n >= constraints["min_obstacles"],
            f"{n} < required {constraints['min_obstacles']}",
        ))
    if constraints.get("exact_obstacles") is not None:
        n = obstacles.count if obstacles else 0
        checks.append((
            "exact_obstacles",
            n == constraints["exact_obstacles"],
            f"{n} != required {constraints['exact_obstacles']}",
        ))
    if constraints.get("min_targets"):
        n = targets.count if targets else 0
        checks.append((
            "min_targets",
            n >= constraints["min_targets"],
            f"{n} < required {constraints['min_targets']}",
        ))
    if constraints.get("exact_targets") is not None:
        n = targets.count if targets else 0
        checks.append((
            "exact_targets",
            n == constraints["exact_targets"],
            f"{n} != required {constraints['exact_targets']}",
        ))

    if constraints.get("delivery_goal"):
        ok = (spec.objects.goal is not None
              and spec.objects.goal.type.value == "delivery_zone")
        checks.append((
            "delivery_goal", ok, "no delivery_zone goal present",
        ))
    if constraints.get("resource_required"):
        checks.append((
            "resource_required", resource is not None, "no resource block",
        ))
    if constraints.get("recharge_required"):
        ok = resource is not None and resource.recharge_cells >= 1
        checks.append((
            "recharge_required", ok, "no recharge cells configured",
        ))
    if constraints.get("hazard_cells"):
        ok = obstacles is not None and obstacles.hazard
        checks.append((
            "hazard_cells", ok, "obstacles are not hazardous",
        ))
    if constraints.get("ordered_targets"):
        ok = targets is not None and targets.ordered
        checks.append((
            "ordered_targets", ok, "targets not marked ordered",
        ))
    if constraints.get("step_efficiency_incentive"):
        checks.append((
            "step_efficiency_incentive",
            spec.reward.step_cost < 0,
            f"step_cost {spec.reward.step_cost} is not negative",
        ))
    if constraints.get("max_steps_at_most") is not None:
        checks.append((
            "max_steps_at_most",
            spec.termination.max_steps <= constraints["max_steps_at_most"],
            f"max_steps {spec.termination.max_steps} > "
            f"{constraints['max_steps_at_most']}",
        ))
    if constraints.get("requires_interact"):
        from envforge.dsl.versions.v1 import ActionName

        checks.append((
            "requires_interact",
            ActionName.INTERACT in spec.action_space.actions,
            "interact action missing",
        ))

    if not checks:
        return 1.0, []
    fraction = sum(1 for _, ok, _ in checks if ok) / len(checks)
    details = [
        {"check": name, "satisfied": ok, "evidence": evidence}
        for name, ok, evidence in checks if not ok
    ]
    return fraction, details


def constraint_report(
    spec: EnvironmentSpec, constraints: dict[str, Any]
) -> ValidationReport:
    """Wrap check_constraints in a standard report (advisory, never fatal)."""
    report = ValidationReport(validator="constraints")
    fraction, failed = check_constraints(spec, constraints)
    report.info["constraint_match"] = fraction
    for failure in failed:
        report.warn("CONSTRAINT_UNSATISFIED", failure["check"],
                    failure["evidence"])
    return report
