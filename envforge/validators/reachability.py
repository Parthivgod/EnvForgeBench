"""Reachability and solvability validation (PRD §19).

Deterministic graph search over the compiled layout, run **before** any RL
training is allowed to start (AGENTS.md §3). Checks: valid start cell, goal
reachability, per-target reachability, delivery chains, and resource-budget
feasibility (exact BFS over (cell, budget) states).
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym

from envforge.validators.base import ValidationReport


def _layout(env: gym.Env) -> dict:
    """Extract the layout facts every template exposes."""
    return {
        "width": env.width,
        "height": env.height,
        "start": env._start,
        "goal": getattr(env, "_goal", None),
        "targets": list(getattr(env, "_targets", []) or []),
        "obstacles": set(env._obstacles),
        "hazards": bool(getattr(env, "_hazards", False)),
        "resource": getattr(env, "resource", None),
    }


def bfs_distance(
    start: tuple[int, int],
    goal: tuple[int, int],
    width: int,
    height: int,
    blocked: set[tuple[int, int]],
) -> int | None:
    """Shortest unweighted path length from start to goal, or None."""
    if start == goal:
        return 0
    seen = {start}
    queue = deque([(start, 0)])
    while queue:
        (x, y), dist = queue.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nxt = (x + dx, y + dy)
            if (
                0 <= nxt[0] < width and 0 <= nxt[1] < height
                and nxt not in blocked and nxt not in seen
            ):
                if nxt == goal:
                    return dist + 1
                seen.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def resource_feasible(layout: dict) -> bool:
    """Exact feasibility under a resource budget, via BFS over (cell, budget).

    Budget is capped at initial_level (recharge restores to the cap), so the
    state space stays finite and small for benchmark-sized grids.
    """
    res = layout["resource"]
    if res is None:
        return True
    cost, cap = res.cost, res.initial_level
    recharge = res.recharge_cells
    start = (layout["start"][0], layout["start"][1], cap)
    seen = {start}
    queue = deque([start])
    width, height = layout["width"], layout["height"]
    blocked = layout["obstacles"] if not layout["hazards"] else set()
    goal = layout["goal"]
    while queue:
        x, y, budget = queue.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if (nx, ny) in blocked or budget < cost:
                continue
            nb = cap if (nx, ny) in recharge else budget - cost
            state = (nx, ny, nb)
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return False


def validate_reachability(env: gym.Env) -> ValidationReport:
    """BFS-based solvability check on a compiled environment."""
    report = ValidationReport(validator="reachability")
    layout = _layout(env)
    width, height = layout["width"], layout["height"]
    # hazards terminate instead of blocking, so they never block a path
    blocked = layout["obstacles"] if not layout["hazards"] else set()
    start = layout["start"]

    if start in layout["obstacles"]:
        report.error(
            "NO_VALID_START", "agent.start",
            "start cell is an obstacle",
        )
        return report

    goal = layout["goal"]
    goal_dist = None
    if goal is not None:
        goal_dist = bfs_distance(start, goal, width, height, blocked)
        if goal_dist is None:
            report.error(
                "UNREACHABLE_GOAL", "objects.goal",
                f"goal {goal} is unreachable from start {start}",
            )
    report.info["goal_distance"] = goal_dist

    for i, target in enumerate(layout["targets"]):
        dist = bfs_distance(start, target, width, height, blocked)
        if dist is None:
            report.error(
                "UNREACHABLE_TARGET", f"objects.targets[{i}]",
                f"target {target} is unreachable from start {start}",
            )
        elif goal is not None:
            chain = bfs_distance(target, goal, width, height, blocked)
            if chain is None:
                report.error(
                    "BROKEN_DELIVERY_CHAIN", f"objects.targets[{i}]",
                    f"goal unreachable from target {target}",
                )

    if layout["resource"] is not None:
        if not resource_feasible(layout):
            report.error(
                "INFEASIBLE_RESOURCE_BUDGET", "resource",
                "no path to the goal stays within the configured resource budget "
                "(including recharge cells)",
            )
        else:
            report.info["resource_feasible"] = True

    return report
