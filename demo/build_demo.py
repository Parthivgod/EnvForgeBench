"""Rebuild the offline Grid Navigation examples with python -m demo.build_demo."""

import json
from pathlib import Path

from envforge.compiler.compiler import compile_environment
from envforge.validators.execution import validate_execution
from envforge.validators.reachability import bfs_distance, validate_reachability
from envforge.validators.reward import validate_reward
from envforge.validators.schema import validate_schema
from envforge.validators.termination import validate_termination

ROOT = Path(__file__).resolve().parent
CASES = {
    "route": (
        "Warehouse detour",
        "Guide a cart from the northwest dock to the southeast bay in 20 moves.",
    ),
    "blocked": (
        "Sealed bay",
        "Move a parcel from the northwest dock to the southeast bay in 20 moves.",
    ),
    "budget": ("Rush delivery", "Take the warehouse detour again, this time with only 12 moves."),
}
MOVES = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def _trace(env, distance):
    """Follow decreasing BFS distances, recording only actual episode steps."""
    path, steps = [], []
    if distance is None:
        return path, steps
    path.append(env._start)
    for remaining in range(distance - 1, -1, -1):
        x, y = path[-1]
        for action, (dx, dy) in MOVES.items():
            cell = (x + dx, y + dy)
            if not (0 <= cell[0] < env.width and 0 <= cell[1] < env.height):
                continue
            if cell in env._obstacles:
                continue
            if bfs_distance(cell, env._goal, env.width, env.height, env._obstacles) == remaining:
                path.append(cell)
                break
        else:
            raise ValueError("BFS distance has no matching move")
        if len(steps) < env.max_steps:
            _, reward, terminated, truncated, info = env.step(env._actions.index(action))
            if info["agent"] != cell or terminated != (remaining == 0):
                raise ValueError("Replay disagrees with BFS")
            if truncated != (remaining > 0 and len(steps) + 1 == env.max_steps):
                raise ValueError("Replay disagrees with step limit")
            steps.append(
                {
                    "action": action,
                    "position": cell,
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
    return path, steps


def _check(name, report, detail):
    findings = [f"{issue.code} — {issue.message}" for issue in report.errors + report.warnings]
    return {"name": name, "passed": report.passed, "detail": " ".join(findings) or detail}


def _case(key):
    title, brief = CASES[key]
    raw = json.loads((ROOT / "examples" / f"{key}.json").read_text(encoding="utf-8"))
    spec, schema = validate_schema(raw)
    if spec is None:
        raise ValueError(schema.errors)
    env = compile_environment(spec, render_mode="ansi")
    try:
        env.action_space.seed(spec.seed)
        execution = validate_execution(env, seed=spec.seed)
        reachability = validate_reachability(env)
        shortest = reachability.info["goal_distance"]
        termination = validate_termination(spec, env, seed=spec.seed)
        reward = validate_reward(spec, shortest)
        env.reset(seed=spec.seed)
        board = env.render().replace(" ", "").replace("A", "S").splitlines()
        if sum(row.count("G") for row in board) != 1 or env._goal in env._obstacles:
            raise ValueError("Expected one unobstructed goal")
        path, steps = _trace(env, shortest)
        limit = env.max_steps
    finally:
        env.close()
    checks = [
        _check("Schema", schema, "DSL v1.0 fields and types passed validation."),
        {
            "name": "Compilation",
            "passed": True,
            "detail": f"Built a {spec.grid.width}×{spec.grid.height} Gymnasium grid.",
        },
        _check("Execution", execution, "Gymnasium checks and 100 sampled steps passed."),
        _check("Reachability", reachability, f"BFS found a {shortest}-step route."),
    ]
    # The reachability validator checks connectivity. Compare the distance separately.
    if shortest is not None:
        checks.append(
            {
                "name": "Step budget",
                "passed": shortest <= limit,
                "detail": f"Shortest route needs {shortest} moves. Limit is {limit}.",
            }
        )
    checks.extend(
        [
            _check("Termination", termination, f"Probe ended within {limit} steps."),
            _check("Reward", reward, "Heuristic diagnostic found no warnings."),
        ]
    )
    return {
        "id": key,
        "title": title,
        "brief": brief + f" Avoid {spec.objects.obstacles.count} obstacles. "
        f"Each move costs {-spec.reward.step_cost:g} points and arrival earns {spec.reward.goal_reached:g}.",
        "spec": raw,
        "board": board,
        "path": path,
        "steps": steps,
        "shortest": shortest,
        "limit": limit,
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }


def build_data() -> str:
    """Serialize fixed examples for a standalone browser page."""
    cases = [_case(key) for key in CASES]
    return "window.ENVFORGE_DEMO = " + json.dumps(cases, indent=2, ensure_ascii=False) + ";\n"


if __name__ == "__main__":
    (ROOT / "data.js").write_text(build_data(), encoding="utf-8", newline="\n")
