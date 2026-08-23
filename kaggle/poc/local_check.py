"""Local sanity check for kaggle/poc/task.py — exercises the deterministic
machinery (normalize/validate/constraints/BFS/env/PPO) without any LLM access.

Strips the final `.run()` call so importing the task module is side-effect
free, then runs known-good/known-bad cases against the helpers.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))


def load_task_module():
    import types

    source = (HERE / "task.py").read_text(encoding="utf-8")
    # Drop the trailing module-level .run() call so the import is inert.
    lines = source.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    assert lines[-1].strip() == "envforge_gridnav_poc.run(kbench.llm)", (
        f"expected final .run() line, got: {lines[-1]!r}"
    )
    lines = lines[:-1]
    module = types.ModuleType("task_under_test")
    sys.modules["task_under_test"] = module
    exec(compile("\n".join(lines), "task.py", "exec"), module.__dict__)
    return module.__dict__


def good_dsl():
    task = load_task_module()
    return task, task["GridNavDSL"](
        width=6, height=6, start_x=0, start_y=0, goal_x=5, goal_y=5,
        obstacles=[(2, 1), (3, 3), (1, 4)],
        step_reward=-0.1, goal_reward=10.0, max_steps=80,
    )


def main() -> int:
    task, dsl = good_dsl()
    env = task["normalize_dsl"](dsl)
    assert env is not None, "known-good DSL must normalize"

    ok, errors = task["validate_dsl"](env)
    assert ok, f"known-good DSL must validate: {errors}"
    assert task["bfs_reachable"](env), "known-good DSL must be reachable"
    cm = task["constraint_match"](env, 6, 6, 2)
    assert cm == 1.0, f"constraints should fully match, got {cm}"

    # Gymnasium API round-trip
    genv = task["GridNavEnv"](env)
    obs, _ = genv.reset(seed=0)
    assert genv.observation_space.contains(obs)
    for _ in range(200):
        obs, r, term, trunc, _ = genv.step(genv.action_space.sample())
        assert genv.observation_space.contains(obs)
        assert isinstance(r, float)
        if term or trunc:
            genv.reset()
    genv.close()

    # Short PPO smoke test (reduced timesteps for speed)
    task["SMOKE_TIMESTEPS"] = 400
    smoke = task["run_rl_smoke"](env, seed=0)
    print(f"RL smoke on known-good env: {smoke}")

    # Known-bad: goal on an obstacle
    bad = dict(env)
    bad["obstacles"] = env["obstacles"] + [env["goal"]]
    ok_bad, errors_bad = task["validate_dsl"](bad)
    assert not ok_bad and any("goal on an obstacle" in e for e in errors_bad)

    # Known-bad: goal walled off (unreachable) — only in-bounds neighbors
    walled = dict(env)
    gx, gy = env["goal"]
    wall_cells = [
        (nx, ny) for nx, ny in
        ((gx - 1, gy), (gx + 1, gy), (gx, gy - 1), (gx, gy + 1))
        if 0 <= nx < env["width"] and 0 <= ny < env["height"]
    ]
    walled["obstacles"] = env["obstacles"] + wall_cells
    ok_w, _ = task["validate_dsl"](walled)
    assert ok_w, "walled env is structurally valid"
    assert not task["bfs_reachable"](walled), "walled goal must be unreachable"

    # Constraint mismatch case
    cm2 = task["constraint_match"](env, 8, 10, 5)
    assert cm2 == 0.0, f"6x6/3-obstacle env vs 8-10/5 constraints: {cm2}"

    # Prompt set sanity
    prompts = task["PROMPTS"]
    assert 10 <= len(prompts) <= 15, f"expected 10-15 prompts, got {len(prompts)}"
    assert len({p["task_id"] for p in prompts}) == len(prompts)

    print("ALL LOCAL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
