# %%
"""EnvForge Grid Navigation PoC — Kaggle Benchmark task.

Self-contained proof-of-concept: schema-constrained DSL generation for Grid
Navigation environments, deterministic validation, BFS reachability, and a
short PPO smoke test. Deliberately does NOT import the local `envforge`
package — this file is standalone by design.

Component metrics (schema_valid / reachable / learnable / constraint_match)
are reported per example in results.json; the leaderboard only sees the
(mean, std) pass-rate pair.
"""

import json
import subprocess
import sys


def _ensure_deps() -> None:
    try:
        import gymnasium  # noqa: F401
        import stable_baselines3  # noqa: F401
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "gymnasium",
             "stable-baselines3"],
            check=True,
        )


_ensure_deps()

from collections import deque  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from gymnasium import spaces  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

import kaggle_benchmarks as kbench  # noqa: E402

# %%
# --- Minimal self-contained DSL ------------------------------------------------

MAX_SIDE = 50


@dataclass
class GridNavDSL:
    width: int
    height: int
    start_x: int
    start_y: int
    goal_x: int
    goal_y: int
    # list[list[int]] (not list[tuple[int, int]]): tuple types emit minItems>1 in
    # the JSON schema, which Anthropic's structured-output backend rejects.
    # Pair shape is enforced in normalize_dsl.
    obstacles: list[list[int]]
    step_reward: float
    goal_reward: float
    max_steps: int


# %%
# --- Frozen prompt set (12 hand-written Grid Navigation tasks) ------------------
# Constraint fields: grid sides within [min_side, max_side]; obstacle count
# must be >= min_obstacles. These are deterministic checks only.

PROMPTS: list[dict] = [
    {
        "task_id": "GN-A-01",
        "prompt": "Create a 5x5 grid navigation environment. The agent starts "
            "at the top-left and must reach the bottom-right. Movement costs "
            "-0.1 per step and reaching the goal gives +10.",
        "min_side": 5, "max_side": 5, "min_obstacles": 0,
    },
    {
        "task_id": "GN-A-02",
        "prompt": "Build an 8x8 grid where the agent starts at (0, 0) and must "
            "reach (7, 7). Place exactly 6 wall cells that do not block all "
            "paths. Each step costs -0.05, the goal gives +10.",
        "min_side": 8, "max_side": 8, "min_obstacles": 6,
    },
    {
        "task_id": "GN-A-03",
        "prompt": "Create a 6x6 navigation task. Start in the center at (2, 2), "
            "goal in the bottom-right corner. Two obstacles anywhere except "
            "start and goal. Step penalty -0.1, goal reward +8.",
        "min_side": 6, "max_side": 6, "min_obstacles": 2,
    },
    {
        "task_id": "GN-B-01",
        "prompt": "Create a small navigation task where a robot should reach "
            "its destination efficiently while avoiding obstacles.",
        "min_side": 4, "max_side": 10, "min_obstacles": 3,
    },
    {
        "task_id": "GN-B-02",
        "prompt": "Design a maze-like grid world in which the agent must find "
            "the exit. Choose a reasonable size and a fair number of walls.",
        "min_side": 5, "max_side": 12, "min_obstacles": 5,
    },
    {
        "task_id": "GN-B-03",
        "prompt": "Make a tiny grid world with a goal and some walls. Keep "
            "rewards modest but make reaching the goal clearly worth more "
            "than wandering.",
        "min_side": 4, "max_side": 8, "min_obstacles": 2,
    },
    {
        "task_id": "GN-C-01",
        "prompt": "Create a 10x10 warehouse grid. The robot starts in one "
            "corner, must reach the charging dock in the opposite corner, and "
            "must avoid 12 shelf cells. Prefer shorter routes.",
        "min_side": 10, "max_side": 10, "min_obstacles": 12,
    },
    {
        "task_id": "GN-C-02",
        "prompt": "Build a 12x12 grid with at least 15 wall cells. The goal "
            "must be far from the start. Movement has a small cost; the goal "
            "is the main reward.",
        "min_side": 12, "max_side": 12, "min_obstacles": 15,
    },
    {
        "task_id": "GN-C-03",
        "prompt": "Create a 9x9 navigation environment with 10 obstacles. The "
            "agent must reach the goal within 60 steps. Step cost -0.1, goal "
            "+10.",
        "min_side": 9, "max_side": 9, "min_obstacles": 10,
    },
    {
        "task_id": "GN-D-01",
        "prompt": "Reward the agent slightly for exploring, but make "
            "completing the task the most important objective. The agent "
            "should not be able to gain unlimited reward by walking in "
            "circles.",
        "min_side": 6, "max_side": 10, "min_obstacles": 3,
    },
    {
        "task_id": "GN-D-02",
        "prompt": "Make a hard navigation task: a large grid with many walls "
            "and only narrow passages. The goal reward should dominate.",
        "min_side": 10, "max_side": 15, "min_obstacles": 12,
    },
    {
        "task_id": "GN-D-03",
        "prompt": "Create a sparse-reward navigation task: the agent only gets "
            "a reward at the goal, no step penalty. Choose a moderate grid "
            "with a few obstacles.",
        "min_side": 5, "max_side": 10, "min_obstacles": 2,
    },
]

# %%
# --- Deterministic validation ---------------------------------------------------


def _as_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value)


def _as_float(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def normalize_dsl(dsl: GridNavDSL) -> dict | None:
    """Coerce and type-check the generated object; return a plain dict or None."""
    try:
        width = _as_int(dsl.width)
        height = _as_int(dsl.height)
        sx, sy = _as_int(dsl.start_x), _as_int(dsl.start_y)
        gx, gy = _as_int(dsl.goal_x), _as_int(dsl.goal_y)
        step_reward = _as_float(dsl.step_reward)
        goal_reward = _as_float(dsl.goal_reward)
        max_steps = _as_int(dsl.max_steps)
        obstacles = []
        for ob in dsl.obstacles:
            if isinstance(ob, (list, tuple)) and len(ob) == 2:
                ox, oy = _as_int(ob[0]), _as_int(ob[1])
                obstacles.append((ox, oy))
            else:
                obstacles.append((None, None))
        if None in (width, height, sx, sy, gx, gy, max_steps):
            return None
        if step_reward is None or goal_reward is None:
            return None
        return {
            "width": width, "height": height,
            "start": (sx, sy), "goal": (gx, gy),
            "obstacles": obstacles,
            "step_reward": step_reward, "goal_reward": goal_reward,
            "max_steps": max_steps,
        }
    except Exception:
        return None


def validate_dsl(env: dict) -> tuple[bool, list[str]]:
    """Structural checks: bounds, overlaps, max_steps."""
    errors: list[str] = []
    w, h = env["width"], env["height"]
    if not (2 <= w <= MAX_SIDE and 2 <= h <= MAX_SIDE):
        errors.append("grid dimensions out of bounds")
    sx, sy = env["start"]
    gx, gy = env["goal"]
    if not (0 <= sx < w and 0 <= sy < h):
        errors.append("start out of bounds")
    if not (0 <= gx < w and 0 <= gy < h):
        errors.append("goal out of bounds")
    if env["max_steps"] <= 0:
        errors.append("max_steps must be positive")
    obs = env["obstacles"]
    if len(set(obs)) != len(obs):
        errors.append("duplicate obstacles")
    for ox, oy in obs:
        if ox is None or not (0 <= ox < w and 0 <= oy < h):
            errors.append("obstacle out of bounds")
    if (gx, gy) in obs:
        errors.append("goal on an obstacle")
    if (sx, sy) in obs:
        errors.append("start on an obstacle")
    if (sx, sy) == (gx, gy):
        errors.append("start equals goal")
    return (len(errors) == 0), errors


def constraint_match(env: dict, min_side: int, max_side: int,
                     min_obstacles: int) -> float:
    """Fraction of the prompt's explicit constraints satisfied."""
    checks = [
        min_side <= env["width"] <= max_side,
        min_side <= env["height"] <= max_side,
        len(env["obstacles"]) >= min_obstacles,
    ]
    return sum(checks) / len(checks)


# %%
# --- BFS reachability -----------------------------------------------------------


def bfs_reachable(env: dict) -> bool:
    w, h = env["width"], env["height"]
    blocked = set(env["obstacles"])
    start, goal = env["start"], env["goal"]
    seen = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if (0 <= nx < w and 0 <= ny < h and (nx, ny) not in blocked
                    and (nx, ny) not in seen):
                seen.add((nx, ny))
                queue.append((nx, ny))
    return False


# %%
# --- Minimal Gymnasium environment compiled from the DSL -------------------------


class GridNavEnv(gym.Env):
    """4-move grid navigation with walls, step cost, and goal reward."""

    metadata = {"render_modes": []}

    def __init__(self, env: dict):
        super().__init__()
        self.cfg = env
        self.action_space = spaces.Discrete(4)
        hi = float(max(env["width"], env["height"]))
        self.observation_space = spaces.Box(0.0, hi, shape=(4,), dtype=np.float64)
        self._moves = ((0, -1), (0, 1), (-1, 0), (1, 0))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._pos = self.cfg["start"]
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        dx, dy = self._moves[int(action)]
        x, y = self._pos
        nx, ny = x + dx, y + dy
        blocked = set(self.cfg["obstacles"])
        if 0 <= nx < self.cfg["width"] and 0 <= ny < self.cfg["height"] \
                and (nx, ny) not in blocked:
            self._pos = (nx, ny)
        reward = self.cfg["step_reward"]
        terminated = False
        if self._pos == self.cfg["goal"]:
            reward += self.cfg["goal_reward"]
            terminated = True
        self._steps += 1
        truncated = (not terminated) and self._steps >= self.cfg["max_steps"]
        return self._obs(), float(reward), terminated, truncated, {}

    def _obs(self):
        return np.array([self._pos[0], self._pos[1],
                         self.cfg["goal"][0], self.cfg["goal"][1]],
                        dtype=np.float64)


# %%
# --- PPO smoke test --------------------------------------------------------------
# PoC placeholder thresholds; the frozen v1 numeric criterion lives in the
# benchmark config once real smoke-test data exists (Phase 4).

SMOKE_TIMESTEPS = 2500  # per the PoC plan: 2,000-3,000, not 15-30k
EVAL_EPISODES = 8
RETURN_MARGIN = 0.5
SUCCESS_MARGIN = 0.2


def run_rl_smoke(env: dict, seed: int = 0) -> dict:
    genv = GridNavEnv(env)

    def episode_returns(policy, n_episodes):
        returns, successes = [], []
        for ep in range(n_episodes):
            obs, _ = genv.reset(seed=seed * 1000 + ep)
            total, done, steps = 0.0, False, 0
            while not done and steps < env["max_steps"]:
                action = policy(obs)
                obs, reward, term, trunc, _ = genv.step(action)
                total += reward
                done = term or trunc
                steps += 1
            returns.append(total)
            successes.append(term)
        return returns, successes

    rng = np.random.default_rng(seed)
    base_returns, base_success = episode_returns(
        lambda obs: int(rng.integers(4)), EVAL_EPISODES
    )

    model = PPO("MlpPolicy", genv, n_steps=128, batch_size=64, seed=seed,
                verbose=0)
    model.learn(total_timesteps=SMOKE_TIMESTEPS)

    def trained_policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    tr_returns, tr_success = episode_returns(trained_policy, EVAL_EPISODES)

    baseline_return = float(np.mean(base_returns))
    trained_return = float(np.mean(tr_returns))
    baseline_sr = float(np.mean(base_success))
    trained_sr = float(np.mean(tr_success))
    learnable = ((trained_return - baseline_return) > RETURN_MARGIN
                 or (trained_sr - baseline_sr) >= SUCCESS_MARGIN)
    return {
        "baseline_return": baseline_return,
        "trained_return": trained_return,
        "baseline_success_rate": baseline_sr,
        "trained_success_rate": trained_sr,
        "learnable": bool(learnable),
    }


# %%
# --- Per-example task --------------------------------------------------------------


SCHEMA_DESCRIPTION = """You are designing a reinforcement-learning grid navigation
environment. Return a JSON object with exactly these fields:
- width, height: integers, the grid dimensions (origin top-left; x is the
  column 0..width-1, y is the row 0..height-1).
- start_x, start_y: integers, the agent's start cell.
- goal_x, goal_y: integers, the goal cell (must differ from the start).
- obstacles: list of [x, y] integer pairs, wall cells. Never place a wall on
  the start or goal, and never wall the goal off completely.
- step_reward: float, reward per step (typically a small negative value).
- goal_reward: float, reward for reaching the goal (should dominate).
- max_steps: positive integer, episode truncation limit."""


FEW_SHOT_EXAMPLE = """Example:
{
  "width": 5, "height": 5,
  "start_x": 0, "start_y": 0,
  "goal_x": 4, "goal_y": 4,
  "obstacles": [[2, 1], [3, 2], [1, 3]],
  "step_reward": -0.1,
  "goal_reward": 10.0,
  "max_steps": 100
}"""


@kbench.task(name="envforge-gridnav-example", store_task=False)
def gridnav_example(llm, task_id: str, prompt: str, min_side: int,
                    max_side: int, min_obstacles: int) -> dict:
    result = {
        "task_id": task_id,
        "schema_valid": False,
        "reachable": False,
        "learnable": False,
        "constraint_match": 0.0,
        "baseline_return": None,
        "trained_return": None,
        "error": None,
    }
    full_prompt = (
        f"{SCHEMA_DESCRIPTION}\n\n{FEW_SHOT_EXAMPLE}\n\n"
        f"Now design the environment for this task:\n{prompt}"
    )
    try:
        dsl = llm.prompt(full_prompt, schema=GridNavDSL)
        env = normalize_dsl(dsl)
        if env is None:
            result["error"] = "unparseable DSL field types"
            return result
        result["schema_valid"], errors = validate_dsl(env)
        result["constraint_match"] = constraint_match(
            env, min_side, max_side, min_obstacles
        )
        result["errors"] = errors
        if not result["schema_valid"]:
            return result
        result["reachable"] = bfs_reachable(env)
        if not result["reachable"]:
            return result
        # BFS passes before any RL compute is spent (cheap checks first).
        smoke = run_rl_smoke(env, seed=0)
        result.update(smoke)
        return result
    except Exception as exc:  # noqa: BLE001 — a failed generation is data
        result["error"] = f"{type(exc).__name__}: {exc}"[:500]
        return result


# %%
# --- Dataset-level task ------------------------------------------------------------


@kbench.task(
    name="EnvForge GridNav PoC",
    description=(
        "Grid Navigation DSL generation: schema validity, reachability, "
        "constraint match, and PPO smoke-test learnability across 12 frozen "
        "prompts. Returns (mean pass rate, std)."
    ),
)
def envforge_gridnav_poc(llm) -> tuple[float, float]:
    df = pd.DataFrame(PROMPTS)
    runs = gridnav_example.evaluate(
        evaluation_data=df,
        grid={"llm": [llm]},
        on_failure="continue",
        max_attempts=2,
    )
    records = [
        r.result for r in runs
        if isinstance(r.result, dict) and "task_id" in r.result
    ]
    # Full per-example evidence goes to disk; the leaderboard sees one pair.
    with open("results.json", "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, default=str)
    if not records:
        return (0.0, 0.0)
    passes = [
        1.0 if (r.get("schema_valid") and r.get("reachable")
                and r.get("learnable")) else 0.0
        for r in records
    ]
    mean = float(np.mean(passes))
    std = float(np.std(passes))
    return (mean, std)


envforge_gridnav_poc.run(kbench.llm)
