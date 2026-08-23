"""FROZEN prompt templates for the generation arms (PRD §16, AGENTS.md §3).

These templates are frozen BEFORE any reported benchmark run. Changing any
string here requires bumping PROMPT_TEMPLATE_VERSION and the experiment
config version — never edit in place after a reported result.

The few-shot examples below are original constructions, deliberately NOT
taken from benchmark/v1 (evaluation-integrity rule, PRD §47): a CI test
asserts no benchmark prompt text appears in these templates.
"""

from __future__ import annotations

PROMPT_TEMPLATE_VERSION = "1.0"

DSL_SCHEMA_DESCRIPTION = """You design reinforcement-learning environments as JSON.

Return a single JSON object with exactly these fields:
- "version": always "1.0"
- "environment_type": one of "grid_navigation", "collection_delivery",
  "resource_task"
- "seed": integer >= 0 (use 0 unless told otherwise)
- "grid": {"width": int, "height": int} — both between 2 and 50; the origin
  is the top-left cell, x is the column 0..width-1, y is the row
  0..height-1
- "agent": {"start_mode": "fixed" | "random_valid",
  "start_position": [x, y]} — start_position is required when fixed
- "objects": optional groups:
    "obstacles": {"count": int, "hazard": bool} — hazard cells terminate
      the episode with a penalty instead of blocking movement
    "targets": {"count": int, "role": "package" | "waypoint",
      "ordered": bool}
    "goal": {"type": "single_target" | "multi_target" | "delivery_zone",
      "position": [x, y] or null}
- "action_space": {"type": "discrete", "actions": [...]} where actions come
  from ["up", "down", "left", "right", "wait", "interact"]; collection
  tasks need "interact"; navigation never uses it
- "observation": {"encoding": "vector", "include_agent_position": true,
  "include_target_state": true, "include_goal_position": true,
  "include_resource_level": false}
- "reward": {"goal_reached": float, "target_collected": float,
  "successful_delivery": float, "invalid_move": float, "step_cost": float,
  "hazard_penalty": float}
- "resource": optional {"type": "battery" | "energy", "initial_level": int,
  "cost_per_move": int, "recharge_cells": int, "exhausted_penalty": float}
  — required for resource_task; forbidden to leave the resource level out
  of the observation (it is added automatically)
- "termination": {"success_condition": one of "goal_reached",
  "all_targets_visited", "all_targets_delivered", "targets_collected",
  "max_steps": int}

Rules: the start must differ from the goal; never place objects on the
start or goal; never wall the goal off; max_steps must be positive; the
terminal reward should dominate per-step shaping; every requested detail of
the task (grid size, number of obstacles or targets, resource budget)
must appear in the numbers you choose."""

STRUCTURED_FEW_SHOT = """Example task: "Create a 7x7 grid where a robot starts at (0,0), avoids "
"4 walls, and reaches the far corner. Step penalty -0.1, goal +10."
Example answer:
{"version": "1.0", "environment_type": "grid_navigation", "seed": 0,
 "grid": {"width": 7, "height": 7},
 "agent": {"start_mode": "fixed", "start_position": [0, 0]},
 "objects": {"obstacles": {"count": 4, "hazard": false},
             "goal": {"type": "single_target", "position": [6, 6]}},
 "action_space": {"type": "discrete",
                  "actions": ["up", "down", "left", "right"]},
 "observation": {"encoding": "vector", "include_agent_position": true,
                 "include_target_state": true,
                 "include_goal_position": true,
                 "include_resource_level": false},
 "reward": {"goal_reached": 10.0, "target_collected": 0.0,
            "successful_delivery": 0.0, "invalid_move": -1.0,
            "step_cost": -0.1, "hazard_penalty": -10.0},
 "resource": null,
 "termination": {"success_condition": "goal_reached", "max_steps": 120}}"""


def structured_prompt(task: str) -> str:
    """Arm B prompt: schema description + frozen few-shot + the task."""
    return (
        f"{DSL_SCHEMA_DESCRIPTION}\n\n{STRUCTURED_FEW_SHOT}\n\n"
        f"Now design the environment for this task:\n{task}\n\n"
        "Return only the JSON object."
    )


def repair_prompt(task: str, previous_dsl: str, error_report: str) -> str:
    """Arm C repair prompt: smallest change that fixes the reported errors."""
    return (
        "You previously designed this RL environment as JSON for the task "
        f"below, but validation failed.\n\nTask:\n{task}\n\nYour previous "
        f"JSON:\n{previous_dsl}\n\nValidator error report:\n{error_report}\n\n"
        "Return the corrected JSON. Make the SMALLEST change that fixes the "
        "reported errors — do not redesign the task unless the errors force "
        "it. Keep every part of the design that was not reported as broken. "
        "Return only the JSON object."
    )


DIRECT_CODE_SYSTEM = """You write reinforcement-learning environments in Python using Gymnasium.

Return a single Python code block that defines exactly one class subclassing
gymnasium.Env, named Env, with:
- __init__(self) setting self.action_space (gymnasium.spaces.Discrete) and
  self.observation_space (gymnasium.spaces.Box) appropriately,
- reset(self, *, seed=None, options=None) returning (observation, info) and
  calling super().reset(seed=seed),
- step(self, action) returning (observation, reward, terminated, truncated,
  info),
- a deterministic layout fixed at construction (same layout every reset).

Rules: episodes must end (terminated on success, truncated via a max_steps
counter); rewards must be finite floats; the environment must implement the
task exactly as described. Import only gymnasium and numpy. Return only the
code block."""

DIRECT_CODE_FEW_SHOT = """Example task: "A 6x6 grid, agent from (0,0) to (5,5), 3 walls, step -0.1,
goal +10."
Example answer:
```python
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Env(gym.Env):
    def __init__(self):
        super().__init__()
        self.width = self.height = 6
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0.0, 6.0, shape=(4,), dtype=np.float64)
        self.start = (0, 0)
        self.goal = (5, 5)
        self.obstacles = {(2, 1), (3, 3), (1, 4)}
        self.max_steps = 120
        self._moves = ((0, -1), (0, 1), (-1, 0), (1, 0))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._pos = self.start
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        dx, dy = self._moves[int(action)]
        x, y = self._pos
        nx, ny = x + dx, y + dy
        reward = -0.1
        terminated = False
        if 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in self.obstacles:
            self._pos = (nx, ny)
        else:
            reward -= 1.0
        if self._pos == self.goal:
            reward += 10.0
            terminated = True
        self._steps += 1
        truncated = (not terminated) and self._steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, {}

    def _obs(self):
        return np.array([self._pos[0], self._pos[1], self.goal[0], self.goal[1]], dtype=np.float64)
```"""


def direct_code_prompt(task: str) -> str:
    """Arm A prompt: raw Gymnasium code generation."""
    return (
        f"{DIRECT_CODE_FEW_SHOT}\n\nNow write the environment for this "
        f"task:\n{task}"
    )
