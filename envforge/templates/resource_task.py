"""Resource-Constrained task Gymnasium template (PRD §9.3, §15).

Goal-reaching navigation under a finite battery/energy budget: every move
costs resource, recharge cells restore the budget, and exhausting the
resource terminates the episode with a penalty.
"""

from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envforge.dsl.versions.v1 import (
    ActionName,
    EnvironmentSpec,
    StartMode,
)
from envforge.templates._resource import ResourceTracker

_MOVES: dict[ActionName, tuple[int, int]] = {
    ActionName.UP: (0, -1),
    ActionName.DOWN: (0, 1),
    ActionName.LEFT: (-1, 0),
    ActionName.RIGHT: (1, 0),
    ActionName.WAIT: (0, 0),
}


class ResourceTaskEnv(gym.Env):
    """Grid navigation with battery cost, recharge cells, and exhaustion."""

    metadata: dict[str, Any] = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, spec: EnvironmentSpec, render_mode: str | None = None) -> None:
        super().__init__()
        if spec.environment_type.value != "resource_task":
            raise ValueError("ResourceTaskEnv requires a resource_task spec")
        if spec.resource is None or spec.objects.goal is None:
            raise ValueError("resource_task requires a goal and a resource config")
        self.spec_dsl = spec
        self.render_mode = render_mode
        self._rng = random.Random(spec.seed)

        self.width = spec.grid.width
        self.height = spec.grid.height
        self.max_steps = spec.termination.max_steps

        self._actions = [a for a in spec.action_space.actions if a in _MOVES]
        if len(self._actions) != len(spec.action_space.actions):
            raise ValueError("resource_task does not support the 'interact' action")
        self.action_space = spaces.Discrete(len(self._actions))

        self._obs_dim = 5  # agent (2), goal (2), resource level (1)
        self.observation_space = spaces.Box(
            -1.0, float(max(self.width, self.height, spec.resource.initial_level)),
            shape=(self._obs_dim,), dtype=np.float64,
        )
        self._layout_rng = random.Random(spec.seed)
        self._build_layout()

    def _build_layout(self) -> None:
        rng = self._layout_rng
        spec = self.spec_dsl
        cells = [(x, y) for x in range(self.width) for y in range(self.height)]
        start = (
            spec.agent.start_position
            if spec.agent.start_mode == StartMode.FIXED
            else rng.choice(cells)
        )
        occupied: set[tuple[int, int]] = {start}

        def take(n: int) -> list[tuple[int, int]]:
            free = [c for c in cells if c not in occupied]
            picked = rng.sample(free, n)
            occupied.update(picked)
            return picked

        self._start = start
        self._obstacles: set[tuple[int, int]] = set()
        if spec.objects.obstacles is not None:
            self._obstacles = set(take(spec.objects.obstacles.count))

        assert spec.objects.goal is not None
        if spec.objects.goal.position is not None:
            self._goal = spec.objects.goal.position
            occupied.add(self._goal)
        else:
            self._goal = take(1)[0]

        recharge = set(take(spec.resource.recharge_cells))  # may be empty
        self.resource = ResourceTracker(spec.resource, recharge)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)
        self._agent = self._start
        self._steps = 0
        self.resource.reset()
        return self._get_obs(), self._get_info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        spec = self.spec_dsl
        act = self._actions[int(action)]
        dx, dy = _MOVES[act]

        reward = spec.reward.step_cost
        terminated = False

        if not self.resource.can_move() and (dx, dy) != (0, 0):
            reward += self.resource.config.exhausted_penalty
            terminated = True
        else:
            x, y = self._agent
            nx, ny = x + dx, y + dy
            if (
                0 <= nx < self.width and 0 <= ny < self.height
                and (nx, ny) not in self._obstacles
            ):
                self._agent = (nx, ny)
                if (dx, dy) != (0, 0):
                    self.resource.charge_move()
                self.resource.recharge_if_on(self._agent)
            else:
                reward += spec.reward.invalid_move

            if self._agent == self._goal:
                reward += spec.reward.goal_reached
                terminated = True

        self._steps += 1
        truncated = self._steps >= self.max_steps and not terminated
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        rows = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                cell = (x, y)
                if cell == self._agent:
                    row.append("A")
                elif cell == self._goal:
                    row.append("G")
                elif cell in self.resource.recharge_cells:
                    row.append("R")
                elif cell in self._obstacles:
                    row.append("#")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    def _get_obs(self) -> np.ndarray:
        obs = np.array(
            [
                float(self._agent[0]), float(self._agent[1]),
                float(self._goal[0]), float(self._goal[1]),
                self.resource.obs_component(),
            ],
            dtype=np.float64,
        )
        return obs

    def _get_info(self) -> dict[str, Any]:
        return {
            "steps": self._steps,
            "agent": self._agent,
            "resource_level": self.resource.level,
        }


def build_resource_task_env(spec: EnvironmentSpec,
                            render_mode: str | None = None) -> gym.Env:
    """Compile a resource_task DSL spec into its Gymnasium environment."""
    return ResourceTaskEnv(spec, render_mode=render_mode)
