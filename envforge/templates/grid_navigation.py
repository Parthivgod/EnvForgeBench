"""Grid Navigation Gymnasium template (PRD §9.1, §15).

A pre-written environment class *configured* by typed DSL parameters — never by
interpolating untrusted strings into executable source (AGENTS.md §3).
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
    GoalType,
    StartMode,
    SuccessCondition,
)
from envforge.templates._resource import ResourceTracker

_MOVES: dict[ActionName, tuple[int, int]] = {
    ActionName.UP: (0, -1),
    ActionName.DOWN: (0, 1),
    ActionName.LEFT: (-1, 0),
    ActionName.RIGHT: (1, 0),
    ActionName.WAIT: (0, 0),
}


class GridNavigationEnv(gym.Env):
    """Grid navigation with optional obstacles, hazards, and multi-target visits.

    The agent moves on a ``width x height`` grid (origin top-left). An action that
    would leave the grid or enter a blocking obstacle keeps the agent in place and
    yields the ``invalid_move`` penalty. Hazards terminate the episode with a penalty
    if enabled. The episode truncates at ``max_steps``.
    """

    metadata: dict[str, Any] = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, spec: EnvironmentSpec, render_mode: str | None = None) -> None:
        super().__init__()
        if spec.environment_type.value != "grid_navigation":
            raise ValueError("GridNavigationEnv requires a grid_navigation spec")
        self.spec_dsl = spec
        self.render_mode = render_mode
        self._rng = random.Random(spec.seed)

        self.width = spec.grid.width
        self.height = spec.grid.height
        self.max_steps = spec.termination.max_steps

        self._actions = [a for a in spec.action_space.actions if a in _MOVES]
        if len(self._actions) != len(spec.action_space.actions):
            raise ValueError(
                "grid_navigation does not support the 'interact' action"
            )
        self.action_space = spaces.Discrete(len(self._actions))

        obs = spec.observation
        dim = 0
        if obs.include_agent_position:
            dim += 2
        if obs.include_goal_position:
            dim += 2
        if obs.include_target_state and spec.objects.targets is not None:
            dim += 1 + 2 * spec.objects.targets.count
        if obs.include_resource_level:
            dim += 1
        if dim == 0:
            raise ValueError("observation encodes no information; enable at least one flag")
        self._obs_dim = dim
        obs_high = float(max(self.width, self.height))
        if spec.resource is not None:
            obs_high = float(max(obs_high, spec.resource.initial_level))
        self.observation_space = spaces.Box(-1.0, obs_high,
                                            shape=(dim,), dtype=np.float64)

        self._layout_rng = random.Random(spec.seed)
        self._build_layout()

    # -- deterministic layout generation -------------------------------------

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
        self._hazards = bool(spec.objects.obstacles and spec.objects.obstacles.hazard)

        self._goal: tuple[int, int] | None = None
        self._targets: list[tuple[int, int]] = []
        if spec.termination.success_condition == SuccessCondition.ALL_TARGETS_VISITED:
            tconf = spec.objects.targets
            assert tconf is not None
            self._targets = take(tconf.count)
        elif spec.objects.goal is not None:
            if spec.objects.goal.position is not None:
                self._goal = spec.objects.goal.position
                occupied.add(self._goal)
            else:
                self._goal = take(1)[0]

        recharge: set[tuple[int, int]] = set()
        if spec.resource is not None and spec.resource.recharge_cells > 0:
            recharge = set(take(spec.resource.recharge_cells))
        self.resource = (
            ResourceTracker(spec.resource, recharge) if spec.resource else None
        )

    # -- gym API ---------------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)
        self._agent = self._start
        self._visited: set[int] = set()
        self._steps = 0
        if self.resource is not None:
            self.resource.reset()
        return self._get_obs(), self._get_info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        spec = self.spec_dsl
        act = self._actions[int(action)]
        dx, dy = _MOVES[act]
        x, y = self._agent
        nx, ny = x + dx, y + dy
        blocking = set() if self._hazards else self._obstacles
        valid = 0 <= nx < self.width and 0 <= ny < self.height and (nx, ny) not in blocking

        reward = spec.reward.step_cost
        terminated = False
        if self.resource is not None and not self.resource.can_move():
            reward += self.resource.config.exhausted_penalty
            terminated = True
        elif valid:
            self._agent = (nx, ny)
            if self.resource is not None:
                if act != ActionName.WAIT:
                    self.resource.charge_move()
                self.resource.recharge_if_on(self._agent)
        else:
            reward += spec.reward.invalid_move

        if self._hazards and self._agent in self._obstacles:
            reward += spec.reward.hazard_penalty
            terminated = True

        if not terminated:
            if self._goal is not None and self._agent == self._goal:
                reward += spec.reward.goal_reached
                terminated = True
            for i, t in enumerate(self._targets):
                if self._agent == t and i not in self._visited:
                    self._visited.add(i)
                    reward += spec.reward.target_collected
                    if len(self._visited) == len(self._targets):
                        reward += spec.reward.goal_reached
                        terminated = True
                    break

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
                elif self._goal is not None and cell == self._goal:
                    row.append("G")
                elif any(cell == t for i, t in enumerate(self._targets) if i not in self._visited):
                    row.append("T")
                elif cell in self._obstacles:
                    row.append("H" if self._hazards else "#")
                else:
                    row.append(".")
            rows.append(" ".join(row))
        return "\n".join(rows)

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    # -- helpers ---------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        spec = self.spec_dsl
        obs = spec.observation
        parts: list[float] = []
        if obs.include_agent_position:
            parts += [float(self._agent[0]), float(self._agent[1])]
        if obs.include_goal_position:
            g = self._goal if self._goal is not None else (
                self._targets[-1] if self._targets else self._start
            )
            parts += [float(g[0]), float(g[1])]
        if obs.include_target_state and self._targets:
            parts.append(float(len(self._visited)))
            for i, t in enumerate(self._targets):
                visited = i in self._visited
                parts += [float(t[0]) if not visited else -1.0,
                          float(t[1]) if not visited else -1.0]
        if obs.include_resource_level:
            parts.append(
                self.resource.obs_component() if self.resource is not None else 0.0
            )
        out = np.array(parts, dtype=np.float64)
        assert self.observation_space.contains(out)
        return out

    def _get_info(self) -> dict[str, Any]:
        return {
            "steps": self._steps,
            "agent": self._agent,
            "visited_targets": sorted(self._visited),
        }
