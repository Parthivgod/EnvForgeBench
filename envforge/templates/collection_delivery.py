"""Collection & Delivery Gymnasium template (PRD §9.2, §15).

The agent collects package targets (optionally in a fixed order) with the
``interact`` action and delivers everything to a delivery-zone goal. Movement
uses the four directional actions; a fifth ``wait`` is optional. Configured
entirely by typed DSL parameters — never by interpolating untrusted strings.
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
)
from envforge.templates._resource import ResourceTracker

_MOVES: dict[ActionName, tuple[int, int]] = {
    ActionName.UP: (0, -1),
    ActionName.DOWN: (0, 1),
    ActionName.LEFT: (-1, 0),
    ActionName.RIGHT: (1, 0),
    ActionName.WAIT: (0, 0),
}


class CollectionDeliveryEnv(gym.Env):
    """Grid collection & delivery with interact-based pickup and drop-off."""

    metadata: dict[str, Any] = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, spec: EnvironmentSpec, render_mode: str | None = None) -> None:
        super().__init__()
        if spec.environment_type.value != "collection_delivery":
            raise ValueError("CollectionDeliveryEnv requires a collection_delivery spec")
        if spec.objects.targets is None or spec.objects.goal is None:
            raise ValueError("collection_delivery requires targets and a delivery goal")
        self.spec_dsl = spec
        self.render_mode = render_mode
        self._rng = random.Random(spec.seed)

        self.width = spec.grid.width
        self.height = spec.grid.height
        self.max_steps = spec.termination.max_steps
        self.ordered = spec.objects.targets.ordered

        self._move_actions = [a for a in spec.action_space.actions if a in _MOVES]
        if ActionName.INTERACT not in spec.action_space.actions:
            raise ValueError("collection_delivery requires the 'interact' action")
        self._actions = self._move_actions + [ActionName.INTERACT]
        self.action_space = spaces.Discrete(len(self._actions))

        n_targets = spec.objects.targets.count
        dim = 2 + 2 + 1 + 2 * n_targets  # agent, goal, count, per-target state
        if spec.observation.include_resource_level:
            dim += 1
        self._obs_dim = dim
        self.observation_space = spaces.Box(
            -1.0, float(max(self.width, self.height)), shape=(dim,), dtype=np.float64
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

        tconf = spec.objects.targets
        self._targets = take(tconf.count)
        assert spec.objects.goal is not None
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

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)
        self._agent = self._start
        self._collected: set[int] = set()
        self._delivered = False
        self._steps = 0
        if self.resource is not None:
            self.resource.reset()
        return self._get_obs(), self._get_info()

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        spec = self.spec_dsl
        act = self._actions[int(action)]

        reward = spec.reward.step_cost
        terminated = False

        if self.resource is not None and not self.resource.can_move():
            reward += self.resource.config.exhausted_penalty
            terminated = True

        if not terminated:
            if act == ActionName.INTERACT:
                reward += self._interact()
            else:
                dx, dy = _MOVES[act]
                x, y = self._agent
                nx, ny = x + dx, y + dy
                if (
                    0 <= nx < self.width and 0 <= ny < self.height
                    and (nx, ny) not in self._obstacles
                ):
                    self._agent = (nx, ny)
                    if self.resource is not None:
                        self.resource.charge_move()
                        self.resource.recharge_if_on(self._agent)
                else:
                    reward += spec.reward.invalid_move

            if self._delivered:
                reward += spec.reward.successful_delivery
                terminated = True

        self._steps += 1
        truncated = self._steps >= self.max_steps and not terminated
        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def _interact(self) -> float:
        """Pick up a package here, or deliver everything at the goal zone."""
        spec = self.spec_dsl
        for i, target in enumerate(self._targets):
            if self._agent == target and i not in self._collected:
                if self.ordered and i != len(self._collected):
                    break  # out-of-order pickup is a no-op under ordered targets
                self._collected.add(i)
                return spec.reward.target_collected
        if self._agent == self._goal and len(self._collected) == len(self._targets):
            self._delivered = True
            return 0.0  # successful_delivery is granted on the terminating step
        return 0.0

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
                    row.append("D")
                elif any(cell == t for i, t in enumerate(self._targets)
                         if i not in self._collected):
                    row.append("P")
                elif self.resource and cell in self.resource.recharge_cells:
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
        parts: list[float] = [
            float(self._agent[0]), float(self._agent[1]),
            float(self._goal[0]), float(self._goal[1]),
            float(len(self._collected)),
        ]
        for i, t in enumerate(self._targets):
            if i in self._collected:
                parts += [-1.0, -1.0]
            else:
                parts += [float(t[0]), float(t[1])]
        if self.resource is not None:
            parts.append(self.resource.obs_component())
        return np.array(parts, dtype=np.float64)

    def _get_info(self) -> dict[str, Any]:
        return {
            "steps": self._steps,
            "agent": self._agent,
            "collected": sorted(self._collected),
            "delivered": self._delivered,
        }


def build_collection_delivery_env(spec: EnvironmentSpec,
                                  render_mode: str | None = None) -> gym.Env:
    """Compile a collection_delivery DSL spec into its Gymnasium environment."""
    return CollectionDeliveryEnv(spec, render_mode=render_mode)
