"""Shared resource-constraint mechanics (PRD §9.3, §14 "Composable").

A ``ResourceTracker`` is mixed into any template when the DSL carries a
``resource`` block: battery/energy level, per-move cost, recharge cells, and
exhaustion termination. This keeps resource constraints composable over
navigation and collection tasks without a separate code path.
"""

from __future__ import annotations

from envforge.dsl.versions.v1 import ResourceConfig


class ResourceTracker:
    """Tracks a finite resource consumed by movement and refilled at cells.

    Semantics (frozen for DSL v1):
    - ``cost_per_move`` is charged only when the agent actually moves (blocked
      or out-of-bounds moves cost no resource).
    - entering a recharge cell resets the level to ``initial_level``.
    - the episode terminates with ``exhausted_penalty`` when the remaining
      level is below the cost of the next move.
    """

    def __init__(self, config: ResourceConfig, recharge_cells: set[tuple[int, int]]):
        self.config = config
        self.initial_level = config.initial_level
        self.cost = config.cost_per_move
        self.recharge_cells = recharge_cells
        self.level = config.initial_level

    def reset(self) -> None:
        self.level = self.initial_level

    def can_move(self) -> bool:
        return self.level >= self.cost

    def charge_move(self) -> None:
        self.level = max(0, self.level - self.cost)

    def recharge_if_on(self, cell: tuple[int, int]) -> bool:
        if cell in self.recharge_cells:
            self.level = self.initial_level
            return True
        return False

    @property
    def exhausted(self) -> bool:
        return not self.can_move()

    def obs_component(self) -> float:
        return float(self.level)
