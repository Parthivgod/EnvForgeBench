"""EnvForge DSL — version 1.0.

Typed Pydantic v2 models describing small, discrete, grid-based RL environments
(PRD §13). Every field is typed and range-checked; there is deliberately **no**
field anywhere in this schema that accepts raw source code, shell commands, import
strings, or arbitrary expressions (PRD §14 "Restricted", AGENTS.md §3).
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DSL_VERSION = "1.0"

MAX_GRID_SIZE = 50
MAX_OBJECT_COUNT = 200
MAX_STEPS_LIMIT = 10_000


class EnvironmentType(str, Enum):
    GRID_NAVIGATION = "grid_navigation"
    COLLECTION_DELIVERY = "collection_delivery"
    RESOURCE_TASK = "resource_task"


class StartMode(str, Enum):
    FIXED = "fixed"
    RANDOM_VALID = "random_valid"


class GoalType(str, Enum):
    SINGLE_TARGET = "single_target"
    MULTI_TARGET = "multi_target"
    DELIVERY_ZONE = "delivery_zone"


class ActionName(str, Enum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    WAIT = "wait"
    INTERACT = "interact"


class ObservationEncoding(str, Enum):
    VECTOR = "vector"
    GRID = "grid"


class SuccessCondition(str, Enum):
    GOAL_REACHED = "goal_reached"
    ALL_TARGETS_VISITED = "all_targets_visited"
    ALL_TARGETS_DELIVERED = "all_targets_delivered"
    TARGETS_COLLECTED = "targets_collected"


class GridConfig(BaseModel):
    """Rectangular grid dimensions."""

    model_config = ConfigDict(extra="forbid")

    width: int = Field(ge=2, le=MAX_GRID_SIZE)
    height: int = Field(ge=2, le=MAX_GRID_SIZE)


class AgentConfig(BaseModel):
    """Agent start configuration."""

    model_config = ConfigDict(extra="forbid")

    start_mode: StartMode = StartMode.FIXED
    start_position: tuple[int, int] | None = None

    @model_validator(mode="after")
    def _require_position_when_fixed(self) -> "AgentConfig":
        if self.start_mode == StartMode.FIXED and self.start_position is None:
            raise ValueError("start_position is required when start_mode is 'fixed'")
        return self


class ObstaclesConfig(BaseModel):
    """Static obstacle cells, placed deterministically from the seed."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=0, le=MAX_OBJECT_COUNT)
    hazard: bool = Field(
        default=False,
        description="If true, obstacle cells terminate the episode with a penalty "
        "instead of blocking movement.",
    )


class TargetsConfig(BaseModel):
    """Collectible / visitable targets."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=1, le=MAX_OBJECT_COUNT)
    role: Literal["package", "waypoint"] = "waypoint"
    ordered: bool = Field(default=False, description="If true, targets must be visited in order.")


class GoalConfig(BaseModel):
    """Task goal object."""

    model_config = ConfigDict(extra="forbid")

    type: GoalType
    position: tuple[int, int] | None = None


class ObjectsConfig(BaseModel):
    """Object layout of the environment."""

    model_config = ConfigDict(extra="forbid")

    obstacles: ObstaclesConfig | None = None
    targets: TargetsConfig | None = None
    goal: GoalConfig | None = None


class ResourceConfig(BaseModel):
    """Optional resource constraint (composable over other families, PRD §14)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["battery", "energy"]
    initial_level: int = Field(ge=1)
    cost_per_move: int = Field(ge=1)
    recharge_cells: int = Field(default=0, ge=0)
    exhausted_penalty: float = Field(default=-10.0)


class ActionSpaceConfig(BaseModel):
    """Discrete action space over a fixed action vocabulary."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["discrete"] = "discrete"
    actions: list[ActionName] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_duplicate_actions(self) -> "ActionSpaceConfig":
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must not contain duplicates")
        return self


class ObservationConfig(BaseModel):
    """Vector observation content flags."""

    model_config = ConfigDict(extra="forbid")

    encoding: Literal[ObservationEncoding.VECTOR, ObservationEncoding.GRID] = (
        ObservationEncoding.VECTOR
    )
    include_agent_position: bool = True
    include_target_state: bool = True
    include_goal_position: bool = True
    include_resource_level: bool = False


class RewardConfig(BaseModel):
    """Numeric reward parameters. All values finite floats; no expressions allowed."""

    model_config = ConfigDict(extra="forbid")

    goal_reached: float = 10.0
    target_collected: float = 5.0
    successful_delivery: float = 25.0
    invalid_move: float = -1.0
    step_cost: float = -0.05
    hazard_penalty: float = -10.0

    @model_validator(mode="after")
    def _finite_rewards(self) -> "RewardConfig":
        for name in (
            "goal_reached",
            "target_collected",
            "successful_delivery",
            "invalid_move",
            "step_cost",
            "hazard_penalty",
        ):
            value = getattr(self, name)
            if value != value or value in (float("inf"), float("-inf")):
                raise ValueError(f"reward field '{name}' must be finite")
        return self


class TerminationConfig(BaseModel):
    """Episode termination and truncation."""

    model_config = ConfigDict(extra="forbid")

    success_condition: SuccessCondition
    max_steps: int = Field(ge=1, le=MAX_STEPS_LIMIT)


class EnvironmentSpec(BaseModel):
    """Root of the EnvForge DSL v1 specification."""

    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0"]
    environment_type: EnvironmentType
    seed: int = Field(ge=0)
    grid: GridConfig
    agent: AgentConfig
    objects: ObjectsConfig
    action_space: ActionSpaceConfig
    observation: ObservationConfig
    reward: RewardConfig = RewardConfig()
    resource: ResourceConfig | None = None
    termination: TerminationConfig

    @model_validator(mode="after")
    def _family_consistency(self) -> "EnvironmentSpec":
        t = self.environment_type
        if (
            t in {EnvironmentType.GRID_NAVIGATION, EnvironmentType.RESOURCE_TASK}
            and ActionName.INTERACT in self.action_space.actions
        ):
            raise ValueError(f"{t.value} does not support the 'interact' action")
        if t == EnvironmentType.COLLECTION_DELIVERY:
            if self.objects.targets is None:
                raise ValueError("collection_delivery requires objects.targets")
            if self.objects.goal is None or self.objects.goal.type != GoalType.DELIVERY_ZONE:
                raise ValueError("collection_delivery requires a delivery_zone goal")
            if ActionName.INTERACT not in self.action_space.actions:
                raise ValueError("collection_delivery requires the 'interact' action")
        if t == EnvironmentType.GRID_NAVIGATION:
            if self.termination.success_condition == SuccessCondition.ALL_TARGETS_VISITED:
                if self.objects.targets is None:
                    raise ValueError(
                        "success_condition 'all_targets_visited' requires objects.targets"
                    )
            elif self.objects.goal is None:
                raise ValueError("grid_navigation requires objects.goal")
        if t == EnvironmentType.RESOURCE_TASK:
            if self.objects.goal is None:
                raise ValueError("resource_task requires objects.goal")
            if self.objects.goal.type != GoalType.SINGLE_TARGET:
                raise ValueError("resource_task requires a single_target goal")
            if self.resource is None:
                raise ValueError("resource_task requires a resource configuration")
            if self.termination.success_condition != SuccessCondition.GOAL_REACHED:
                raise ValueError("resource_task success_condition must be 'goal_reached'")
        if self.resource is not None:
            self.observation.include_resource_level = True
            if self.observation.encoding != ObservationEncoding.VECTOR:
                raise ValueError("resource constraints require vector observations")
        # start position must lie inside the grid when fixed
        if self.agent.start_position is not None:
            x, y = self.agent.start_position
            if not (0 <= x < self.grid.width and 0 <= y < self.grid.height):
                raise ValueError("agent.start_position is outside the grid")
        # objects must fit in the free grid area (minus the start cell)
        occupied = 1  # start cell
        if self.objects.obstacles is not None:
            occupied += self.objects.obstacles.count
        if self.objects.targets is not None:
            occupied += self.objects.targets.count
        if self.objects.goal is not None and self.objects.goal.type != GoalType.MULTI_TARGET:
            if (
                self.objects.targets is None
                or self.termination.success_condition != SuccessCondition.ALL_TARGETS_VISITED
            ):
                occupied += 1
        if occupied > self.grid.width * self.grid.height:
            raise ValueError("grid is too small for the requested object counts")
        return self
