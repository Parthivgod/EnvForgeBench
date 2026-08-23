"""Resource-Constrained template: compile, battery semantics, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from envforge.compiler.compiler import compile_environment
from envforge.dsl.schema import load_spec


def rt_spec_dict(battery: int = 100, recharge: int = 1) -> dict:
    return {
        "version": "1.0",
        "environment_type": "resource_task",
        "seed": 5,
        "grid": {"width": 4, "height": 4},
        "agent": {"start_mode": "fixed", "start_position": [0, 0]},
        "objects": {"obstacles": {"count": 2}, "goal": {"type": "single_target"}},
        "action_space": {
            "type": "discrete",
            "actions": ["up", "down", "left", "right"],
        },
        "observation": {"encoding": "vector"},
        "reward": {"goal_reached": 10.0, "step_cost": -0.05},
        "resource": {
            "type": "battery",
            "initial_level": battery,
            "cost_per_move": 1,
            "recharge_cells": recharge,
            "exhausted_penalty": -10.0,
        },
        "termination": {"success_condition": "goal_reached", "max_steps": 100},
    }


@pytest.fixture
def env():
    e = compile_environment(load_spec(rt_spec_dict()), render_mode="ansi")
    yield e
    e.close()


class TestCompilation:
    def test_valid_spec_compiles(self, env):
        assert env.action_space.n == 4
        assert env.observation_space.shape == (5,)


class TestBatterySemantics:
    def test_level_decreases_and_terminates_on_exhaustion(self):
        spec = load_spec(rt_spec_dict(battery=2, recharge=0))
        env = compile_environment(spec)
        obs, _ = env.reset(seed=0)
        assert obs[4] == 2.0
        obs, r, term, trunc, _ = env.step(3)  # right
        assert obs[4] == 1.0
        obs, r, term, trunc, _ = env.step(3)  # right
        assert obs[4] == 0.0
        obs, r, term, trunc, info = env.step(3)  # no battery left for this move
        assert term, "exhaustion must terminate"
        assert r < -5.0, "exhaustion must apply the configured penalty"
        env.close()

    def test_recharge_restores_level_after_reset(self):
        """Tracker-level recharge semantics, exercised deterministically."""
        from envforge.templates._resource import ResourceTracker
        from envforge.dsl.versions.v1 import ResourceConfig

        tracker = ResourceTracker(
            ResourceConfig(
                type="battery", initial_level=50, cost_per_move=1, recharge_cells=0
            ),
            recharge_cells={(2, 2)},
        )
        for _ in range(10):
            tracker.charge_move()
        assert tracker.level == 40
        assert tracker.recharge_if_on((2, 2)) is True
        assert tracker.level == 50
        assert tracker.recharge_if_on((0, 0)) is False

    def test_exhaustion_state_transitions(self):
        from envforge.templates._resource import ResourceTracker
        from envforge.dsl.versions.v1 import ResourceConfig

        tracker = ResourceTracker(
            ResourceConfig(
                type="energy", initial_level=3, cost_per_move=2, recharge_cells=0
            ),
            recharge_cells=set(),
        )
        assert tracker.can_move() is True
        tracker.charge_move()
        assert tracker.level == 1
        assert tracker.exhausted is True  # 1 < cost 2
        assert tracker.can_move() is False

    def test_random_rollout_runs(self, env):
        obs, _ = env.reset(seed=0)
        rng = np.random.default_rng(0)
        for _ in range(300):
            obs, r, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
            assert env.observation_space.contains(obs)
            assert np.isfinite(r)
            if term or trunc:
                obs, _ = env.reset()
        env.close()


class TestDeterminism:
    def test_same_seed_same_layout(self):
        def build():
            e = compile_environment(load_spec(rt_spec_dict()))
            e.reset(seed=5)
            return (e._agent, sorted(e._obstacles), e._goal,
                    sorted(e.resource.recharge_cells), e.resource.level)

        assert build() == build()

    def test_render_produces_grid(self, env):
        env.reset(seed=0)
        text = env.render()
        assert text is not None
        assert len(text.splitlines()) == 4


class TestResourceOverlayOnNavigation:
    def test_grid_navigation_accepts_resource_block(self):
        data = {
            "version": "1.0",
            "environment_type": "grid_navigation",
            "seed": 9,
            "grid": {"width": 5, "height": 5},
            "agent": {"start_mode": "fixed", "start_position": [0, 0]},
            "objects": {"obstacles": {"count": 2}, "goal": {"type": "single_target"}},
            "action_space": {
                "type": "discrete",
                "actions": ["up", "down", "left", "right"],
            },
            "observation": {"encoding": "vector"},
            "reward": {"goal_reached": 10.0},
            "resource": {
                "type": "energy",
                "initial_level": 10,
                "cost_per_move": 1,
                "recharge_cells": 1,
            },
            "termination": {"success_condition": "goal_reached", "max_steps": 100},
        }
        env = compile_environment(load_spec(data))
        obs, _ = env.reset(seed=0)
        assert env.observation_space.shape == (5,)  # agent, goal, level
        assert obs[4] == 10.0
        env.step(3)
        assert env.resource.level == 9
        env.close()
