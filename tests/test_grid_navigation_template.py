"""Grid Navigation template: compile, rollout, spaces, determinism (PRD §44)."""

from __future__ import annotations

import numpy as np
import pytest

from envforge.compiler.compiler import compile_environment
from envforge.dsl.schema import load_spec


def nav_spec_dict() -> dict:
    return {
        "version": "1.0",
        "environment_type": "grid_navigation",
        "seed": 7,
        "grid": {"width": 6, "height": 6},
        "agent": {"start_mode": "fixed", "start_position": [0, 0]},
        "objects": {"obstacles": {"count": 4}, "goal": {"type": "single_target"}},
        "action_space": {"type": "discrete", "actions": ["up", "down", "left", "right"]},
        "observation": {"encoding": "vector"},
        "reward": {"goal_reached": 10.0, "step_cost": -0.1},
        "termination": {"success_condition": "goal_reached", "max_steps": 200},
    }


def multi_target_spec_dict() -> dict:
    return {
        "version": "1.0",
        "environment_type": "grid_navigation",
        "seed": 3,
        "grid": {"width": 5, "height": 5},
        "agent": {"start_mode": "random_valid"},
        "objects": {"targets": {"count": 3, "role": "waypoint"}},
        "action_space": {"type": "discrete", "actions": ["up", "down", "left", "right", "wait"]},
        "observation": {"encoding": "vector"},
        "termination": {"success_condition": "all_targets_visited", "max_steps": 150},
    }


@pytest.fixture
def env():
    e = compile_environment(load_spec(nav_spec_dict()), render_mode="ansi")
    yield e
    e.close()


class TestCompilation:
    def test_valid_spec_compiles(self, env):
        assert env.action_space.n == 4
        assert env.observation_space.shape == (4,)


class TestRollout:
    def test_random_rollout_runs(self, env):
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        rng = np.random.default_rng(0)
        for _ in range(300):
            a = int(rng.integers(env.action_space.n))
            obs, reward, terminated, truncated, _ = env.step(a)
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            assert isinstance(terminated, bool) and isinstance(truncated, bool)
            if terminated or truncated:
                obs, _ = env.reset()
        env.close()

    def test_goal_is_reachable_and_terminates(self, env):
        """A BFS-driven greedy rollout must be able to reach the goal."""
        from collections import deque

        obs, _ = env.reset(seed=1)
        goal = (int(obs[2]), int(obs[3]))
        obstacles = env._obstacles
        for _ in range(500):
            # one BFS step toward the goal
            start = env._agent
            q = deque([start])
            prev: dict = {start: None}
            while q:
                cur = q.popleft()
                if cur == goal:
                    break
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nxt = (cur[0] + dx, cur[1] + dy)
                    if (
                        0 <= nxt[0] < env.width and 0 <= nxt[1] < env.height
                        and nxt not in obstacles and nxt not in prev
                    ):
                        prev[nxt] = cur
                        q.append(nxt)
            assert goal in prev, "goal must be reachable from the start cell"
            path = []
            cur = goal
            while prev[cur] is not None:
                path.append(cur)
                cur = prev[cur]
            nxt = path[-1]
            action = {
                (0, -1): 0, (0, 1): 1, (-1, 0): 2, (1, 0): 3
            }[(nxt[0] - start[0], nxt[1] - start[1])]
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated:
                assert reward > 0
                break
        else:
            pytest.fail("greedy BFS rollout never terminated at the goal")


class TestDeterminism:
    def test_same_seed_same_layout(self):
        def build():
            e = compile_environment(load_spec(nav_spec_dict()))
            e.reset(seed=7)
            return e._agent, sorted(e._obstacles), e._goal

        assert build() == build()

    def test_render_produces_grid(self, env):
        env.reset(seed=0)
        text = env.render()
        assert text is not None
        assert len(text.splitlines()) == 6
        assert "A" in text
