"""Collection & Delivery template: compile, spaces, semantics, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from envforge.compiler.compiler import compile_environment
from envforge.dsl.schema import load_spec


def cd_spec_dict() -> dict:
    return {
        "version": "1.0",
        "environment_type": "collection_delivery",
        "seed": 11,
        "grid": {"width": 3, "height": 3},
        "agent": {"start_mode": "fixed", "start_position": [0, 0]},
        "objects": {
            "obstacles": {"count": 0},
            "targets": {"count": 1, "role": "package"},
            "goal": {"type": "delivery_zone"},
        },
        "action_space": {
            "type": "discrete",
            "actions": ["up", "down", "left", "right", "interact"],
        },
        "observation": {"encoding": "vector"},
        "reward": {
            "target_collected": 5.0,
            "successful_delivery": 25.0,
            "step_cost": -0.05,
        },
        "termination": {"success_condition": "all_targets_delivered", "max_steps": 50},
    }


@pytest.fixture
def env():
    e = compile_environment(load_spec(cd_spec_dict()), render_mode="ansi")
    yield e
    e.close()


class TestCompilation:
    def test_valid_spec_compiles(self, env):
        assert env.action_space.n == 5  # 4 moves + interact
        n_targets = 1
        assert env.observation_space.shape == (2 + 2 + 1 + 2 * n_targets,)


class TestSemantics:
    def test_collect_then_deliver_terminates(self, env):
        """Right to the package, interact, right to the zone, interact."""
        obs, _ = env.reset(seed=0)
        # layout: start (0,0), package and zone placed by seed; drive toward
        # them using the observation (positions are observable).
        total = 0.0
        collected_reward_seen = False
        for _ in range(200):
            ax, ay, gx, gy, count = obs[0], obs[1], obs[2], obs[3], obs[4]
            if count < 1:
                # move toward nearest uncollected package, interact when on it
                tx, ty = obs[5], obs[6]
                if (ax, ay) == (tx, ty):
                    obs, r, term, trunc, _ = env.step(4)  # interact
                    total += r
                    collected_reward_seen = True
                    assert r > 0, "pickup must be rewarded"
                    continue
                action = _step_toward(ax, ay, tx, ty)
            else:
                if (ax, ay) == (gx, gy):
                    obs, r, term, trunc, _ = env.step(4)  # deliver
                    total += r
                    assert term, "full delivery must terminate the episode"
                    assert r > 0, "delivery must be rewarded"
                    break
                action = _step_toward(ax, ay, gx, gy)
            obs, r, term, trunc, _ = env.step(action)
            total += r
        else:
            pytest.fail("scripted collect+deliver rollout never terminated")
        assert collected_reward_seen

    def test_interact_on_empty_cell_is_noop(self, env):
        obs, _ = env.reset(seed=0)
        obs, r, term, trunc, info = env.step(4)  # interact at start (no package)
        assert not term and not trunc
        assert info["collected"] == []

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


def _step_toward(ax: float, ay: float, tx: float, ty: float) -> int:
    """Greedy single step toward a target; action ids 0-3 = up,down,left,right."""
    if tx > ax:
        return 3
    if tx < ax:
        return 2
    if ty > ay:
        return 1
    return 0


class TestDeterminism:
    def test_same_seed_same_layout(self):
        def build():
            e = compile_environment(load_spec(cd_spec_dict()))
            e.reset(seed=11)
            return e._agent, sorted(e._obstacles), e._goal, tuple(e._targets)

        assert build() == build()

    def test_render_produces_grid(self, env):
        env.reset(seed=0)
        text = env.render()
        assert text is not None
        assert len(text.splitlines()) == 3
        assert "A" in text
