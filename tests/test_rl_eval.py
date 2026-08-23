"""RL evaluator: criterion logic (deterministic) + smoke-run structure."""

from __future__ import annotations

import math

import pytest

from envforge.compiler.compiler import compile_environment
from envforge.dsl.schema import load_spec
from envforge.rl_eval.metrics import RunMetrics, evaluate_learnability
from envforge.rl_eval.thresholds import default_thresholds, thresholds_from_dict
from envforge.rl_eval.ppo import run_ppo_smoke_test
from envforge.rl_eval.dqn import run_dqn_smoke_test


def easy_spec() -> dict:
    return {
        "version": "1.0",
        "environment_type": "grid_navigation",
        "seed": 1,
        "grid": {"width": 4, "height": 4},
        "agent": {"start_mode": "fixed", "start_position": [0, 0]},
        "objects": {"obstacles": {"count": 0},
                    "goal": {"type": "single_target", "position": [3, 3]}},
        "action_space": {"type": "discrete",
                         "actions": ["up", "down", "left", "right"]},
        "observation": {"encoding": "vector"},
        "reward": {"goal_reached": 10.0, "step_cost": -0.1},
        "termination": {"success_condition": "goal_reached", "max_steps": 50},
    }


def loose_thresholds():
    return thresholds_from_dict({
        "min_return_improvement": 0.0,
        "min_success_improvement": 0.0,
        "min_timesteps": 100,
        "max_timesteps": 100_000,
    })


def make_metrics(**overrides) -> RunMetrics:
    defaults = dict(
        algorithm="PPO", timesteps=15_000,
        baseline_return=-5.0, trained_return=5.0,
        baseline_success_rate=0.0, trained_success_rate=1.0,
        baseline_episode_length=50.0, trained_episode_length=8.0,
        exploit_suspected=False,
    )
    defaults.update(overrides)
    return RunMetrics(**defaults)


class TestCriterion:
    def test_all_conditions_met_passes(self):
        thresholds = thresholds_from_dict({
            "min_return_improvement": 1.0, "min_success_improvement": 0.2,
            "min_timesteps": 15000, "max_timesteps": 30000,
        })
        result = evaluate_learnability(make_metrics(), thresholds)
        assert result.learnable is True
        assert "smoke test" in result.learnability_reason

    def test_insufficient_return_improvement_fails(self):
        thresholds = thresholds_from_dict({
            "min_return_improvement": 20.0, "min_success_improvement": 0.2,
            "min_timesteps": 15000, "max_timesteps": 30000,
        })
        result = evaluate_learnability(make_metrics(), thresholds)
        assert result.learnable is False
        assert "return improvement" in result.learnability_reason

    def test_insufficient_success_improvement_fails(self):
        thresholds = thresholds_from_dict({
            "min_return_improvement": 1.0, "min_success_improvement": 0.5,
            "min_timesteps": 15000, "max_timesteps": 30000,
        })
        result = evaluate_learnability(
            make_metrics(trained_success_rate=0.3), thresholds
        )
        assert result.learnable is False
        assert "success improvement" in result.learnability_reason

    def test_no_success_condition_skips_condition_3(self):
        thresholds = thresholds_from_dict({
            "min_return_improvement": 1.0, "min_success_improvement": 0.5,
            "min_timesteps": 15000, "max_timesteps": 30000,
        })
        result = evaluate_learnability(
            make_metrics(trained_success_rate=0.0), thresholds,
            has_explicit_success=False,
        )
        assert result.learnable is True

    def test_suspected_exploit_blocks_learnable(self):
        thresholds = thresholds_from_dict({
            "min_return_improvement": 1.0, "min_success_improvement": 0.0,
            "min_timesteps": 15000, "max_timesteps": 30000,
        })
        result = evaluate_learnability(
            make_metrics(exploit_suspected=True), thresholds
        )
        assert result.learnable is False
        assert "exploit" in result.learnability_reason

    def test_budget_outside_frozen_range_rejected(self):
        thresholds = thresholds_from_dict({
            "min_return_improvement": 1.0, "min_success_improvement": 0.2,
            "min_timesteps": 15000, "max_timesteps": 30000,
        })
        result = evaluate_learnability(make_metrics(timesteps=8_000), thresholds)
        assert result.learnable is False
        assert "budget" in result.learnability_reason


class TestThresholdLoading:
    def test_frozen_config_loads(self):
        thresholds = default_thresholds()
        assert thresholds.min_return_improvement == 1.0
        assert (thresholds.min_timesteps, thresholds.max_timesteps) == (15000, 30000)


class TestPPOSmoke:
    def test_run_structure_and_finiteness(self):
        env = compile_environment(load_spec(easy_spec()))
        metrics = run_ppo_smoke_test(
            env, timesteps=600, eval_episodes=3, seed=0,
            thresholds=loose_thresholds(), curve_checkpoints=2,
        )
        env.close()
        for value in (metrics.baseline_return, metrics.trained_return,
                      metrics.baseline_success_rate, metrics.trained_success_rate):
            assert math.isfinite(value)
        assert metrics.algorithm == "PPO"
        assert metrics.timesteps == 600
        assert len(metrics.learning_curve) == 2
        assert isinstance(metrics.learnable, bool)
        d = metrics.to_dict()
        assert "learnability_reason" in d


class TestDQNSmoke:
    def test_run_structure(self):
        env = compile_environment(load_spec(easy_spec()))
        metrics = run_dqn_smoke_test(
            env, timesteps=500, eval_episodes=3, seed=0,
            thresholds=loose_thresholds(),
        )
        env.close()
        assert metrics.algorithm == "DQN"
        assert math.isfinite(metrics.trained_return)

    def test_rejects_non_discrete(self):
        class FakeEnv:
            action_space = "continuous"

        with pytest.raises(ValueError):
            run_dqn_smoke_test(FakeEnv(), timesteps=10)  # type: ignore[arg-type]
