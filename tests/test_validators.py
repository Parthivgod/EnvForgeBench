"""Validator coverage: known-good / known-bad for every validator (AGENTS.md §3)."""

from __future__ import annotations

import pytest

from envforge.compiler.compiler import compile_environment
from envforge.dsl.schema import load_spec
from envforge.validators.execution import validate_execution
from envforge.validators.reachability import validate_reachability
from envforge.validators.reward import validate_reward
from envforge.validators.schema import validate_schema
from envforge.validators.termination import validate_termination


def good_spec_dict() -> dict:
    return {
        "version": "1.0",
        "environment_type": "grid_navigation",
        "seed": 42,
        "grid": {"width": 6, "height": 6},
        "agent": {"start_mode": "fixed", "start_position": [0, 0]},
        "objects": {"obstacles": {"count": 3}, "goal": {"type": "single_target"}},
        "action_space": {"type": "discrete",
                         "actions": ["up", "down", "left", "right"]},
        "observation": {"encoding": "vector"},
        "reward": {"goal_reached": 10.0, "step_cost": -0.1},
        "termination": {"success_condition": "goal_reached", "max_steps": 100},
    }


class TestSchemaValidator:
    def test_known_good_passes(self):
        spec, report = validate_schema(good_spec_dict())
        assert report.passed and spec is not None

    def test_missing_required_field(self):
        data = good_spec_dict()
        del data["termination"]
        spec, report = validate_schema(data)
        assert not report.passed and spec is None
        assert any(e.code == "MISSING_FIELD" for e in report.errors)

    def test_forbidden_extra_field(self):
        data = good_spec_dict()
        data["surprise"] = True
        _, report = validate_schema(data)
        assert any(e.code == "FORBIDDEN_FIELD" for e in report.errors)

    def test_wrong_version(self):
        data = good_spec_dict()
        data["version"] = "2.0"
        _, report = validate_schema(data)
        assert any(e.code == "UNSUPPORTED_VERSION" for e in report.errors)

    def test_invalid_action_name(self):
        data = good_spec_dict()
        data["action_space"]["actions"] = ["up", "jump"]
        _, report = validate_schema(data)
        assert any(e.code == "INVALID_VALUE" for e in report.errors)


class TestExecutionValidator:
    def test_known_good_env_passes(self):
        env = compile_environment(load_spec(good_spec_dict()))
        report = validate_execution(env, rollout_steps=200, seed=0)
        env.close()
        assert report.passed, [e.message for e in report.errors]

    def test_reproducibility_detects_nondeterminism(self):
        """An env whose reset ignores the seed must be flagged."""
        env = compile_environment(load_spec(good_spec_dict()))
        original_reset = env.reset
        calls = {"n": 0}

        def bad_reset(*args, **kwargs):
            obs, info = original_reset(*args, **kwargs)
            calls["n"] += 1
            if calls["n"] > 1:  # second reset returns a perturbed obs
                import numpy as np

                perturbed = obs.copy()
                perturbed[0] = (perturbed[0] + calls["n"]) % env.width
                return perturbed, info
            return obs, info

        env.reset = bad_reset
        report = validate_execution(env, rollout_steps=10, seed=0)
        env.close()
        assert any(e.code == "NOT_REPRODUCIBLE" for e in report.errors)


class TestReachabilityValidator:
    def test_known_good_env_passes(self):
        env = compile_environment(load_spec(good_spec_dict()))
        report = validate_reachability(env)
        env.close()
        assert report.passed, [e.message for e in report.errors]
        assert report.info["goal_distance"] is not None

    def test_walled_goal_fails(self):
        data = good_spec_dict()
        data["objects"]["goal"] = {"type": "single_target", "position": [5, 5]}
        data["objects"]["obstacles"] = {"count": 0}
        spec = load_spec(data)
        env = compile_environment(spec)
        # wall the corner goal off deterministically (in-bounds neighbors only)
        env._obstacles = {(4, 5), (5, 4)}
        report = validate_reachability(env)
        env.close()
        assert not report.passed
        assert any(e.code == "UNREACHABLE_GOAL" for e in report.errors)

    def test_unreachable_target_fails(self):
        data = good_spec_dict()
        data["objects"]["obstacles"] = {"count": 0}
        data["objects"]["goal"] = {"type": "multi_target"}
        data["objects"]["targets"] = {"count": 1}
        data["termination"] = {
            "success_condition": "all_targets_visited", "max_steps": 50,
        }
        spec = load_spec(data)
        env = compile_environment(spec)
        gx, gy = env._targets[0]
        env._obstacles = {
            (nx, ny)
            for nx, ny in ((gx - 1, gy), (gx + 1, gy), (gx, gy - 1), (gx, gy + 1))
            if 0 <= nx < env.width and 0 <= ny < env.height
        }
        report = validate_reachability(env)
        env.close()
        assert any(e.code == "UNREACHABLE_TARGET" for e in report.errors)

    def test_infeasible_resource_budget_fails(self):
        data = {
            "version": "1.0",
            "environment_type": "resource_task",
            "seed": 3,
            "grid": {"width": 5, "height": 5},
            "agent": {"start_mode": "fixed", "start_position": [0, 0]},
            "objects": {"obstacles": {"count": 1},
                        "goal": {"type": "single_target", "position": [4, 4]}},
            "action_space": {"type": "discrete",
                             "actions": ["up", "down", "left", "right"]},
            "observation": {"encoding": "vector"},
            "reward": {"goal_reached": 10.0, "step_cost": -0.1},
            "resource": {"type": "battery", "initial_level": 2,
                         "cost_per_move": 1, "recharge_cells": 0},
            "termination": {"success_condition": "goal_reached", "max_steps": 100},
        }
        env = compile_environment(load_spec(data))
        report = validate_reachability(env)
        env.close()
        assert any(e.code == "INFEASIBLE_RESOURCE_BUDGET" for e in report.errors)

    def test_feasible_with_recharge_passes(self):
        data = {
            "version": "1.0",
            "environment_type": "resource_task",
            "seed": 3,
            "grid": {"width": 5, "height": 5},
            "agent": {"start_mode": "fixed", "start_position": [0, 0]},
            "objects": {"obstacles": {"count": 0},
                        "goal": {"type": "single_target", "position": [4, 4]}},
            "action_space": {"type": "discrete",
                             "actions": ["up", "down", "left", "right"]},
            "observation": {"encoding": "vector"},
            "reward": {"goal_reached": 10.0, "step_cost": -0.1},
            "resource": {"type": "battery", "initial_level": 2,
                         "cost_per_move": 1, "recharge_cells": 1},
            "termination": {"success_condition": "goal_reached", "max_steps": 200},
        }
        env = compile_environment(load_spec(data))
        # battery 2 only crosses 2 cells between recharges; place a chain of
        # recharge cells along a feasible path to the corner goal.
        env.resource.recharge_cells = {(2, 0), (4, 0), (4, 2)}
        report = validate_reachability(env)
        env.close()
        assert report.info.get("resource_feasible", False), (
            "a recharge chain along the path must make the task feasible"
        )


class TestTerminationValidator:
    def test_known_good_env_passes(self):
        spec = load_spec(good_spec_dict())
        env = compile_environment(spec)
        report = validate_termination(spec, env)
        env.close()
        assert report.passed, [e.message for e in report.errors]

    def test_impossible_condition_detected_statically(self):
        data = good_spec_dict()
        data["objects"]["goal"] = None
        data["termination"]["success_condition"] = "goal_reached"
        spec, report = validate_schema(data)
        assert not report.passed  # schema itself rejects this combination

    def test_unbounded_episode_detected(self):
        spec = load_spec(good_spec_dict())
        env = compile_environment(spec)
        original_step = env.step

        def never_ending_step(action):
            obs, r, _, _, info = original_step(action)
            return obs, r, False, False, info

        env.step = never_ending_step
        report = validate_termination(spec, env)
        env.close()
        assert any(e.code == "UNBOUNDED_EPISODE" for e in report.errors)


class TestRewardValidator:
    def test_known_good_spec_has_no_warnings(self):
        spec = load_spec(good_spec_dict())
        report = validate_reward(spec, goal_distance=8)
        assert report.passed
        assert report.warnings == []

    def test_positive_step_reward_flags_loop_risk(self):
        data = good_spec_dict()
        data["reward"] = {"goal_reached": 10.0, "step_cost": 0.2}
        spec = load_spec(data)
        report = validate_reward(spec)
        codes = {w.code for w in report.warnings}
        assert "R3_POSITIVE_LOOP_RISK" in codes
        assert "R4_GOAL_AVOIDANCE_INCENTIVE" in codes

    def test_excessive_step_penalty_flagged(self):
        data = good_spec_dict()
        data["reward"] = {"goal_reached": 5.0, "step_cost": -2.0,
                          "successful_delivery": 0.0, "target_collected": 0.0}
        spec = load_spec(data)
        report = validate_reward(spec, goal_distance=8)
        assert any(w.code == "R5_EXCESSIVE_STEP_PENALTY" for w in report.warnings)

    def test_sparse_reward_flagged_as_characteristic(self):
        data = good_spec_dict()
        data["reward"] = {"goal_reached": 10.0, "step_cost": 0.0,
                          "invalid_move": 0.0, "hazard_penalty": 0.0}
        spec = load_spec(data)
        report = validate_reward(spec)
        assert any(w.code == "R6_SPARSE_REWARD" for w in report.warnings)
        assert report.info["heuristic"] is True  # must stay labeled heuristic

    def test_zero_reward_flags_constant(self):
        data = good_spec_dict()
        data["reward"] = {"goal_reached": 0.0, "step_cost": 0.0,
                          "invalid_move": 0.0, "hazard_penalty": 0.0,
                          "target_collected": 0.0, "successful_delivery": 0.0}
        spec = load_spec(data)
        report = validate_reward(spec)
        assert any(w.code == "R1_CONSTANT_REWARD" for w in report.warnings)
