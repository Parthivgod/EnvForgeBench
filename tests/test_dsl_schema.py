"""Known-good / known-bad DSL schema coverage (AGENTS.md §3 Testing)."""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from envforge.dsl.schema import load_spec
from envforge.dsl.versions.v1 import EnvironmentSpec


def good_spec_dict() -> dict:
    return {
        "version": "1.0",
        "environment_type": "grid_navigation",
        "seed": 42,
        "grid": {"width": 8, "height": 8},
        "agent": {"start_mode": "fixed", "start_position": [0, 0]},
        "objects": {
            "obstacles": {"count": 5},
            "goal": {"type": "single_target"},
        },
        "action_space": {"type": "discrete", "actions": ["up", "down", "left", "right"]},
        "observation": {"encoding": "vector"},
        "reward": {"goal_reached": 10.0, "step_cost": -0.1},
        "termination": {"success_condition": "goal_reached", "max_steps": 100},
    }


class TestKnownGood:
    def test_valid_spec_loads(self):
        spec = load_spec(good_spec_dict())
        assert isinstance(spec, EnvironmentSpec)
        assert spec.environment_type.value == "grid_navigation"


class TestKnownBad:
    def test_missing_required_field_rejected(self):
        data = good_spec_dict()
        del data["termination"]
        with pytest.raises(ValidationError):
            load_spec(data)

    def test_invalid_action_name_rejected(self):
        data = good_spec_dict()
        data["action_space"]["actions"] = ["up", "jump", "teleport"]
        with pytest.raises(ValidationError):
            load_spec(data)

    @pytest.mark.parametrize("environment_type", ["grid_navigation", "resource_task"])
    def test_interact_rejected_for_unsupported_family(self, environment_type: str):
        data = copy.deepcopy(good_spec_dict())
        data["environment_type"] = environment_type
        data["action_space"]["actions"].append("interact")
        if environment_type == "resource_task":
            data["resource"] = {
                "type": "battery",
                "initial_level": 20,
                "cost_per_move": 1,
            }
        with pytest.raises(ValidationError, match="does not support the 'interact' action"):
            load_spec(data)

    def test_grid_too_small_for_objects_rejected(self):
        data = good_spec_dict()
        data["grid"] = {"width": 2, "height": 2}
        data["objects"]["obstacles"]["count"] = 10
        with pytest.raises(ValidationError):
            load_spec(data)

    def test_raw_code_field_rejected(self):
        data = good_spec_dict()
        data["reward"]["step_cost"] = "exec('boom')"  # type: ignore[assignment]
        with pytest.raises(ValidationError):
            load_spec(data)

    def test_wrong_version_rejected(self):
        data = good_spec_dict()
        data["version"] = "9.9"
        with pytest.raises(ValueError):
            load_spec(data)
