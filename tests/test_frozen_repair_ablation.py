from __future__ import annotations

import importlib.util
import json
import pathlib

from envforge.generation.backends import EchoBackend

MODULE_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "experiments" / "frozen_repair_ablation.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("frozen_repair_ablation_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ablation = _load_module()

GOOD_DSL = {
    "version": "1.0",
    "environment_type": "grid_navigation",
    "seed": 0,
    "grid": {"width": 4, "height": 4},
    "agent": {"start_mode": "fixed", "start_position": [0, 0]},
    "objects": {
        "obstacles": {"count": 0},
        "goal": {"type": "single_target", "position": [3, 3]},
    },
    "action_space": {
        "type": "discrete",
        "actions": ["up", "down", "left", "right"],
    },
    "observation": {"encoding": "vector"},
    "reward": {"goal_reached": 10.0, "step_cost": -0.1},
    "termination": {"success_condition": "goal_reached", "max_steps": 50},
}


def test_validation_snapshot_preserves_stage_codes_and_paths() -> None:
    bad = json.loads(json.dumps(GOOD_DSL))
    del bad["termination"]

    snapshot = ablation.validation_snapshot(ablation.run_full_validation(bad))

    assert snapshot["passed"] is False
    assert snapshot["failure_class"] == "schema"
    assert snapshot["error_codes"] == ["MISSING_FIELD"]
    assert snapshot["failure_ids"] == ["schema:MISSING_FIELD:termination"]


def test_one_trajectory_derives_all_three_repair_conditions() -> None:
    bad = json.loads(json.dumps(GOOD_DSL))
    del bad["termination"]
    reports = ablation.run_full_validation(bad)
    entry = {
        "frozen_input_sha256": "input-hash",
        "source_record_sha256": "source-hash",
        "task_id": "GN-A-001",
        "family": "grid_navigation",
        "difficulty_tier": "A",
        "model": "fake/model",
        "task_prompt": "make a grid",
        "initial_dsl": bad,
        "initial_raw": json.dumps(bad),
        "before_repair": ablation.validation_snapshot(reports),
    }
    backend = EchoBackend([json.dumps(GOOD_DSL)])

    result = ablation.run_ablation_case(entry, backend, require_token_usage=False)

    assert result["conditions"]["no_repair"]["passed"] is False
    assert result["conditions"]["one_repair"]["passed"] is True
    assert result["conditions"]["up_to_three_repairs"]["passed"] is True
    assert result["successful_repair_attempt"] == 1
    assert result["repair_max_tokens"] == 4096
    assert result["attempts"][0]["error_codes_supplied"] == ["MISSING_FIELD"]
    assert result["attempts"][0]["introduced_failure_ids"] == []
    assert len(backend.calls) == 1


def test_run_requires_token_usage_metadata() -> None:
    bad = json.loads(json.dumps(GOOD_DSL))
    del bad["termination"]
    entry = {
        "frozen_input_sha256": "input-hash",
        "source_record_sha256": "source-hash",
        "task_id": "GN-A-001",
        "family": "grid_navigation",
        "difficulty_tier": "A",
        "model": "fake/model",
        "task_prompt": "make a grid",
        "initial_dsl": bad,
        "initial_raw": json.dumps(bad),
        "before_repair": ablation.validation_snapshot(ablation.run_full_validation(bad)),
    }

    try:
        ablation.run_ablation_case(entry, EchoBackend([json.dumps(GOOD_DSL)]))
    except RuntimeError as exc:
        assert "token usage" in str(exc)
    else:
        raise AssertionError("missing token metadata should fail the ablation record")


def test_overall_summary_counts_branch_outcomes(tmp_path: pathlib.Path) -> None:
    model_dir = tmp_path / "fake-model"
    model_dir.mkdir()
    records = [
        {
            "model": "fake/model",
            "failure_class_before_repair": "none",
            "conditions": {
                "no_repair": {"passed": True},
                "one_repair": {"passed": True},
                "up_to_three_repairs": {"passed": True},
            },
            "attempts": [],
            "successful_repair_attempt": None,
        },
        {
            "model": "fake/model",
            "failure_class_before_repair": "schema",
            "conditions": {
                "no_repair": {"passed": False},
                "one_repair": {"passed": True},
                "up_to_three_repairs": {"passed": True},
            },
            "attempts": [
                {
                    "outcome": {"passed": True},
                    "introduced_failure_ids": [],
                    "input_tokens": 100,
                    "output_tokens": 25,
                    "latency_seconds": 1.5,
                }
            ],
            "successful_repair_attempt": 1,
        },
    ]
    for index, record in enumerate(records):
        (model_dir / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")

    row = ablation.summarize_overall(tmp_path)[0]

    assert row["n"] == 2
    assert row["no_repair_success_count"] == 1
    assert row["one_repair_success_count"] == 2
    assert row["three_repair_success_count"] == 2
    assert row["success_on_attempt_1"] == 1
    assert row["mean_input_tokens_per_successful_attempt"] == 100.0
