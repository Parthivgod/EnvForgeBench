from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "kaggle" / "analyze_results.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("kaggle_analyze_results_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze_results = _load_module()


def _record(task_id: str, *, error: str | None = None) -> dict:
    return {
        "task_id": task_id,
        "method": "structured",
        "model": "provider/model",
        "generation_max_output_tokens": 4096,
        "rl_budget_label": "learnability @ 8k steps (Kaggle budget)",
        "first_pass": {
            "schema_valid": True,
            "execution_valid": True,
            "solvable": True,
        },
        "final": {
            "schema_valid": True,
            "execution_valid": True,
            "solvable": True,
            "learnable": False,
            "constraint_match": 0.75,
        },
        "rl": {"timesteps": 8000},
        "error": error,
    }


def _write_run(tmp_path, records: list[dict]):
    run_dir = tmp_path / "123"
    raw_dir = run_dir / "results" / "raw"
    raw_dir.mkdir(parents=True)
    for index, record in enumerate(records):
        (raw_dir / f"record-{index}.json").write_text(json.dumps(record), encoding="utf-8")
    return run_dir


def test_summarize_run_rejects_adapter_wide_failure(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(analyze_results, "EXPECTED_TASKS", 2)
    records = [_record("one", error="boom"), _record("two", error="boom")]
    for record in records:
        record["first_pass"] = {}
        record["final"] = {}
    run_dir = _write_run(tmp_path, records)

    with pytest.raises(ValueError, match="all 2 records failed before evaluation: boom"):
        analyze_results.summarize_run(
            task_slug="envforge-bench-arm-b",
            task_version=10,
            model_slug="model",
            run_dir=run_dir,
        )


def test_summarize_run_reports_separate_component_metrics(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(analyze_results, "EXPECTED_TASKS", 2)
    second = _record("two")
    second["final"]["execution_valid"] = False
    second["final"]["solvable"] = False
    second["final"]["learnable"] = False
    second["final"]["constraint_match"] = 0.25
    second["rl"] = None
    second["error"] = "model output did not validate"
    run_dir = _write_run(tmp_path, [_record("one"), second])

    row = analyze_results.summarize_run(
        task_slug="envforge-bench-arm-b",
        task_version=10,
        model_slug="model",
        run_dir=run_dir,
    )

    assert row["n"] == 2
    assert row["model_failure_count"] == 1
    assert row["unevaluated_error_count"] == 0
    assert row["schema_valid_rate"] == 1.0
    assert row["execution_success_rate"] == 0.5
    assert row["reachability_pass_rate"] == 0.5
    assert row["fully_gated_rate"] == 0.5
    assert row["ppo_eligible_count"] == 1
    assert row["ppo_evaluated_count"] == 1
    assert row["learnable_rate"] == 0.0
    assert row["mean_constraint_match"] == 0.5


def test_summarize_run_separates_reachability_flag_from_full_gate(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(analyze_results, "EXPECTED_TASKS", 2)
    inconsistent = _record("two")
    inconsistent["final"]["execution_valid"] = False
    inconsistent["rl"] = None
    run_dir = _write_run(tmp_path, [_record("one"), inconsistent])

    row = analyze_results.summarize_run(
        task_slug="envforge-bench-arm-c",
        task_version=3,
        model_slug="model",
        run_dir=run_dir,
    )

    assert row["reachability_pass_count"] == 2
    assert row["reachability_pass_rate"] == 1.0
    assert row["fully_gated_count"] == 1
    assert row["fully_gated_rate"] == 0.5
