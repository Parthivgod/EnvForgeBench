"""Benchmark runner end-to-end with a mock backend (PRD §44: 'a mock
generator can complete an end-to-end benchmark item; raw results contain
all required fields')."""

from __future__ import annotations

import json

from benchmark.runner import load_benchmark, run_one, save_record
from envforge.generation.backends import EchoBackend

GOOD_DSL = {
    "version": "1.0", "environment_type": "grid_navigation", "seed": 0,
    "grid": {"width": 5, "height": 5},
    "agent": {"start_mode": "fixed", "start_position": [0, 0]},
    "objects": {"obstacles": {"count": 2},
                "goal": {"type": "single_target", "position": [4, 4]}},
    "action_space": {"type": "discrete",
                     "actions": ["up", "down", "left", "right"]},
    "observation": {"encoding": "vector"},
    "reward": {"goal_reached": 10.0, "step_cost": -0.1},
    "termination": {"success_condition": "goal_reached", "max_steps": 100},
}


def test_mock_generator_completes_end_to_end(tmp_path):
    import pathlib

    bench_dir = pathlib.Path(__file__).resolve().parents[1] / "benchmark" / "v1"
    prompts, annotations = load_benchmark(bench_dir)
    task = next(p for p in prompts if p["id"] == "GN-A-001")
    annotation = annotations["GN-A-001"]

    backend = EchoBackend([json.dumps(GOOD_DSL)])
    record = run_one(backend, "structured", task, annotation,
                     timesteps=15_000, seed=0)

    required = {"benchmark_version", "task_id", "method", "model",
                "generation_seed", "first_pass", "repairs", "final", "rl",
                "failure_labels", "timing"}
    missing = required - set(record)
    assert not missing, f"record missing fields: {missing}"
    assert record["final"]["schema_valid"] is True
    assert record["final"]["execution_valid"] is True
    assert record["final"]["solvable"] is True
    assert isinstance(record["rl"]["learnable"], bool)
    assert record["rl"]["timesteps"] == 15_000

    path = save_record(tmp_path, record)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["task_id"] == "GN-A-001"


def test_mock_invalid_generation_is_kept_as_data(tmp_path):
    import pathlib

    bench_dir = pathlib.Path(__file__).resolve().parents[1] / "benchmark" / "v1"
    prompts, annotations = load_benchmark(bench_dir)
    task = prompts[0]
    backend = EchoBackend(["I cannot answer that"])  # no JSON
    record = run_one(backend, "structured", task, annotations[task["id"]],
                     timesteps=15_000, seed=0)
    assert record["first_pass"]["schema_valid"] is False
    assert record["error"] == "no JSON object in response"
    assert "F1_SCHEMA_SYNTAX" in record["failure_labels"]
