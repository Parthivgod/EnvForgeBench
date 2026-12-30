from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib

import pytest

from envforge.rl_eval.metrics import RunMetrics

MODULE_PATH = pathlib.Path(__file__).resolve().parents[1] / "experiments" / "five_seed_reeval.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("five_seed_reeval_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reeval = _load_module()


def _metrics(seed: int, learnable: bool) -> dict:
    return {
        "algorithm": "PPO",
        "timesteps": 8000,
        "baseline_return": 0.0,
        "trained_return": float(seed),
        "baseline_success_rate": 0.0,
        "trained_success_rate": seed / 10,
        "return_improvement": float(seed),
        "success_improvement": seed / 10,
        "learning_curve": [],
        "learnable": learnable,
        "learnability_reason": "test",
        "exploit_suspected": False,
    }


def _seed_record(seed: int, learnable: bool) -> dict:
    return {
        "task_id": "GN-A-001",
        "family": "grid_navigation",
        "difficulty_tier": "A",
        "method": "structured",
        "model": "fake/model",
        "environment_sha256": "env-hash",
        "rl_seed": seed,
        "metrics": _metrics(seed, learnable),
    }


def test_environment_summary_reports_seed_sensitivity_and_descriptives() -> None:
    records = [_seed_record(seed, seed in {3, 4}) for seed in range(5)]

    row = reeval.summarize_environment(records)

    assert row["n_seeds"] == 5
    assert row["return_improvement_mean"] == 2.0
    assert row["return_improvement_std"] == pytest.approx(1.5811388300841898)
    assert row["return_improvement_min"] == 0.0
    assert row["return_improvement_max"] == 4.0
    assert row["success_improvement_mean"] == pytest.approx(0.2)
    assert row["learnable_seed_fraction"] == 0.4
    assert row["seed_sensitivity"] == "seed_sensitive"


def test_environment_summary_classifies_stable_outcomes() -> None:
    never = reeval.summarize_environment([_seed_record(seed, False) for seed in range(5)])
    always = reeval.summarize_environment([_seed_record(seed, True) for seed in range(5)])

    assert never["seed_sensitivity"] == "stable_not_learnable"
    assert always["seed_sensitivity"] == "stable_learnable"


def test_evaluate_source_reuses_seed_zero_and_runs_four_new_seeds(tmp_path, monkeypatch) -> None:
    class FakeEnv:
        def close(self) -> None:
            pass

    monkeypatch.setattr(reeval, "_make_environment", lambda record: FakeEnv())
    calls: list[int] = []

    def fake_runner(env, *, timesteps, seed, thresholds):
        calls.append(seed)
        return RunMetrics(
            algorithm="PPO",
            timesteps=timesteps,
            baseline_return=0.0,
            trained_return=float(seed),
            baseline_success_rate=0.0,
            trained_success_rate=0.0,
            baseline_episode_length=10.0,
            trained_episode_length=10.0,
            learnable=False,
        )

    source = {
        "source_path": reeval.REPO_ROOT / "source.json",
        "source_record_sha256": "source-hash",
        "environment_sha256": "env-hash",
        "record": {
            "task_id": "GN-A-001",
            "family": "grid_navigation",
            "difficulty_tier": "A",
            "method": "structured",
            "model": "fake/model",
            "rl_thresholds": {
                "min_return_improvement": 1.0,
                "min_success_improvement": 0.2,
                "min_timesteps": 8000,
                "max_timesteps": 8000,
            },
            "rl": _metrics(0, False),
        },
    }

    written = reeval.evaluate_source(source, tmp_path, reuse_seed_zero=True, ppo_runner=fake_runner)

    assert written == 5
    assert calls == [1, 2, 3, 4]
    assert len(list(tmp_path.glob("*/*/*/seed-*.json"))) == 5


def test_select_model_sources_restricts_batch_and_rejects_unknown_model() -> None:
    sources = [
        {"record": {"model": "model/a"}},
        {"record": {"model": "model/b"}},
        {"record": {"model": "model/a"}},
    ]

    selected = reeval.select_model_sources(sources, "model/a")

    assert len(selected) == 2
    assert all(source["record"]["model"] == "model/a" for source in selected)
    with pytest.raises(ValueError, match="unknown model"):
        reeval.select_model_sources(sources, "model/c")


def test_load_source_manifest_verifies_hashes_and_identity(tmp_path: pathlib.Path) -> None:
    record = {
        "task_id": "GN-A-001",
        "method": "structured",
        "model": "fake/model",
        "final_dsl": {"version": "1.0"},
    }
    source_path = tmp_path / "sources" / "record.json"
    source_path.parent.mkdir()
    source_path.write_text(json.dumps(record), encoding="utf-8")
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    environment_hash = reeval._artifact_hash(record)
    manifest_path = tmp_path / "source_manifest.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "source_record": "results/source.json",
                "staged_record": "sources/record.json",
                "source_record_sha256": source_hash,
                "environment_sha256": environment_hash,
                "task_id": "GN-A-001",
                "method": "structured",
                "model": "fake/model",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    source = reeval.load_source_manifest(manifest_path)[0]

    assert source["source_record"] == "results/source.json"
    assert source["source_record_sha256"] == source_hash
    assert source["environment_sha256"] == environment_hash


def test_stress_summary_uses_fixed_prompt_denominator(tmp_path: pathlib.Path) -> None:
    model = "fake/model"
    model_slug = reeval._safe_slug(model)
    for task_id, learnable_seeds in (("GN-A-001", set(range(5))), ("GN-A-002", {0})):
        task_root = tmp_path / "structured" / model_slug / task_id
        task_root.mkdir(parents=True)
        for seed in range(5):
            record = _seed_record(seed, seed in learnable_seeds)
            record["task_id"] = task_id
            (task_root / f"seed-{seed}.json").write_text(
                json.dumps(record), encoding="utf-8"
            )

    rows = reeval.summarize_stress_test(
        [{"task_id": "GN-A-001"}, {"task_id": "GN-A-002"}],
        [
            {
                "method": "structured",
                "model": model,
                "n_environments": 2,
                "stable_learnable": 1,
                "stable_not_learnable": 0,
                "seed_sensitive": 1,
                "seed_sensitive_rate": 0.5,
            }
        ],
        tmp_path,
    )

    assert rows[0]["gated_environment_rate"] == 2 / 120
    assert rows[0]["seed_zero_learnable_count"] == 2
    assert rows[0]["five_seed_learnable_outcome_count"] == 6
    assert rows[0]["five_seed_learnable_rate_all_prompts"] == 6 / 600
