"""Benchmark v1 integrity: counts, distribution, uniqueness (PRD §11)."""

from __future__ import annotations

import json
import pathlib

import pytest

BENCH_DIR = pathlib.Path(__file__).resolve().parents[1] / "benchmark" / "v1"


def load_jsonl(name: str) -> list[dict]:
    lines = (BENCH_DIR / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module")
def prompts() -> list[dict]:
    return load_jsonl("prompts.jsonl")


@pytest.fixture(scope="module")
def annotations() -> list[dict]:
    return load_jsonl("annotations.jsonl")


def test_120_prompts_exist(prompts):
    assert len(prompts) == 120


def test_ids_unique_and_paired(prompts, annotations):
    p_ids = [p["id"] for p in prompts]
    a_ids = [a["id"] for a in annotations]
    assert len(set(p_ids)) == 120
    assert set(p_ids) == set(a_ids)


def test_distribution_matches_prd_table(prompts):
    """PRD §11: 3 families x 4 tiers x 10 prompts each."""
    from collections import Counter

    counts = Counter((p["family"], p["difficulty_tier"]) for p in prompts)
    families = {"grid_navigation", "collection_delivery", "resource_task"}
    assert set(f for f, _ in counts) == families
    for family in families:
        for tier in "ABCD":
            assert counts[(family, tier)] == 10, (
                f"{family}/{tier}: {counts[(family, tier)]} != 10"
            )


def test_prompt_text_nontrivial(prompts):
    for p in prompts:
        assert len(p["prompt"]) > 40, f"{p['id']} prompt suspiciously short"
        assert p["prompt"].endswith("."), f"{p['id']} not a complete sentence"


def test_annotations_have_deterministic_constraints(annotations):
    required_keys = {
        "grid", "min_obstacles", "exact_obstacles", "min_targets",
        "exact_targets", "delivery_goal", "resource_required",
        "recharge_required", "hazard_cells", "ordered_targets",
        "step_efficiency_incentive", "max_steps_at_most", "requires_interact",
    }
    for a in annotations:
        c = a["required_constraints"]
        missing = required_keys - set(c)
        assert not missing, f"{a['id']} missing constraint keys {missing}"
        assert c["grid"]["min_side"] <= c["grid"]["max_side"]


def test_family_specific_constraint_sanity(annotations):
    for a in annotations:
        c = a["required_constraints"]
        if a["family"] == "collection_delivery":
            assert c["delivery_goal"] is True
            assert c["requires_interact"] is True
        if a["family"] == "resource_task":
            assert c["resource_required"] is True
        if a["family"] == "grid_navigation":
            assert not c["delivery_goal"]
            assert not c["resource_required"]


def test_frozen_config_loads_and_is_pinned():
    from envforge.rl_eval.thresholds import default_thresholds

    t = default_thresholds()
    assert (t.min_return_improvement, t.min_success_improvement) == (1.0, 0.2)
    assert (t.min_timesteps, t.max_timesteps) == (15000, 30000)


def test_regeneration_is_stable(tmp_path):
    """Reproduce frozen JSONL in isolation, allowing platform line endings."""
    import shutil
    import subprocess
    import sys

    script = shutil.copyfile(BENCH_DIR / "author_prompts.py", tmp_path / "author_prompts.py")
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True, text=True, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr
    for name in ("prompts.jsonl", "annotations.jsonl"):
        frozen = (BENCH_DIR / name).read_bytes().replace(b"\r\n", b"\n")
        regenerated = (tmp_path / name).read_bytes().replace(b"\r\n", b"\n")
        assert regenerated == frozen
