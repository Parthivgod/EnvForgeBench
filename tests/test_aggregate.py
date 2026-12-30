"""Reporting tests for primary versus multi-seed benchmark records."""

from __future__ import annotations

from experiments.aggregate import fully_gated, multiseed_table, primary_records, summarize_arm


def record(seed: int, learnable: bool, *, rerun: bool = False) -> dict:
    """Build a minimal aggregate input record."""
    return {
        "method": "structured",
        "model": "model",
        "task_id": "GN-A-001",
        "generation_seed": seed,
        "rl_seed_rerun": rerun,
        "final": {"learnable": learnable},
    }


def test_primary_records_excludes_rl_seed_reruns() -> None:
    records = [record(0, False), record(1, True, rerun=True), record(2, False, rerun=True)]
    assert primary_records(records) == [records[0]]


def test_multiseed_table_includes_base_and_reports_flip() -> None:
    records = [record(0, False), record(1, True, rerun=True), record(2, False, rerun=True)]
    assert multiseed_table(records) == [
        {
            "task_id": "GN-A-001",
            "arm": "Structured DSL",
            "model": "model",
            "n_seeds": 3,
            "seeds": "0;1;2",
            "learnable_count": 1,
            "learnable_rate": 0.3333,
            "seed_sensitive": True,
        }
    ]


def test_fully_gated_requires_all_three_prerequisites() -> None:
    assert fully_gated(
        {"schema_valid": True, "execution_valid": True, "solvable": True}
    )
    assert not fully_gated(
        {"schema_valid": True, "execution_valid": False, "solvable": True}
    )


def test_arm_summary_separates_reachability_from_full_gate() -> None:
    records = [
        {
            "method": "structured_repair",
            "first_pass": {},
            "final": {
                "schema_valid": True,
                "execution_valid": True,
                "solvable": True,
                "learnable": False,
            },
        },
        {
            "method": "structured_repair",
            "first_pass": {},
            "final": {
                "schema_valid": True,
                "execution_valid": False,
                "solvable": True,
                "learnable": False,
            },
        },
    ]

    row = summarize_arm("structured_repair", records)

    assert row["reachability_pass_count"] == 2
    assert row["fully_gated_count"] == 1
    assert row["reachability_pass_rate"] == 1.0
    assert row["fully_gated_rate"] == 0.5
