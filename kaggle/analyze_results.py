"""Build a reproducible comparison table from downloaded Kaggle runs.

Only the newest downloaded version of each benchmark arm is considered. A run
is accepted only when it contains one evaluated raw record for every frozen v1
prompt; Kaggle's infrastructure-level ``COMPLETED`` status is not enough.
Model-output failures remain data and are counted rather than discarded.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections.abc import Iterable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "kaggle"
DEFAULT_OUTPUT = DEFAULT_RESULTS_ROOT / "full_comparison.csv"
EXPECTED_TASKS = 120


def _rate(values: Iterable[bool]) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else 0.0


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def _fully_gated(final: dict) -> bool:
    """Return whether a record passed every prerequisite for PPO evaluation."""
    return bool(
        final.get("schema_valid")
        and final.get("execution_valid")
        and final.get("solvable")
    )


def _numeric_prefix(path: pathlib.Path) -> int:
    try:
        return int(path.name.removesuffix(".download"))
    except ValueError:
        return -1


def _latest_numeric_directory(parent: pathlib.Path) -> pathlib.Path:
    candidates = [path for path in parent.iterdir() if path.is_dir() and path.name.isdigit()]
    if not candidates:
        raise ValueError(f"no numeric version directories under {parent}")
    return max(candidates, key=lambda path: int(path.name))


def _latest_run_directory(model_dir: pathlib.Path) -> pathlib.Path:
    candidates = [
        path for path in model_dir.iterdir() if path.is_dir() and _numeric_prefix(path) >= 0
    ]
    if not candidates:
        raise ValueError(f"no run directories under {model_dir}")
    # Prefer the finalized directory when both ``123`` and ``123.download``
    # exist. The latter is still accepted because OneDrive can block the
    # Kaggle CLI's final rename after every artifact has been downloaded.
    return max(
        candidates,
        key=lambda path: (_numeric_prefix(path), not path.name.endswith(".download")),
    )


def load_run_records(run_dir: pathlib.Path) -> list[dict]:
    """Load and validate the raw records belonging to one downloaded run."""
    raw_dir = run_dir / "results" / "raw"
    records = [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(raw_dir.glob("*.json"))
    ]
    task_ids = {record.get("task_id") for record in records}
    unevaluated_errors = [
        record.get("error")
        for record in records
        if record.get("error") and not record.get("first_pass") and not record.get("final")
    ]
    if len(records) != EXPECTED_TASKS or len(task_ids) != EXPECTED_TASKS:
        raise ValueError(
            f"{run_dir}: expected {EXPECTED_TASKS} unique task records, "
            f"found {len(records)} records / {len(task_ids)} unique task ids"
        )
    if len(unevaluated_errors) == len(records):
        examples = "; ".join(str(error) for error in unevaluated_errors[:3])
        raise ValueError(
            f"{run_dir}: all {len(records)} records failed before evaluation: {examples}"
        )
    return records


def summarize_run(
    *, task_slug: str, task_version: int, model_slug: str, run_dir: pathlib.Path
) -> dict:
    """Return component metrics for one complete, error-free Kaggle run."""
    records = load_run_records(run_dir)
    finals = [record.get("final") or {} for record in records]
    firsts = [record.get("first_pass") or {} for record in records]
    methods = {record.get("method") for record in records}
    models = {record.get("model") for record in records}
    caps = {record.get("generation_max_output_tokens") for record in records}
    budgets = {record.get("rl_budget_label") for record in records}
    if len(methods) != 1 or len(models) != 1 or len(caps) != 1 or len(budgets) != 1:
        raise ValueError(f"{run_dir}: inconsistent run metadata")

    fully_gated = [_fully_gated(final) for final in finals]
    ppo_evaluated = [bool(record.get("rl")) for record in records]
    if fully_gated != ppo_evaluated:
        mismatches = [
            record.get("task_id")
            for record, gated, evaluated in zip(records, fully_gated, ppo_evaluated)
            if gated != evaluated
        ]
        raise ValueError(
            f"{run_dir}: PPO evaluation does not match the full prerequisite gate: "
            f"{mismatches}"
        )
    if any(bool(final.get("learnable")) and not gated for final, gated in zip(finals, fully_gated)):
        raise ValueError(f"{run_dir}: learnable=true appears on a record that failed the gate")

    method = methods.pop()
    if method == "direct_code":
        first_pass = [bool(first.get("schema_valid")) for first in firsts]
        mean_constraint_match = None
    else:
        first_pass = [
            bool(
                first.get("schema_valid") and first.get("execution_valid") and first.get("solvable")
            )
            for first in firsts
        ]
        mean_constraint_match = _mean(
            float(final["constraint_match"])
            for final in finals
            if final.get("constraint_match") is not None
        )

    return {
        "task_slug": task_slug,
        "task_version": task_version,
        "model_slug": model_slug,
        "run_id": _numeric_prefix(run_dir),
        "method": method,
        "model": models.pop(),
        "n": len(records),
        "model_failure_count": sum(bool(record.get("error")) for record in records),
        "unevaluated_error_count": sum(
            bool(record.get("error")) and not record.get("first_pass") and not record.get("final")
            for record in records
        ),
        "generation_max_output_tokens": caps.pop(),
        "rl_budget_label": budgets.pop(),
        "schema_valid_count": sum(bool(final.get("schema_valid")) for final in finals),
        "schema_valid_rate": _rate(bool(final.get("schema_valid")) for final in finals),
        "execution_valid_count": sum(bool(final.get("execution_valid")) for final in finals),
        "execution_success_rate": _rate(bool(final.get("execution_valid")) for final in finals),
        "reachability_pass_count": sum(bool(final.get("solvable")) for final in finals),
        "reachability_pass_rate": _rate(bool(final.get("solvable")) for final in finals),
        "fully_gated_count": sum(fully_gated),
        "fully_gated_rate": _rate(fully_gated),
        "ppo_eligible_count": sum(fully_gated),
        "ppo_eligible_rate": _rate(fully_gated),
        "ppo_evaluated_count": sum(ppo_evaluated),
        "ppo_evaluated_rate": _rate(ppo_evaluated),
        "learnable_count": sum(bool(final.get("learnable")) for final in finals),
        "learnable_rate": _rate(bool(final.get("learnable")) for final in finals),
        "mean_constraint_match": mean_constraint_match,
        "first_pass_success_rate": _rate(first_pass),
    }


def build_comparison(results_root: pathlib.Path) -> list[dict]:
    """Summarize the latest downloaded task versions under ``results_root``."""
    rows = []
    task_dirs = sorted(results_root.glob("envforge-bench-arm-*"))
    if not task_dirs:
        raise ValueError(f"no downloaded benchmark task directories under {results_root}")
    for task_dir in task_dirs:
        version_dir = _latest_numeric_directory(task_dir)
        for model_dir in sorted(path for path in version_dir.iterdir() if path.is_dir()):
            run_dir = _latest_run_directory(model_dir)
            rows.append(
                summarize_run(
                    task_slug=task_dir.name,
                    task_version=int(version_dir.name),
                    model_slug=model_dir.name,
                    run_dir=run_dir,
                )
            )
    return rows


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    """Write comparison rows to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=pathlib.Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        rows = build_comparison(args.results_root)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_csv(args.output, rows)
    print(f"wrote {len(rows)} validated run summaries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
