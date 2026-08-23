"""Build the model-comparison table from downloaded Kaggle PoC results.

Reads every per-run ``results.json`` (written by the task itself) under
``results/kaggle_poc/envforge-gridnav-poc/<version>/<model>/<run_id>/`` and
falls back to the ``.run.json`` subrun records when results.json is absent.
Produces ``results/kaggle_poc/comparison_table.csv`` with the component
breakdown — never just the leaderboard scalar.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
POC_RESULTS = REPO_ROOT / "results" / "kaggle_poc" / "envforge-gridnav-poc"
OUTPUT_CSV = REPO_ROOT / "results" / "kaggle_poc" / "comparison_table.csv"


def collect_records(poc_dir: Path) -> dict[str, list[dict]]:
    """Map model slug -> list of per-example result records."""
    by_model: dict[str, list[dict]] = {}
    for results_file in sorted(poc_dir.glob("*/*/*/results.json")):
        # layout: <version>/<model>/<run_id>/results.json
        model = results_file.relative_to(poc_dir).parts[1]
        try:
            records = json.loads(results_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: unreadable {results_file}: {exc}", file=sys.stderr)
            continue
        if isinstance(records, list) and records:
            by_model.setdefault(model, []).extend(records)
    return by_model


def fallback_from_run_json(poc_dir: Path) -> dict[str, list[dict]]:
    """Extract subrun dictResults from downloaded *.run.json files."""
    by_model: dict[str, list[dict]] = {}
    for run_file in sorted(poc_dir.glob("*/*/*/*.run.json")):
        # layout: <version>/<model>/<run_id>/<file>.run.json
        model = run_file.relative_to(poc_dir).parts[1]
        try:
            data = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for subrun in data.get("subruns", []):
            for entry in subrun.get("results", []):
                rec = entry.get("dictResult")
                if isinstance(rec, dict) and "task_id" in rec:
                    by_model.setdefault(model, []).append(rec)
    return by_model


def summarize(model: str, records: list[dict]) -> dict:
    n = len(records)

    def rate(key: str) -> float:
        return sum(1 for r in records if r.get(key)) / n if n else 0.0

    return {
        "model": model,
        "n_examples": n,
        "schema_valid_rate": round(rate("schema_valid"), 4),
        "reachable_rate": round(rate("reachable"), 4),
        "learnable_rate": round(rate("learnable"), 4),
        "mean_constraint_match": round(
            sum(float(r.get("constraint_match") or 0.0) for r in records) / n, 4
        ) if n else 0.0,
    }


def main() -> int:
    if not POC_RESULTS.is_dir():
        print(f"no results directory at {POC_RESULTS}", file=sys.stderr)
        return 1
    by_model = collect_records(POC_RESULTS) or fallback_from_run_json(POC_RESULTS)
    if not by_model:
        print("no per-example records found", file=sys.stderr)
        return 1
    rows = [summarize(model, recs) for model, recs in sorted(by_model.items())]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    headers = ["model", "n", "schema_valid", "reachable", "learnable",
               "mean_constraint_match"]
    print(f"{'model':<32}{'n':>4}{'schema_valid':>14}{'reachable':>11}"
          f"{'learnable':>11}{'constraint':>12}")
    for row in rows:
        print(f"{row['model']:<32}{row['n_examples']:>4}"
              f"{row['schema_valid_rate']:>14.2%}{row['reachable_rate']:>11.2%}"
              f"{row['learnable_rate']:>11.2%}"
              f"{row['mean_constraint_match']:>12.2%}")
    print(f"\nwrote {OUTPUT_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
