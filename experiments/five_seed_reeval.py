"""Five-seed PPO re-evaluation of already-stored solvable environments.

No LLM calls or environment generations occur here. The ``plan`` command is
read-only and reports the fixed workload. The ``run`` command requires an
explicit ``--execute`` acknowledgement because it performs substantial local
PPO training. Seed 0 is reused from the original 8k-step record by default;
seeds 1-4 are trained from the exact stored DSL or sandbox-approved Arm A code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from envforge.compiler.compiler import compile_environment
from envforge.generation.sandbox import (
    import_generated_env,
    run_code_in_sandbox,
)
from envforge.rl_eval.metrics import LearnabilityThresholds, RunMetrics
from envforge.validators.schema import validate_schema

RESULTS_ROOT = REPO_ROOT / "results" / "kaggle"
RAW_OUTPUT_ROOT = REPO_ROOT / "results" / "raw" / "five_seed_ppo" / "v1"
ENV_SUMMARY_PATH = REPO_ROOT / "results" / "processed" / "five_seed_environments.csv"
CELL_SUMMARY_PATH = REPO_ROOT / "results" / "processed" / "five_seed_cells.csv"
STRESS_SUMMARY_PATH = REPO_ROOT / "results" / "processed" / "five_seed_stress_test.csv"
SEEDS = (0, 1, 2, 3, 4)
TIMESTEPS = 8_000
EXPECTED_TASKS_PER_CELL = 120


def _numeric_prefix(path: pathlib.Path) -> int:
    try:
        return int(path.name.removesuffix(".download"))
    except ValueError:
        return -1


def _latest_directory(parent: pathlib.Path) -> pathlib.Path:
    candidates = [path for path in parent.iterdir() if path.is_dir() and _numeric_prefix(path) >= 0]
    if not candidates:
        raise ValueError(f"no numeric directories under {parent}")
    return max(
        candidates,
        key=lambda path: (_numeric_prefix(path), not path.name.endswith(".download")),
    )


def _safe_slug(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value).strip("-")


def _artifact_hash(record: dict[str, Any]) -> str:
    artifact = record.get("final_dsl") if record.get("final_dsl") else record.get("code")
    return hashlib.sha256(
        json.dumps(artifact, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def discover_sources(results_root: pathlib.Path = RESULTS_ROOT) -> list[dict[str, Any]]:
    """Discover every latest-version, already-solvable stored environment."""
    sources: list[dict[str, Any]] = []
    for task_root in sorted(results_root.glob("envforge-bench-arm-*")):
        version_dir = _latest_directory(task_root)
        for model_dir in sorted(path for path in version_dir.iterdir() if path.is_dir()):
            run_dir = _latest_directory(model_dir)
            raw_paths = sorted((run_dir / "results" / "raw").glob("*.json"))
            if len(raw_paths) != EXPECTED_TASKS_PER_CELL:
                raise ValueError(
                    f"{run_dir}: expected {EXPECTED_TASKS_PER_CELL} records, found {len(raw_paths)}"
                )
            for path in raw_paths:
                record = json.loads(path.read_text(encoding="utf-8"))
                final = record.get("final") or {}
                if not (
                    final.get("schema_valid")
                    and final.get("execution_valid")
                    and final.get("solvable")
                ):
                    continue
                method = record.get("method")
                if method == "direct_code":
                    if not record.get("code") or not (record.get("sandbox_report") or {}).get("ok"):
                        raise ValueError(
                            f"{path}: solvable Arm A record lacks sandbox-approved code"
                        )
                elif not isinstance(record.get("final_dsl"), dict):
                    raise ValueError(f"{path}: solvable DSL record lacks final_dsl")
                sources.append(
                    {
                        "source_path": path,
                        "source_record_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "environment_sha256": _artifact_hash(record),
                        "record": record,
                    }
                )
    sources.sort(
        key=lambda source: (
            source["record"]["method"],
            source["record"]["model"],
            source["record"]["task_id"],
        )
    )
    return sources


def load_source_manifest(manifest_path: pathlib.Path) -> list[dict[str, Any]]:
    """Load and verify a portable frozen-source manifest for remote execution."""
    sources: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        source_path = manifest_path.parent / entry["staged_record"]
        source_bytes = source_path.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        if source_hash != entry["source_record_sha256"]:
            raise ValueError(f"{source_path}: source-record hash mismatch")
        record = json.loads(source_bytes)
        environment_hash = _artifact_hash(record)
        if environment_hash != entry["environment_sha256"]:
            raise ValueError(f"{source_path}: environment hash mismatch")
        if (
            record.get("model") != entry["model"]
            or record.get("method") != entry["method"]
            or record.get("task_id") != entry["task_id"]
        ):
            raise ValueError(f"{source_path}: manifest identity mismatch")
        sources.append(
            {
                "source_path": source_path,
                "source_record": entry["source_record"],
                "source_record_sha256": source_hash,
                "environment_sha256": environment_hash,
                "record": record,
            }
        )
    sources.sort(
        key=lambda source: (
            source["record"]["method"],
            source["record"]["model"],
            source["record"]["task_id"],
        )
    )
    return sources


def select_model_sources(
    sources: list[dict[str, Any]], model: str | None
) -> list[dict[str, Any]]:
    """Select exactly one model batch when a model filter is supplied."""
    if model is None:
        return sources
    selected = [source for source in sources if source["record"]["model"] == model]
    if not selected:
        available = sorted({source["record"]["model"] for source in sources})
        raise ValueError(f"unknown model {model!r}; available models: {available}")
    return selected


def _thresholds(record: dict[str, Any]) -> LearnabilityThresholds:
    data = record.get("rl_thresholds")
    if not data:
        raise ValueError(f"{record.get('task_id')}: missing frozen Kaggle RL thresholds")
    thresholds = LearnabilityThresholds.from_dict(data)
    if (thresholds.min_timesteps, thresholds.max_timesteps) != (TIMESTEPS, TIMESTEPS):
        raise ValueError(
            f"{record.get('task_id')}: expected frozen {TIMESTEPS}-step thresholds, "
            f"found [{thresholds.min_timesteps}, {thresholds.max_timesteps}]"
        )
    return thresholds


def _make_environment(record: dict[str, Any]):
    if record["method"] == "direct_code":
        code = record["code"]
        sandbox = run_code_in_sandbox(code)
        if not sandbox.get("ok"):
            raise RuntimeError(
                f"stored Arm A code failed repeat sandbox gate: {sandbox.get('error')}"
            )
        return import_generated_env(code)()
    spec, report = validate_schema(record["final_dsl"])
    if spec is None or not report.passed:
        raise ValueError(f"stored DSL failed repeat schema validation: {report.to_dict()}")
    return compile_environment(spec)


def _output_path(output_root: pathlib.Path, record: dict[str, Any], seed: int) -> pathlib.Path:
    return (
        output_root
        / record["method"]
        / _safe_slug(record["model"])
        / record["task_id"]
        / f"seed-{seed}.json"
    )


def seed_record(
    source: dict[str, Any], seed: int, metrics: dict[str, Any], *, reused: bool
) -> dict[str, Any]:
    """Build one append-only seed result linked to its stored environment."""
    record = source["record"]
    source_record = source.get("source_record")
    if source_record is None:
        source_record = str(source["source_path"].relative_to(REPO_ROOT))
    return {
        "experiment_version": "1.0",
        "source_record": source_record,
        "source_record_sha256": source["source_record_sha256"],
        "environment_sha256": source["environment_sha256"],
        "task_id": record["task_id"],
        "family": record.get("family"),
        "difficulty_tier": record.get("difficulty_tier"),
        "method": record["method"],
        "model": record["model"],
        "rl_seed": seed,
        "timesteps": TIMESTEPS,
        "ppo_device": "cpu",
        "reused_original_seed_zero": reused,
        "rl_thresholds": record["rl_thresholds"],
        "metrics": metrics,
    }


def evaluate_source(
    source: dict[str, Any],
    output_root: pathlib.Path = RAW_OUTPUT_ROOT,
    *,
    reuse_seed_zero: bool = True,
    ppo_runner: Callable[..., RunMetrics] | None = None,
) -> int:
    """Evaluate all missing seeds for one stored environment."""
    record = source["record"]
    thresholds = _thresholds(record)
    written = 0
    for seed in SEEDS:
        output = _output_path(output_root, record, seed)
        if output.exists():
            continue
        reused = seed == 0 and reuse_seed_zero
        if reused:
            metrics = record.get("rl")
            if not metrics or int(metrics.get("timesteps", -1)) != TIMESTEPS:
                raise ValueError(
                    f"{record['task_id']}: seed-0 reuse requested but matching RL metrics missing"
                )
        else:
            if ppo_runner is None:
                from envforge.rl_eval.ppo import run_ppo_smoke_test

                ppo_runner = run_ppo_smoke_test
            env = _make_environment(record)
            try:
                run_metrics = ppo_runner(
                    env,
                    timesteps=TIMESTEPS,
                    seed=seed,
                    thresholds=thresholds,
                )
                metrics = run_metrics.to_dict()
            finally:
                env.close()
        result = seed_record(source, seed, metrics, reused=reused)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        written += 1
    return written


def summarize_environment(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the requested five-seed descriptive statistics."""
    records = sorted(records, key=lambda record: int(record["rl_seed"]))
    return_improvements = [float(record["metrics"]["return_improvement"]) for record in records]
    success_improvements = [float(record["metrics"]["success_improvement"]) for record in records]
    learnable = [bool(record["metrics"]["learnable"]) for record in records]
    fraction = sum(learnable) / len(learnable)
    if len(records) < len(SEEDS):
        classification = "incomplete"
    elif all(learnable):
        classification = "stable_learnable"
    elif not any(learnable):
        classification = "stable_not_learnable"
    else:
        classification = "seed_sensitive"
    first = records[0]
    return {
        "task_id": first["task_id"],
        "family": first.get("family"),
        "difficulty_tier": first.get("difficulty_tier"),
        "method": first["method"],
        "model": first["model"],
        "environment_sha256": first["environment_sha256"],
        "n_seeds": len(records),
        "seeds": ";".join(str(record["rl_seed"]) for record in records),
        "return_improvement_mean": statistics.fmean(return_improvements),
        "return_improvement_std": statistics.stdev(return_improvements)
        if len(return_improvements) > 1
        else 0.0,
        "return_improvement_min": min(return_improvements),
        "return_improvement_max": max(return_improvements),
        "success_improvement_mean": statistics.fmean(success_improvements),
        "success_improvement_std": statistics.stdev(success_improvements)
        if len(success_improvements) > 1
        else 0.0,
        "success_improvement_min": min(success_improvements),
        "success_improvement_max": max(success_improvements),
        "learnable_seed_fraction": fraction,
        "seed_sensitivity": classification,
    }


def summarize_results(
    raw_root: pathlib.Path = RAW_OUTPUT_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build per-environment and per-cell descriptive summaries."""
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(raw_root.glob("*/*/*/seed-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = (
            record["method"],
            record["model"],
            record["task_id"],
            record["environment_sha256"],
        )
        grouped[key].append(record)
    environment_rows = [summarize_environment(records) for records in grouped.values()]
    environment_rows.sort(key=lambda row: (row["method"], row["model"], row["task_id"]))

    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in environment_rows:
        cells[(row["method"], row["model"])].append(row)
    cell_rows: list[dict[str, Any]] = []
    for (method, model), rows in sorted(cells.items()):
        complete = [row for row in rows if row["n_seeds"] == len(SEEDS)]
        sensitive = [row for row in complete if row["seed_sensitivity"] == "seed_sensitive"]
        cell_rows.append(
            {
                "method": method,
                "model": model,
                "n_environments": len(rows),
                "n_complete_five_seed": len(complete),
                "stable_learnable": sum(
                    row["seed_sensitivity"] == "stable_learnable" for row in complete
                ),
                "stable_not_learnable": sum(
                    row["seed_sensitivity"] == "stable_not_learnable" for row in complete
                ),
                "seed_sensitive": len(sensitive),
                "seed_sensitive_rate": len(sensitive) / len(complete) if complete else None,
                "mean_learnable_seed_fraction": statistics.fmean(
                    row["learnable_seed_fraction"] for row in complete
                )
                if complete
                else None,
            }
        )
    return environment_rows, cell_rows


def summarize_stress_test(
    environment_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    raw_root: pathlib.Path = RAW_OUTPUT_ROOT,
) -> list[dict[str, Any]]:
    """Compare original seed-0 and five-seed rates on a fixed 120-prompt denominator."""
    records_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(raw_root.glob("*/*/*/seed-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records_by_cell[(record["method"], record["model"])].append(record)

    rows: list[dict[str, Any]] = []
    for cell in cell_rows:
        key = (cell["method"], cell["model"])
        records = records_by_cell[key]
        seed_zero_learnable = sum(
            int(record["rl_seed"]) == 0 and bool(record["metrics"]["learnable"])
            for record in records
        )
        five_seed_learnable = sum(bool(record["metrics"]["learnable"]) for record in records)
        five_seed_denominator = EXPECTED_TASKS_PER_CELL * len(SEEDS)
        seed_zero_rate = seed_zero_learnable / EXPECTED_TASKS_PER_CELL
        five_seed_rate = five_seed_learnable / five_seed_denominator
        rows.append(
            {
                "method": cell["method"],
                "model": cell["model"],
                "prompt_count": EXPECTED_TASKS_PER_CELL,
                "gated_environment_count": cell["n_environments"],
                "gated_environment_rate": cell["n_environments"] / EXPECTED_TASKS_PER_CELL,
                "seed_zero_learnable_count": seed_zero_learnable,
                "seed_zero_learnable_rate_all_prompts": seed_zero_rate,
                "five_seed_learnable_outcome_count": five_seed_learnable,
                "five_seed_normalization_denominator_all_prompts": five_seed_denominator,
                "five_seed_learnable_rate_all_prompts": five_seed_rate,
                "five_seed_minus_seed_zero_rate": five_seed_rate - seed_zero_rate,
                "five_seed_learnable_rate_gated": five_seed_learnable / len(records),
                "stable_learnable": cell["stable_learnable"],
                "stable_not_learnable": cell["stable_not_learnable"],
                "seed_sensitive": cell["seed_sensitive"],
                "seed_sensitive_rate_gated": cell["seed_sensitive_rate"],
            }
        )

    if sum(int(row["gated_environment_count"]) for row in rows) != len(environment_rows):
        raise ValueError("stress-test cell totals do not match environment summary")
    return rows


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("no five-seed PPO records found")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_plan(sources: list[dict[str, Any]]) -> None:
    cells: dict[tuple[str, str], int] = defaultdict(int)
    for source in sources:
        record = source["record"]
        cells[(record["method"], record["model"])] += 1
    for (method, model), count in sorted(cells.items()):
        print(f"{method:20} {model:45} environments={count:3} seed_runs={count * 5:4}")
    print(
        f"total environments={len(sources)}; five-seed outcomes={len(sources) * 5}; "
        f"new PPO runs with seed-0 reuse={len(sources) * 4}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("plan", help="show the fixed workload without training")
    run_parser = subparsers.add_parser("run", help="perform missing PPO seed runs")
    run_parser.add_argument(
        "--model",
        help="restrict execution to one exact stored model identifier",
    )
    run_parser.add_argument("--limit", type=int)
    run_parser.add_argument("--rerun-seed-zero", action="store_true")
    run_parser.add_argument(
        "--execute",
        action="store_true",
        help="required safety acknowledgement: this command performs PPO training",
    )
    subparsers.add_parser("report", help="write per-environment and per-cell summaries")
    args = parser.parse_args()
    try:
        if args.command == "plan":
            _print_plan(discover_sources())
        elif args.command == "run":
            if not args.execute:
                raise ValueError("refusing PPO training without explicit --execute")
            sources = select_model_sources(discover_sources(), args.model)
            if args.limit is not None:
                sources = sources[: args.limit]
            written = 0
            started = time.perf_counter()
            for index, source in enumerate(sources, start=1):
                written += evaluate_source(
                    source, reuse_seed_zero=not args.rerun_seed_zero
                )
                elapsed = time.perf_counter() - started
                print(
                    f"completed {index}/{len(sources)} environments; "
                    f"wrote {written} records; elapsed_seconds={elapsed:.2f}",
                    flush=True,
                )
            print(f"wrote {written} append-only five-seed PPO records")
        else:
            environments, cells = summarize_results()
            stress_rows = summarize_stress_test(environments, cells)
            _write_csv(ENV_SUMMARY_PATH, environments)
            _write_csv(CELL_SUMMARY_PATH, cells)
            _write_csv(STRESS_SUMMARY_PATH, stress_rows)
            print(
                f"wrote {len(environments)} environment rows, {len(cells)} cell rows, "
                f"and {len(stress_rows)} stress-test comparison rows"
            )
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
