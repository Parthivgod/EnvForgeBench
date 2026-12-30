"""Frozen-first-pass repair ablation over downloaded Arm B records.

The ``freeze`` command is offline: it copies no model outputs and makes no
model calls. It creates a hash-addressed manifest of the existing Arm B
first-pass outputs. The ``run`` command is separately execution-gated and is
the only command that may call a repair model. One three-attempt trajectory is
used to derive the no-repair, one-repair, and up-to-three-repair conditions so
that all conditions share the identical frozen initial output.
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
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from envforge.generation.prompt_templates import repair_prompt  # noqa: E402
from envforge.generation.repair import run_full_validation  # noqa: E402
from envforge.generation.structured import extract_json  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results" / "kaggle"
PROMPTS_PATH = REPO_ROOT / "benchmark" / "v1" / "prompts.jsonl"
MANIFEST_PATH = REPO_ROOT / "results" / "processed" / "frozen_arm_b_first_pass.jsonl"
RAW_OUTPUT_ROOT = REPO_ROOT / "results" / "raw" / "frozen_repair_ablation" / "v1"
SUMMARY_PATH = REPO_ROOT / "results" / "processed" / "repair_ablation_summary.csv"
OVERALL_SUMMARY_PATH = (
    REPO_ROOT / "results" / "processed" / "repair_ablation_overall.csv"
)
EXPECTED_TASKS_PER_MODEL = 120
MAX_REPAIRS = 3
REPAIR_MAX_TOKENS = 4096


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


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


def _report_errors(reports: dict[str, Any] | None) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for stage, report in (reports or {}).items():
        if not report:
            continue
        for error in report.get("errors", []):
            errors.append(
                {
                    "stage": stage,
                    "code": str(error.get("code", "UNKNOWN")),
                    "path": str(error.get("path", "$")),
                    "message": str(error.get("message", "")),
                }
            )
    return errors


def validation_snapshot(
    reports: dict[str, Any] | None, *, parse_error: str | None = None
) -> dict[str, Any]:
    """Return a compact, comparable outcome for one validation state."""
    errors = _report_errors(reports)
    if parse_error:
        errors.insert(
            0,
            {
                "stage": "generation",
                "code": "NO_JSON_OBJECT",
                "path": "$",
                "message": parse_error,
            },
        )
    stage_order = ("generation", "schema", "execution", "reachability")
    stages = {error["stage"] for error in errors}
    failure_class = next((stage for stage in stage_order if stage in stages), "none")
    return {
        "passed": not errors,
        "failure_class": failure_class,
        "error_codes": sorted({error["code"] for error in errors}),
        "failure_ids": sorted(
            {f"{error['stage']}:{error['code']}:{error['path']}" for error in errors}
        ),
        "errors": errors,
    }


def freeze_arm_b_inputs(
    results_root: pathlib.Path = RESULTS_ROOT,
    prompts_path: pathlib.Path = PROMPTS_PATH,
    output_path: pathlib.Path = MANIFEST_PATH,
) -> list[dict[str, Any]]:
    """Freeze all latest Arm B first-pass outputs into a derived manifest."""
    prompts = {
        row["id"]: row
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }
    task_root = results_root / "envforge-bench-arm-b"
    version_dir = _latest_directory(task_root)
    entries: list[dict[str, Any]] = []
    for model_dir in sorted(path for path in version_dir.iterdir() if path.is_dir()):
        run_dir = _latest_directory(model_dir)
        raw_paths = sorted((run_dir / "results" / "raw").glob("*.json"))
        if len(raw_paths) != EXPECTED_TASKS_PER_MODEL:
            raise ValueError(
                f"{run_dir}: expected {EXPECTED_TASKS_PER_MODEL} records, found {len(raw_paths)}"
            )
        for path in raw_paths:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("method") != "structured":
                raise ValueError(f"{path}: expected an Arm B structured record")
            prompt = prompts[record["task_id"]]
            reports = (record.get("validator_reports") or {}).get("first_pass")
            initial_dsl = record.get("final_dsl")
            parse_error = (
                None
                if isinstance(initial_dsl, dict)
                else (record.get("error") or "first-pass response contained no JSON object")
            )
            frozen_payload = {
                "task_id": record["task_id"],
                "model": record["model"],
                "initial_dsl": initial_dsl,
                "initial_raw": record.get("generated_raw"),
                "first_pass_reports": reports,
            }
            entries.append(
                {
                    "experiment_version": "1.0",
                    "source_task_version": int(version_dir.name),
                    "source_run_id": _numeric_prefix(run_dir),
                    "source_record": str(path.relative_to(REPO_ROOT)),
                    "source_record_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "frozen_input_sha256": _sha256(frozen_payload),
                    "task_id": record["task_id"],
                    "family": record.get("family"),
                    "difficulty_tier": record.get("difficulty_tier"),
                    "model": record["model"],
                    "task_prompt": prompt["prompt"],
                    "initial_dsl": initial_dsl,
                    "initial_raw": record.get("generated_raw"),
                    "first_pass_reports": reports,
                    "before_repair": validation_snapshot(reports, parse_error=parse_error),
                }
            )
    entries.sort(key=lambda row: (row["model"], row["task_id"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries),
        encoding="utf-8",
    )
    return entries


def _error_text(snapshot: dict[str, Any]) -> str:
    return "\n".join(
        f"[{error['stage']}] {error['code']} at {error['path']}: {error['message']}"
        for error in snapshot["errors"]
    )


def _backend_metadata(backend: Any, measured_latency: float) -> dict[str, Any]:
    metadata = dict(getattr(backend, "last_call_metadata", {}) or {})
    metadata.setdefault("input_tokens", None)
    metadata.setdefault("output_tokens", None)
    metadata.setdefault("total_tokens", None)
    metadata.setdefault("latency_seconds", round(measured_latency, 4))
    return metadata


def run_ablation_case(
    entry: dict[str, Any], backend: Any, *, require_token_usage: bool = True
) -> dict[str, Any]:
    """Run one adaptive repair trajectory and derive all three conditions."""
    current_dsl = entry.get("initial_dsl")
    current_raw = entry.get("initial_raw") or _canonical_json(current_dsl)
    current_snapshot = entry["before_repair"]
    attempts: list[dict[str, Any]] = []
    one_repair_outcome = current_snapshot

    for attempt_number in range(1, MAX_REPAIRS + 1):
        if current_snapshot["passed"]:
            break
        prompt = repair_prompt(entry["task_prompt"], current_raw, _error_text(current_snapshot))
        started = time.perf_counter()
        response = backend.generate(prompt)
        metadata = _backend_metadata(backend, time.perf_counter() - started)
        if require_token_usage and (
            metadata["input_tokens"] is None or metadata["output_tokens"] is None
        ):
            raise RuntimeError(
                "repair backend did not expose input/output token usage; "
                "ablation records require token cost metadata"
            )
        candidate = extract_json(response)
        if candidate is None:
            candidate_snapshot = validation_snapshot(
                None, parse_error="repair response contained no JSON object"
            )
        else:
            candidate_snapshot = validation_snapshot(run_full_validation(candidate))
        previous_ids = set(current_snapshot["failure_ids"])
        candidate_ids = set(candidate_snapshot["failure_ids"])
        attempt = {
            "attempt": attempt_number,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "error_codes_supplied": current_snapshot["error_codes"],
            "failure_ids_supplied": current_snapshot["failure_ids"],
            "fixed_failure_ids": sorted(previous_ids - candidate_ids),
            "introduced_failure_ids": sorted(candidate_ids - previous_ids),
            "outcome": candidate_snapshot,
            "response": response,
            **metadata,
        }
        attempts.append(attempt)
        if candidate is not None:
            current_dsl = candidate
            current_raw = _canonical_json(candidate)
        else:
            current_raw = response
        current_snapshot = candidate_snapshot
        if attempt_number == 1:
            one_repair_outcome = candidate_snapshot

    if not attempts:
        one_repair_outcome = entry["before_repair"]
    return {
        "experiment_version": "1.0",
        "repair_max_tokens": REPAIR_MAX_TOKENS,
        "frozen_input_sha256": entry["frozen_input_sha256"],
        "source_record_sha256": entry["source_record_sha256"],
        "task_id": entry["task_id"],
        "family": entry["family"],
        "difficulty_tier": entry["difficulty_tier"],
        "model": entry["model"],
        "failure_class_before_repair": entry["before_repair"]["failure_class"],
        "conditions": {
            "no_repair": entry["before_repair"],
            "one_repair": one_repair_outcome,
            "up_to_three_repairs": current_snapshot,
        },
        "attempts": attempts,
        "successful_repair_attempt": next(
            (attempt["attempt"] for attempt in attempts if attempt["outcome"]["passed"]),
            None,
        ),
        "final_dsl": current_dsl,
    }


def _safe_slug(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value).strip("-")


def execute_manifest(
    manifest_path: pathlib.Path,
    output_root: pathlib.Path,
    model: str,
    *,
    limit: int | None = None,
) -> int:
    """Execute repair calls for one model, writing append-only case records."""
    from dotenv import load_dotenv

    from envforge.generation.backends import OpenAICompatibleBackend

    load_dotenv(REPO_ROOT / ".env", override=True)

    entries = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    entries = [entry for entry in entries if entry["model"] == model]
    if limit is not None:
        entries = entries[:limit]
    backend = OpenAICompatibleBackend(model=model, max_tokens=REPAIR_MAX_TOKENS)
    written = 0
    for entry in entries:
        output = output_root / _safe_slug(model) / f"{entry['task_id']}.json"
        if output.exists():
            continue
        result = run_ablation_case(entry, backend)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        written += 1
    return written


def summarize_results(raw_root: pathlib.Path = RAW_OUTPUT_ROOT) -> list[dict[str, Any]]:
    """Aggregate completed ablation cases by model and initial failure class."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(raw_root.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        grouped[(record["model"], record["failure_class_before_repair"])].append(record)
    rows: list[dict[str, Any]] = []
    for (model, failure_class), records in sorted(grouped.items()):
        successful_attempts = [
            attempt
            for record in records
            for attempt in record["attempts"]
            if attempt["outcome"]["passed"]
        ]
        latencies = [float(attempt["latency_seconds"]) for attempt in successful_attempts]
        input_tokens = [int(attempt["input_tokens"]) for attempt in successful_attempts]
        output_tokens = [int(attempt["output_tokens"]) for attempt in successful_attempts]
        n = len(records)
        rows.append(
            {
                "model": model,
                "failure_class": failure_class,
                "n": n,
                "no_repair_success_rate": sum(
                    record["conditions"]["no_repair"]["passed"] for record in records
                )
                / n,
                "one_repair_success_rate": sum(
                    record["conditions"]["one_repair"]["passed"] for record in records
                )
                / n,
                "three_repair_success_rate": sum(
                    record["conditions"]["up_to_three_repairs"]["passed"] for record in records
                )
                / n,
                "success_on_attempt_1": sum(
                    record["successful_repair_attempt"] == 1 for record in records
                ),
                "success_on_attempt_2": sum(
                    record["successful_repair_attempt"] == 2 for record in records
                ),
                "success_on_attempt_3": sum(
                    record["successful_repair_attempt"] == 3 for record in records
                ),
                "cases_with_regression": sum(
                    any(attempt["introduced_failure_ids"] for attempt in record["attempts"])
                    for record in records
                ),
                "mean_input_tokens_per_successful_attempt": statistics.fmean(input_tokens)
                if input_tokens
                else None,
                "mean_output_tokens_per_successful_attempt": statistics.fmean(output_tokens)
                if output_tokens
                else None,
                "mean_latency_seconds_per_successful_attempt": statistics.fmean(latencies)
                if latencies
                else None,
            }
        )
    return rows


def summarize_overall(raw_root: pathlib.Path = RAW_OUTPUT_ROOT) -> list[dict[str, Any]]:
    """Aggregate completed ablation cases into one row per model."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(raw_root.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        grouped[record["model"]].append(record)
    rows: list[dict[str, Any]] = []
    for model, records in sorted(grouped.items()):
        successful_attempts = [
            attempt
            for record in records
            for attempt in record["attempts"]
            if attempt["outcome"]["passed"]
        ]
        n = len(records)
        rows.append(
            {
                "model": model,
                "n": n,
                "initial_failures": sum(
                    record["failure_class_before_repair"] != "none" for record in records
                ),
                "repair_attempts": sum(len(record["attempts"]) for record in records),
                "no_repair_success_count": sum(
                    record["conditions"]["no_repair"]["passed"] for record in records
                ),
                "no_repair_success_rate": sum(
                    record["conditions"]["no_repair"]["passed"] for record in records
                )
                / n,
                "one_repair_success_count": sum(
                    record["conditions"]["one_repair"]["passed"] for record in records
                ),
                "one_repair_success_rate": sum(
                    record["conditions"]["one_repair"]["passed"] for record in records
                )
                / n,
                "three_repair_success_count": sum(
                    record["conditions"]["up_to_three_repairs"]["passed"]
                    for record in records
                ),
                "three_repair_success_rate": sum(
                    record["conditions"]["up_to_three_repairs"]["passed"]
                    for record in records
                )
                / n,
                "success_on_attempt_1": sum(
                    record["successful_repair_attempt"] == 1 for record in records
                ),
                "success_on_attempt_2": sum(
                    record["successful_repair_attempt"] == 2 for record in records
                ),
                "success_on_attempt_3": sum(
                    record["successful_repair_attempt"] == 3 for record in records
                ),
                "cases_with_regression": sum(
                    any(attempt["introduced_failure_ids"] for attempt in record["attempts"])
                    for record in records
                ),
                "mean_input_tokens_per_successful_attempt": statistics.fmean(
                    int(attempt["input_tokens"]) for attempt in successful_attempts
                )
                if successful_attempts
                else None,
                "mean_output_tokens_per_successful_attempt": statistics.fmean(
                    int(attempt["output_tokens"]) for attempt in successful_attempts
                )
                if successful_attempts
                else None,
                "mean_latency_seconds_per_successful_attempt": statistics.fmean(
                    float(attempt["latency_seconds"]) for attempt in successful_attempts
                )
                if successful_attempts
                else None,
            }
        )
    return rows


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("no completed repair-ablation records found")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_plan(manifest_path: pathlib.Path = MANIFEST_PATH) -> None:
    entries = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grouped: dict[tuple[str, str], int] = defaultdict(int)
    for entry in entries:
        grouped[(entry["model"], entry["before_repair"]["failure_class"])] += 1
    for (model, failure_class), count in sorted(grouped.items()):
        print(f"{model:45} {failure_class:14} inputs={count:3}")
    failed = sum(not entry["before_repair"]["passed"] for entry in entries)
    print(
        f"total frozen inputs={len(entries)}; repair-eligible failures={failed}; "
        f"maximum adaptive repair calls={failed * MAX_REPAIRS}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("freeze", help="freeze existing Arm B first-pass outputs")
    subparsers.add_parser("plan", help="show the frozen repair workload without calls")
    run_parser = subparsers.add_parser("run", help="execute repair calls for one model")
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--limit", type=int)
    run_parser.add_argument(
        "--execute",
        action="store_true",
        help="required safety acknowledgement: this command makes model calls",
    )
    subparsers.add_parser("report", help="summarize completed ablation records")
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            entries = freeze_arm_b_inputs()
            print(f"froze {len(entries)} Arm B first-pass records to {MANIFEST_PATH}")
        elif args.command == "plan":
            _print_plan()
        elif args.command == "run":
            if not args.execute:
                raise ValueError("refusing model calls without explicit --execute")
            written = execute_manifest(MANIFEST_PATH, RAW_OUTPUT_ROOT, args.model, limit=args.limit)
            print(f"wrote {written} append-only repair-ablation records")
        else:
            rows = summarize_results()
            _write_csv(SUMMARY_PATH, rows)
            overall_rows = summarize_overall()
            _write_csv(OVERALL_SUMMARY_PATH, overall_rows)
            print(f"wrote {len(rows)} failure-class summary rows to {SUMMARY_PATH}")
            print(f"wrote {len(overall_rows)} overall summary rows to {OVERALL_SUMMARY_PATH}")
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
