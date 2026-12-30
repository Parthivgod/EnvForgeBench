"""Consolidate the completed repair and five-seed stress tests offline.

The script reads existing raw/downloaded artifacts and writes derived CSV and
Markdown outputs. It cannot call a model, launch PPO, or submit a Kaggle task.
"""

from __future__ import annotations

import csv
import json
import pathlib
import statistics
from collections import Counter, defaultdict
from itertools import pairwise
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PROCESSED_ROOT = REPO_ROOT / "results" / "processed"
KAGGLE_COMPARISON = REPO_ROOT / "results" / "kaggle" / "full_comparison.csv"
FIVE_SEED_ENVIRONMENTS = PROCESSED_ROOT / "five_seed_environments.csv"
FIVE_SEED_STRESS = PROCESSED_ROOT / "five_seed_stress_test.csv"
FIVE_SEED_RAW = REPO_ROOT / "results" / "raw" / "five_seed_ppo" / "v1"
REPAIR_RAW = REPO_ROOT / "results" / "raw" / "frozen_repair_ablation" / "v1"
REPAIR_OVERALL = PROCESSED_ROOT / "repair_ablation_overall.csv"

CONSOLIDATED_PATH = PROCESSED_ROOT / "consolidated_stress_test.csv"
UNRESOLVED_CASES_PATH = PROCESSED_ROOT / "repair_unresolved_cases.csv"
UNRESOLVED_SUMMARY_PATH = PROCESSED_ROOT / "repair_unresolved_summary.csv"
SENSITIVE_CASES_PATH = PROCESSED_ROOT / "five_seed_sensitive_cases.csv"
SENSITIVITY_BREAKDOWN_PATH = PROCESSED_ROOT / "five_seed_sensitivity_breakdown.csv"
SENSITIVITY_DRIVERS_PATH = PROCESSED_ROOT / "five_seed_sensitivity_drivers.csv"
CLAIM_LEDGER_PATH = PROCESSED_ROOT / "claim_ledger.csv"
OBSERVATIONS_PATH = REPO_ROOT / "paper" / "OBSERVATIONS_STRESS_TEST.md"
CLAIM_LEDGER_MD_PATH = REPO_ROOT / "paper" / "CLAIM_LEDGER.md"

ARM_LABELS = {
    "direct_code": "Arm A — Direct Code",
    "structured": "Arm B — Structured DSL",
    "structured_repair": "Arm C — DSL + Repair",
}
MODEL_LABELS = {
    "google/gemini-3-flash-preview": "Gemini 3 Flash",
    "google/gemini-3.1-flash-lite-preview": "Gemini 3.1 Flash Lite",
    "openai/gpt-5.4-nano-2026-03-17": "GPT-5.4 Nano",
}


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty derived table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _safe_slug(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value).strip("-")


def _join(values: set[str] | list[str]) -> str:
    return ";".join(sorted(values))


def _pct(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator} ({100 * numerator / denominator:.7f}%)"


def terminal_pattern(initial_ids: set[str], final_ids: set[str]) -> str:
    """Classify the final relationship to the original failure identifiers."""
    if final_ids == initial_ids:
        return "persistent_same_failure_ids"
    if initial_ids & final_ids:
        return "persistent_with_changes"
    if final_ids:
        return "replaced_by_new_failure"
    return "cleared"


def sensitivity_driver(
    return_passes: list[bool], success_passes: list[bool], exploit_flags: list[bool]
) -> str:
    """Describe which frozen learnability components flip across seeds."""
    drivers = []
    if len(set(return_passes)) > 1:
        drivers.append("return_threshold")
    if len(set(success_passes)) > 1:
        drivers.append("success_threshold")
    if len(set(exploit_flags)) > 1:
        drivers.append("exploit_flag")
    return "+".join(drivers) if drivers else "other_criterion"


def consolidate_results() -> list[dict[str, Any]]:
    """Join structural and five-seed metrics with invariant checks."""
    structural = _read_csv(KAGGLE_COMPARISON)
    stress = {
        (row["method"], row["model"]): row for row in _read_csv(FIVE_SEED_STRESS)
    }
    rows: list[dict[str, Any]] = []
    for source in structural:
        key = (source["method"], source["model"])
        seed = stress[key]
        fully_gated = int(source["fully_gated_count"])
        learnable = int(source["learnable_count"])
        if fully_gated != int(seed["gated_environment_count"]):
            raise ValueError(f"{key}: structural and five-seed gated counts disagree")
        if learnable != int(seed["seed_zero_learnable_count"]):
            raise ValueError(f"{key}: original and reused seed-0 counts disagree")
        rows.append(
            {
                "arm": ARM_LABELS[source["method"]],
                "method": source["method"],
                "model": source["model"],
                "prompt_count": int(source["n"]),
                "schema_valid_count": int(source["schema_valid_count"]),
                "schema_valid_rate": source["schema_valid_rate"],
                "execution_valid_count": int(source["execution_valid_count"]),
                "execution_valid_rate": source["execution_success_rate"],
                "reachability_pass_count": int(source["reachability_pass_count"]),
                "reachability_pass_rate": source["reachability_pass_rate"],
                "fully_gated_count": fully_gated,
                "fully_gated_rate": source["fully_gated_rate"],
                "reachability_minus_gate_count": int(source["reachability_pass_count"])
                - fully_gated,
                "ppo_eligible_count": int(source["ppo_eligible_count"]),
                "ppo_evaluated_count": int(source["ppo_evaluated_count"]),
                "seed_zero_learnable_count": learnable,
                "seed_zero_learnable_rate_all_prompts": source["learnable_rate"],
                "five_seed_learnable_count": int(seed["five_seed_learnable_outcome_count"]),
                "five_seed_normalization_denominator": int(
                    seed["five_seed_normalization_denominator_all_prompts"]
                ),
                "five_seed_learnable_rate_all_prompts": seed[
                    "five_seed_learnable_rate_all_prompts"
                ],
                "five_seed_learnable_rate_gated": seed["five_seed_learnable_rate_gated"],
                "stable_learnable": int(seed["stable_learnable"]),
                "stable_not_learnable": int(seed["stable_not_learnable"]),
                "seed_sensitive": int(seed["seed_sensitive"]),
                "seed_sensitive_rate_gated": seed["seed_sensitive_rate_gated"],
                "mean_constraint_match": source["mean_constraint_match"],
            }
        )
    return rows


def analyze_unresolved_repairs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Describe every initially failed case that remained failed after three repairs."""
    cases: list[dict[str, Any]] = []
    for path in sorted(REPAIR_RAW.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        initial = record["conditions"]["no_repair"]
        final = record["conditions"]["up_to_three_repairs"]
        if initial["passed"] or final["passed"]:
            continue
        attempts = record["attempts"]
        initial_ids = set(initial["failure_ids"])
        final_ids = set(final["failure_ids"])
        supplied_code_sets = [set(attempt["error_codes_supplied"]) for attempt in attempts]
        repeated_codes = set.intersection(*supplied_code_sets) if supplied_code_sets else set()
        snapshots = [initial_ids] + [set(attempt["outcome"]["failure_ids"]) for attempt in attempts]
        cases.append(
            {
                "model": record["model"],
                "task_id": record["task_id"],
                "family": record["family"],
                "difficulty_tier": record["difficulty_tier"],
                "initial_failure_class": initial["failure_class"],
                "initial_error_codes": _join(initial["error_codes"]),
                "final_failure_class": final["failure_class"],
                "final_error_codes": _join(final["error_codes"]),
                "attempt_count": len(attempts),
                "attempt_failure_classes": ";".join(
                    f"{attempt['attempt']}:{attempt['outcome']['failure_class']}"
                    for attempt in attempts
                ),
                "repeated_error_codes_supplied": _join(repeated_codes),
                "original_failure_ids_remaining": _join(initial_ids & final_ids),
                "original_failure_ids_fixed": _join(initial_ids - final_ids),
                "terminal_failure_ids_introduced": _join(final_ids - initial_ids),
                "terminal_pattern": terminal_pattern(initial_ids, final_ids),
                "failure_signature_changed_during_loop": any(
                    before != after for before, after in pairwise(snapshots)
                ),
                "any_repair_regression": any(
                    attempt["introduced_failure_ids"] for attempt in attempts
                ),
                "input_tokens_total": sum(int(attempt["input_tokens"]) for attempt in attempts),
                "output_tokens_total": sum(
                    int(attempt["output_tokens"]) for attempt in attempts
                ),
                "latency_seconds_total": sum(
                    float(attempt["latency_seconds"]) for attempt in attempts
                ),
            }
        )

    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        key = (
            case["model"],
            case["initial_failure_class"],
            case["final_failure_class"],
            case["terminal_pattern"],
            case["final_error_codes"],
        )
        grouped[key].append(case)
    summary = [
        {
            "model": key[0],
            "initial_failure_class": key[1],
            "final_failure_class": key[2],
            "terminal_pattern": key[3],
            "final_error_codes": key[4],
            "case_count": len(group),
            "task_ids": _join([case["task_id"] for case in group]),
            "cases_with_regression": sum(bool(case["any_repair_regression"]) for case in group),
        }
        for key, group in sorted(grouped.items())
    ]
    return cases, summary


def _load_seed_groups() -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(FIVE_SEED_RAW.glob("*/*/*/seed-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        grouped[(record["method"], record["model"], record["task_id"])].append(record)
    return grouped


def analyze_seed_sensitivity() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Describe threshold drivers for sensitive cases and subgroup stability counts."""
    environment_rows = _read_csv(FIVE_SEED_ENVIRONMENTS)
    raw_groups = _load_seed_groups()
    sensitive_cases: list[dict[str, Any]] = []
    for environment in environment_rows:
        key = (environment["method"], environment["model"], environment["task_id"])
        records = sorted(raw_groups[key], key=lambda record: int(record["rl_seed"]))
        if len(records) != 5:
            raise ValueError(f"{key}: expected five seed records, found {len(records)}")
        thresholds = records[0]["rl_thresholds"]
        if any(record["rl_thresholds"] != thresholds for record in records):
            raise ValueError(f"{key}: thresholds differ across seeds")
        return_margins = [
            float(record["metrics"]["return_improvement"])
            - float(thresholds["min_return_improvement"])
            for record in records
        ]
        success_margins = [
            float(record["metrics"]["success_improvement"])
            - float(thresholds["min_success_improvement"])
            for record in records
        ]
        return_passes = [margin >= 0 for margin in return_margins]
        success_passes = [margin >= 0 for margin in success_margins]
        exploit_flags = [bool(record["metrics"]["exploit_suspected"]) for record in records]
        expected = [
            return_ok and success_ok and not exploit
            for return_ok, success_ok, exploit in zip(
                return_passes, success_passes, exploit_flags
            )
        ]
        observed = [bool(record["metrics"]["learnable"]) for record in records]
        if expected != observed:
            raise ValueError(f"{key}: frozen learnability flags do not match component metrics")
        if environment["seed_sensitivity"] != "seed_sensitive":
            continue
        sensitive_cases.append(
            {
                "method": environment["method"],
                "model": environment["model"],
                "task_id": environment["task_id"],
                "family": environment["family"],
                "difficulty_tier": environment["difficulty_tier"],
                "learnable_seed_count": sum(observed),
                "learnable_seeds": _join(
                    [str(record["rl_seed"]) for record, passed in zip(records, observed) if passed]
                ),
                "sensitivity_driver": sensitivity_driver(
                    return_passes, success_passes, exploit_flags
                ),
                "return_threshold_flip": len(set(return_passes)) > 1,
                "success_threshold_flip": len(set(success_passes)) > 1,
                "exploit_flag_flip": len(set(exploit_flags)) > 1,
                "return_margin_mean": statistics.fmean(return_margins),
                "return_margin_std": statistics.stdev(return_margins),
                "return_margin_min": min(return_margins),
                "return_margin_max": max(return_margins),
                "return_margin_nearest_threshold": min(abs(value) for value in return_margins),
                "success_margin_mean": statistics.fmean(success_margins),
                "success_margin_std": statistics.stdev(success_margins),
                "success_margin_min": min(success_margins),
                "success_margin_max": max(success_margins),
                "success_margin_nearest_threshold": min(
                    abs(value) for value in success_margins
                ),
                "return_improvement_std": environment["return_improvement_std"],
                "success_improvement_std": environment["success_improvement_std"],
            }
        )

    breakdown_groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in environment_rows:
        dimensions = {
            "overall": "all",
            "method": row["method"],
            "model": row["model"],
            "family": row["family"],
            "difficulty_tier": row["difficulty_tier"],
            "method_model": f"{row['method']}|{row['model']}",
        }
        for dimension, value in dimensions.items():
            breakdown_groups[(dimension, value)].append(row)
    breakdown: list[dict[str, Any]] = []
    for (dimension, value), group in sorted(breakdown_groups.items()):
        seed_counts = Counter(round(float(row["learnable_seed_fraction"]) * 5) for row in group)
        breakdown.append(
            {
                "dimension": dimension,
                "value": value,
                "n_gated_environments": len(group),
                "stable_learnable": sum(
                    row["seed_sensitivity"] == "stable_learnable" for row in group
                ),
                "stable_not_learnable": sum(
                    row["seed_sensitivity"] == "stable_not_learnable" for row in group
                ),
                "seed_sensitive": sum(
                    row["seed_sensitivity"] == "seed_sensitive" for row in group
                ),
                "seed_sensitive_rate": sum(
                    row["seed_sensitivity"] == "seed_sensitive" for row in group
                )
                / len(group),
                **{f"learnable_on_{count}_seeds": seed_counts[count] for count in range(6)},
            }
        )
    return sensitive_cases, breakdown


def build_claim_ledger(
    consolidated: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    sensitive: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build the locked evidence-to-wording claim ledger."""
    totals = {
        "prompts": sum(int(row["prompt_count"]) for row in consolidated),
        "gated": sum(int(row["fully_gated_count"]) for row in consolidated),
        "seed_zero": sum(int(row["seed_zero_learnable_count"]) for row in consolidated),
        "five_seed": sum(int(row["five_seed_learnable_count"]) for row in consolidated),
        "five_seed_denominator": sum(
            int(row["five_seed_normalization_denominator"]) for row in consolidated
        ),
        "stable_learnable": sum(int(row["stable_learnable"]) for row in consolidated),
        "stable_not": sum(int(row["stable_not_learnable"]) for row in consolidated),
    }
    repair = {row["model"]: row for row in _read_csv(REPAIR_OVERALL)}
    gpt = repair["openai/gpt-5.4-nano-2026-03-17"]
    repair_evidence = (
        f"GPT frozen Arm B: {gpt['no_repair_success_count']}/120 without repair, "
        f"{gpt['one_repair_success_count']}/120 after one repair, and "
        f"{gpt['three_repair_success_count']}/120 after up to three; "
        f"{len([row for row in unresolved if row['model'] == gpt['model']])} remained unresolved."
    )
    return [
        {
            "claim_id": "C1",
            "claim": "Repair improves structural success.",
            "status": "supported",
            "evidence": repair_evidence,
            "required_wording": "Frozen-input repair increased fully validated success, with the largest gain on attempt 1.",
            "scope": "Frozen Arm B first passes; maximum three repair attempts.",
        },
        {
            "claim_id": "C2",
            "claim": "Repair fully explains the GPT Arm B-to-C difference.",
            "status": "not_supported",
            "evidence": "Repair recovered 68 of the observed 80 additional successes and reached 106/120, versus 118/120 in independently generated Arm C.",
            "required_wording": "Repair accounts for 68/80 (85%) of the observed GPT increase but does not reproduce the full Arm C result.",
            "scope": "Comparison of the frozen ablation with the independently generated Arm C run.",
        },
        {
            "claim_id": "C3",
            "claim": "The original single-seed aggregate scores are unusable.",
            "status": "not_supported",
            "evidence": f"The fixed-prompt score changed from {totals['seed_zero']}/{totals['prompts']} at seed 0 to {totals['five_seed']}/{totals['five_seed_denominator']} across five seeds.",
            "required_wording": "The aggregate score is similar across five seeds, while per-environment labels can remain seed-sensitive.",
            "scope": "Fixed 8,000-step PPO smoke test and frozen thresholds.",
        },
        {
            "claim_id": "C4",
            "claim": "Individual environment learnability labels are seed-stable.",
            "status": "not_supported",
            "evidence": f"{len(sensitive)}/{totals['gated']} gated environments changed learnability outcome across seeds; {totals['stable_learnable']} were positive for all five and {totals['stable_not']} were negative for all five.",
            "required_wording": "Individual outcomes exhibit material seed sensitivity and should be reported as five-seed fractions or stability classes.",
            "scope": "The 804 fully gated stored environments.",
        },
        {
            "claim_id": "C5",
            "claim": "Structural validity implies learnability.",
            "status": "not_supported",
            "evidence": f"{totals['gated']}/{totals['prompts']} records passed the full gate, while the five-seed fixed-prompt score was {totals['five_seed']}/{totals['five_seed_denominator']}.",
            "required_wording": "Passing structural, execution, and reachability checks does not imply meeting the PPO learnability criterion under budget.",
            "scope": "EnvForge-Bench v1, three models, Arms A-C, 8,000-step PPO budget.",
        },
        {
            "claim_id": "C6",
            "claim": "Structural validity is decoupled from learnability.",
            "status": "supported_with_qualification",
            "evidence": f"The full gate passed for {totals['gated']}/{totals['prompts']} records, but only {totals['stable_learnable']}/{totals['gated']} gated environments were learnable for all five seeds.",
            "required_wording": "Structural validity is descriptively decoupled from learnability under the fixed 8,000-step PPO smoke-test budget.",
            "scope": "Descriptive benchmark result; not statistical independence, convergence, or theoretical learnability.",
        },
    ]


def summarize_sensitivity_drivers(sensitive: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count the frozen learnability components that flip across seeds."""
    grouped = Counter(row["sensitivity_driver"] for row in sensitive)
    return [
        {
            "sensitivity_driver": driver,
            "case_count": count,
            "case_fraction": count / len(sensitive),
        }
        for driver, count in sorted(grouped.items())
    ]


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join("---" for _ in headers) + "|",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
    )


def write_observations(
    consolidated: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    sensitive: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> None:
    """Write the integrated descriptive results and separate claim ledger."""
    total_prompts = sum(int(row["prompt_count"]) for row in consolidated)
    total_gated = sum(int(row["fully_gated_count"]) for row in consolidated)
    total_reachable = sum(int(row["reachability_pass_count"]) for row in consolidated)
    total_seed_zero = sum(int(row["seed_zero_learnable_count"]) for row in consolidated)
    total_five = sum(int(row["five_seed_learnable_count"]) for row in consolidated)
    total_five_denominator = sum(
        int(row["five_seed_normalization_denominator"]) for row in consolidated
    )
    total_stable_yes = sum(int(row["stable_learnable"]) for row in consolidated)
    total_stable_no = sum(int(row["stable_not_learnable"]) for row in consolidated)
    repair = _read_csv(REPAIR_OVERALL)
    repair_by_model = {row["model"]: row for row in repair}

    structural_rows = [
        [
            row["arm"].split(" — ")[0],
            MODEL_LABELS[row["model"]],
            _pct(int(row["schema_valid_count"]), 120),
            _pct(int(row["execution_valid_count"]), 120),
            _pct(int(row["reachability_pass_count"]), 120),
            _pct(int(row["fully_gated_count"]), 120),
            _pct(int(row["seed_zero_learnable_count"]), 120),
            _pct(int(row["five_seed_learnable_count"]), 600),
        ]
        for row in consolidated
    ]
    repair_rows = [
        [
            MODEL_LABELS[row["model"]],
            _pct(int(row["no_repair_success_count"]), 120),
            _pct(int(row["one_repair_success_count"]), 120),
            _pct(int(row["three_repair_success_count"]), 120),
            str(row["success_on_attempt_1"]),
            str(row["success_on_attempt_2"]),
            str(row["success_on_attempt_3"]),
            str(row["cases_with_regression"]),
        ]
        for row in repair
    ]
    stability_rows = [
        [
            row["arm"].split(" — ")[0],
            MODEL_LABELS[row["model"]],
            str(row["fully_gated_count"]),
            str(row["stable_learnable"]),
            str(row["stable_not_learnable"]),
            str(row["seed_sensitive"]),
            f"{100 * float(row['seed_sensitive_rate_gated']):.7f}%",
        ]
        for row in consolidated
    ]

    gpt = repair_by_model["openai/gpt-5.4-nano-2026-03-17"]
    max_return = max(
        _read_csv(FIVE_SEED_ENVIRONMENTS), key=lambda row: float(row["return_improvement_std"])
    )
    max_success = max(
        _read_csv(FIVE_SEED_ENVIRONMENTS),
        key=lambda row: float(row["success_improvement_std"]),
    )
    driver_counts = Counter(row["sensitivity_driver"] for row in sensitive)
    unresolved_patterns = Counter(row["terminal_pattern"] for row in unresolved)
    unresolved_regressions = sum(bool(row["any_repair_regression"]) for row in unresolved)
    text = f"""# Observations — Repair Ablation and Five-Seed PPO Stress Test

This section reports the frozen-first-pass repair ablation and the five-seed PPO
re-evaluation of the existing EnvForge-Bench environments. Structural outcomes
were measured over 120 prompts per model–arm cell. PPO outcomes used seeds
{{0,1,2,3,4}}, a fixed 8,000-step budget, and the frozen learnability thresholds.
Counts are exact; displayed percentages contain seven decimal places.

## Structural and learnability results

{_markdown_table(['Arm', 'Model', 'Schema valid', 'Execution valid', 'Reachability pass', 'Fully gated', 'Seed-0 learnable', 'Five-seed fixed-prompt score'], structural_rows)}

Across the nine cells, {total_reachable}/{total_prompts} records reported a
reachability pass and {total_gated}/{total_prompts} passed the complete schema,
execution, and reachability gate. The three-record difference comprised Arm C
records with `solvable=true` and `execution_valid=false`. PPO was evaluated for
exactly the {total_gated} fully gated records.

The original seed-0 learnability score was {_pct(total_seed_zero, total_prompts)}.
The corresponding five-seed fixed-prompt score was
{_pct(total_five, total_five_denominator)}. Across cells, the largest positive
difference was observed for Gemini 3 Flash Arm B, from 17/120 to 102/600, a
difference of 2.8333333 percentage points. The largest negative difference was
observed for GPT-5.4 Nano Arm A, from 18/120 to 85/600, a difference of
-0.8333333 percentage points.

## Frozen-first-pass repair ablation

{_markdown_table(['Model', 'No repair', 'One repair', 'Up to three', 'First success A1', 'A2', 'A3', 'Cases with regression'], repair_rows)}

For GPT-5.4 Nano, the fixed Arm B inputs increased from
{gpt['no_repair_success_count']}/120 without repair to
{gpt['one_repair_success_count']}/120 after one attempt and
{gpt['three_repair_success_count']}/120 after up to three attempts. First
success occurred on attempts 1, 2, and 3 for {gpt['success_on_attempt_1']},
{gpt['success_on_attempt_2']}, and {gpt['success_on_attempt_3']} cases,
respectively. The up-to-three result remained 12 cases below the independently
generated Arm C result of 118/120. Repair therefore recovered 68 of the 80
additional successes observed between the original GPT Arm B and Arm C cells.

After three attempts, {len(unresolved)} initially failed cases remained
unresolved: {sum(row['model'] == 'google/gemini-3-flash-preview' for row in unresolved)}
for Gemini 3 Flash,
{sum(row['model'] == 'google/gemini-3.1-flash-lite-preview' for row in unresolved)}
for Gemini 3.1 Flash Lite, and
{sum(row['model'] == 'openai/gpt-5.4-nano-2026-03-17' for row in unresolved)}
for GPT-5.4 Nano.

Of these unresolved cases, {unresolved_patterns['replaced_by_new_failure']}
ended with failure identifiers disjoint from their original identifiers,
{unresolved_patterns['persistent_same_failure_ids']} retained the same failure
identifiers, and {unresolved_patterns['persistent_with_changes']} retained at
least one original identifier while also changing the terminal signature. A
repair regression was recorded in {unresolved_regressions}/{len(unresolved)}
unresolved cases.

## Seed sensitivity

{_markdown_table(['Arm', 'Model', 'Gated environments', 'Stable learnable', 'Stable not learnable', 'Seed-sensitive', 'Seed-sensitive rate'], stability_rows)}

Of the {total_gated} gated environments, {total_stable_yes} were learnable for
all five seeds, {total_stable_no} were not learnable for any seed, and
{len(sensitive)} were seed-sensitive. These counts correspond to
{100 * total_stable_yes / total_gated:.7f}%,
{100 * total_stable_no / total_gated:.7f}%, and
{100 * len(sensitive) / total_gated:.7f}%, respectively.

The success-improvement threshold flipped across seeds in all
{len(sensitive)} sensitive cases. The return-improvement threshold also
flipped in
{driver_counts['return_threshold+success_threshold'] + driver_counts['return_threshold+success_threshold+exploit_flag']}
cases, and the exploit flag changed in
{driver_counts['success_threshold+exploit_flag'] + driver_counts['return_threshold+success_threshold+exploit_flag']}
cases. The joint driver counts were
{driver_counts['return_threshold+success_threshold']} for return plus success,
{driver_counts['return_threshold+success_threshold+exploit_flag']} for return
plus success plus exploit,
{driver_counts['success_threshold']} for success only, and
{driver_counts['success_threshold+exploit_flag']} for success plus exploit.

The largest return-improvement standard deviation was observed for
{MODEL_LABELS[max_return['model']]} {ARM_LABELS[max_return['method']].split(' — ')[0]}
task `{max_return['task_id']}`: mean {float(max_return['return_improvement_mean']):.6f},
standard deviation {float(max_return['return_improvement_std']):.6f}, minimum
{float(max_return['return_improvement_min']):.6f}, and maximum
{float(max_return['return_improvement_max']):.6f}. The largest
success-improvement standard deviation was observed for
{MODEL_LABELS[max_success['model']]} {ARM_LABELS[max_success['method']].split(' — ')[0]}
task `{max_success['task_id']}`: mean
{float(max_success['success_improvement_mean']):.6f}, standard deviation
{float(max_success['success_improvement_std']):.6f}, minimum
{float(max_success['success_improvement_min']):.6f}, and maximum
{float(max_success['success_improvement_max']):.6f}.

## Observable relationship between structural and PPO outcomes

The Arm C cells passed the full structural gate for 111/120 Gemini 3 Flash,
120/120 Gemini 3.1 Flash Lite, and 117/120 GPT-5.4 Nano records. Their
five-seed fixed-prompt learnability scores were 103/600, 88/600, and 86/600,
respectively. Thus, the high structural pass rates did not coincide with
similarly high rates of meeting the frozen PPO criterion.
"""
    OBSERVATIONS_PATH.write_text(text, encoding="utf-8")

    claim_rows = [
        [
            row["claim_id"],
            row["claim"],
            row["status"],
            row["required_wording"],
        ]
        for row in claims
    ]
    claim_text = f"""# EnvForge-Bench Claim Ledger

This ledger separates empirical observations from permitted interpretation.
Every evidence statement is derived from `results/processed/consolidated_stress_test.csv`,
`results/processed/repair_ablation_overall.csv`, or the append-only stress-test records.

{_markdown_table(['ID', 'Claim', 'Status', 'Required wording'], claim_rows)}

The term *learnability* must always be qualified as measurable learning under
the frozen 8,000-step PPO smoke-test budget. The results do not establish
theoretical learnability, convergence, or statistical independence.
"""
    CLAIM_LEDGER_MD_PATH.write_text(claim_text, encoding="utf-8")


def main() -> int:
    consolidated = consolidate_results()
    unresolved, unresolved_summary = analyze_unresolved_repairs()
    sensitive, breakdown = analyze_seed_sensitivity()
    sensitivity_drivers = summarize_sensitivity_drivers(sensitive)
    claims = build_claim_ledger(consolidated, unresolved, sensitive)
    _write_csv(CONSOLIDATED_PATH, consolidated)
    _write_csv(UNRESOLVED_CASES_PATH, unresolved)
    _write_csv(UNRESOLVED_SUMMARY_PATH, unresolved_summary)
    _write_csv(SENSITIVE_CASES_PATH, sensitive)
    _write_csv(SENSITIVITY_BREAKDOWN_PATH, breakdown)
    _write_csv(SENSITIVITY_DRIVERS_PATH, sensitivity_drivers)
    _write_csv(CLAIM_LEDGER_PATH, claims)
    write_observations(consolidated, unresolved, sensitive, claims)
    print(
        f"wrote {len(consolidated)} consolidated cells, {len(unresolved)} unresolved "
        f"repairs, {len(sensitive)} seed-sensitive cases, and {len(claims)} claims"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
