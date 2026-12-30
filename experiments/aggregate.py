"""Aggregate raw benchmark records into tables and figures (PRD §33-35).

Everything here is regenerated from results/raw/ — never hand-edited
(AGENTS.md §6). No single aggregate score replaces the component metrics.
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "results" / "raw"
PROCESSED_DIR = REPO_ROOT / "results" / "processed"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

ARM_LABELS = {
    "direct_code": "Direct Code",
    "structured": "Structured DSL",
    "structured_repair": "DSL + Repair",
}


def load_records(raw_dir: pathlib.Path = RAW_DIR) -> list[dict]:
    records = []
    for path in sorted(raw_dir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"warning: skipping unreadable {path.name}: {exc}", file=sys.stderr)
    return records


def primary_records(records: list[dict]) -> list[dict]:
    """Return the one seed-0 generation record used for primary arm comparisons."""
    return [
        record
        for record in records
        if record.get("generation_seed", 0) == 0 and not record.get("rl_seed_rerun", False)
    ]


def multiseed_table(records: list[dict]) -> list[dict]:
    """Summarize RL seed sensitivity without reweighting primary arm tables."""
    rerun_keys = {
        (record.get("method"), record.get("model"), record.get("task_id"))
        for record in records
        if record.get("rl_seed_rerun")
    }
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        key = (record.get("method"), record.get("model"), record.get("task_id"))
        if key in rerun_keys:
            grouped[key].append(record)

    rows = []
    for (arm, model, task_id), group in sorted(grouped.items()):
        group = sorted(group, key=lambda record: record.get("generation_seed", 0))
        seeds = [int(record.get("generation_seed", 0)) for record in group]
        outcomes = [bool(record.get("final", {}).get("learnable")) for record in group]
        rows.append(
            {
                "task_id": task_id,
                "arm": ARM_LABELS.get(arm, arm),
                "model": model,
                "n_seeds": len(seeds),
                "seeds": ";".join(str(seed) for seed in seeds),
                "learnable_count": sum(outcomes),
                "learnable_rate": _rate(outcomes),
                "seed_sensitive": len(set(outcomes)) > 1,
            }
        )
    return rows


def measured_difficulty(record: dict) -> float | None:
    """Transparent difficulty index (PRD §27), 0-10 scale.

    Components: grid area, obstacle density, target count, goal distance,
    resource pressure — each normalized against benchmark-wide maxima.
    Benchmark-specific index, not a universal RL difficulty metric.
    """
    dsl = record.get("final_dsl")
    if not dsl:
        return None
    grid = dsl.get("grid", {})
    w, h = grid.get("width", 0), grid.get("height", 0)
    area = w * h
    obstacles = (dsl.get("objects", {}).get("obstacles") or {}).get("count", 0)
    targets = (dsl.get("objects", {}).get("targets") or {}).get("count", 0)
    dist = record.get("goal_distance")
    resource = dsl.get("resource") or {}
    budget = resource.get("initial_level", 0) or 0
    cost = resource.get("cost_per_move", 0) or 0
    pressure = (dist * cost / budget) if (budget and cost and dist) else 0.0

    parts = [
        min(area / 225.0, 1.0),  # 15x15 = 1.0
        min(obstacles / 20.0, 1.0),
        min(targets / 6.0, 1.0),
        min((dist or 0) / 22.0, 1.0),
        min(pressure / 1.5, 1.0),
    ]
    return round(10.0 * sum(parts) / len(parts), 2)


def _rate(values: list[bool]) -> float:
    return round(sum(1 for v in values if v) / len(values), 4) if values else 0.0


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def fully_gated(final: dict) -> bool:
    """Return whether schema, execution, and reachability all passed."""
    return bool(
        final.get("schema_valid")
        and final.get("execution_valid")
        and final.get("solvable")
    )


def spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation (ties averaged), no scipy dependency."""

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranked = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                ranked[order[k]] = avg_rank
            i = j + 1
        return ranked

    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return round(num / den, 4) if den else None


def summarize_arm(arm: str, records: list[dict]) -> dict:
    rows = [r for r in records if r.get("method") == arm]
    if not rows:
        return {"arm": ARM_LABELS.get(arm, arm), "n": 0}
    finals = [r.get("final", {}) for r in rows]
    firsts = [r.get("first_pass", {}) for r in rows]
    rl_rows = [r["rl"] for r in rows if r.get("rl")]

    if arm == "direct_code":
        # Arm A has no DSL: first-pass = structural check; constraints are
        # not deterministically computable (recorded as None, shown as n/a)
        first_pass_ok = [bool(f.get("schema_valid")) for f in firsts]
    else:
        first_pass_ok = [
            bool(f.get("schema_valid") and f.get("execution_valid") and f.get("solvable"))
            for f in firsts
        ]
    compiled = [
        not any(
            e["code"] == "COMPILE_FAILED"
            for stage in (r.get("validator_reports", {}).values())
            if stage
            for e in stage.get("errors", [])
        )
        for r in rows
    ]
    constraint_matches = [
        f["constraint_match"] for f in finals if f.get("constraint_match") is not None
    ]
    success_improvements = [
        rl["success_improvement"] for rl in rl_rows if "success_improvement" in rl
    ]
    return_improvements = [rl["return_improvement"] for rl in rl_rows if "return_improvement" in rl]
    warning_counts = Counter(w["code"] for r in rows for w in (r.get("reward_warnings") or []))
    repair_counts = [len(r.get("repairs") or []) for r in rows if r.get("repairs")]
    gated = [fully_gated(final) for final in finals]
    return {
        "arm": ARM_LABELS.get(arm, arm),
        "n": len(rows),
        "schema_valid_count": sum(bool(f.get("schema_valid")) for f in finals),
        "schema_valid_rate": _rate([bool(f.get("schema_valid")) for f in finals]),
        "compilation_success_rate": _rate(compiled),
        "execution_valid_count": sum(bool(f.get("execution_valid")) for f in finals),
        "execution_success_rate": _rate([bool(f.get("execution_valid")) for f in finals]),
        "reachability_pass_count": sum(bool(f.get("solvable")) for f in finals),
        "reachability_pass_rate": _rate([bool(f.get("solvable")) for f in finals]),
        "fully_gated_count": sum(gated),
        "fully_gated_rate": _rate(gated),
        "ppo_eligible_count": sum(gated),
        "ppo_eligible_rate": _rate(gated),
        "learnable_count": sum(bool(f.get("learnable")) for f in finals),
        "learnable_rate": _rate([bool(f.get("learnable")) for f in finals]),
        "mean_constraint_match": (_mean(constraint_matches) if constraint_matches else None),
        "first_pass_success_rate": _rate(first_pass_ok),
        "post_repair_success_rate": _rate(
            [
                bool(f.get("schema_valid") and f.get("execution_valid") and f.get("solvable"))
                for f in finals
            ]
        ),
        "mean_repair_count": _mean([float(c) for c in repair_counts]),
        "mean_success_improvement": _mean(success_improvements),
        "mean_return_improvement": _mean(return_improvements),
        "reward_warning_top": "; ".join(
            f"{code}:{count}" for code, count in warning_counts.most_common(5)
        ),
    }


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def group_table(records: list[dict], key: str) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        groups[(record.get("method"), record.get(key))].append(record)
    rows = []
    for (arm, value), rows_in in sorted(groups.items()):
        finals = [r.get("final", {}) for r in rows_in]
        rows.append(
            {
                "arm": ARM_LABELS.get(arm, arm),
                key: value,
                "n": len(rows_in),
                "schema_valid_count": sum(bool(f.get("schema_valid")) for f in finals),
                "schema_valid_rate": _rate([bool(f.get("schema_valid")) for f in finals]),
                "execution_valid_count": sum(
                    bool(f.get("execution_valid")) for f in finals
                ),
                "execution_success_rate": _rate(
                    [bool(f.get("execution_valid")) for f in finals]
                ),
                "reachability_pass_count": sum(bool(f.get("solvable")) for f in finals),
                "reachability_pass_rate": _rate(
                    [bool(f.get("solvable")) for f in finals]
                ),
                "fully_gated_count": sum(fully_gated(f) for f in finals),
                "fully_gated_rate": _rate([fully_gated(f) for f in finals]),
                "learnable_count": sum(bool(f.get("learnable")) for f in finals),
                "learnable_rate": _rate([bool(f.get("learnable")) for f in finals]),
            }
        )
    return rows


def difficulty_table(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        index = measured_difficulty(record)
        if index is None:
            continue
        rows.append(
            {
                "task_id": record["task_id"],
                "arm": record["method"],
                "tier": record.get("difficulty_tier"),
                "requested": {"A": 1, "B": 2, "C": 3, "D": 4}.get(record.get("difficulty_tier"), 0),
                "measured": index,
            }
        )
    return rows


def main() -> int:
    all_records = load_records()
    if not all_records:
        print("no raw records found", file=sys.stderr)
        return 1
    records = primary_records(all_records)
    extra_seed_records = len(all_records) - len(records)
    print(
        f"loaded {len(all_records)} raw records; using {len(records)} primary "
        f"seed-0 records ({extra_seed_records} additional RL seed reruns excluded)"
    )

    arms = sorted({r.get("method") for r in records if r.get("method")})
    summary = [summarize_arm(arm, records) for arm in arms]
    summary = [s for s in summary if s.get("n")]
    write_csv(PROCESSED_DIR / "summary_by_arm.csv", summary)
    write_csv(PROCESSED_DIR / "multiseed_sensitivity.csv", multiseed_table(all_records))

    taxonomy_rows = []
    for arm in arms:
        arm_records = [r for r in records if r.get("method") == arm]
        counter = Counter(label for r in arm_records for label in r.get("failure_labels", []))
        for label, count in sorted(counter.items()):
            taxonomy_rows.append({"arm": ARM_LABELS.get(arm, arm), "label": label, "count": count})
    write_csv(PROCESSED_DIR / "failure_taxonomy.csv", taxonomy_rows)

    write_csv(PROCESSED_DIR / "per_family.csv", group_table(records, "family"))
    write_csv(PROCESSED_DIR / "per_tier.csv", group_table(records, "difficulty_tier"))

    diff_rows = difficulty_table(records)
    write_csv(PROCESSED_DIR / "difficulty.csv", diff_rows)
    tier_means = defaultdict(list)
    for row in diff_rows:
        tier_means[row["tier"]].append(row["measured"])
    agreement_rows = [
        {"tier": tier, "mean_measured": _mean(vals), "n": len(vals)}
        for tier, vals in sorted(tier_means.items())
    ]
    write_csv(PROCESSED_DIR / "difficulty_agreement.csv", agreement_rows)

    # figures
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        # taxonomy distribution
        if taxonomy_rows:
            fig, ax = plt.subplots(figsize=(10, 5))
            labels = sorted({r["label"] for r in taxonomy_rows})
            arm_names = sorted({r["arm"] for r in taxonomy_rows})
            width = 0.8 / max(1, len(arm_names))
            for i, arm_name in enumerate(arm_names):
                counts = [
                    next(
                        (
                            r["count"]
                            for r in taxonomy_rows
                            if r["arm"] == arm_name and r["label"] == label
                        ),
                        0,
                    )
                    for label in labels
                ]
                ax.barh(
                    [j + i * width for j in range(len(labels))],
                    counts,
                    height=width,
                    label=arm_name,
                )
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("count")
            ax.set_title("Failure taxonomy distribution by arm")
            ax.legend()
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / "taxonomy_distribution.png", dpi=150)
            plt.close(fig)

        # sample learning curves
        curves = [
            (r["task_id"], r["method"], r["rl"]["learning_curve"])
            for r in records
            if r.get("rl") and r["rl"].get("learning_curve")
        ]
        if curves:
            fig, ax = plt.subplots(figsize=(8, 5))
            for task_id, arm, curve in curves[:24]:
                ax.plot(
                    [p["timestep"] for p in curve],
                    [p["mean_return"] for p in curve],
                    alpha=0.5,
                    linewidth=1,
                    label=f"{task_id}" if curve is curves[0][2] else None,
                )
            ax.set_xlabel("timestep")
            ax.set_ylabel("mean return (checkpoint eval)")
            ax.set_title("PPO smoke-test learning curves (sample of 24)")
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / "learning_curves.png", dpi=150)
            plt.close(fig)

        # tier vs measured difficulty
        if agreement_rows:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(
                [r["tier"] for r in agreement_rows],
                [r["mean_measured"] for r in agreement_rows],
                marker="o",
            )
            ax.set_xlabel("requested difficulty tier (A=1 .. D=4)")
            ax.set_ylabel("measured difficulty index (0-10)")
            ax.set_title("Requested vs measured difficulty")
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / "tier_vs_measured_difficulty.png", dpi=150)
            plt.close(fig)
    except ImportError:
        print("matplotlib not installed; figures skipped", file=sys.stderr)

    # console summary — full component breakdown, never one scalar
    header = (
        f"{'arm':<16}{'n':>4}{'schema':>8}{'exec':>7}{'reach':>7}"
        f"{'gated':>7}{'learn':>7}{'constraint':>11}{'1st-pass':>9}"
    )
    print(header)
    for row in summary:
        match = row.get("mean_constraint_match")
        match_text = f"{match:>11.2f}" if match is not None else f"{'n/a':>11}"
        print(
            f"{row['arm']:<16}{row['n']:>4}"
            f"{row.get('schema_valid_rate', 0):>8.2f}"
            f"{row.get('execution_success_rate', 0):>7.2f}"
            f"{row.get('reachability_pass_rate', 0):>7.2f}"
            f"{row.get('fully_gated_rate', 0):>7.2f}"
            f"{row.get('learnable_rate', 0):>7.2f}"
            f"{match_text}"
            f"{row.get('first_pass_success_rate', 0):>9.2f}"
        )

    tiers = [float(r["requested"]) for r in diff_rows]
    measured = [float(r["measured"]) for r in diff_rows]
    rho = spearman(tiers, measured)
    if rho is not None:
        print(f"\nrequested-vs-measured difficulty Spearman rho: {rho}")
    print(f"\nwrote tables to {PROCESSED_DIR} and figures to {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
