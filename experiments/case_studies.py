"""Select and render the five PRD §36 case studies from raw records.

Writes paper/notes/case_studies.md. Selection is deterministic (first match
by task_id order) and every study cites its raw record file.
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "results" / "raw"
OUT = REPO_ROOT / "paper" / "notes" / "case_studies.md"


def load() -> list[dict]:
    records = []
    for path in sorted(RAW_DIR.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            record["_file"] = path.name
            records.append(record)
        except (OSError, json.JSONDecodeError):
            continue
    return records


def final(record: dict) -> dict:
    return record.get("final", {})


def render(record: dict) -> str:
    f = final(record)
    rl = record.get("rl") or {}
    lines = [
        f"### {record['task_id']} — {record.get('method')} ({record.get('model')})",
        "",
        f"Raw record: `results/raw/{record['_file']}`",
        "",
        "**Prompt:**",
        "",
        f"> {record.get('prompt', '(see benchmark/v1/prompts.jsonl)')}"[:1200],
        "",
        "**Outcome:**",
        "",
        f"- schema_valid: {f.get('schema_valid')}  "
        f"execution_valid: {f.get('execution_valid')}  "
        f"solvable: {f.get('solvable')}  "
        f"learnable: {f.get('learnable')}",
        f"- constraint_match: {f.get('constraint_match')}",
        f"- failure labels: {', '.join(record.get('failure_labels') or []) or 'none'}",
        f"- repairs: {len(record.get('repairs') or [])}"
        if record.get("method") == "structured_repair" else
        f"- repairs: n/a (not a repair arm)",
        f"- error: {str(record.get('error'))[:300] or 'none'}",
    ]
    if rl:
        lines += [
            f"- RL: baseline {rl.get('baseline_return'):.2f} → trained "
            f"{rl.get('trained_return'):.2f} "
            f"(success {rl.get('baseline_success_rate')} → "
            f"{rl.get('trained_success_rate')}); "
            f"{rl.get('learnability_reason')}",
        ]
    validator_errors = record.get("validator_errors") or []
    if validator_errors:
        lines += ["", "**Validator evidence:**", ""]
        lines += [f"- [{e['code']}] {e['path']}: {e['message']}"
                  for e in validator_errors[:6]]
    lines += ["", "**Interpretation:**", ""]
    return "\n".join(lines)


def main() -> int:
    records = load()
    if not records:
        print("no records", file=sys.stderr)
        return 1

    by_task = {}
    for record in records:
        by_task.setdefault(record["task_id"], {})[record["method"]] = record

    def pick(predicate):
        for task_id in sorted(by_task):
            for record in by_task[task_id].values():
                if predicate(record):
                    return record
        return None

    studies = [
        ("Case 1 — direct code fails while DSL succeeds",
         lambda r: (r.get("method") == "direct_code"
                    and final(r).get("solvable") is False
                    and any(m.get("method") == "structured"
                            and final(m).get("solvable")
                            for m in by_task.get(r["task_id"], {}).values()))),
        ("Case 2 — structurally valid but unreachable",
         lambda r: (r.get("method") == "structured"
                    and final(r).get("schema_valid")
                    and final(r).get("solvable") is False)),
        ("Case 3 — reward diagnostic flags what API checks miss",
         lambda r: (r.get("method") == "structured"
                    and bool(r.get("reward_warnings"))
                    and final(r).get("execution_valid"))),
        ("Case 4 — repair successfully fixes an environment",
         lambda r: (r.get("method") == "structured_repair"
                    and r.get("repairs")
                    and not final(r).get("solvable") is None
                    and (final(r).get("solvable")
                         or final(r).get("execution_valid")))),
        ("Case 5 — executes and is solvable but not learnable in budget",
         lambda r: (r.get("method") == "structured"
                    and final(r).get("execution_valid")
                    and final(r).get("solvable")
                    and final(r).get("learnable") is False)),
    ]

    sections = ["# Case studies (PRD §36)", "",
                "Selected deterministically from results/raw/ by "
                "experiments/case_studies.py; regenerate with `python "
                "experiments/case_studies.py`.", ""]
    interpretations = [
        "The same task, the same model: unrestricted code generation "
        "produced an environment whose objective is unreachable, "
        "while the structured DSL formulation solved it.",
        "Perfect syntax and a working Gymnasium API say nothing about "
        "solvability — only the deterministic BFS check catches this.",
        "Heuristic reward diagnostics (labeled as such) surface "
        "incentive problems that schema and execution checks cannot see.",
        "Validator feedback plus a smallest-change repair prompt turned a "
        "failing design into a passing one.",
        "Executable and solvable are still not learnable: no measurable PPO "
        "improvement under the frozen budget (F15, smoke-test language — "
        "not a learnability proof).",
    ]
    found = 0
    for idx, (title, predicate) in enumerate(studies):
        record = pick(predicate)
        if record is None:
            sections += [f"## {title}", "", "_No matching record in the "
                         "current raw set._", ""]
            continue
        found += 1
        sections += [f"## {title}", "", render(record), "",
                     interpretations[idx], ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(sections), encoding="utf-8")
    print(f"wrote {OUT} ({found}/5 studies matched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
