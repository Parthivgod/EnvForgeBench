"""Multi-seed RL evaluation on a subset (PRD §34: multiple RL seeds).

Re-evaluates already-generated DSL specs (from Arm B records) under
additional RL seeds — no new LLM calls, so this needs no credentials.
Subset: every 4th task (30 tasks, stratified across families/tiers by
construction of the ordered prompt file). Records are saved with the
alternate ``generation_seed`` and an ``rl_seed_rerun`` marker.
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.runner import save_record  # noqa: E402
from envforge.compiler.compiler import compile_environment  # noqa: E402
from envforge.rl_eval.ppo import run_ppo_smoke_test  # noqa: E402
from envforge.rl_eval.thresholds import default_thresholds  # noqa: E402
from envforge.validators.schema import validate_schema  # noqa: E402

ARM = "structured"
MODEL_SLUG = "anthropic-claude-sonnet-5-default"
EXTRA_SEEDS = (1, 2)
STRIDE = 4  # every 4th task -> 30 of 120


def main() -> int:
    raw = REPO_ROOT / "results" / "raw"
    base_records = sorted(
        raw.glob(f"{ARM}_{MODEL_SLUG}_*_0.json"))
    subset = base_records[::STRIDE]
    print(f"re-evaluating {len(subset)} tasks x {len(EXTRA_SEEDS)} seeds")
    thresholds = default_thresholds()
    for path in subset:
        base = json.loads(path.read_text(encoding="utf-8"))
        dsl = base.get("final_dsl")
        if not dsl or not base.get("final", {}).get("solvable"):
            continue  # RL only ever ran on valid+solvable designs
        for seed in EXTRA_SEEDS:
            out_path = raw / f"{ARM}_{MODEL_SLUG}_{base['task_id']}_{seed}.json"
            if out_path.exists():
                continue
            spec, report = validate_schema(dsl)
            if not report.passed:
                continue
            env = compile_environment(spec)
            try:
                metrics = run_ppo_smoke_test(
                    env, timesteps=15_000, seed=seed, thresholds=thresholds)
            finally:
                env.close()
            record = dict(base)
            record["generation_seed"] = seed
            record["rl"] = metrics.to_dict()
            record["final"]["learnable"] = metrics.learnable
            record["rl_seed_rerun"] = True
            record["rl_seed_rerun_from"] = path.name
            save_record(raw, record)
            print(f"{base['task_id']} seed={seed} "
                  f"learnable={metrics.learnable}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
