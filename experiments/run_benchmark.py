"""Run the EnvForge-Bench benchmark for one arm/model (PRD §32).

Usage:
    python experiments/run_benchmark.py --arm structured --model <slug> \
        [--limit N] [--timesteps 15000] [--seed 0] [--sleep 1.5]

Appends one raw JSON per attempt under results/raw/ (append-only; existing
records are skipped, so the script is resumable). Failed generations are
kept as data.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmark.runner import (  # noqa: E402
    load_benchmark,
    make_backend,
    record_path,
    run_one,
    save_record,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True,
                        choices=["direct_code", "structured",
                                 "structured_repair"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="run only the first N tasks (pilot)")
    parser.add_argument("--timesteps", type=int, default=15_000,
                        help="PPO smoke-test budget (frozen range 15k-30k)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=1.5,
                        help="seconds between LLM calls (rate-limit safety)")
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "raw"))
    args = parser.parse_args()

    if not (15_000 <= args.timesteps <= 30_000):
        print("refusing: timesteps outside the frozen 15k-30k budget",
              file=sys.stderr)
        return 2

    bench_dir = REPO_ROOT / "benchmark" / "v1"
    prompts, annotations = load_benchmark(bench_dir)
    if args.limit:
        prompts = prompts[: args.limit]

    backend = make_backend(args.model)
    out_dir = pathlib.Path(args.out)

    done = skipped = 0
    for i, task in enumerate(prompts, 1):
        path = record_path(out_dir, args.arm, args.model, task["id"],
                           args.seed)
        if path.exists():
            skipped += 1
            continue
        t0 = time.time()
        try:
            record = run_one(
                backend, args.arm, task, annotations[task["id"]],
                timesteps=args.timesteps, seed=args.seed,
            )
            save_record(out_dir, record)
            done += 1
            final = record.get("final", {})
            print(
                f"[{i:>3}/{len(prompts)}] {task['id']} "
                f"schema={final.get('schema_valid')} "
                f"exec={final.get('execution_valid')} "
                f"solvable={final.get('solvable')} "
                f"learnable={final.get('learnable')} "
                f"({time.time() - t0:.1f}s)", flush=True,
            )
        except Exception as exc:  # noqa: BLE001 — never kill the whole run
            print(f"[{i:>3}/{len(prompts)}] {task['id']} RUNNER-ERROR "
                  f"{type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.sleep)
    print(f"done: {done} new, {skipped} already present", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
