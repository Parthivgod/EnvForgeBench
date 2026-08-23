"""Orchestrate a full benchmark run for one or all arms.

The Kaggle Model Proxy key expires hourly, so this wrapper runs the
benchmark runner in ~45-minute passes, refreshing credentials between
passes. Records already present are skipped (the runner is resumable), so
each pass continues where the previous stopped. Infra errors (auth/quota)
raise inside the runner and kill the current pass; the next pass retries
them after a key refresh.

Usage:
    python experiments/run_all_arms.py --arm structured --model <slug>
    python experiments/run_all_arms.py --all --model <slug>
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PYTHON = sys.executable
PASS_MINUTES = 45


def refresh_key() -> bool:
    proc = subprocess.run(
        [PYTHON, "-m", "kaggle", "b", "auth", "-y"],
        capture_output=True, text=True, cwd=str(REPO_ROOT),
    )
    ok = proc.returncode == 0
    print(f"key refresh {'ok' if ok else 'FAILED'}", flush=True)
    if not ok:
        print(proc.stderr[-500:], flush=True)
    return ok


def run_pass(arm: str, model: str, seed: int) -> int:
    env = dict(os.environ)
    for line in (REPO_ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            env[key.strip()] = value.strip()
    env.setdefault("OMP_NUM_THREADS", "2")
    cmd = [
        PYTHON, str(REPO_ROOT / "experiments" / "run_benchmark.py"),
        "--arm", arm, "--model", model, "--seed", str(seed), "--sleep", "1",
    ]
    return subprocess.run(cmd, env=env, cwd=str(REPO_ROOT),
                          timeout=PASS_MINUTES * 60 + 600).returncode


def records_present(arm: str, model: str) -> int:
    import re

    slug = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")
    return len(list((REPO_ROOT / "results" / "raw").glob(
        f"{arm}_{slug}_*_*.json")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["direct_code", "structured",
                                          "structured_repair"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    arms = (["direct_code", "structured", "structured_repair"]
            if args.all else [args.arm])
    target = {arm: 120 for arm in arms}

    for attempt in range(1, 12):
        for arm in arms:
            have = records_present(arm, args.model)
            if have >= target[arm]:
                print(f"{arm}: {have} records — complete", flush=True)
                continue
            print(f"--- pass {attempt}: {arm} ({have}/{target[arm]}) ---",
                  flush=True)
            refresh_key()
            try:
                run_pass(arm, args.model, args.seed)
            except subprocess.TimeoutExpired:
                print(f"pass timed out after {PASS_MINUTES}+ min", flush=True)
        if all(records_present(arm, args.model) >= target[arm] for arm in arms):
            print("ALL ARMS COMPLETE", flush=True)
            return 0
        time.sleep(30)
    print("gave up after 12 passes — run again to resume", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
