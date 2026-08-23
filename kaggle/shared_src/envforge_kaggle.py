"""Shared Kaggle-Benchmarks scaffolding for EnvForge Arms A/B/C.

Single source of truth for the three arm notebooks: they import THIS module
(from the envforge-bench-core dataset) and differ only in the arm constant.
The evaluation logic itself is the local ``benchmark.runner`` — the exact
same validators/compiler/RL code as the local framework, packaged for
Kaggle (KAGGLE_IMPLEMENTATION_PROMPT Step 1 single-source-of-truth rule).

Kaggle-specific deviation, documented per Step 5 of the implementation
prompt: the RL smoke-test budget here is 8,000 timesteps (session-budget
sized), NOT the local frozen 15k-30k. Results produced with this module
must be labeled "learnability @ 8k steps (Kaggle budget)".
"""

from __future__ import annotations

import json
import pathlib
import sys
import zipfile

KAGGLE_SMOKE_TEST_STEPS = 8000

# Kaggle-budget variant of the frozen learnability thresholds. Structure is
# identical to benchmark/v1/benchmark_config.yaml; only the timestep budget
# differs (documented deviation, results labeled accordingly).
KAGGLE_THRESHOLDS_DICT = {
    "min_return_improvement": 1.0,
    "min_success_improvement": 0.2,
    "min_timesteps": KAGGLE_SMOKE_TEST_STEPS,
    "max_timesteps": KAGGLE_SMOKE_TEST_STEPS,
}


def install_core() -> None:
    """Locate the attached envforge-bench-core dataset and import envforge.

    Handles both layouts: an unzipped ``envforge/`` package directory, or an
    ``envforge.zip`` (unpacked into a working directory).
    """
    candidates = ["/kaggle/input", "../input", "input", "."]
    for base in candidates:
        root = pathlib.Path(base)
        if not root.exists():
            continue
        for dataset_dir in root.iterdir():
            if not dataset_dir.is_dir():
                continue
            if (dataset_dir / "envforge" / "dsl").is_dir():
                sys.path.insert(0, str(dataset_dir))
                return
            zip_path = dataset_dir / "envforge.zip"
            if zip_path.exists():
                target = pathlib.Path("/kaggle/working/envforge_core")
                if not (target / "envforge" / "dsl").exists():
                    with zipfile.ZipFile(zip_path) as zf:
                        zf.extractall(target)
                sys.path.insert(0, str(target))
                return
    raise FileNotFoundError(
        "envforge-bench-core dataset not attached (expected /kaggle/input/"
        "envforge-bench-core containing envforge/ or envforge.zip)"
    )


def load_benchmark_files() -> tuple[list[dict], dict[str, dict]]:
    """Load prompts + annotations from the attached envforge-bench-v1 dataset."""
    for base in ("/kaggle/input", "../input", "input", "."):
        root = pathlib.Path(base)
        for dataset_dir in root.glob("*envforge-bench-v1*"):
            prompts_file = dataset_dir / "prompts.jsonl"
            if prompts_file.exists():
                prompts = [json.loads(line) for line in prompts_file
                           .read_text(encoding="utf-8").splitlines() if line.strip()]
                annotations = {
                    json.loads(line)["id"]: json.loads(line)
                    for line in (dataset_dir / "annotations.jsonl")
                    .read_text(encoding="utf-8").splitlines() if line.strip()
                }
                return prompts, annotations
    raise FileNotFoundError("envforge-bench-v1 dataset not attached")


class KbenchBackend:
    """Adapter: kbench llm -> envforge GeneratorBackend protocol."""

    def __init__(self, llm):
        self.name = getattr(llm, "name", None) or "kbench-model"
        self._llm = llm

    def generate(self, prompt: str, system: str | None = None) -> str:
        if system:
            return self._llm.prompt(f"{system}\n\n{prompt}")
        return self._llm.prompt(prompt)


def evaluate_arm(arm: str, llm, limit: int | None = None,
                 subset: list[str] | None = None):
    """Run one arm over the benchmark; per-task JSON under results/raw/.

    Returns the (mean, std) solvable rate for the leaderboard; full
    per-example records are persisted as the real research artifact.
    """
    import numpy as np

    from benchmark.runner import run_one, save_record  # type: ignore
    from envforge.rl_eval.thresholds import thresholds_from_dict

    install_core()
    prompts, annotations = load_benchmark_files()
    if subset:
        prompts = [p for p in prompts if p["id"] in subset]
    if limit:
        prompts = prompts[:limit]

    thresholds = thresholds_from_dict(KAGGLE_THRESHOLDS_DICT)
    backend = KbenchBackend(llm)

    out_root = pathlib.Path("results/raw")
    flags = []
    for task in prompts:
        record = run_one(
            backend, arm, task, annotations[task["id"]],
            timesteps=KAGGLE_SMOKE_TEST_STEPS, seed=0,
            thresholds=thresholds,
        )
        record["rl_budget_label"] = "learnability @ 8k steps (Kaggle budget)"
        record["rl_thresholds"] = KAGGLE_THRESHOLDS_DICT
        save_record(out_root, record)
        final = record.get("final", {})
        flags.append(
            1.0 if (final.get("schema_valid") and final.get("execution_valid")
                    and final.get("solvable")) else 0.0
        )
    summary = {
        "arm": arm,
        "model": backend.name,
        "timesteps": KAGGLE_SMOKE_TEST_STEPS,
        "budget_label": "learnability @ 8k steps (Kaggle budget)",
        "records": len(flags),
        "solvable_rate_mean": float(np.mean(flags)) if flags else 0.0,
    }
    pathlib.Path("results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    mean = float(np.mean(flags)) if flags else 0.0
    std = float(np.std(flags)) if flags else 0.0
    return mean, std
