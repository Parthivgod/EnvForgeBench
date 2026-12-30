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
import os
import pathlib
import sys
import zipfile

KAGGLE_SMOKE_TEST_STEPS = 8000
KAGGLE_MAX_OUTPUT_TOKENS = 4096

# Kaggle-budget variant of the frozen learnability thresholds. Structure is
# identical to benchmark/v1/benchmark_config.yaml; only the timestep budget
# differs (documented deviation, results labeled accordingly).
KAGGLE_THRESHOLDS_DICT = {
    "min_return_improvement": 1.0,
    "min_success_improvement": 0.2,
    "min_timesteps": KAGGLE_SMOKE_TEST_STEPS,
    "max_timesteps": KAGGLE_SMOKE_TEST_STEPS,
}


def _walk_input_files(max_depth: int = 5) -> list[pathlib.Path]:
    """Recursively list files under any plausible Kaggle input root."""
    seen: list[pathlib.Path] = []
    for base in ("/kaggle/input", "../input", "input", ".", ".."):
        root = pathlib.Path(base)
        if not root.is_dir():
            continue
        base_depth = len(root.resolve().parts)
        for current, _dirs, files in os.walk(root):
            depth = len(pathlib.Path(current).resolve().parts) - base_depth
            if depth > max_depth:
                continue
            for name in files:
                seen.append(pathlib.Path(current) / name)
    return seen


def install_core() -> None:
    """Locate the attached envforge-bench-core dataset and import envforge.

    Robust to Kaggle's mounting layout (observed: /kaggle/input/datasets/...)
    — walks the input roots looking for either an unpacked ``envforge/``
    package or ``envforge.zip``.
    """
    import tempfile

    for candidate in _walk_input_files():
        if candidate.name == "envforge.zip":
            target = pathlib.Path(tempfile.gettempdir()) / "envforge_core"
            if not (target / "envforge" / "dsl").exists():
                with zipfile.ZipFile(candidate) as zf:
                    zf.extractall(target)
            sys.path.insert(0, str(target))
            return
    # unzipped layout: a directory named envforge containing dsl/
    for base in ("/kaggle/input", "../input", "input"):
        for candidate in pathlib.Path(base).rglob("envforge/dsl"):
            sys.path.insert(0, str(candidate.parent.parent))
            return
    listing = [str(p) for p in _walk_input_files()[:40]]
    raise FileNotFoundError(f"envforge-bench-core dataset not found; input files seen: {listing}")


def load_benchmark_files() -> tuple[list[dict], dict[str, dict]]:
    """Load prompts + annotations from the attached envforge-bench-v1 dataset."""
    for prompts_file in _walk_input_files():
        if prompts_file.name != "prompts.jsonl":
            continue
        dataset_dir = prompts_file.parent
        annotations_file = dataset_dir / "annotations.jsonl"
        if not annotations_file.exists():
            continue
        prompts = [
            json.loads(line)
            for line in prompts_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        annotations = {
            json.loads(line)["id"]: json.loads(line)
            for line in annotations_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        return prompts, annotations
    raise FileNotFoundError(
        "envforge-bench-v1 dataset (prompts.jsonl + annotations.jsonl) not found"
    )


class KbenchBackend:
    """Adapter: kbench llm -> envforge GeneratorBackend protocol."""

    def __init__(self, llm):
        self.name = getattr(llm, "name", None) or "kbench-model"
        self._llm = llm

    def generate(self, prompt: str, system: str | None = None) -> str:
        extra_api_params = {
            "max_tokens": KAGGLE_MAX_OUTPUT_TOKENS,
        }
        if system:
            return self._llm.prompt(
                f"{system}\n\n{prompt}",
                extra_api_params=extra_api_params,
            )
        return self._llm.prompt(prompt, extra_api_params=extra_api_params)


def _ensure_deps() -> None:
    """Benchmark kernels don't preinstall gymnasium/sb3; pip them (the
    PoC task proved pip works in these kernels)."""
    try:
        import gymnasium  # noqa: F401
        import stable_baselines3  # noqa: F401
    except ImportError:
        import subprocess

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "gymnasium",
                "stable-baselines3",
                "pyyaml",
            ],
            check=True,
        )


def evaluate_arm(arm: str, llm, limit: int | None = None, subset: list[str] | None = None):
    """Run one arm over the benchmark; per-task JSON under results/raw/.

    Returns the (mean, std) solvable rate for the leaderboard; full
    per-example records are persisted as the real research artifact.
    """
    import numpy as np

    _ensure_deps()

    install_core()
    from benchmark.runner import run_one, save_record  # type: ignore
    from envforge.rl_eval.thresholds import thresholds_from_dict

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
            backend,
            arm,
            task,
            annotations[task["id"]],
            timesteps=KAGGLE_SMOKE_TEST_STEPS,
            seed=0,
            thresholds=thresholds,
        )
        record["rl_budget_label"] = "learnability @ 8k steps (Kaggle budget)"
        record["rl_thresholds"] = KAGGLE_THRESHOLDS_DICT
        record["generation_max_output_tokens"] = KAGGLE_MAX_OUTPUT_TOKENS
        save_record(out_root, record)
        final = record.get("final", {})
        flags.append(
            1.0
            if (
                final.get("schema_valid") and final.get("execution_valid") and final.get("solvable")
            )
            else 0.0
        )
    summary = {
        "arm": arm,
        "model": backend.name,
        "timesteps": KAGGLE_SMOKE_TEST_STEPS,
        "generation_max_output_tokens": KAGGLE_MAX_OUTPUT_TOKENS,
        "budget_label": "learnability @ 8k steps (Kaggle budget)",
        "records": len(flags),
        "solvable_rate_mean": float(np.mean(flags)) if flags else 0.0,
    }
    pathlib.Path("results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mean = float(np.mean(flags)) if flags else 0.0
    std = float(np.std(flags)) if flags else 0.0
    return mean, std
