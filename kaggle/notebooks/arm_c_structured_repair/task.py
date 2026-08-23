# %%
"""EnvForge-Bench Arm C — Structured DSL + validation + repair (Kaggle task).

Arm B plus a repair loop: structured validator error report -> LLM makes
the smallest fix -> full suite re-validated (regression detection), capped
at 3 repair attempts. Every intermediate DSL version is stored.
"""

# %%
import kaggle_benchmarks as kbench

ARM = "structured_repair"

# bootstrap: make the shared core dataset importable. Kaggle mounts task
# datasets under /kaggle/input/datasets/... in benchmark kernels.
import pathlib  # noqa: E402
import sys  # noqa: E402

for _base in ("/kaggle/input/datasets", "/kaggle/input", "../input/datasets",
              "../input", "input", "."):
    for _dir in list(pathlib.Path(_base).glob("*/")) + list(
            pathlib.Path(_base).glob("*/*")):
        if (_dir / "envforge_kaggle.py").exists():
            sys.path.insert(0, str(_dir))


# %%
@kbench.task(
    name="EnvForge Bench Arm C",
    description="Structured DSL + validator-driven repair (max 3) over the "
                "EnvForge-Bench v1 prompt set: first-pass vs post-repair "
                "success, repair regressions, and PPO learnability @ 8k "
                "steps (Kaggle budget).",
)
def envforge_arm_c(llm) -> tuple[float, float]:
    import envforge_kaggle as ek

    return ek.evaluate_arm(ARM, llm)


envforge_arm_c.run(kbench.llm)
