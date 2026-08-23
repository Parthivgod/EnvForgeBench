# %%
"""EnvForge-Bench Arm A — Direct Code generation (Kaggle task).

Naive baseline: raw prompt -> Gymnasium Python. Generated code runs first
in an isolated subprocess (timeout, scrubbed env) before the shared
validators and RL evaluator see it. Arm-specific logic lives in the shared
envforge-bench-core dataset (envforge_kaggle.evaluate_arm) so the three
arms can never drift apart.
"""

# %%
import kaggle_benchmarks as kbench

ARM = "direct_code"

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
    name="EnvForge Bench Arm A",
    description="Direct-code baseline over the EnvForge-Bench v1 prompt "
                "set: structural validity, execution, solvability, and PPO "
                "learnability @ 8k steps (Kaggle budget).",
)
def envforge_arm_a(llm) -> tuple[float, float]:
    import envforge_kaggle as ek

    return ek.evaluate_arm(ARM, llm)


envforge_arm_a.run(kbench.llm)
