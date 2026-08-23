# %%
"""EnvForge-Bench Arm B — Structured DSL generation (Kaggle task).

Prompt + DSL schema description + frozen few-shot -> EnvForge DSL ->
compiler + validators + RL. On schema failure the failure is recorded and
NOT retried (retry is Arm C's contribution; blurring them invalidates RQ7).
"""

# %%
import kaggle_benchmarks as kbench

ARM = "structured"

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
    name="EnvForge Bench Arm B",
    description="Structured-DSL generation over the EnvForge-Bench v1 "
                "prompt set: schema validity, execution, solvability, "
                "constraint match, and PPO learnability @ 8k steps "
                "(Kaggle budget).",
)
def envforge_arm_b(llm) -> tuple[float, float]:
    try:
        import envforge_kaggle as ek
    except ModuleNotFoundError:
        import os

        listing = []
        for base in ("/kaggle/input", "../input", "input", ".", ".."):
            if os.path.isdir(base):
                try:
                    listing.append(
                        f"{base}: {sorted(os.listdir(base))[:20]}")
                except OSError as exc:
                    listing.append(f"{base}: <{exc}>")
        import sys as _sys

        raise RuntimeError(
            f"envforge_kaggle not importable. sys.path={_sys.path[:6]} "
            f"dirs={listing}"
        )
    return ek.evaluate_arm(ARM, llm)


envforge_arm_b.run(kbench.llm)
