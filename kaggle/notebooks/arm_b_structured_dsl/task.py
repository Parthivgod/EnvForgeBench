# %%
"""EnvForge-Bench Arm B — Structured DSL generation (Kaggle task).

Prompt + DSL schema description + frozen few-shot -> EnvForge DSL ->
compiler + validators + RL. On schema failure the failure is recorded and
NOT retried (retry is Arm C's contribution; blurring them invalidates RQ7).
"""

# %%
import kaggle_benchmarks as kbench

ARM = "structured"

# bootstrap: make the shared core dataset importable
import pathlib  # noqa: E402
import sys  # noqa: E402

for _base in ("/kaggle/input", "../input", "input", "."):
    for _dir in pathlib.Path(_base).glob("*envforge-bench-core*"):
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
    import envforge_kaggle as ek

    return ek.evaluate_arm(ARM, llm)


envforge_arm_b.run(kbench.llm)
