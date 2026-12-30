# EnvForge-Bench on Kaggle

Kaggle-hosted Arms A–C of EnvForge-Bench, per `docs/KAGGLE_IMPLEMENTATION_PROMPT.md`.

## Layout

```
kaggle/
├── build_shared.py            # build the two Kaggle datasets from repo sources
├── shared_src/
│   └── envforge_kaggle.py     # single-source-of-truth arm scaffolding
├── shared/                    # (generated) envforge-bench-core dataset files
├── dataset_upload/            # (generated) envforge-bench-v1 dataset files
├── notebooks/
│   ├── arm_a_direct_code/task.py      # slug: envforge-bench-arm-a
│   ├── arm_b_structured_dsl/task.py   # slug: envforge-bench-arm-b
│   └── arm_c_structured_repair/task.py # slug: envforge-bench-arm-c
└── poc/                       # the standalone Grid Navigation PoC task
```

## Arm D exclusion (documented scope boundary, not an oversight)

Arm D (the fine-tuned model) is intentionally **excluded** from the Kaggle
benchmark flow: Kaggle's leaderboard evaluates "any model against a fixed
task," which does not fit a single fine-tuned checkpoint that only we can
run. Arm D stays a separate, non-public research notebook path under
`finetuning/` in the main repo.

## Running all three arms

```bash
# 1. build + upload the shared datasets (one-time per version)
python kaggle/build_shared.py
kaggle datasets create -p kaggle/shared
kaggle datasets create -p kaggle/dataset_upload

# 2. push each arm task with BOTH datasets attached
kaggle b t push envforge-bench-arm-a -f kaggle/notebooks/arm_a_direct_code/task.py \
    -d parthivgod/envforge-bench-core -d parthivgod/envforge-bench-v1 --wait
# (repeat for arm-b and arm-c)

# 3. run against a model
kaggle b t run envforge-bench-arm-b -m <model-slug> --wait

# 4. download results back into the repo
kaggle b t download envforge-bench-arm-b -o ./results/kaggle -s

# 5. validate the raw artifacts and rebuild the cross-arm/model table
python kaggle/analyze_results.py
```

The analyzer requires 120 unique raw records per run and rejects runs where
all records failed before evaluation, even if Kaggle marked the kernel
`COMPLETED`. Evaluated model-output failures remain in the comparison as
benchmark data and are reported in `model_failure_count`.

## Documented deviations from the local framework

- **Generation output cap**: all Kaggle arms use a frozen
  `max_tokens=4096` API cap through the shared backend. Every raw record
  stores this value as `generation_max_output_tokens`; changing it requires
  rebuilding the shared dataset and re-pushing all arms.
- **RL budget**: Kaggle tasks use 8,000 PPO timesteps (session-budget
  sized), not the local frozen 15k–30k. Results are labeled
  "learnability @ 8k steps (Kaggle budget)" everywhere they appear.
- **Direct-code sandbox**: Arm A uses the shared subprocess sandbox
  (`envforge/generation/sandbox.py`) rather than the SDK's script runner —
  the same code path as the local framework, keeping the A/B/C comparison
  fair. Isolation guarantees are identical in both environments
  (subprocess, wall-clock timeout, scrubbed environment).
- **Benchmark-version pinning**: the prompt dataset is uploaded per
  benchmark version and attached by dataset id; re-pinning to a new
  version requires re-pushing all three tasks with the updated `-d` list.

## Grouping into a Benchmark (manual step)

The Kaggle CLI is task-scoped: creating a **Benchmark** (the collection
object that groups the three arm tasks into one leaderboard) must be done
manually on kaggle.com with the slugs above. See the halt condition in the
implementation prompt.
