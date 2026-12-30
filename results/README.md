# Results guide

[Back to EnvForge-Bench](../README.md) · [Study notes](../paper/OBSERVATIONS_STRESS_TEST.md) · [Exclusions](processed/exclusions.md)

## Three-model study

| Evidence | Original records | Derived tables |
| --- | --- | --- |
| Generation and validation | [Kaggle runs](kaggle/) | [Model and method comparison](kaggle/full_comparison.csv) |
| PPO smoke tests, 8,000 steps per seed | [Five-seed records](raw/five_seed_ppo/v1/) | [Per environment](processed/five_seed_environments.csv) · [By model and method](processed/consolidated_stress_test.csv) |
| Repair on frozen first passes | [Repair histories](raw/frozen_repair_ablation/v1/) | [By model](processed/repair_ablation_overall.csv) · [Unresolved cases](processed/repair_unresolved_cases.csv) |

### Follow one design

Gemini 3 Flash generated direct Python for **GN-A-002**. The [original attempt](kaggle/envforge-bench-arm-a/3/gemini-3-flash-preview/466120/results/raw/direct_code_google-gemini-3-flash-preview_GN-A-002_0.json) passed validation. The same design met the PPO learning criterion on seeds 0, 1, 3 and 4. Seed 2 missed it under the same 8,000-step budget.

Seed records · [0](raw/five_seed_ppo/v1/direct_code/google-gemini-3-flash-preview/GN-A-002/seed-0.json) · [1](raw/five_seed_ppo/v1/direct_code/google-gemini-3-flash-preview/GN-A-002/seed-1.json) · [2](raw/five_seed_ppo/v1/direct_code/google-gemini-3-flash-preview/GN-A-002/seed-2.json) · [3](raw/five_seed_ppo/v1/direct_code/google-gemini-3-flash-preview/GN-A-002/seed-3.json) · [4](raw/five_seed_ppo/v1/direct_code/google-gemini-3-flash-preview/GN-A-002/seed-4.json)

Each record links to its source through `source_record`. Compare `metrics.learnable` and `metrics.learnability_reason` across seeds. The [sensitivity table](processed/five_seed_sensitive_cases.csv) lists all 113 designs with mixed outcomes.

## Historical local baseline

The JSON files directly under [raw/](raw/) include the earlier Claude Sonnet 5 runs. The [local summary](processed/summary_by_arm.csv) pools these by method. Keep this baseline separate from the three-model study.

From the repository root, run `python experiments/aggregate.py` for local results or `python experiments/consolidate_stress_test.py` for the study tables and notes.
