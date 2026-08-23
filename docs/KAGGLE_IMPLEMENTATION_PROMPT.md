# Kaggle Implementation Prompt — EnvForge-Bench

**Purpose of this document:** this is the complete, standalone prompt for the coding-agent
session(s) that implement EnvForge-Bench on the Kaggle Benchmarks platform. Paste this whole
document as the task description, or work through it section by section. It assumes `AGENTS.md`
and `docs/PRD.md` already exist in the repository and follows every rule in `AGENTS.md` — this
document adds Kaggle-specific scope and technical detail on top, it does not replace either.

**Scope of this phase:** the full local framework (DSL, compiler, validators, RL harness) plus
Arms A, B, and C (direct code, structured DSL, structured DSL + repair), implemented so they
run as Kaggle Community Benchmark tasks via the `kaggle-benchmarks` SDK, buildable and
runnable from a local development environment via the Kaggle CLI.

**Explicitly excluded from this phase:** Arm D (the fine-tuned model). Kaggle's public
leaderboard mechanism evaluates "any model against a fixed task," which doesn't fit a single
fine-tuned checkpoint that only you can run. Arm D stays a separate, non-public research
notebook — do not try to force it into the same publishing flow. Note this explicitly in the
repo README as a documented scope boundary, not an oversight.

---

## Step 0 — Install the Kaggle Benchmarks skill first

Before writing any Kaggle-specific code, install the `write-kaggle-benchmarks` skill, which
teaches you the current, authoritative usage of the `kaggle-benchmarks` SDK and the Kaggle CLI.
Do this literally as your first action in this phase:

> Install the write-kaggle-benchmarks skill: https://github.com/Kaggle/kaggle-skills

Also read, before writing code:

- SDK Quick Start: https://github.com/Kaggle/kaggle-benchmarks/blob/ci/quick_start.md
- SDK Cookbook: https://github.com/Kaggle/kaggle-benchmarks/blob/ci/cookbook.md
- SDK User Guide: https://github.com/Kaggle/kaggle-benchmarks/blob/ci/user_guide.md
- Kaggle CLI benchmarks docs: https://github.com/Kaggle/kaggle-cli/blob/main/docs/benchmarks.md
- Example tasks: https://github.com/Kaggle/kaggle-benchmarks/tree/ci/documentation/examples

The SDK is under active development. Treat the code skeletons in this document as the intended
*pattern*, not a guaranteed-exact API — if a signature has changed, follow what the installed
skill and current docs say and note the deviation in `docs/DEVELOPMENT_LOG.md`.

---

## Step 1 — Repo layout for this phase

Add to the existing repo structure (do not restructure what already exists):

```
kaggle/
├── shared/                      # the envforge core package, packaged for Kaggle import
│   └── (built from envforge/ via the packaging step below)
├── notebooks/
│   ├── arm_a_direct_code/
│   │   └── task.py              # or .ipynb per Kaggle CLI conventions — see Step 0 docs
│   ├── arm_b_structured_dsl/
│   │   └── task.py
│   └── arm_c_structured_repair/
│       └── task.py
├── dataset_upload/
│   ├── prompts.jsonl            # copied from benchmark/v1/, never edited here
│   └── annotations.jsonl
└── README.md                    # documents the Arm D exclusion and how to run all three arms
```

**Single source of truth rule:** all three arm notebooks must import the exact same
`envforge` validator/compiler/RL code — never let logic drift or get copy-pasted between the
three notebooks. Package `envforge/` as a Kaggle Dataset (or Kaggle Utility Script, whichever
the current CLI docs recommend) and have all three notebooks depend on it. If the three arms
run against even slightly different validator code, the A/B/C comparison in the PRD's
Experimental Design (§32) is no longer fair, which invalidates the whole point of the
benchmark. Verify all three notebooks pin the same `envforge` package version before any run
counts as "final."

---

## Step 2 — Benchmark dataset as a Kaggle Dataset

1. Copy `benchmark/v1/prompts.jsonl` and `benchmark/v1/annotations.jsonl` into
   `kaggle/dataset_upload/` (copy, not symlink — Kaggle Datasets need real files to upload).
2. Upload as a versioned Kaggle Dataset (e.g. `envforge-bench-v1`) via the Kaggle CLI.
3. Attach this dataset to all three arm notebooks. Every arm notebook must load prompts from
   this exact dataset version — never inline a subset of prompts directly in notebook code,
   since that breaks the "same benchmark version across arms" requirement in `AGENTS.md` §7.

---

## Step 3 — Task design pattern (applies to all three arms)

Use the two-tier pattern confirmed in the SDK Quick Start (§7, "Evaluating on a Dataset"): a
per-example task that does the real work and is evaluated once per benchmark row, and a
dataset-level main task that runs `.evaluate()` over the full prompt set and returns the one
scalar/tuple the leaderboard needs. Full per-example detail still gets written to
`results/raw/`-equivalent JSON for the actual research report — the leaderboard return value is
never the only place results live.

```python
import kaggle_benchmarks as kbench
import pandas as pd
from envforge.dsl import EnvForgeDSL          # your Pydantic schema, imported from the shared package
from envforge.compiler import compile_dsl
from envforge.validators import (
    validate_schema, validate_execution, validate_reachability, validate_reward,
)
from envforge.rl_eval import run_ppo_smoke_test

# --- Per-example task: does the real generate -> validate -> compile -> RL work ---
@kbench.task(store_task=False)
def evaluate_one_prompt(llm, task_id, family, tier, prompt, required_constraints) -> dict:
    record = {"task_id": task_id, "family": family, "tier": tier}

    # 1. Generation (arm-specific — see Step 4 for what differs per arm)
    dsl = generate_dsl(llm, prompt)               # arm-specific function, see Step 4
    record["first_pass"] = {"schema_valid": dsl is not None}
    if dsl is None:
        record["final"] = {"schema_valid": False}
        return record

    # 2. Deterministic validation — ordinary Python, no LLM calls
    exec_ok, exec_report = validate_execution(dsl)
    reach_ok, reach_report = validate_reachability(dsl) if exec_ok else (False, None)
    reward_report = validate_reward(dsl) if exec_ok else None

    record["final"] = {
        "schema_valid": True,
        "execution_valid": exec_ok,
        "solvable": reach_ok,
    }

    # 3. Deterministic constraint check against the benchmark annotation (PRD §25, Layer 1)
    record["constraint_match"] = check_constraints(dsl, required_constraints)

    # 4. RL smoke test — only if the environment already passed cheap checks (AGENTS.md §3)
    if exec_ok and reach_ok:
        rl_metrics = run_ppo_smoke_test(dsl, timesteps=KAGGLE_SMOKE_TEST_STEPS)
        record["rl"] = rl_metrics
        record["final"]["learnable"] = rl_metrics["learnable"]

    return record


# --- Dataset-level task: runs the per-example task over all 120 prompts ---
@kbench.task(name="envforge_bench_structured_dsl")   # name differs per arm notebook
def envforge_bench_main(llm, df) -> tuple[float, float]:
    with kbench.client.enable_cache():
        runs = evaluate_one_prompt.evaluate(
            llm=[llm],
            evaluation_data=df,
            on_failure="continue",      # don't let one bad row kill a 120-row run
            max_attempts=3,
            retry_delay=5,
            n_jobs=4,                   # tune against Kaggle session limits, see Step 5
        )
    eval_df = runs.completed_runs.as_dataframe()

    # Persist full per-example results — this is the real research artifact
    save_raw_results(eval_df, arm="structured_dsl")   # write JSON to /kaggle/working/results/raw/

    # One scalar (+ spread) for the leaderboard; full breakdown lives in the saved JSON
    pass_rate = eval_df.result.apply(lambda r: r["final"].get("solvable", False)).mean()
    return float(pass_rate), float(eval_df.result.apply(
        lambda r: r["final"].get("solvable", False)).std())

benchmark_prompts_df = pd.read_json("path/to/attached/dataset/prompts.jsonl", lines=True)
run = envforge_bench_main.run(kbench.llm, benchmark_prompts_df)
```

```python
# Final cell of the notebook — publishes this as the notebook's leaderboard task
%choose envforge_bench_main
```

Adjust exact method names (`.completed_runs`, `enable_cache`, etc.) to whatever the installed
skill and current SDK docs specify — verify against Step 0's sources rather than trusting this
skeleton verbatim if there's any discrepancy.

---

## Step 4 — What differs per arm

### Arm A — Direct Code (`kaggle/notebooks/arm_a_direct_code/`)

- `generate_dsl(llm, prompt)` is replaced by direct code generation: prompt the model for raw
  Gymnasium Python, not a DSL.
- **Execute the generated Python only through the SDK's sandboxed script runner**
  (`kbench.tools.python.script_runner.run_code`, per the Cookbook's "Using the Built-in Python
  Script Runner" recipe) — never `exec()` it directly in the notebook process. This satisfies
  `AGENTS.md`'s security rule for the riskiest arm.
- Since there's no DSL here, "schema_valid" isn't meaningful — replace it with a looser
  structural check (does the returned code define a class with `reset`/`step`/`action_space`/
  `observation_space`) and note in the record that this arm skips DSL-level validation by
  design, matching PRD §16's description of B0 as the naive baseline.
- Reuse the same execution/reachability/reward/RL validators as the other arms once you have a
  compiled/imported environment object — this is what makes the comparison fair.

### Arm B — Structured DSL (`kaggle/notebooks/arm_b_structured_dsl/`)

- `generate_dsl(llm, prompt)` calls `llm.prompt(full_prompt, schema=EnvForgeDSL)` where
  `full_prompt` includes the DSL schema description and a small number of frozen few-shot
  examples (frozen per `AGENTS.md` §3 — never sourced from `benchmark/v1/`).
- On a schema validation failure, record it as a first-pass failure and **do not retry** — that
  retry behavior is Arm C's whole point, and blurring the two invalidates RQ7 (PRD §5).

### Arm C — Structured DSL + Repair (`kaggle/notebooks/arm_c_structured_repair/`)

- Same as Arm B, plus: on any validator failure, construct a structured error report (failed
  check, error code, minimal evidence — see PRD §28) and re-prompt the same `llm` with the
  original prompt, the previous DSL, and the error report, asking for the smallest change that
  fixes it.
- Cap at 3 repair attempts (`AGENTS.md` §3, PRD §28). Store every intermediate DSL version in
  the record's `repairs` list, matching the raw result schema in PRD §45 — this is required for
  the repair-effectiveness metrics (mean repair attempts, repair regressions).
- A repair that fixes one validator failure while introducing another is a **repair
  regression** — detect this by re-running the full validator suite after every repair
  attempt, not just the specific check that failed before.

---

## Step 5 — RL smoke-test budget: Kaggle-specific sizing

The PRD's general target (§23) is 15,000–30,000 PPO timesteps per environment. That is very
likely too expensive to run 120 times per arm inside a single Kaggle session alongside
generation and validation. Before committing to a full run:

1. Set a module-level constant `KAGGLE_SMOKE_TEST_STEPS` (start at **8,000**, not 20,000) so it
   can be tuned in one place.
2. Run a pilot on 8–10 prompts first and measure actual wall-clock time per row, including
   generation latency, validation, and PPO training. Extrapolate to the full 120-prompt run.
3. If the extrapolated time doesn't comfortably fit within a Kaggle session budget with margin
   for retries, lower `KAGGLE_SMOKE_TEST_STEPS` further or increase `n_jobs` — do not silently
   let a run get killed mid-way through a session. Log whatever value you land on, and why, in
   `docs/DEVELOPMENT_LOG.md` — this is a documented deviation from the general PRD budget, not
   a silent one, and must be reported as such in any results table (label the column
   "learnability @ 8k steps (Kaggle budget)" rather than implying it matches the general
   15–30k target).
4. Reachability validation must gate RL training (already required by `AGENTS.md` §3) — this
   alone should cut wasted PPO runs substantially, since unreachable environments are rejected
   before any training starts.

---

## Step 6 — Results persistence

Kaggle notebook working directories are not permanent. Before a session ends:

1. Write every per-example record to `/kaggle/working/results/raw/<arm>/<task_id>.json`,
   matching the schema in PRD §45 exactly (so it's a drop-in match for the aggregation scripts
   that already exist in `experiments/` from the local-framework phase).
2. At the end of the notebook (after `%choose`, in a diagnostic cell that doesn't affect the
   published task), zip and push `/kaggle/working/results/` to a Kaggle Dataset (e.g.
   `envforge-bench-results-arm-b`) so results survive past the session and can be pulled back
   into the local repo's `results/raw/` for the aggregate tables and figures described in PRD
   §35.
3. Do not rely on the leaderboard's own scalar output as the research record — it's a summary
   for the platform UI, not a replacement for the full raw JSON.

---

## Step 7 — Push, run, and pull via the Kaggle CLI

Use the local development workflow (launched June 2026) rather than building exclusively in
the Kaggle web notebook editor. From the repo root, after Step 0's skill is installed:

- Validate a task locally before pushing.
- Push each arm notebook as its own Kaggle Benchmark task.
- Run it against `kbench.llm` locally for a fast pilot before relying on Kaggle's "Add Models"
  flow for the broader multi-model comparison.
- Download results back into the repo.

Exact subcommands and flags are documented at
https://github.com/Kaggle/kaggle-cli/blob/main/docs/benchmarks.md and via `kaggle benchmarks
--help` — consult these directly rather than guessing flag names, since CLI surfaces change
faster than this document gets updated.

---

## Step 8 — Group into a Benchmark

Once all three arm tasks are pushed and individually runnable, group them into a single Kaggle
Benchmark (per the two-step model: tasks → benchmark) so a leaderboard comparing models across
all three arms exists in one place. Name it clearly, e.g. `EnvForge-Bench v1 (Arms A–C)`, and
note in its description that Arm D (fine-tuned model) is intentionally excluded and evaluated
separately — link to `paper/` or the relevant README section rather than leaving that
unexplained on the public benchmark page.

---

## Step 9 — Definition of Done for this phase

This phase is complete when all of the following hold:

- [ ] `envforge/` core package (DSL, compiler, validators, RL harness) is shared, versioned,
      and imported identically by all three arm notebooks — no drift.
- [ ] `benchmark/v1/` prompts + annotations are uploaded as a single versioned Kaggle Dataset
      and attached identically to all three arm notebooks.
- [ ] Arms A, B, and C each run end-to-end against `kbench.llm` for a full 120-prompt pilot
      without silent failures (`on_failure="continue"` + review of `errored_runs`).
- [ ] Arm A's generated code executes exclusively through the sandboxed script runner.
- [ ] Arm C's repair loop stores every intermediate DSL version and correctly flags repair
      regressions.
- [ ] The `KAGGLE_SMOKE_TEST_STEPS` value actually used is documented, along with the pilot
      timing data that justified it.
- [ ] Full per-example raw JSON for all three arms is pushed to a persistent Kaggle Dataset and
      pulled back into the local repo's `results/raw/`.
- [ ] All three tasks are grouped into one published Kaggle Benchmark, with Arm D's exclusion
      documented on the benchmark page and in the repo README.
- [ ] `docs/DEVELOPMENT_LOG.md` has an entry for this phase covering what was built, the smoke
      test budget decision, and any SDK deviations from this document's skeletons.

When done, report back with: what's live on Kaggle (links), the pilot timing numbers, the
final `KAGGLE_SMOKE_TEST_STEPS` value, and any open issues that need a decision before the
first full multi-model comparison run.
