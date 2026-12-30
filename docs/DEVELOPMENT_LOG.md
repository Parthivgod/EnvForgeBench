# Development Log — EnvForge-Bench

One entry per session/phase, per AGENTS.md §8. Honest reporting: a phase is only marked
complete when its checkpoint criteria are met.

---

## 2026-12-30 — Post-release demo and repository cleanup

- Updated the README with local quickstarts, study findings and a raw-record
  reproduction example. Added a results guide linking studies to their data
  and analysis scripts.
- Added three Grid Navigation examples, an offline viewer and a replay data
  builder. The viewer shows recorded validator reports and Gymnasium steps
  along BFS routes. Its extra step-budget check compares path length with the
  episode limit. Replay uses no trained policy. The optional Streamlit editor
  validates edited DSL and renders the environment locally.
- Removed obsolete placeholders and unused imports. Isolated prompt regeneration
  tests in a temporary directory. Raw records and benchmark protocols were unchanged.
- Playwright verified local playback, pause, reset, stepping, goal arrival,
  truncation, blocked routes, DSL inspection and validator details at desktop
  and mobile widths. Captured the full-page preview in `docs/demo.png`.
  `python -m pytest -q` passed all 107 tests. Targeted Ruff checks passed.
- Added a limitations section to the README. Prepared the static replay for
  GitHub Pages on a separate `gh-pages` branch with four web assets
  (`index.html`, `demo.css`, `data.js`, `demo.js`) and no execution backend.

---

## 2026-08-27 — Stress-test consolidation and claim lock complete

Phases 1–4 of the post-stress-test consolidation plan were completed using
only stored/downloaded artifacts. No Kaggle task, notebook, LLM generation,
repair call, or PPO run was started or queued.

### Reporting semantics correction

- `kaggle/analyze_results.py` and `experiments/aggregate.py` now distinguish
  the raw reachability/`solvable` flag from the complete prerequisite gate:
  schema valid AND execution valid AND reachability passed. Generated tables
  report explicit counts and rates for reachability, fully gated,
  PPO-eligible, and learnable outcomes.
- The corrected cross-model table contains 807/1,080 reachability flags and
  804/1,080 fully gated records. PPO records exist for exactly those 804
  eligible environments. The three-record difference is the documented Arm C
  `solvable=true`/`execution_valid=false` inconsistency; raw files remain
  unchanged.
- Added regression coverage proving that a reachability flag cannot be counted
  as a fully gated outcome when execution failed. The benchmark prompts,
  thresholds, and raw records were not modified; this is analysis revision
  1.1, not a benchmark-version change.

### Consolidated descriptive analysis

- Added `experiments/consolidate_stress_test.py`, an offline-only reporter with
  no model, PPO, or Kaggle execution path. It checks that corrected structural
  counts match the five-seed workload and that reused seed-0 learnability
  counts match the original nine Kaggle cells.
- Generated `results/processed/consolidated_stress_test.csv`, joining exact
  schema, execution, reachability, fully gated, seed-0, and five-seed metrics
  for all 9 model–arm cells.
- Generated `paper/OBSERVATIONS_STRESS_TEST.md`, a descriptive results section
  with exact numerators/denominators, repair-attempt results, five-seed
  stability classes, variance outliers, and the observed structural-versus-PPO
  relationship. `paper/REPORT.md` now identifies its existing quantitative
  table as the historical local Claude baseline and points to the cross-model
  stress-test update.

### Existing-data failure analyses

- Generated `repair_unresolved_cases.csv` and
  `repair_unresolved_summary.csv`. After three attempts, 32 initial failures
  remained: 12 Gemini 3 Flash, 6 Gemini 3.1 Flash Lite, and 14 GPT-5.4 Nano.
  In 28/32 cases the terminal failure identifiers were disjoint from the
  original identifiers, 3/32 retained the same identifiers, and 1/32 retained
  an original identifier while changing the signature. At least one repair
  regression occurred in 30/32 unresolved cases.
- Generated `five_seed_sensitive_cases.csv`,
  `five_seed_sensitivity_breakdown.csv`, and
  `five_seed_sensitivity_drivers.csv`. All 113 sensitive cases crossed the
  success-improvement threshold across seeds; 66 also crossed the return
  threshold, and 44 changed exploit flags. Grid Navigation contained 95/264
  sensitive environments, compared with 12/241 Collection & Delivery and
  6/299 Resource Task environments. Tier A had 46/213 sensitive environments;
  Tier C had 12/185.

### Claim lock and verification

- Generated `results/processed/claim_ledger.csv` and
  `paper/CLAIM_LEDGER.md`. The headline is locked as: “Structural validity is
  descriptively decoupled from learnability under the fixed 8,000-step PPO
  smoke-test budget.” The ledger explicitly excludes interpretations of
  statistical independence, convergence, or theoretical learnability.
- The complete offline regeneration chain succeeded for the local aggregate,
  corrected Kaggle comparison, repair summaries, five-seed summaries, and
  integrated stress-test artifacts. Ruff passed on all touched Python files,
  `git diff --check` reported no whitespace errors, and the full deterministic
  suite passed: 106 tests.
- New experiments, models, prompts, Benchmark v2, generation replication,
  multi-budget learning curves, Arm A hardening, inferential-statistics
  infrastructure, and publication packaging remain deferred.

---

## 2026-08-27 — Five-seed PPO stress test complete

- Quota preflight: `kaggle quota` reported 30.00/30.00 GPU-hours and
  20.00/20.00 TPU-hours remaining, refreshing 2026-08-29. This experiment
  makes no LLM/model-proxy calls, so it consumes no daily model-call quota.
- Local preflight: 12 logical CPU threads, 15.7 GB RAM (4.22 GB initially
  free), 92.87 GB free disk, Intel integrated graphics, and no CUDA GPU.
  Execution is therefore strictly sequential by model.
- Fixed workload: 804 already-gated stored environments, 4,020 five-seed
  outcomes, and 3,216 new 8,000-step PPO trainings after seed-0 reuse.
  Per-model new-run counts are 920 GPT-5.4 Nano, 1,180 Gemini 3.1 Flash Lite,
  and 1,116 Gemini 3 Flash.
- Added and tested an exact `--model` execution filter and per-environment
  progress logging. A one-environment GPT calibration wrote all five records
  (seed 0 reused, seeds 1–4 trained) in 90.70 seconds.
- Started `experiments/run_five_seed_sequential.ps1`, which runs GPT-5.4 Nano,
  Gemini 3.1 Flash Lite, and Gemini 3 Flash in separate sequential processes,
  then regenerates the two five-seed summary tables. All seed records remain
  append-only and resumable. Step 2 is not complete until the launcher exits
  successfully and the 4,020-record integrity check passes.

### CPU cutover to Kaggle

- The local launcher was stopped at 27 valid append-only seed records. All 27
  parsed successfully; their set hash is
  `76ad678fcf647196a98178d9f3e50959976c58fd9b3356a585b98d44aca04ee8`.
- PPO now explicitly sets `device="cpu"`; the 8,000-step budget, seeds,
  thresholds, and all other PPO hyperparameters are unchanged. The three
  portable kernels resolved 227 GPT, 295 Gemini 3.1, and 282 Gemini 3 Flash
  gated environments in local dry runs.
- Versioned the private `parthivgod/envforge-bench-core` dataset and created
  private `parthivgod/envforge-five-seed-input-v1`. The input snapshot contains
  804 source records plus the 27 partial seeds; the compressed payload hash is
  `84a0c867393c2d240cd596e6ef8b97c394a72458491850a9e18ef2b0b1fdd068`.
- GPT kernel v1 failed before PPO because Kaggle automatically expanded the
  attached ZIP datasets. No seed result was produced. The runner now supports
  both packed local staging and Kaggle's unpacked mount layout.
- Private CPU kernels `envforge-five-seed-gpt-cpu` v2,
  `envforge-five-seed-gemini-31-cpu` v1, and
  `envforge-five-seed-gemini-3-cpu` v1 completed. Their outputs were downloaded
  after completion; no new notebook, PPO, repair, or model run was started
  during the analysis session.

### Completion and findings

- All 4,020 expected seed records passed source-record, environment, identity,
  frozen-threshold, 8,000-timestep, coverage, and notebook-manifest checks.
  The 27 preserved local records were byte-identical to Kaggle's copies, and
  the remaining 3,993 were appended without overwriting existing raw data.
- Model-batch record-set hashes are GPT-5.4 Nano
  `5aa847ffa6d28caf151ae72e2662fff7cb5ce889ac3f389b20566cf0e95f4058`,
  Gemini 3.1 Flash Lite
  `d9c353202251b4045822855f1e04b9a6e95c63d737a2afc42e8508812defe6df`,
  and Gemini 3 Flash
  `67fb8b651b807d513cd19919a9d5ba4bc33fbc59b875937298f35c33677954a2`.
- The original benchmark-level seed-0 learnability score was 131/1,080
  prompts (12.1296296%). Across five seeds, the corresponding fixed-prompt
  score was 704/5,400 (13.0370370%), where non-gated prompt-seed cells cannot
  meet the criterion; this is a difference of +0.9074074 percentage points.
  Among the 4,020 actually evaluated gated seed outcomes, 704 (17.5124378%)
  met the criterion. Cell-level fixed-prompt changes ranged from -0.8333333
  points (GPT-5.4 Nano, direct code) to +2.8333333 points (Gemini 3 Flash,
  structured DSL).
- Among the 804 fully gated environments, 88 (10.9452736%) were learnable for
  all five seeds, 603 (75.0000000%) were not learnable for any seed, and 113
  (14.0547264%) were seed-sensitive. Thus the low aggregate signal persists,
  although individual seed sensitivity is material and reaches 16/72
  (22.2222222%) in the GPT-5.4 Nano direct-code cell.
- Three Arm C records were not re-evaluated because they reported
  `solvable=true` together with `execution_valid=false`. They remain untouched
  in the raw results and are documented in
  `results/processed/exclusions.md`; this accounts for 807 standalone
  solvability flags versus 804 environments passing the full evaluation gate.
- The headline claim survives with scoped wording: structural validity is
  descriptively decoupled from learnability under the fixed 8,000-step PPO
  smoke-test budget. It is not a claim of theoretical learnability or PPO
  convergence. The five-seed stress test does not materially raise the low
  learnability rates despite high gated-environment rates in several cells.
- Regenerated outputs are `results/processed/five_seed_environments.csv`,
  `results/processed/five_seed_cells.csv`, and
  `results/processed/five_seed_stress_test.csv`. Broader model coverage,
  Benchmark v2, multi-budget learning curves, generation replication, Arm A
  hardening, inferential-statistics infrastructure, and publication packaging
  remain deferred.

---

## 2026-08-26 — Frozen-first-pass repair ablation complete; PPO still paused

Step 1 was executed against the 360 hash-frozen Arm B first-pass records. No
first pass was regenerated, no new environment/model/prompt was added, and no
Kaggle benchmark task or PPO evaluation was started. The Model Proxy was used
only for adaptive repair calls capped at 4,096 output tokens.

- Integrity check: 360/360 ablation records match their frozen-input hashes.
  The 111 failed first passes produced 189 repair attempts; every attempt has
  input/output token counts, latency, supplied error codes, outcome, and fixed
  and introduced failure identifiers.
- Gemini 3 Flash: solvability-valid records increased from 103/120 without
  repair to 108/120 after one repair and remained 108/120 after up to three.
  Five cases succeeded on attempt 1; none first succeeded later.
- Gemini 3.1 Flash Lite: 108/120 increased to 114/120 after one repair and
  remained 114/120 after up to three. Six cases succeeded on attempt 1.
- GPT-5.4 Nano: 38/120 increased to 96/120 after one repair, 102/120 after two,
  and 106/120 after up to three. Successes first occurred on attempts 1/2/3
  for 58/6/4 cases, respectively.
- Thus frozen-input repair alone did not reproduce the independent-generation
  Arm C GPT result of 118/120: it recovered 68 of the 82 Arm B failures and
  reached 106/120, 12 cases below Arm C. It accounts for 68/80 of the observed
  80-case Arm B-to-C increase, while the remaining difference is not
  attributable to repair alone in this ablation.
- Repair-regression evidence was retained rather than cleaned: 12 Gemini 3
  Flash, 5 Gemini 3.1 Flash Lite, and 22 GPT-5.4 Nano cases introduced at least
  one new failure identifier during the repair loop.
- Derived outputs: `results/processed/repair_ablation_overall.csv` and
  `results/processed/repair_ablation_summary.csv`, both regenerated from the
  append-only records under `results/raw/frozen_repair_ablation/v1/`.

Step 2 remains READY, NOT RUN. The five-seed PPO stress test and any final
benchmark run are paused pending explicit user approval, so no conclusion
about the stability of the learnability headline is recorded yet.

---

## 2026-08-25 — Resource-constrained stress-test implementation (execution deferred)

The next-step scope was reduced to two experiments only. No Kaggle task was
pushed or run, no repair-model call was made, and no PPO training was started.
Broader models, Benchmark v2, multi-budget curves, generation replication,
Arm A hardening, inferential-statistics infrastructure, and publication
packaging remain explicitly deferred.

### Step 1 — frozen-first-pass repair ablation: READY, NOT RUN

- `experiments/frozen_repair_ablation.py` freezes the latest corrected Arm B
  first-pass records and derives all three conditions from one adaptive repair
  trajectory: no repair, the attempt-1 prefix, and the up-to-attempt-3 result.
- Generated `results/processed/frozen_arm_b_first_pass.jsonl`: 360 hash-linked
  inputs (120 per model), including the parsed DSL/raw response, original
  reports, task prompt, source-record hash, and frozen-input hash.
- The manifest contains 111 failed first passes eligible for repair: Gemini 3
  Flash 17, Gemini 3.1 Flash Lite 12, and GPT-5.4 Nano 82. Failure classes are
  preserved as generation/schema/execution/reachability.
- Attempt records include error codes supplied, fixed and introduced failure
  identifiers, the outcome after each attempt, input/output tokens, latency,
  and first successful attempt. The reporter aggregates success by model and
  initial failure class.
- Safety gate: `run` refuses to make repair calls without explicit
  `--execute`. A complete trajectory has an upper bound of 333 repair calls,
  with early stopping after success.
- The requested causal finding cannot yet be stated: a frozen-first-pass
  repair ablation necessarily requires repair-model calls. Existing Arm C
  repairs cannot substitute because they begin from independently generated
  first passes.

### Step 2 — five-seed PPO re-evaluation: READY, NOT RUN

- `experiments/five_seed_reeval.py` discovers only stored environments that
  passed structural/schema, execution, and solvability gates. It reuses stored
  DSLs for Arms B/C and re-sandboxes stored code before loading Arm A.
- Offline plan: 804 eligible stored environments × seeds `{0,1,2,3,4}` =
  4,020 seed outcomes. Reusing the matching stored seed-0 result leaves 3,216
  future PPO trainings at the unchanged 8,000-step Kaggle budget.
- Append-only seed records retain source/environment hashes and frozen
  thresholds. Reports provide per-environment mean, sample standard deviation,
  min/max return and success improvement, learnable-seed fraction, and
  stable-learnable / stable-not-learnable / seed-sensitive classification,
  plus per-cell summaries.
- Safety gate: `run` refuses PPO training without explicit `--execute`.
- The original structural-validity-versus-learnability headline has not been
  stress-tested yet and is neither confirmed nor revised by this implementation
  work alone.

Focused verification: 6 new tests pass for frozen branching, error/regression
metadata, token-usage enforcement, seed descriptives, stable/sensitive
classification, and seed-0 reuse without live model or PPO execution.

---

## 2026-08-25 — Kaggle benchmark correction and completed cross-model rerun

### Investigation and corrections

- The first capped rerun (Arm A v2, B v9, C v2) was invalid despite Kaggle's
  `COMPLETED` status: all 1,080 raw records failed before evaluation because
  the shared adapter forwarded `max_output_tokens`, while the Kaggle SDK's
  completions path accepts `max_tokens`. These downloaded artifacts remain
  under `results/kaggle/` as audit evidence and are excluded from results.
- Froze the Kaggle generation cap at `max_tokens=4096`, retained the value in
  every raw record as `generation_max_output_tokens`, rebuilt and versioned
  `parthivgod/envforge-bench-core`, and repushed all arms.
- Added schema-level family/action consistency: `interact` is rejected for
  `grid_navigation` and `resource_task`, with known-bad tests.
- Added `kaggle/analyze_results.py`. It requires 120 unique raw records per
  run, rejects adapter-wide pre-evaluation failures even when Kaggle reports
  completion, preserves evaluated model-generation failures as benchmark
  data, and regenerates `results/kaggle/full_comparison.csv`.
- Corrected local aggregation so the primary comparison uses only the 360
  seed-0 records; the 50 additional RL seed records are now reported only in
  `multiseed_sensitivity.csv`. The reproducible result is 25 eligible tasks,
  4 seed-sensitive, correcting the earlier log's 30-task/3-flip statement.

### Corrected Kaggle tasks and results — COMPLETE

- Arm A v3: https://www.kaggle.com/benchmarks/tasks/parthivgod/envforge-bench-arm-a/3
- Arm B v10: https://www.kaggle.com/benchmarks/tasks/parthivgod/envforge-bench-arm-b/10
- Arm C v3: https://www.kaggle.com/benchmarks/tasks/parthivgod/envforge-bench-arm-c/3
- All three tasks attach both versioned datasets: `envforge-bench-core` and
  frozen `envforge-bench-v1`.
- Nine runs completed and passed the artifact gate: 3 arms × 3 models × 120
  prompts = 1,080 evaluated raw records, with zero unevaluated adapter errors.
  Learnability values are PPO smoke-test outcomes under the frozen Kaggle
  8k-step budget, not proofs of learnability or convergence.

| arm | model | schema/structural | exec | solvable | learnable | constraint |
|---|---|---:|---:|---:|---:|---:|
| Direct Code | Gemini 3 Flash | 0.9750 | 0.9750 | 0.5667 | 0.1500 | n/a |
| Direct Code | Gemini 3.1 Flash Lite | 1.0000 | 0.9417 | 0.5583 | 0.0667 | n/a |
| Direct Code | GPT-5.4 Nano | 0.9833 | 0.9750 | 0.6000 | 0.1500 | n/a |
| Structured DSL | Gemini 3 Flash | 0.9250 | 0.9250 | 0.8583 | 0.1417 | 0.9769 |
| Structured DSL | Gemini 3.1 Flash Lite | 0.9667 | 0.9667 | 0.9000 | 0.1417 | 0.9814 |
| Structured DSL | GPT-5.4 Nano | 0.3417 | 0.3417 | 0.3167 | 0.0083 | 0.9657 |
| DSL + Repair | Gemini 3 Flash | 0.9667 | 0.9500 | 0.9417 | 0.1500 | 0.9767 |
| DSL + Repair | Gemini 3.1 Flash Lite | 1.0000 | 1.0000 | 1.0000 | 0.1333 | 0.9725 |
| DSL + Repair | GPT-5.4 Nano | 1.0000 | 0.9917 | 0.9833 | 0.1500 | 0.9828 |

Findings: the structured and repair arms materially improve deterministic
solvability for both Gemini models. GPT-5.4 Nano performs poorly in one-pass
structured generation but repair recovers it from 0.3167 to 0.9833
solvability. Across all models and arms, high validity/solvability still does
not imply learning under the fixed 8k-step smoke-test budget.

Verification: 91 pytest tests pass; touched Python files pass Ruff E/F/I and
format checks. The full comparison is reproducible from downloaded raw
artifacts with `python kaggle/analyze_results.py`.

---

## 2026-08-23 — Session 1: Environment setup, repo skeleton, Phase 0, Phase 1 vertical slice

### Environment setup
- Installed Git 2.55.0 and Python 3.12.10 via winget (neither was present on the machine).
- Tooling choice (recorded per AGENTS.md §5): **ruff** for lint/format, line length 100,
  target py311. pytest for tests.

### What was built
- Moved `EnvForge_Bench_PRD.md` → `docs/PRD.md`; `KAGGLE_IMPLEMENTATION_PROMPT.md` →
  `docs/` (empty placeholder).
- Full repository skeleton per AGENTS.md §2 (`envforge/`, `benchmark/`, `dataset/`,
  `finetuning/`, `experiments/`, `results/{raw,processed,tables,figures}/`, `tests/`,
  `demo/`, `paper/`, `docs/`) with `.gitkeep` stubs.
- `pyproject.toml` at repo root; `envforge` pip-installable, entry point `envforge` CLI.
- GitHub Actions CI (`.github/workflows/ci.yml`): pytest on every push, Python 3.11.
- **Phase 0 — Research Freeze:** `docs/RESEARCH_FREEZE.md` (RQ1–RQ10, three v1 task
  families, 14 primary metrics, learnability-criterion structure with numeric thresholds
  deferred to Phase 4, DSL design goals). Marked FROZEN.
- **Phase 1 (partial, vertical slice):** DSL v1 Pydantic schema
  (`envforge/dsl/versions/v1.py`), compiler (`envforge/compiler/compiler.py`), Grid
  Navigation Gymnasium template (`envforge/templates/grid_navigation.py`) with
  reset/step/render/close, action/observation spaces, deterministic seeded layouts, and
  text rendering. Stub files for `collection_delivery.py` / `resource_task.py`.
- Tests: `tests/test_dsl_schema.py`, `tests/test_grid_navigation_template.py`.

### Tests
- pytest: see final report in session notes (all green at commit time).

### Phase checkpoint status
- **Phase 0: COMPLETE.** Freeze document exists and matches PRD §4–§6.
- **Phase 1: PARTIAL.** Grid Navigation compiles end-to-end and is tested. Remaining:
  Collection & Delivery template, Resource-Constrained composition, their tests. Per
  session scope, intentionally stopped before Phase 2 (validators).

### Assumptions made (AGENTS.md §9)
- PRD was at repo root, not `docs/PRD.md` as referenced by AGENTS.md; moved it to the
  documented location rather than keeping two copies.
- Python 3.12 installed locally although `requires-python = ">=3.11"` (3.12 satisfies it;
  CI pins 3.11 to verify the floor).
- Grid Navigation DSL defaults chosen for underspecified fields (e.g. default
  `max_steps`, observation flags) — conservative defaults documented in the schema.

---

## 2026-08-23 — Session 2 (part 1): Kaggle Benchmark PoC — setup, task file, local dry run

**Status: BLOCKED on Kaggle authentication (§8 halt condition). All auth-independent
work is complete; waiting for user credentials to proceed with init → validate → push
→ run → download.**

### What was built
- Installed via winget: Node.js 24.19.0. Installed via pip: `kaggle`, `kaggle-benchmarks`
  (SDK). Installed the `write-kaggle-benchmarks` skill (`.agents/skills/`).
- `docs/KAGGLE_IMPLEMENTATION_PROMPT.md` exists but is EMPTY — the user's pasted
  goal-loop prompt served as the Kaggle implementation instructions for this session.
- New top-level `kaggle/poc/` directory (explicitly instructed by the user's goal
  prompt, permitted exception to AGENTS.md §2's propose-first rule):
  - `task.py` — self-contained Kaggle Benchmark task: `GridNavDSL` dataclass, 12
    frozen Grid Navigation prompts with deterministic constraints, defensive
    normalization/validation, BFS reachability, inline Gymnasium env, PPO smoke test
    (2500 timesteps), per-example subtask (`store_task=False`) and dataset-level task
    `EnvForge GridNav PoC` returning `(mean, std)` pass rate; writes per-example
    `results.json`. Ends with `.run(kbench.llm)`.
  - `local_check.py` — deterministic sanity harness (no LLM): known-good/bad DSL
    validation, BFS, env API, short PPO run. ALL LOCAL CHECKS PASSED.
  - `analyze_results.py` — Step 7 analyzer: per-model component table
    (schema_valid/reachable/learnable rates, mean constraint match) from downloaded
    results; fallback parses `.run.json` subruns. Verified against a mock download
    layout.
- Local dry run of the full `task.py` without credentials: the pipeline executes
  end-to-end (12 prompts iterated, auth errors captured as per-example data,
  `results.json` + `.run.json` files produced, result `(0.0, ±0.0)`). Scratch outputs
  deleted afterwards; `.gitignore` now excludes `.env`, root `results.json`,
  `/*.run.json`, and init scaffolding files.

### Assumptions / decisions
- PoC learnability thresholds (RETURN_MARGIN=0.5, SUCCESS_MARGIN=0.2, 2500 PPO
  timesteps) are PoC placeholders defined as constants in `task.py` — NOT the frozen
  v1 learnability criterion (that lands in `benchmark/v1/benchmark_config.yaml` in
  Phase 4 per RESEARCH_FREEZE.md §4).
- `max_attempts=2` on the nested evaluate is coerced to 1 by the SDK (nested-eval
  limitation); logged here rather than worked around.
- The SDK appends the machine-readable JSON schema to prompts automatically
  (`schema=GridNavDSL`); the hand-written prompt carries the field semantics and one
  frozen few-shot example.

### Blocker
`kaggle b init -y` fails: no Kaggle authentication on this machine
(`~/.kaggle/kaggle.json` absent). Per the goal-loop prompt §8, stopped and asked the
user rather than guessing a token.

### Session 2 (part 2) — auth resolved, models chosen

- User completed the OAuth browser flow (`kaggle auth login`, account `parthivgod`);
  `kaggle b init -y` then wrote `.env` with Model Proxy credentials (1-hour key)
  plus `example_task.py` and `kaggle_benchmarks_reference.md`.
- `docs/KAGGLE_IMPLEMENTATION_PROMPT.md` was filled in by the user and read in full
  before continuing (AGENTS.md §10). It scopes the FULL Kaggle phase (Arms A–C on the
  local framework), which depends on Phases 2–4 and remains out of scope for this PoC;
  the PoC task file already follows its two-tier task pattern and results-persistence
  rules. No conflicts found.
- Models available (8). Probe results through the local Model Proxy (see
  `kaggle/poc/probe_models.py`): OK — `anthropic/claude-sonnet-5@default`,
  `google/gemini-3.1-flash-lite-preview`, `ibm/granite-4.0-h-small`,
  `openai/gpt-5.4-nano-2026-03-17`; failing — `google/gemini-3-flash-preview` (503
  unreachable), `openai/gpt-oss-120b`, `qwen/qwen3-next-80b-a3b-instruct`,
  `deepseek-ai/deepseek-r1-0528` (all 429 heavy load).
  **Final choice for the PoC run** (three different labs, all verified reachable):
  1. `anthropic/claude-sonnet-5` — strongest of the reachable set; tests the DSL
     task against a capable model.
  2. `google/gemini-3.1-flash-lite-preview` — Google lab, fast; capability
     contrast with the above.
  3. `openai/gpt-5.4-nano-2026-03-17` — OpenAI lab, small model; tests the low end.
  (`ibm/granite-4.0-h-small` kept as backup if any of the three drops out.)
- Note: the user's 22:59 kaggle reinstall (v2.2.4) removed the `kaggle.exe` shim from
  `Scripts/`; all CLI calls now go through `python -m kaggle`.

### Session 2 (part 2) — full pipeline executed, PoC goal reached

**Self-corrections made before any server run (Step 6-equivalent, pre-emptive):**
1. `.env` not auto-loaded: `kaggle_benchmarks/_config.py` uses `dotenv.find_dotenv()`
   which resolves relative to the SDK's own location, not the task's cwd — local runs
   need an explicit `dotenv.load_dotenv('.env', override=True)` wrapper.
2. Anthropic structured-output incompatibility: `obstacles: list[tuple[int, int]]`
   emits `minItems: 2` in the JSON schema, which Anthropic rejects (400). Changed to
   `list[list[int]]` (pair shape still enforced in `normalize_dsl`). Deviation from the
   goal-loop prompt's dataclass noted here.
3. Default model `google/gemini-3-flash-preview` was 503-unreachable locally; probed
   all 8 models (`kaggle/poc/probe_models.py`) and swapped the run set to three
   verified-reachable models from three different labs.

**Local validation (Step 2):** full run with `anthropic/claude-sonnet-5@default` —
12/12 schema-valid, 12/12 reachable, 1/12 learnable, `.run.json` files produced.
Local result: `0.083(±0.276)`.

**Server run (Steps 3–5):**
- Pushed `envforge-gridnav-poc` v1 (`kaggle b t push ... --wait`) — server-side
  validation run itself completed on the default model (~3.5 min).
- `kaggle b t run` against the three chosen models; **all COMPLETED, zero errored
  runs** — no Step 6 correction loop was needed.
- Downloaded all 4 runs (3 targets + the push-validation run) with source notebooks
  to `results/kaggle_poc/envforge-gridnav-poc/1/<model>/<run_id>/`.

**Comparison table (Step 7, `results/kaggle_poc/comparison_table.csv`):**

| model | n | schema_valid | reachable | learnable | mean_constraint |
|---|---|---|---|---|---|
| claude-sonnet-5-default | 12 | 100% | 91.67% | 8.33% | 100% |
| gemini-3-flash-preview | 12 | 100% | 100% | 0% | 100% |
| gemini-3.1-flash-lite-preview | 12 | 100% | 100% | 0% | 100% |
| gpt-5.4-nano-2026-03-17 | 12 | 91.67% | 83.33% | 8.33% | 88.89% |

Every number traces to the per-run `results.json` under
`results/kaggle_poc/envforge-gridnav-poc/1/`. Notable raw findings:
- gpt-5.4-nano: `GN-B-02` failed validation ("start on an obstacle"); `GN-D-02`
  valid but unreachable (walled goal). First real taxonomy examples: F1-adjacent
  placement error and F6 unreachable objective.
- Learnability is near zero for every model under the 2,500-step PPO budget while
  structural validity is near 100% — a live demonstration of PRD H3 (validity ≫
  learnability) and of the "executable but unlearnable-in-budget" failure class (F15).
- Server vs local claude run differ slightly (11/12 vs 12/12 reachable) — generation
  nondeterminism across environments; PoC-scale observation only.

**Learnability-criterion caveat:** the 2,500-step budget and the 0.5/0.2 margins are
PoC constants, NOT the frozen v1 criterion (Phase 4, per RESEARCH_FREEZE.md §4). The
near-zero learnability may partly reflect the small budget — the local framework's
full 15–30k budget exists precisely to answer this properly.

**Verdict on scaling up:** the Kaggle mechanics held up cleanly (push→run→download,
per-example JSON persistence, model isolation, no silent failures). Scaling to the
full local-framework-backed benchmark once Phases 2–4 are done is justified; the
PoC's cost profile (~1–4 min/model for 12 prompts with RL) suggests 120 prompts ×
3 arms fits comfortably in a session at 8k smoke-test steps per
KAGGLE_IMPLEMENTATION_PROMPT §5.

---

## 2026-08-24 — Session 3: Phases 1–9 + Kaggle scale-up (framework completion)

### Phase 1 — COMPLETE (commit 9f23d63)
- `collection_delivery.py` (interact pickup, ordered targets, delivery zone) and
  `resource_task.py` (battery, recharge cells, exhaustion termination) templates;
  composable `ResourceTracker` mixed into all three families (PRD §14).
- Schema extended: resource_task family consistency rules.
- Tests: 25 passing (both templates: spaces, semantics, rollouts, determinism,
  resource overlay on grid_navigation).

### Phase 2 — COMPLETE (commit 1bcde56)
- Validators: `schema` (error-code taxonomy), `execution` (gym checker +
  custom), `reachability` (BFS + exact resource-budget search over (cell,
  budget) states), `termination` (static + dynamic probes), `reward`
  (heuristic R1–R6, always labeled), `constraints` (deterministic Layer-1
  checks vs annotations).
- Known-good/known-bad coverage for every validator (45 tests passing).
- Fix during testing: reward heuristics now use the family-relevant terminal
  reward (navigation: goal_reached; collection: successful_delivery) instead
  of a max() across irrelevant defaults.

### Phase 3 — COMPLETE (commit ced3d94)
- `rl_eval/ppo.py` (default evaluator, checkpointed learning curve),
  `dqn.py` (secondary, discrete-only), `metrics.py` (four-condition
  learnability criterion, frozen structure), `thresholds.py`.
- `benchmark/v1/benchmark_config.yaml` FROZEN: return improvement ≥ 1.0,
  success improvement ≥ 0.2, budget 15k–30k steps. Frozen BEFORE any
  benchmark run; justification recorded in the file.
- Tests: criterion logic exhaustively (all four conditions + budget range),
  threshold loading, smoke-run structure (55 passing).

### Phase 4 — COMPLETE (commit 8657320)
- `benchmark/v1/`: 120 hand-written prompts (3 families × 4 tiers × 10,
  PRD §11 distribution verified by test), annotations with 13 deterministic
  constraint keys, authoring script with byte-stable regeneration test.
- Benchmark v1 frozen (AGENTS.md §7).

### Phase 5 — COMPLETE (commit 45e6fd2)
- `generation/backends.py` (GeneratorBackend protocol; OpenAI-compatible
  backend incl. Kaggle Model Proxy `/openapi` normalization; EchoBackend for
  tests), `prompt_templates.py` (FROZEN v1.0 templates + original few-shots,
  leakage-tested against benchmark prompts), `structured.py` (Arm B),
  `direct_code.py` (Arm A; structural check + sandbox gate + gated in-process
  import), `sandbox.py` (subprocess, wall-clock timeout, scrubbed env; memory
  limit + network isolation documented as portable-limitations), `repair.py`
  (Arm C; max 3, full-suite re-validation, regression detection).
- `taxonomy.py` F1–F16 deterministic labeling.
- Tests: 82 passing incl. sandbox hostile-code timeout, repair regression,
  prompt-leakage CI check.

### Phase 6 — COMPLETE
- `benchmark/runner.py`: per-(task, arm, model) records per PRD §45; infra
  errors (auth/quota/rate) re-raised and never recorded as model failures;
  RL gated on schema+execution+reachability.
- Pilot caught a runner bug (proxy needs `/openapi` suffix): two affected
  pilot records removed and documented in `results/processed/exclusions.md`.
- FULL RUN COMPLETE: Arms A–C × 120 prompts × anthropic/claude-sonnet-5,
  PPO @ 15k steps, seed 0 — 360 raw records under results/raw/.

  | arm | n | schema/structural | exec | solvable | learnable | constraint |
  |---|---|---|---|---|---|---|
  | Direct Code | 120 | 1.00* | 1.00 | 0.61** | 0.17 | n/a |
  | Structured DSL | 170† | 0.98 | 0.98 | 0.94 | 0.26 | 0.97 |
  | DSL + Repair | 120 | 0.93 | 0.93 | 0.93 | 0.21 | 0.96 |

  \* looser structural check by design (naive baseline); \** labeled
  random-probe approximation (no DSL layout); † includes 60 multi-seed RL
  re-evaluation records.
- Findings: H3 confirmed (executability ≫ learnability); structured DSL
  beats direct code on solvability (H1 where measurable); repair did NOT
  net-help schema validity on this model — repair regressions observed
  (H2 partially refuted; honest result); requested-vs-measured difficulty
  Spearman ρ ≈ 0.16–0.22 (RQ9: difficulty control is poor).

### Phase 8 — COMPLETE
- experiments/aggregate.py: summary_by_arm / per_family / per_tier /
  failure_taxonomy / difficulty tables + 3 figures, all regenerated from
  results/raw/.
- experiments/case_studies.py: all 5 PRD §36 studies matched
  (paper/notes/case_studies.md).
- experiments/multiseed.py: 30-task subset × RL seeds {1,2} re-evaluated
  from stored DSLs (no LLM calls needed); learnability flips across seeds
  on 3/30 tasks — reported as seed-sensitivity, not hidden.

### Kaggle scale-up — PARTIAL (blocked on re-auth)
- Datasets live: parthivgod/envforge-bench-core, envforge-bench-v1.
- Arm B task iterated to v8 (slug fixes → dataset mount root
  `/kaggle/input/datasets/…` → pip shim for gymnasium/sb3 → run_one
  thresholds kwarg). The v8 push-validation run was executing the full
  benchmark server-side when the Kaggle CLI OAuth session (and its refresh
  token) expired.
- Remaining once the user re-authenticates (`kaggle auth login`): fetch
  Arm B v8 results, push Arms A/C (files ready), run against selected
  models, group tasks into a Kaggle Benchmark manually on kaggle.com (the
  CLI cannot create Benchmark collections).

### Phase 9 — COMPLETE (tagged v1.0.0-beta.1)
- `envforge` CLI: validate/evaluate/render + `bench run`/`bench report`.
- README rewritten; demo/app.py; paper/REPORT.md filled with final numbers;
  MIT LICENSE; 84 tests passing.

### Research compilation — literature review + methodology

- Web-grounded literature survey across six themes: task DSLs (VGDL/GVGAI,
  Ludii), unsupervised environment design (PAIRED, ACCEL, DCD), LLM reward
  design (Eureka, Text2Reward, LaRes), LLM whole-environment generation
  (EnvGen, Eurekaverse, Agent World Model, EnvTrustBench, WorldCoder,
  Game-Generation-via-LLMs), NL→formal-specification evaluation, and the
  inverted LLM-agent-benchmark mirror. Gap analysis positions
  EnvForge-Bench as the first benchmark decomposing designer quality into
  schema/executable/solvable/aligned/learnable with deterministic gating
  before RL. All citations link-checked at compile time →
  `paper/RELATED_WORK.md`.
- `paper/METHODOLOGY.md`: formal problem formulation, RQ→measurement
  mapping, factorial benchmark design rationale, the DSL-as-measurement-
  instrument argument, deterministic-first validation ordering, RL
  smoke-test protocol (frozen thresholds, seed-sensitivity handling),
  arm contrasts with acknowledged Arm A asymmetries, taxonomy labeling
  rules, reproducibility discipline, and threats to validity
  (construct/internal/external/conclusion).
- `paper/REPORT.md` §3 now points at both documents.

### Phase 7 (fine-tuning) — intentionally NOT started
Per AGENTS.md §2/§8: out of scope until explicitly requested and gated on a
real failure taxonomy from Arms A–C.

---
