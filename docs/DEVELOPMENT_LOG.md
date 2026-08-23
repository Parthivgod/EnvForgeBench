# Development Log — EnvForge-Bench

One entry per session/phase, per AGENTS.md §8. Honest reporting: a phase is only marked
complete when its checkpoint criteria are met.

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
