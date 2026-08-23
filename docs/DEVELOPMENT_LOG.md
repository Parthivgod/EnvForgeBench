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
