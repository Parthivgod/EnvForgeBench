# AGENTS.md — EnvForge-Bench

This file is read by the coding agent at the start of every task in this repository. It is
the primary source of behavioral rules. `docs/PRD.md` (the full Product/Research Requirements
Document) is the source of truth for *what* to build; this file governs *how* to build it —
workflow order, hard constraints, and things that must never happen regardless of how a task
is phrased.

If any instruction in a task conflicts with a rule in this file, the rule in this file wins.
Ask before overriding it.

---

## 0. Before Doing Anything

1. Read `docs/PRD.md` in full before writing code in a new area of the codebase. It is long
   and detailed on purpose — do not infer requirements from filenames or partial context.
2. Check `docs/DEVELOPMENT_LOG.md` (create it if it doesn't exist yet) for what phase the
   project is currently in and what the last session left unfinished.
3. Do not start a new development phase (§8 below) until the previous phase's checkpoint
   criteria are met and recorded in the development log.

---

## 1. Project Identity

EnvForge-Bench is an open-source **research benchmark and evaluation framework**, not a
hosted product. Its lasting output is: the EnvForge DSL, a deterministic compiler, a
validation suite, an RL-based evaluation harness, a frozen 120-prompt benchmark, a failure
taxonomy, baseline results, and a reproducible results package. A local CLI and an optional
local demo exist to make the framework usable without any deployed service — never build
against the assumption of a permanent hosted backend.

Positioning to hold onto in code comments, READMEs, and docstrings: this is not "an LLM that
generates Gymnasium environments." It is a system that generates, validates, and *empirically
tests* RL problem formulations, and reports where they fail.

---

## 2. Repository Structure — Enforce This Layout

Follow the structure in `docs/PRD.md` §38 exactly. Do not invent a different top-level layout
partway through. If a new top-level directory seems necessary, propose it and get confirmation
before creating it rather than adding it silently.

```
envforge-bench/
├── envforge/          # core library: dsl/, compiler/, templates/, validators/, generation/, rl_eval/, cli.py
├── benchmark/         # frozen prompts + annotations + runner, versioned (v1/, v2/, ...)
├── dataset/           # fine-tuning dataset generation + splits (kept separate from benchmark/)
├── finetuning/        # training scripts + configs (out of scope until explicitly requested)
├── experiments/       # experiment configs + run scripts
├── results/           # raw/, processed/, tables/, figures/ — see §6
├── tests/
├── demo/
├── paper/
└── docs/
    ├── PRD.md
    ├── DEVELOPMENT_LOG.md
    └── KAGGLE_IMPLEMENTATION_PROMPT.md   # only relevant once the Kaggle phase starts
```

`envforge/` must be pip-installable (`pyproject.toml` at repo root) so that both the local CLI
and any Kaggle notebooks can `pip install` or import it as a single shared package rather than
duplicating validator/compiler code between environments.

---

## 3. Hard Rules — Never Violate These

These are non-negotiable regardless of how a task is worded, including tasks that ask you to
"just make it work" or "skip validation for now."

### DSL & Compiler
- The DSL is the only interface between the LLM and executable code. Never build a path where
  LLM output is executed directly as Python outside of the explicitly sandboxed direct-code
  baseline (see Security below).
- Every DSL field must be typed and schema-validated (Pydantic). No field may accept a raw
  code string, shell command, import string, or arbitrary expression.
- The compiler configures pre-written templates with typed parameters. It must never
  string-interpolate an LLM- or user-influenced value into a string that gets `exec()`'d or
  `eval()`'d. If a template needs a new capability, add a new typed parameter to the template —
  do not add a "raw code" escape hatch to work around a missing feature.
- A DSL specification plus a seed must compile to the same environment every time.

### Security & Sandboxing
- Generated raw Python from the direct-code baseline (Arm A / B0) is the only place unrestricted
  LLM output touches an interpreter. It must run in an isolated subprocess (or the Kaggle
  script-runner sandbox when running on Kaggle — see the Kaggle prompt) with:
  - a hard wall-clock timeout,
  - a memory limit,
  - no network access,
  - no access to host credentials or environment secrets.
- DSL-compiled environments do not need the same level of isolation as the direct-code
  baseline, but should still run under a timeout — a malformed template configuration should
  fail fast, not hang a benchmark run.

### Validators
- Every validator (schema, execution, reachability, reward, observation, termination) must be
  deterministic and independently testable — each needs at least one known-good fixture that
  must pass and one known-bad fixture that must fail with the expected error code.
- The reward analyzer and observation diagnostics are heuristic. Never present their output as
  a general reward-hacking or Markov-property proof, in code comments, docstrings, CLI output,
  or the eventual paper. Label it "heuristic diagnostic" everywhere it surfaces.
- Reachability/solvability checks (BFS/A*) must run **before** any RL training is triggered for
  a given environment. Never spend RL compute on an environment that failed a cheap
  deterministic check first.

### RL Evaluation
- PPO is the default evaluator; DQN is secondary. Never silently swap in a different algorithm
  without it being a documented, configured choice.
- The RL smoke test measures "does a standard algorithm show measurable learning under this
  fixed budget" — never phrase results, logs, or reports as "proof the environment is
  learnable" or "proof of convergence." Use "smoke test" / "learnability under budget"
  language consistently.
- Numerical learnability thresholds (minimum return-improvement margin, etc.) must be defined
  in a versioned benchmark config file and never hand-tuned after seeing results for a specific
  run.

### Reproducibility & Evaluation Integrity
- Every benchmark run writes one raw JSON record per attempt matching the schema in
  `docs/PRD.md` §45, to `results/raw/`. This file is the source of truth — aggregate tables and
  figures are always regenerated from it, never hand-edited.
- Never manually patch, delete, or "clean up" a failed generation from the raw results. Failed
  generations are data. If a run must be excluded (e.g., known evaluator bug, not a model
  failure), document the exclusion and the reason in `results/processed/exclusions.md` — do not
  just remove the record.
- Post-repair results are never reported as first-pass results. Always report both explicitly
  and keep the intermediate (pre-repair) record in the raw JSON.
- Benchmark prompts in `benchmark/v1/` (or any frozen version) must never appear in
  `dataset/` (fine-tuning data) or in few-shot examples used by any generation method. Treat
  this as a hard boundary enforced by directory separation, not just convention — add a CI
  check that fails if any benchmark prompt string appears in a dataset file.
- Prompt templates for each generation method (direct-code, structured, repair) must be frozen
  before a run counts as a "final" reported result. Once frozen, changing a prompt template
  requires bumping the experiment config version, not editing in place.
- No single aggregate score ever replaces the component metrics in a report, README, or CLI
  summary. Always show (or link to) the full breakdown: schema validity, execution,
  reachability, constraint match, learnability, reported separately.

### Testing
- Every validator, the compiler, and the reachability checker need pytest coverage with
  explicit known-good/known-bad cases before being considered done — not just "it ran once in
  a notebook."
- CI (GitHub Actions) runs the full deterministic test suite on every push. Full RL benchmark
  runs do not belong in CI — keep them in `experiments/` scripts run manually or in scheduled
  jobs.

### Non-Goals — Do Not Scope-Creep Into These
Continuous-control environments, realistic physics, image-based observations, multi-agent
learning, external simulation engines, procedurally generated 3D worlds, unrestricted arbitrary
code execution outside the sandboxed direct-code baseline, claims of global/theoretical
optimality, training any environment to full convergence automatically. If a task seems to
require one of these, stop and flag it rather than quietly implementing a workaround.

---

## 4. Model / LLM Access

The generation backend must be model-swappable (`GeneratorBackend` interface per PRD §42). Do
not hard-code a single commercial provider anywhere in `envforge/generation/`. Local
Hugging Face models, OpenAI-compatible endpoints, and Kaggle's model access (once the Kaggle
phase starts) should all satisfy the same interface.

---

## 5. Coding Conventions

- Python 3.11+, type hints on all public functions, docstrings on all public classes/functions.
- Pydantic v2 for the DSL schema.
- `pytest` for tests, `ruff`/`black`-equivalent formatting (pick one, apply consistently, note
  the choice in `docs/DEVELOPMENT_LOG.md` the first time it's set up).
- Commit messages: short imperative summary line, referencing the PRD section being
  implemented where relevant (e.g., `Add BFS reachability validator (PRD §19)`).
- No commented-out code left in commits. No `# TODO` without a corresponding entry in
  `docs/DEVELOPMENT_LOG.md`.

---

## 6. Results & Data Handling

- `results/raw/` — one JSON per benchmark attempt, append-only, never hand-edited.
- `results/processed/` — CSVs/tables regenerated by scripts in `experiments/`, safe to delete
  and regenerate from `results/raw/` at any time. If it isn't reproducible from raw + scripts,
  it doesn't belong here.
- `results/figures/` — same rule: regenerable from `results/processed/`, not hand-built.
- Every reported percentage in any document must be traceable to a `results/raw/` count. If
  you can't point to the raw records behind a number, don't report the number yet.

---

## 7. Benchmark Versioning

- `benchmark/v1/` is frozen once §50's "minimum viable research project" criteria are met.
  Corrections that don't change task intent bump to `v1.1`; new families or metric changes
  bump to `v2.0`. Never edit `benchmark/v1/prompts.jsonl` in place after it's been used to
  produce any reported result — copy forward to a new version instead.

---

## 8. Development Phase Order

Follow the phase order in `docs/PRD.md` §53 (Phase 0 Research Freeze → ... → Phase 9 Release).
Each phase assumes the previous one works end-to-end. Specifically:

- Do not start RL integration (Phase 3) before validators (Phase 2) are tested and passing.
- Do not start the fine-tuning extension (Phase 7) before the initial benchmark run (Phase 6)
  has produced a real failure taxonomy from Arms A–C — the taxonomy informs what "hard" repair
  cases the fine-tuning dataset should be checked against.
- At the end of each phase, write a short entry to `docs/DEVELOPMENT_LOG.md`: what was built,
  what tests pass, what the checkpoint criteria were and whether they were met. Do not mark a
  phase complete in the log if a checkpoint criterion is unmet — log it as "partial" and note
  what's missing.

---

## 9. When Requirements Are Ambiguous

Pick the most reasonable interpretation consistent with `docs/PRD.md` and the hard rules above,
state the assumption in the commit message or code comment, and proceed. Stop and ask only
when: (a) a plausible reading would violate a hard rule in §3, (b) the ambiguity affects the
frozen benchmark (`benchmark/v1/`) after it's been used for any reported result, or (c) the
task would require a new top-level directory or a new external dependency with real cost
(e.g., a paid API, a large model download). Everything else — reasonable default, note the
assumption, keep moving.

---

## 10. Kaggle Implementation Phase

Once instructed to begin the Kaggle-hosted implementation, read `docs/KAGGLE_IMPLEMENTATION_PROMPT.md`
in full before writing any notebook or CLI code. It contains the complete scope, SDK patterns,
and constraints for that phase and follows all rules in this file in addition to its own.

---

## 11. Definition of Done (Whole Project)

Per `docs/PRD.md` §55: a new model can be evaluated by running a documented local command
against a frozen benchmark version, and the framework automatically produces per-task evidence
answering all eight questions listed there. Another researcher must be able to reproduce the
published tables from raw outputs without a hosted EnvForge service. Do not consider the
project "done" while any reported number lacks a raw-result trail, or while any validator
lacks known-good/known-bad test coverage.
