# EnvForge-Bench: Benchmarking LLMs as Reinforcement Learning Environment Designers

**Technical report — v1.0 draft, analysis revision 1.1.** The original local
single-model baseline regenerates via `python experiments/aggregate.py`. The
later three-model Kaggle evaluation, frozen repair ablation, and five-seed PPO
stress test are consolidated in `paper/OBSERVATIONS_STRESS_TEST.md` via
`python experiments/consolidate_stress_test.py`. The benchmark prompts and raw
records were not changed by this reporting revision.

## 1. Abstract

Plausible Gymnasium code is not a good RL environment. EnvForge-Bench is an
open-source benchmark and evaluation framework that measures whether LLMs
can translate natural-language task descriptions into RL environments that
are structurally valid, executable, solvable, semantically aligned, and
*empirically learnable* under a fixed RL budget. Across three generation
arms — direct code generation, structured DSL generation, and DSL generation
with validator-driven repair — evaluated on a frozen 120-prompt benchmark
spanning three grid-world task families and four difficulty tiers, the
framework separates these properties and reports where models fail, with a
deterministic 16-category failure taxonomy.

## 2. Introduction

Designing an RL environment requires correctly formulating state, actions,
transitions, rewards, termination, and solvability. Code-generation metrics
stop at "does it run." EnvForge-Bench treats environment generation as a
*problem-formulation and evaluation* problem: generated designs pass
through a deterministic validation pipeline and an empirical RL smoke test
before any success is claimed.

## 3. Problem definition and related work

The formal problem formulation, experimental design rationale, and threats
to validity are documented in `paper/METHODOLOGY.md`. The literature
review — spanning UED (PAIRED/ACCEL), LLM reward design
(Eureka/Text2Reward), LLM environment generation (EnvGen/Eurekaverse/AWM),
game DSLs (VGDL/Ludii), and NL→formal-specification evaluation — is in
`paper/RELATED_WORK.md`; to our knowledge no prior benchmark decomposes
LLM-designed environment quality into schema/executable/solvable/aligned/
learnable with deterministic checks gated before RL compute.

Natural-language task → LLM environment design → EnvForge DSL (Arms B/C) or
raw Gymnasium code (Arm A) → structural validation → compilation →
execution + reachability + reward/termination diagnostics → PPO smoke test
→ failure classification → optional repair → benchmark record.

## 4. The EnvForge DSL

A typed, versioned JSON specification (Pydantic v2) covering three
families — Grid Navigation, Collection & Delivery, Resource-Constrained —
with composable resource constraints. Restricted by construction: no raw
code, shell commands, import strings, or arbitrary expressions are
representable. A spec plus seed compiles deterministically to a Gymnasium
environment via controlled templates.

## 5. Benchmark design

120 hand-written prompts: 3 families × 4 tiers (explicit, underspecified,
constraint-heavy, design-trap) × 10. Each prompt carries machine-readable
constraint annotations enabling deterministic semantic checks (PRD §25
Layer 1); no LLM judge is used in the deterministic pipeline.

## 6. Validation framework

- **Schema** (pre-execution): typed field/range/consistency checks with
  stable error codes.
- **Execution**: Gymnasium API conformance, reproducible seeding, bounded
  rollouts, finiteness.
- **Reachability**: BFS solvability before any RL compute; exact
  resource-budget feasibility via (cell, budget) search.
- **Termination**: static + dynamic probes for impossible/immediate/
  unbounded termination.
- **Reward analyzer**: heuristic diagnostics R1–R7 — labeled as heuristic
  diagnostics everywhere, never presented as proofs.

## 7. RL evaluation

PPO smoke test (default) and DQN (secondary) under a frozen budget
(15k–30k timesteps locally; 8k on Kaggle, labeled separately). An
environment shows *measurable learning under budget* when the frozen
criterion's four conditions hold (RESEARCH_FREEZE §4). No convergence or
learnability-proof claims are made.

## 8. Generation arms

| Arm | Input | Output |
|---|---|---|
| A — Direct Code | raw task prompt | Gymnasium Python (sandboxed subprocess first contact) |
| B — Structured DSL | prompt + schema description + frozen few-shot | EnvForge DSL |
| C — DSL + Repair | Arm B + structured validator errors, max 3 repairs, full-suite re-validation | EnvForge DSL |

## 9. Experimental setup

Model: anthropic/claude-sonnet-5@default via the Kaggle Model Proxy
(OpenAI-compatible backend; model-swappable). Decoding: server defaults
(proxy does not support temperature), seed fixed. Prompt templates frozen
at version 1.0 before the run. RL: PPO, 15,000 timesteps, frozen
thresholds (return improvement ≥ 1.0; success improvement ≥ 0.2).

## 10. Quantitative results — original local baseline

Full Arms A–C run, benchmark v1 (120 prompts), anthropic/claude-sonnet-5,
PPO @ 15,000 timesteps, seed 0. Regenerated from results/raw/ via
`python experiments/aggregate.py`.

| Method | Schema/Structural Valid | Executes | Solvable | Constraint Match | Learnable |
|---|---:|---:|---:|---:|---:|
| Direct Code (A) | 100%* | 100% | 61%** | n/a | 17% |
| Structured DSL (B) | 97% | 97% | 91% | 97% | 22% |
| DSL + Repair (C) | 93% | 93% | 93% | 96% | 21% |

\* Arm A's "validity" is a looser structural check (a class with
reset/step/spaces exists) — it is not comparable in strictness to DSL
schema validation, by design (naive baseline).
\** Arm A solvability uses a labeled random-probe approximation (no DSL
layout to BFS over).

These values are the original Claude Sonnet local baseline and are retained as
historical results. They must not be substituted for the later cross-model
Kaggle results. The current nine-cell table, exact gate definitions, repair
ablation, and five-seed results are reported in
`paper/OBSERVATIONS_STRESS_TEST.md`.

Key findings for this original baseline:

- **H3 supported in this baseline**: executability is 93–100% while
  learnability under the frozen budget is 17–22%. The later five-seed claim is
  scoped in `paper/CLAIM_LEDGER.md` as descriptive decoupling under the fixed
  PPO smoke-test budget.
- **H1 (structured > direct) holds where it is measurable**: DSL-constrained
  generation reaches 91% solvability vs 61% for direct code under the
  probe-based check.
- **H2 (repair helps) is NOT supported on this model**: repair slightly
  improved final solvability (91%→93%) but reduced final schema validity
  (97%→93%) — some repairs introduced regressions (F16). With an already
  strong base model, the repair loop's error reports occasionally
  confused more than they fixed.
- **RQ9 (difficulty control)**: requested tier vs measured difficulty index
  Spearman ρ = 0.16 — requested difficulty labels barely predict measured
  complexity. Models say "hard" and build medium.

## 11. Failure taxonomy

Deterministic labels F1–F16 (envforge/taxonomy.py) derived from validator
outcomes; distribution in results/processed/failure_taxonomy.csv.

## 12. Qualitative case studies

See paper/notes/case_studies.md (five studies per PRD §36).

## 13. Discussion & limitations

- The RL smoke test is a proxy: short budgets make "unlearnable-in-budget"
  a budget-relative statement, labeled as such.
- The reward analyzer is heuristic; findings are advisory diagnostics.
- Arm A lacks deterministic constraint checks (no DSL to check against) —
  reported as n/a rather than approximated.
- Arm A sandboxing on Windows: subprocess + timeout + scrubbed
  environment; portable memory limits and network isolation are not
  claimed.

## 14. Reproducibility

Everything regenerates from the repo: `pytest` (deterministic suite),
`python experiments/aggregate.py` (original local tables + figures),
`python kaggle/analyze_results.py` (downloaded cross-model component table),
`python experiments/frozen_repair_ablation.py report` (repair summaries),
`python experiments/five_seed_reeval.py report` (five-seed summaries), and
`python experiments/consolidate_stress_test.py` (integrated observations,
failure analyses, and claim ledger). Raw per-example JSON is append-only under
`results/raw/`. Commands that generate environments, call repair models, or
train PPO are intentionally separate and execution-gated.

## 15. Conclusion

EnvForge-Bench turns "can an LLM write an RL environment?" into a set of
separable, measurable questions — and the answers differ dramatically
across them.
