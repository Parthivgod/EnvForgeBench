# Methodology — EnvForge-Bench

How the benchmark is designed, what each design decision is *for*, and
where the method's validity can be questioned. Companion documents:
`paper/RELATED_WORK.md` (literature), `paper/REPORT.md` (results),
`docs/RESEARCH_FREEZE.md` (frozen scope), `docs/PRD.md` (requirements).

---

## 1. Problem formulation

Given a natural-language task description `T`, a generation method `φ`
(an LLM with a prompt template, optionally with validator feedback), and a
measured subject model `M`, the method produces an artifact:
a typed DSL specification `D = φ_M(T)` (Arms B/C) or raw Gymnasium code
`C = φ_M(T)` (Arm A). The artifact is compiled `E = K(D)` to a Gymnasium
environment (or imported after sandboxing, for `C`), then evaluated by a
deterministic validator stack `V` and an RL smoke test `R`.

The core methodological claim: **"designed a good RL environment" is not
one property but at least five**, measured separately:

1. **Schema validity** — the artifact is well-formed w.r.t. the DSL
   (or, for code, structurally complete).
2. **Executability** — it compiles and satisfies the Gymnasium API.
3. **Solvability** — the stated objective is reachable under the
   artifact's own transition rules.
4. **Alignment** — the artifact satisfies the task's explicit constraints.
5. **Learnability under budget** — a standard RL algorithm shows
   measurable improvement within a fixed, frozen budget.

Collapsing these into one score (e.g., "does the code run") is exactly the
failure mode of code-generation metrics that this benchmark exists to
expose; our headline result (97–100% executability vs 17–26% learnability)
is the empirical demonstration.

## 2. Research questions → design features

Each frozen research question (RQ1–RQ10, `docs/RESEARCH_FREEZE.md`) is
operationalized by a specific, separable measurement:

| RQ | Measurement |
|---|---|
| RQ1 formulation validity | schema-validity rate (validator codes) |
| RQ2 executability | execution-validator pass rate |
| RQ3 solvability | BFS reachability + exact resource-feasibility rate |
| RQ4 learnability | frozen-budget PPO smoke test, 4-condition criterion |
| RQ5 semantic alignment | deterministic constraint-match vs annotations |
| RQ6 structured vs direct | Arm B vs Arm A, same prompts, same validators |
| RQ7 repair | Arm C vs Arm B: first-pass vs post-repair rates, regression counts |
| RQ8 fine-tuning | out of scope this version (Phase 7 boundary) |
| RQ9 difficulty control | requested tier vs measured difficulty index (Spearman ρ) |
| RQ10 residual failure patterns | F1–F16 taxonomy distribution conditioned on validity |

Hypotheses H1–H6 map onto contrasts between these cells; the run reported
in `paper/REPORT.md` confirms H3, supports H1 on the solvability axis, and
**refutes the naive reading of H2** for a strong model (repair introduced
regressions) — reported as a finding, not hidden.

## 3. Benchmark construction

**Factorial design.** 120 prompts = 3 task families (Grid Navigation,
Collection & Delivery, Resource-Constrained) × 4 difficulty tiers
(A explicit, B underspecified, C constraint-heavy, D design-trap) × 10
replicates. Tiers manipulate *where the difficulty lies*: A tests
parameter extraction, B tests default-selection judgment, C tests
compositional constraint satisfaction, D tests knowledge of RL-specific
traps (reward loops, sparsity, near-infeasibility, trivialization).

**Annotations, not reference solutions.** Many valid environments satisfy
one prompt, so each prompt carries machine-checkable constraints (grid
bounds, exact/minimum object counts, required capabilities, efficiency
incentives) instead of a single gold environment. This converts semantic
alignment into a deterministic check (Layer-1 of PRD §25) and removes LLM
judges from the primary metric path entirely.

**Freezing and contamination control.** The prompt set is byte-frozen at
benchmark creation (regeneration-stability test in CI). Generation
few-shots are original constructions, never benchmark prompts, and a CI
test asserts no benchmark prompt text appears in any template. Prompt
templates are versioned and frozen before any reported run.

## 4. The DSL as a measurement instrument

The EnvForge DSL is not (only) an interface convenience — it is what makes
several measurements possible at all:

- **Typed + restricted** (no code/expression fields): schema validity
  becomes decidable and total; the F1/F3/F4 taxonomy categories have exact
  meaning.
- **Deterministic** (spec + seed ⇒ same environment): execution and
  reachability results are reproducible; no layout noise between
  validation and RL.
- **Composable** (resource block overlays any family): lets the benchmark
  test cross-family reasoning (C-tier prompts) without new templates.
- **Versioned**: results from older DSL versions remain interpretable.

The restriction is also a scoping decision: things the DSL cannot express
are *unsupported formulation* (F2), a measured failure mode — models must
approximate or fail visibly rather than emit uninspectable code. Arm A
exists precisely to quantify what the DSL trades away.

## 5. Validation stack: deterministic-first, cheap-before-expensive

Validators run in strictly increasing cost order, and every stage is
gated on the previous one: schema → compile → execution (Gymnasium
checker + custom API probes) → reachability (BFS; exact (cell, budget)
search for resource feasibility) → termination probes → constraint check
→ reward heuristics → RL. No RL compute is ever spent on an environment
that failed a cheaper deterministic check.

Error codes (e.g. `UNREACHABLE_GOAL`, `INFEASIBLE_RESOURCE_BUDGET`) are
the atoms of the failure taxonomy and of the repair protocol; they are
part of the frozen public interface.

**Honesty policy for heuristics:** the reward analyzer (R1–R7) is
labeled a *heuristic diagnostic* in its module, its report payloads, and
every downstream document; its findings are advisory warnings and never
block or pass an example. Observation/termination diagnostics are
described as template-bounded checks, never as Markov-property proofs.

## 6. RL evaluation protocol

- **Algorithm**: PPO (default evaluator), DQN (secondary, discrete-only) —
  documented, configured, never silently swapped.
- **Budget**: 15,000–30,000 timesteps (frozen range; local run at the
  15k floor). The Kaggle deployment uses a documented 8k variant, and all
  its outputs carry the label "learnability @ 8k steps (Kaggle budget)".
- **Criterion**: an environment shows *measurable learning under budget*
  iff (1) valid and solvable, (2) return improvement ≥ frozen margin,
  (3) success-rate improvement ≥ frozen margin where an explicit success
  condition exists, (4) the improvement is not explained by a suspected
  reward exploit. Numeric thresholds are frozen in the versioned config
  *before* runs and never tuned after seeing results.
- **Language rule**: "smoke test", "measurable learning under the fixed
  budget"; never "proof of learnability" or "convergence".
- **Seed sensitivity**: learnability labels flip across RL seeds on a
  non-trivial minority of tasks (3/30 in our multi-seed subset). We
  report per-seed records rather than averaging away the flips, and the
  multi-seed subset exists to quantify this variance honestly.

## 7. Generation arms as experimental design

The three arms isolate two factors — *representation* and *feedback*:

- **A vs B** isolates representation (raw code vs constrained DSL) with
  identical prompts and identical downstream validators.
- **B vs C** isolates validator feedback (identical representation; C
  adds structured error reports + smallest-change repair, capped at 3,
  with full-suite re-validation after every attempt so regressions are
  detected, not assumed away).

Fair-comparison rules: same prompt set, same validators, same RL budget,
same model across arms, frozen templates, fixed seeds, per-example paired
outcomes.

**Acknowledged asymmetries (measurement validity):** Arm A has no DSL, so
its "validity" is a deliberately looser structural check; its solvability
uses a labeled random-probe approximation; constraint matching is reported
as n/a rather than approximated. These are flagged on every Arm A table so
cross-arm schema comparisons are never over-read.

**Security:** Arm A's raw code is the only place unrestricted LLM output
touches an interpreter. First contact is a sandboxed subprocess with a
hard wall-clock timeout and a scrubbed environment (no credentials);
in-process import for the shared validator/RL pipeline happens only after
the sandbox gate — the same isolation pattern as the Kaggle deployment,
keeping A/B/C code paths identical. Portable memory limits and network
isolation are documented as limitations, not claimed.

## 8. Failure taxonomy methodology

F1–F16 labels are assigned by deterministic rules from validator outcomes
(`envforge/taxonomy.py`) — the mapping is code, reviewable and testable,
not an LLM judgment. Labels attach to final states; repair history
contributes F16 when a repair introduced a previously-absent failure.
Because labels derive from validators, taxonomy statistics are exactly
reproducible from raw records. F14 (difficulty miscalibration) is
currently a coarse heuristic hook (tier-vs-measured index); we say so
rather than over-claiming calibration analysis.

## 9. Statistical reporting and reproducibility

- Every rate is reported with its numerator/denominator (n=120 per arm;
  30-task × 3-seed subset for RL variance).
- No single aggregate score replaces the component metrics anywhere in
  the reporting chain (CLI, tables, paper).
- Raw per-example JSON records are append-only (`results/raw/`); failed
  generations are data. The only removals in the project's history are two
  infra-error pilot records, documented in
  `results/processed/exclusions.md` with the runner bug that caused them.
- All tables/figures regenerate from raw records via
  `experiments/aggregate.py`; case studies regenerate via
  `experiments/case_studies.py`.
- The deterministic test suite (84 tests) runs in CI on every push; RL
  runs never run in CI.

## 10. Threats to validity

**Construct.** (1) The 15k-step PPO improvement is a proxy for "provides
a learnable problem"; a longer budget or better hyperparameters could
reclassify borderline environments (we bound this with the multi-seed
subset and the frozen-range rule, and label everything "under budget").
(2) The reward analyzer is heuristic; we never let it gate outcomes.
(3) The measured-difficulty index is benchmark-specific, not a universal
difficulty metric.

**Internal.** (1) Generation went through a Model Proxy without
temperature control (server defaults) — generation stochasticity across
replicas is possible; single-run-per-prompt is a known limitation (pass@k
extensions are designed but not yet run). (2) Arm A's probe-based
solvability can under-detect solvability (random policy may fail to reach
a reachable goal) — its numbers are a lower bound and labeled as such.

**External.** One model (claude-sonnet-5) on the full grid; three
grid-based families; small discrete state spaces. Generalization to
continuous control, image observations, or multi-agent is explicitly out
of scope, and the PoC comparison across four models is the current
evidence of cross-model discrimination.

**Conclusion.** Per-tier cells are n=10; we report descriptive statistics
and per-example evidence rather than significance tests, following the
PRD's preference for transparent per-example evidence over small-sample
testing.

## 11. Deliberate scope boundaries

Phase 7 (fine-tuning, RQ8) is architecturally supported (the DSL-first
dataset pipeline is specified) but intentionally not executed: AGENTS.md
gates it on a real failure taxonomy from Arms A–C, which this run
produces. Kaggle's leaderboard model cannot host a private fine-tuned
checkpoint as "any model against a fixed task," so Arm D remains a
separate, non-public notebook path (documented in `kaggle/README.md`).
