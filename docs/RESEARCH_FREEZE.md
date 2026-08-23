# Research Freeze — EnvForge-Bench v1

**Status:** FROZEN (Phase 0, per PRD §53).
This document operationalizes PRD §4–§6 (research objectives, questions, hypotheses) plus
the scope decisions other phases must not re-derive. Later phases point here instead of
re-opening these decisions. Changes require a benchmark version bump (PRD §46).

## 1. Research Questions (PRD §5) — FROZEN

1. **RQ1 — Formulation validity:** Can LLMs convert natural-language tasks into
   structurally valid RL environment specifications?
2. **RQ2 — Executability:** How often do generated specifications compile into
   environments that satisfy the Gymnasium API and execute correctly?
3. **RQ3 — Solvability:** How often are generated objectives actually reachable under
   the environment's transition rules?
4. **RQ4 — Learnability:** How often does a standard RL algorithm show measurable
   learning on an LLM-designed environment?
5. **RQ5 — Semantic alignment:** How faithfully does the generated environment represent
   the constraints and objective expressed in the natural-language prompt?
6. **RQ6 — Structured generation:** Does DSL-constrained generation outperform direct
   code generation?
7. **RQ7 — Repair:** How much do automatic validation and iterative repair improve final
   pass rates?
8. **RQ8 — Fine-tuning:** Does task-specific fine-tuning improve environment-design
   quality beyond few-shot structured prompting?
9. **RQ9 — Difficulty control:** Can LLMs reliably generate environments at requested
   difficulty levels?
10. **RQ10 — Failure patterns:** Which categories of RL-design failure remain after
    syntax and API errors are largely eliminated?

Hypotheses H1–H6 (PRD §6) are tested against these questions and are likewise frozen.

## 2. v1 Task Families (PRD §9) — FROZEN, FINAL FOR v1

1. **Grid Navigation** — reach target(s), avoid obstacles/hazards, minimize path length,
   obey movement constraints.
2. **Collection & Delivery** — collect items (ordered or unordered), deliver to a goal
   zone, trade off collection against movement cost.
3. **Resource-Constrained Tasks** — finite battery/energy, limited carrying capacity,
   recharge zones, per-move resource cost, exhaustion termination.

No other families in v1. Continuous control, realistic physics, image observations,
multi-agent, external simulators, and 3D procedural worlds are permanently out of scope
for v1 (PRD §7.2).

## 3. Primary Benchmark Metrics (PRD §33) — FROZEN

For every arm (Direct Code, Structured DSL, DSL + Repair, optional Fine-Tuned):

1. DSL/schema validity rate
2. Compilation success rate
3. Gymnasium execution success rate
4. Reachability/solvability rate
5. Prompt-constraint satisfaction rate
6. Reward diagnostic pass/warning distribution
7. Learnability rate
8. Mean success-rate improvement after RL training
9. Mean return improvement
10. Requested-vs-measured difficulty agreement
11. First-pass success rate
12. Post-repair success rate
13. Average repair count
14. Failure-category distribution

No single aggregate score replaces these component metrics.

## 4. Learnability Criterion — STRUCTURE FROZEN, NUMERIC THRESHOLDS PENDING

An environment counts as showing **measurable learnability** when all applicable
conditions hold (PRD §24):

1. The environment is structurally valid and solvable.
2. Post-training mean return improves over the pre-training/random baseline by at least
   a predefined minimum margin.
3. Success rate improves where the task has an explicit success condition.
4. The result is not explained solely by a pathological reward exploit detected by the
   evaluator.

**Frozen now:** the four-condition structure and the requirement that exact numerical
thresholds live in a versioned benchmark config file.
**Deferred:** the numeric values (minimum return-improvement margin, success-rate margin,
exploit thresholds) — finalized in Phase 4 once real RL smoke-test data exists, then
frozen in `benchmark/v1/benchmark_config.yaml`. Thresholds must never be hand-tuned
after seeing results for a specific run.

## 5. DSL Design Goals (PRD §14) — FROZEN

The EnvForge DSL must be:

- **Typed** — all fields have known types and allowed ranges.
- **Deterministic** — a DSL spec plus a seed compiles to the same environment every time.
- **Validatable** — invalid combinations are rejected before Python execution.
- **Composable** — resource constraints can augment navigation or collection tasks
  without a separate code path.
- **Human-readable** — the environment is understandable from the JSON alone.
- **Versioned** — every specification carries a DSL version.
- **Restricted** — no raw source code, shell commands, import strings, arbitrary
  expressions, or user-supplied executable fragments, ever.
