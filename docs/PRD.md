# EnvForge-Bench
## Benchmarking LLMs as Reinforcement Learning Environment Designers

**Product / Research Requirements Document**  
**Version:** 1.0  
**Primary mode:** Open-source, local-first research framework  
**Core areas:** Generative AI, Reinforcement Learning, benchmark design, automated validation

---

## 1. Executive Summary

EnvForge-Bench is an open-source research framework and benchmark for evaluating whether Large Language Models (LLMs) can translate natural-language task descriptions into **valid, semantically aligned, solvable, and learnable Reinforcement Learning environments**.

The project is not primarily a hosted web application and does not depend on permanent cloud deployment. Its durable outputs are:

1. **EnvForge DSL** — a typed specification for small RL environments.
2. **Environment compiler** — converts a valid DSL specification into a Gymnasium environment.
3. **Automated validator** — checks API correctness, reachability, termination, reward sanity, and other environment properties.
4. **RL evaluator** — uses PPO/DQN smoke tests to measure whether a generated environment provides a learnable problem.
5. **EnvForge-Bench** — a fixed set of human-written natural-language environment-design tasks.
6. **Failure taxonomy** — categorizes common ways LLMs fail when designing RL environments.
7. **Baselines** — direct code generation, structured DSL prompting, repair-augmented generation, and optionally a fine-tuned model.
8. **Dataset** — description-to-DSL pairs for specialization/fine-tuning experiments.
9. **Reproducible results** — per-example generations, validator outputs, RL metrics, plots, and aggregate comparisons.
10. **CLI/local demo** — a lightweight way to generate or evaluate environments without requiring hosted infrastructure.

The central research question is:

> **How reliably can an LLM formulate a reinforcement-learning problem from natural language, and which generation and validation strategies produce environments that are not only syntactically valid but actually solvable and learnable?**

The defining loop is:

```text
Natural-Language Task
        ↓
LLM Environment Design
        ↓
EnvForge DSL
        ↓
Static / Structural Validation
        ↓
Gymnasium Compilation
        ↓
Execution + Reachability + Reward Validation
        ↓
RL Smoke Test
        ↓
Failure Classification / Critique
        ↓
Optional Repair + Re-test
        ↓
Benchmark Result
```

---

## 2. Motivation

Designing an RL environment requires more than producing executable Python. A designer must correctly define:

- the state and observation representation,
- the action space,
- transition dynamics,
- reward structure,
- termination and truncation,
- valid initial states,
- constraints and resources,
- task solvability,
- and a learning signal that makes the intended behavior discoverable.

General-purpose LLMs can often produce plausible Gymnasium code, but plausible code is not equivalent to a good RL problem. Common failure modes include:

- invalid observation/action spaces,
- unreachable targets,
- inconsistent transition logic,
- non-terminating episodes,
- reward loops or reward farming,
- terminal rewards dominated by shaping terms,
- task descriptions that are only partially implemented,
- observations that omit information required by the task,
- environments that run successfully but are too trivial or effectively unlearnable.

EnvForge-Bench treats RL environment generation as a **problem-formulation and evaluation problem**, not simply a code-generation task.

---

## 3. Project Positioning

### 3.1 What EnvForge-Bench is

EnvForge-Bench is:

> **A reproducible benchmark and open-source framework for testing LLM ability to design reinforcement-learning environments from natural language.**

### 3.2 What it is not

It is not primarily:

- a permanently hosted SaaS product,
- a general Python-code generator,
- a replacement for professional simulators,
- a physics-engine generator,
- an RL algorithm discovery system,
- or a claim that short PPO training proves theoretical optimality.

### 3.3 Long-term value

The project remains useful after the college mini-project ends because future users can:

- clone the repository,
- install the evaluator locally,
- run new LLMs against the same benchmark,
- add new benchmark tasks,
- reproduce previous results,
- fine-tune alternative models,
- compare new environment-generation methods,
- and cite/use the dataset and failure taxonomy independently of any hosted service.

---

## 4. Research Objectives

### O1 — Measure LLM environment-design capability

Determine whether an LLM can translate natural language into a complete RL environment formulation.

### O2 — Separate syntax from RL quality

Measure independently whether a generated environment:

1. has valid structure,
2. executes,
3. is solvable,
4. matches the requested task,
5. and supports meaningful RL learning.

### O3 — Test structured generation

Determine whether generating a constrained DSL is more reliable than directly generating Gymnasium Python.

### O4 — Test validation and repair

Determine how much deterministic validation and LLM repair improve final environment quality.

### O5 — Study failure modes

Produce an empirical taxonomy of recurring LLM mistakes in RL problem formulation.

### O6 — Measure model specialization

Compare generic prompting, structured prompting, repair-augmented prompting, and optional QLoRA fine-tuning while holding the base model constant where possible.

### O7 — Build a reusable benchmark

Release a fixed, versioned prompt set and evaluation harness so future models can be compared under the same protocol.

---

## 5. Research Questions

The primary research questions are:

### RQ1 — Formulation validity

**Can LLMs convert natural-language tasks into structurally valid RL environment specifications?**

### RQ2 — Executability

**How often do generated specifications compile into environments that satisfy the Gymnasium API and execute correctly?**

### RQ3 — Solvability

**How often are generated objectives actually reachable under the environment's transition rules?**

### RQ4 — Learnability

**How often does a standard RL algorithm show measurable learning on an LLM-designed environment?**

### RQ5 — Semantic alignment

**How faithfully does the generated environment represent the constraints and objective expressed in the natural-language prompt?**

### RQ6 — Structured generation

**Does DSL-constrained generation outperform direct code generation?**

### RQ7 — Repair

**How much do automatic validation and iterative repair improve final pass rates?**

### RQ8 — Fine-tuning

**Does task-specific fine-tuning improve environment-design quality beyond few-shot structured prompting?**

### RQ9 — Difficulty control

**Can LLMs reliably generate environments at requested difficulty levels?**

### RQ10 — Failure patterns

**Which categories of RL-design failure remain after syntax and API errors are largely eliminated?**

---

## 6. Hypotheses

The project will test the following hypotheses:

- **H1:** DSL-constrained generation will produce a higher structural-validity rate than direct Python generation.
- **H2:** Deterministic validators plus repair will substantially increase final execution and reachability rates.
- **H3:** Structural validity will be substantially higher than learnability, showing that executable code alone is an inadequate measure of RL environment quality.
- **H4:** LLM failures after structured prompting will shift from syntax/API errors toward reward semantics, task alignment, and difficulty calibration.
- **H5:** Fine-tuning on description-to-DSL pairs will improve schema adherence and parameter selection, but may provide smaller gains on true learnability than on syntactic validity.
- **H6:** Requested difficulty labels will correlate with measurable environment complexity and RL performance, but not perfectly.

---

## 7. Scope

### 7.1 In scope

The benchmark focuses on **small, discrete, grid-based RL environments** so correctness and learnability can be evaluated cheaply and reproducibly.

Supported families:

1. **Grid Navigation**
2. **Collection & Delivery**
3. **Resource-Constrained Tasks**

Supported RL algorithms:

- PPO — default evaluator
- DQN — secondary evaluator for discrete action spaces

Supported action primitives:

- up
- down
- left
- right
- optional wait
- optional interact / collect / deliver when required by a template

### 7.2 Out of scope for v1

- continuous-control environments,
- realistic physics,
- image-based observations,
- multi-agent learning,
- external simulation engines,
- large procedurally generated 3D worlds,
- unrestricted arbitrary code execution,
- proving global optimality,
- training every environment to full convergence.

---

## 8. Core Contributions

EnvForge-Bench should produce six clear research artifacts.

### C1 — EnvForge DSL

A typed intermediate representation for describing an RL environment.

### C2 — Environment Compiler

A deterministic DSL-to-Gymnasium compiler based on controlled templates.

### C3 — Environment Validator

Automated checks for structural correctness, execution, reachability, termination, reward issues, and selected observability problems.

### C4 — RL Evaluation Harness

A standardized PPO/DQN smoke-test protocol with fixed seeds and reported learning metrics.

### C5 — EnvForge-Bench Dataset

A versioned set of human-authored natural-language environment-design prompts plus explicit constraints used for scoring.

### C6 — Failure Taxonomy + Benchmark Results

A categorized dataset of model failures and quantitative results across baseline generation methods.

---

## 9. Benchmark Task Families

### 9.1 Grid Navigation

Examples:

- reach one target,
- navigate around obstacles,
- visit multiple targets,
- minimize path length,
- avoid hazardous cells,
- obey movement constraints.

### 9.2 Collection & Delivery

Examples:

- collect one or more items,
- collect items in any order,
- collect items in a specified order,
- deliver items to a goal zone,
- avoid obstacles while carrying items,
- trade off collection against movement cost.

### 9.3 Resource-Constrained Tasks

Examples:

- finite battery,
- finite energy,
- limited carrying capacity,
- recharge zones,
- resource cost per movement,
- early termination when resources are exhausted.

---

## 10. Benchmark Difficulty Tiers

Each task belongs to one of four benchmark tiers.

### Tier A — Explicit / Simple

Nearly all required details are stated.

Example:

> Create a 5x5 grid. The agent starts in the top-left and must reach the bottom-right. Movement costs -0.1 and reaching the goal gives +10.

Purpose: measure basic schema and compilation ability.

### Tier B — Underspecified

The model must choose reasonable defaults.

Example:

> Create a small navigation task where a robot should reach its destination efficiently while avoiding obstacles.

Purpose: measure problem-formulation judgment.

### Tier C — Constraint-Heavy

Multiple requirements must simultaneously hold.

Example:

> Create a warehouse task where the robot must collect three packages, avoid hazardous cells, deliver everything before the battery runs out, and should prefer shorter routes.

Purpose: measure compositional correctness.

### Tier D — Adversarial / Design-Trap

Prompts are written to expose reward, termination, observability, or difficulty mistakes.

Example:

> Reward the agent for exploring but make completing the task the most important objective. The agent should not be able to gain unlimited reward by walking in circles.

Purpose: measure whether the model can avoid common RL-design traps.

---

## 11. Benchmark Size and Composition

### v1 target

**120 hand-written benchmark prompts**.

Suggested distribution:

| Family | Tier A | Tier B | Tier C | Tier D | Total |
|---|---:|---:|---:|---:|---:|
| Grid Navigation | 10 | 10 | 10 | 10 | 40 |
| Collection & Delivery | 10 | 10 | 10 | 10 | 40 |
| Resource-Constrained | 10 | 10 | 10 | 10 | 40 |
| **Total** | **30** | **30** | **30** | **30** | **120** |

Each prompt is accompanied by a machine-readable benchmark annotation containing the **constraints that must be satisfied**, not a single exact environment solution.

This is important because many RL tasks admit multiple valid formulations.

---

## 12. Benchmark Annotation Format

Each benchmark item should contain:

```json
{
  "id": "CD-C-007",
  "family": "collection_delivery",
  "difficulty_tier": "C",
  "prompt": "...",
  "required_constraints": {
    "must_have_targets": true,
    "minimum_target_count": 3,
    "must_have_delivery_goal": true,
    "must_have_obstacles": true,
    "resource_constraint": false,
    "step_efficiency_incentive": true
  },
  "allowed_actions": ["up", "down", "left", "right", "interact"],
  "notes": "No fixed reward magnitudes are required; incentive ordering matters."
}
```

The annotations enable deterministic semantic checks wherever possible and reduce reliance on an LLM judge.

---

## 13. EnvForge DSL

The LLM should produce a typed JSON specification rather than arbitrary executable code.

Example:

```json
{
  "version": "1.0",
  "environment_type": "collection_delivery",
  "seed": 42,
  "grid": {
    "width": 10,
    "height": 10
  },
  "agent": {
    "start_mode": "random_valid"
  },
  "objects": {
    "obstacles": {
      "count": 15
    },
    "targets": {
      "count": 3,
      "role": "package"
    },
    "goal": {
      "type": "delivery_zone"
    }
  },
  "action_space": {
    "type": "discrete",
    "actions": ["up", "down", "left", "right", "interact"]
  },
  "observation": {
    "encoding": "vector",
    "include_agent_position": true,
    "include_target_state": true,
    "include_goal_position": true
  },
  "reward": {
    "target_collected": 5.0,
    "successful_delivery": 25.0,
    "invalid_move": -1.0,
    "step_cost": -0.05
  },
  "termination": {
    "success_condition": "all_targets_delivered",
    "max_steps": 300
  }
}
```

---

## 14. DSL Design Requirements

The DSL must be:

### Typed

All fields have known types and allowed ranges.

### Deterministic

A DSL plus seed should compile into the same environment configuration.

### Validatable

Invalid combinations should be rejected before Python execution.

### Composable

Resource constraints can augment navigation or collection tasks without requiring an entirely separate code path.

### Human-readable

A student should understand the environment from the JSON alone.

### Versioned

Every specification contains a DSL version so the benchmark can evolve without invalidating old results.

### Restricted

No raw source code, shell commands, import strings, arbitrary expressions, or user-supplied executable fragments are permitted.

---

## 15. Environment Compiler

The compiler converts a valid DSL into a Gymnasium environment using controlled templates.

```text
envforge/
  templates/
    grid_navigation.py
    collection_delivery.py
    resource_task.py
```

The compiler should:

1. parse a validated Pydantic model,
2. select a base environment template,
3. instantiate typed parameters,
4. generate or configure obstacle/target layouts using a fixed seed,
5. expose Gymnasium spaces,
6. implement reset/step/render/close,
7. export a standalone Python environment when requested.

The primary implementation should **configure known templates**, not interpolate untrusted strings into Python source.

---

## 16. Environment Generation Methods to Compare

The benchmark should include at least three main methods.

### B0 — Direct Code Generation

```text
Prompt → LLM → Gymnasium Python
```

Purpose: establish the naive baseline.

### B1 — Structured DSL Prompting

```text
Prompt + DSL schema + few-shot examples → LLM → DSL → compiler
```

Purpose: measure the benefit of constrained representation.

### B2 — Structured DSL + Validation + Repair

```text
Prompt → DSL → validation → error report → LLM repair → re-validation
```

Maximum repair attempts: **3**.

Purpose: measure the value of closed-loop correction.

### B3 — Fine-Tuned DSL Model

Optional but strongly recommended for the research version.

```text
Prompt → QLoRA-specialized model → DSL → validation/repair
```

Purpose: measure whether specialization provides value beyond prompting.

---

## 17. Structural Validation

This occurs before environment execution.

Checks include:

- required DSL fields,
- data types,
- supported environment family,
- allowed action names,
- valid grid dimensions,
- valid object counts,
- valid reward value ranges,
- valid success condition,
- maximum episode length,
- resource consistency,
- mutually incompatible options.

Output:

```json
{
  "passed": false,
  "errors": [
    {
      "code": "MISSING_GOAL",
      "path": "objects.goal",
      "message": "collection_delivery requires a delivery goal"
    }
  ]
}
```

The error codes become part of the failure taxonomy and repair protocol.

---

## 18. Gymnasium Execution Validation

After compilation, automatically test:

- `reset()` executes,
- `step()` executes,
- action samples are accepted,
- observation values belong to `observation_space`,
- reward is finite,
- observation contains no NaN/Inf,
- `terminated` and `truncated` are booleans,
- reset after termination works,
- seeding is reproducible,
- random rollouts do not crash.

Where practical, use Gymnasium's own environment checker in addition to custom checks.

---

## 19. Reachability and Solvability Validation

For grid-based tasks, use deterministic graph search before RL training.

### Required checks

- valid start cell exists,
- goal is reachable,
- every mandatory target is reachable,
- required target-to-goal paths exist for delivery tasks,
- resource-constrained tasks have at least one feasible path under the configured budget when this can be determined exactly.

Algorithms:

- BFS for unweighted movement,
- Dijkstra/A* if weighted movement is added later.

The benchmark must distinguish:

- **syntactically valid**,
- **executable**,
- **solvable**,
- **learnable**.

These are separate metrics.

---

## 20. Reward Quality Analyzer

The reward analyzer is intentionally a **heuristic diagnostic system**, not a claim of general reward-hacking detection.

Checks should include:

### R1 — Constant / near-constant reward

The sampled reward provides little distinction between behavior.

### R2 — Reward scale imbalance

One shaping term dominates the intended terminal objective.

### R3 — Positive-loop risk

Repeated non-progress actions can produce positive cumulative reward.

### R4 — Goal avoidance incentive

The expected return of delaying termination may exceed completing the task.

### R5 — Excessive step penalty

The penalty can dominate feasible completion reward.

### R6 — Sparse reward indicator

Report sparsity as a difficulty characteristic, not an automatic failure.

### R7 — Constraint/reward mismatch

A stated prompt constraint such as minimizing movement has no corresponding reward or transition consequence.

Each heuristic finding must expose:

- severity,
- evidence,
- whether it is a hard failure or advisory warning.

---

## 21. Observation and State Diagnostics

Within the limited templates, EnvForge-Bench should catch obvious observation-design failures.

Checks may include:

- goal-dependent task but no goal information is observable,
- collection task but target status is absent from observation,
- resource-constrained task but resource level is hidden,
- two underlying states map to the same observation while requiring different optimal actions in known template cases.

The project should describe these as **template-bounded observability diagnostics**, not a universal Markov-property proof.

---

## 22. Termination Diagnostics

Check for:

- no success termination,
- no truncation limit,
- impossible termination predicate,
- immediate termination at reset,
- resource exhaustion not terminating when required,
- task completion not terminating when specified,
- an episode that can continue indefinitely under ordinary behavior.

---

## 23. RL Smoke-Test Protocol

The RL test asks:

> **Does a standard RL algorithm show measurable learning on this generated environment under a fixed, ordinary training setup?**

It does **not** claim full convergence or theoretical learnability.

### Default algorithm

PPO using Stable-Baselines3.

### Secondary algorithm

DQN for selected discrete tasks.

### Initial v1 budget

- 20,000 training timesteps per run by default,
- configurable within a documented range of approximately 15,000–30,000,
- multiple seeds for final reported experiments.

### Evaluation protocol

For each environment:

1. run an untrained/random baseline,
2. train the RL model,
3. evaluate at fixed intervals or after training,
4. record success and return metrics,
5. save the learning curve,
6. optionally render a trained rollout.

---

## 24. RL Metrics

Record:

- mean pre-training/random return,
- mean post-training return,
- normalized return improvement,
- success rate,
- average episode length,
- steps-to-first-success where meaningful,
- training variance across seeds,
- solved/not-solved under the benchmark criterion.

### Initial learnability criterion

An environment counts as showing **measurable learnability** when all applicable conditions hold:

1. the environment is structurally valid and solvable,
2. post-training mean return improves over the baseline by a predefined minimum margin,
3. success rate improves where the task has an explicit success condition,
4. the result is not explained solely by a pathological reward exploit detected by the evaluator.

The exact numerical thresholds must be frozen before the final benchmark run and stored in the benchmark configuration.

---

## 25. Semantic / Prompt-Adherence Evaluation

Semantic correctness should use deterministic checks first.

### Layer 1 — Constraint checks

Use benchmark annotations to verify explicit requirements such as:

- target count,
- obstacle presence,
- resource requirement,
- goal type,
- required action capabilities,
- maximum-step requirement,
- efficiency incentive.

### Layer 2 — LLM judge

Use a separate judge only for requirements that cannot reasonably be captured deterministically.

Judge inputs:

- original prompt,
- generated DSL,
- deterministic constraint results.

Judge output:

- 0–5 adherence score,
- concise rationale,
- list of missed or incorrectly added requirements.

The report must explicitly mark this metric as LLM-judged.

---

## 26. Failure Taxonomy

A major research output is a standardized failure taxonomy.

### F1 — Schema / Syntax Failure

Invalid DSL or invalid structured output.

### F2 — Unsupported Formulation

Uses concepts outside the supported benchmark substrate instead of producing a supported approximation or declaring unsupported scope.

### F3 — Action-Space Failure

Missing, invalid, redundant, or task-incompatible actions.

### F4 — Observation-Space Failure

Observation does not match the task or implementation.

### F5 — Transition Failure

Actions do not produce coherent or intended state transitions.

### F6 — Unreachable Objective

Required goal/target cannot be reached.

### F7 — Broken Termination

Episodes terminate incorrectly or fail to terminate.

### F8 — Reward Sparsity / Weak Signal

Reward is valid but likely difficult to learn from.

### F9 — Reward Scale Failure

Relative reward magnitudes create unintended incentives.

### F10 — Reward Exploit / Farming

Agent can gain return without pursuing the intended objective.

### F11 — Objective Misalignment

The environment optimizes something different from the natural-language request.

### F12 — Missing Constraint

One or more explicit user constraints are omitted.

### F13 — Trivialization

The model technically satisfies the prompt but creates an environment with negligible challenge.

### F14 — Difficulty Miscalibration

Requested easy/medium/hard difficulty is not reflected by measured complexity/performance.

### F15 — Executable but Unlearnable-in-Budget

Environment passes structural and solvability checks but standard PPO/DQN shows no meaningful improvement under the benchmark budget.

### F16 — Repair Regression

A repair fixes one validator failure while introducing another.

Every failed benchmark example should receive one or more taxonomy labels.

---

## 27. Difficulty Measurement

Requested difficulty should not be accepted at face value.

Compute a transparent difficulty profile using:

- grid area,
- obstacle density,
- number of required targets,
- shortest feasible path length,
- path branching / dead ends where available,
- number of sub-goals,
- resource tightness,
- reward sparsity,
- RL success rate,
- observed learning speed.

Report:

```text
Requested difficulty: Hard
Measured difficulty: 7.8 / 10

Structural complexity: 7.0
Planning complexity:   8.3
Resource pressure:     8.0
Reward sparsity:       6.5
Observed learnability: 7.2
```

The difficulty score should be treated as a benchmark-specific index, not a universal RL difficulty metric.

---

## 28. Automatic Repair Loop

The repair loop operates on structured failures.

```text
Generate DSL
    ↓
Validate
    ↓ fail
Structured error report
    ↓
LLM repair
    ↓
Re-validate
    ↓
Maximum 3 repair attempts
```

The model receives:

- original task,
- previous DSL,
- validator error codes,
- concise evidence.

It should be instructed to make the **smallest change required** rather than redesigning the entire task unless necessary.

Store every intermediate version for research analysis.

Metrics:

- first-pass success rate,
- repaired success rate,
- mean repair attempts,
- failure categories most often repaired,
- repair regressions.

---

## 29. Optional Post-Training Critic

A post-training critic is a secondary research feature, not a requirement for the core benchmark.

Input:

- task prompt,
- DSL,
- validation report,
- reward diagnostics,
- RL learning metrics.

Possible outputs:

- reward too sparse,
- environment trivially easy,
- reward exploit suspected,
- requested difficulty not achieved,
- learning signal dominated by penalty,
- unexpected agent behavior.

If enabled, the critic may propose one revised DSL which is fully re-evaluated.

Benchmark results must distinguish **pre-critic** from **post-critic** performance.

---

## 30. Fine-Tuning Dataset

### 30.1 Goal

Fine-tuning should specialize a base model for:

```text
Natural-language RL task → valid EnvForge DSL
```

not for unrestricted Python code generation.

### 30.2 Dataset construction

Use a **DSL-first** pipeline.

1. Programmatically generate valid DSL configurations across the supported families.
2. Apply deterministic validators.
3. Produce natural-language descriptions from valid specs using varied wording.
4. Include intentionally underspecified descriptions.
5. Deduplicate near-identical items.
6. Manually review a representative sample.
7. Keep benchmark prompts completely separate from training examples.

### 30.3 Target size

**1,500–2,500 training pairs** for the mini-project/research prototype.

### 30.4 Data split

Suggested:

- 80% train
- 10% validation
- 10% internal test

The **120-item EnvForge-Bench is separate** and must never be used for training or prompt-example selection.

---

## 31. Fine-Tuning Method

Recommended approach:

- same base instruction/code model used for structured-prompting baseline,
- LoRA or QLoRA,
- Hugging Face Transformers,
- PEFT,
- TRL,
- constrained target output = EnvForge DSL only.

Report:

- base model,
- model revision,
- tokenizer revision,
- training dataset version,
- hyperparameters,
- random seeds,
- hardware,
- training loss,
- validation loss,
- inference decoding settings.

---

## 32. Experimental Design

### 32.1 Main comparison

| Arm | Input/Method | Output |
|---|---|---|
| **A — Direct Code** | Raw task prompt | Gymnasium Python |
| **B — Structured** | Prompt + DSL schema + few-shot examples | EnvForge DSL |
| **C — Structured + Repair** | Structured generation + validator feedback, max 3 repairs | EnvForge DSL |
| **D — Fine-Tuned** | Same base model fine-tuned on EnvForge pairs | EnvForge DSL |

If fine-tuning cannot be completed, Arms A–C still form a valid research project.

### 32.2 Model fairness

Where possible:

- hold the base model constant,
- hold temperature/top-p constant,
- use the same benchmark prompts,
- freeze prompt templates before final evaluation,
- use fixed environment seeds,
- use fixed RL hyperparameters.

### 32.3 Repeated generation

For stochastic decoding, either:

- use deterministic decoding for the primary benchmark, or
- generate a fixed number of samples per task and report pass@k separately.

The protocol must be decided before the final benchmark run.

---

## 33. Primary Benchmark Metrics

For every arm report:

1. **DSL/schema validity rate**
2. **Compilation success rate**
3. **Gymnasium execution success rate**
4. **Reachability/solvability rate**
5. **Prompt-constraint satisfaction rate**
6. **Reward diagnostic pass/warning distribution**
7. **Learnability rate**
8. **Mean success-rate improvement after RL training**
9. **Mean return improvement**
10. **Requested-vs-measured difficulty agreement**
11. **First-pass success rate**
12. **Post-repair success rate**
13. **Average repair count**
14. **Failure-category distribution**

No single aggregate score should replace the component metrics.

---

## 34. Statistical Reporting

For final reported comparisons:

- always provide numerator/denominator with percentages,
- report means with standard deviation or confidence intervals for continuous metrics,
- use multiple RL seeds for the final result set where compute allows,
- compare paired outcomes on the same benchmark prompts,
- report per-family and per-tier results in addition to overall results.

Potential statistical tests may be added for the final paper, but the benchmark should prioritize transparent per-example evidence over significance testing on a small sample.

---

## 35. Result Tables

Minimum final comparison table:

| Method | Schema Valid | Executes | Solvable | Constraint Match | Learnable |
|---|---:|---:|---:|---:|---:|
| Direct Code | TBD | TBD | TBD | TBD | TBD |
| Structured DSL | TBD | TBD | TBD | TBD | TBD |
| DSL + Repair | TBD | TBD | TBD | TBD | TBD |
| Fine-Tuned | TBD | TBD | TBD | TBD | TBD |

Additional tables:

- per-family performance,
- per-difficulty-tier performance,
- failure taxonomy counts,
- repair success by failure type,
- requested difficulty vs observed difficulty,
- RL performance distribution.

---

## 36. Qualitative Analysis

The final research report must include at least **5 detailed case studies**.

Recommended cases:

1. direct code fails while DSL succeeds,
2. structurally valid but unreachable environment,
3. reward exploit that static API validation misses,
4. repair successfully fixes an environment,
5. environment executes and is solvable but PPO fails to learn within the smoke-test budget.

For each case show:

- prompt,
- generated design,
- relevant validator evidence,
- failure taxonomy label,
- repair if applicable,
- RL curve/behavior if applicable,
- interpretation.

---

## 37. Reproducibility Requirements

Every benchmark result should be reproducible from repository artifacts.

Freeze and publish:

- benchmark version,
- benchmark prompts,
- benchmark constraint annotations,
- DSL schema version,
- generation prompts,
- model identifiers/revisions,
- decoding parameters,
- validation rules,
- RL hyperparameters,
- seeds,
- package versions,
- generated outputs,
- raw per-example evaluation JSON,
- scripts that create aggregate tables and plots.

A reported percentage must be regenerable from the raw result files.

---

## 38. Repository Structure

Recommended structure:

```text
envforge-bench/
│
├── README.md
├── pyproject.toml
├── LICENSE
│
├── envforge/
│   ├── dsl/
│   │   ├── schema.py
│   │   └── versions/
│   ├── compiler/
│   ├── templates/
│   ├── validators/
│   │   ├── schema.py
│   │   ├── execution.py
│   │   ├── reachability.py
│   │   ├── reward.py
│   │   ├── observation.py
│   │   └── termination.py
│   ├── generation/
│   │   ├── direct_code.py
│   │   ├── structured.py
│   │   └── repair.py
│   ├── rl_eval/
│   │   ├── ppo.py
│   │   ├── dqn.py
│   │   └── metrics.py
│   └── cli.py
│
├── benchmark/
│   ├── v1/
│   │   ├── prompts.jsonl
│   │   ├── annotations.jsonl
│   │   └── benchmark_config.yaml
│   └── runner.py
│
├── dataset/
│   ├── generation/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── finetuning/
│   ├── train.py
│   └── configs/
│
├── experiments/
│   ├── configs/
│   └── run_benchmark.py
│
├── results/
│   ├── raw/
│   ├── processed/
│   ├── tables/
│   └── figures/
│
├── tests/
│
├── demo/
│   └── app.py
│
└── paper/
    ├── figures/
    └── notes/
```

---

## 39. CLI Requirements

The benchmark must be usable without a web deployment.

Examples:

```bash
# Generate one environment
envforge generate --prompt "Create a 7x7 maze with obstacles and a goal"

# Validate a specification
envforge validate generated_env.json

# Run RL smoke test
envforge evaluate generated_env.json --algo ppo --steps 20000

# Run benchmark for one method
envforge-bench run --method structured --model <model-id>

# Aggregate existing results
envforge-bench report results/raw/
```

The exact command names may change, but equivalent local workflows are required.

---

## 40. Optional Local Demo UI

A UI is useful for demonstration but is **not a core dependency**.

Recommended implementation for lowest maintenance:

**Streamlit** or a lightweight local React/FastAPI setup.

Required views:

### Input

- natural-language prompt,
- optional difficulty,
- model selection,
- generation method.

### Generated Design

- DSL,
- environment family,
- observation space,
- action space,
- reward terms,
- termination logic.

### Validation

- schema,
- execution,
- reachability,
- reward diagnostics,
- observation diagnostics,
- repair history.

### RL Evaluation

- algorithm,
- timesteps,
- random baseline,
- trained performance,
- success rate,
- learning curve.

### Visualization

- top-down environment render,
- trained rollout GIF/video when available.

### Research View

- failure taxonomy label,
- benchmark task ID,
- raw result JSON.

The demo should run locally with user-provided model credentials or a supported local model.

---

## 41. Technology Stack

| Layer | Choice |
|---|---|
| Language | Python |
| RL environment API | Gymnasium |
| RL algorithms | Stable-Baselines3 PPO/DQN |
| DSL/schema | Pydantic + JSON Schema |
| Search/solvability | BFS, Dijkstra/A* where needed |
| LLM interface | Model-swappable adapter |
| Fine-tuning | Hugging Face Transformers + PEFT + TRL + QLoRA |
| Data | JSONL / YAML / CSV for benchmark outputs |
| Visualization | Matplotlib; optional lightweight GIF/video renderer |
| CLI | Typer or Click |
| Demo | Streamlit preferred for simplicity |
| Tests | pytest |
| CI | GitHub Actions |
| Packaging | `pyproject.toml`, pip-installable package |

A database is not required for the research benchmark. Result files should remain portable and version-controllable.

---

## 42. Model Adapter Requirements

The LLM layer must be model-swappable.

Define a common interface such as:

```python
class GeneratorBackend:
    def generate(self, prompt: str, schema: dict | None = None) -> str:
        ...
```

Adapters may support:

- local Hugging Face models,
- OpenAI-compatible endpoints,
- other APIs when credentials are supplied by the user.

No benchmark result should depend on hard-coding a single commercial provider.

---

## 43. Security

Because the benchmark evaluates model-generated content:

- DSL generation is preferred over arbitrary code.
- Generated raw Python from the direct-code baseline must execute in an isolated subprocess/container.
- Apply hard wall-clock timeouts.
- Apply memory limits where supported.
- Disable network access for untrusted generated code.
- Do not expose host credentials to the child process.
- Template compilation never interpolates arbitrary executable strings.

The direct-code baseline is intentionally riskier and must be isolated more strongly than DSL-based methods.

---

## 44. Automated Tests

Required test coverage includes:

### DSL

- known-valid specifications pass,
- invalid fields are rejected,
- incompatible combinations are rejected.

### Compiler

- every template compiles,
- generated observation/action spaces match execution,
- seeds produce repeatable layouts.

### Reachability

- known reachable maps pass,
- blocked goals fail,
- delivery chains are correctly checked.

### Reward diagnostics

- synthetic known reward traps trigger the intended warning.

### Benchmark runner

- a mock generator can complete an end-to-end benchmark item,
- raw results contain all required fields.

CI should run deterministic tests on every push. Full RL benchmark runs do not need to run in CI.

---

## 45. Raw Result Schema

Every benchmark attempt should write one machine-readable record.

Example:

```json
{
  "benchmark_version": "1.0",
  "task_id": "GN-D-004",
  "method": "structured_repair",
  "model": "model-name",
  "generation_seed": 42,
  "first_pass": {
    "schema_valid": true,
    "execution_valid": true,
    "solvable": false
  },
  "repairs": [
    {
      "attempt": 1,
      "errors": ["UNREACHABLE_GOAL"],
      "result": "fixed"
    }
  ],
  "final": {
    "schema_valid": true,
    "execution_valid": true,
    "solvable": true,
    "constraint_match": 0.92,
    "learnable": true
  },
  "rl": {
    "algorithm": "PPO",
    "timesteps": 20000,
    "baseline_return": -12.4,
    "trained_return": 7.8,
    "success_rate": 0.78
  },
  "failure_labels": []
}
```

---

## 46. Benchmark Versioning

Use semantic or explicit benchmark versions.

Examples:

- EnvForge-Bench v1.0 — initial 120 prompts / 3 families
- v1.1 — annotation corrections without changing task intent
- v2.0 — new task families or metric changes

Published research must name the exact benchmark version.

Old benchmark files should remain available so previous results remain reproducible.

---

## 47. Evaluation Integrity

To prevent contamination and accidental overfitting:

- benchmark prompts are not included in fine-tuning data,
- benchmark prompts are not used as few-shot examples,
- prompt templates are frozen before final evaluation,
- test results are not manually patched,
- failed generations remain in the published raw results,
- post-repair results are not reported as first-pass results,
- all exclusions are documented.

---

## 48. Research Deliverables

### D1 — Open-source repository

Complete framework, benchmark runner, validators, and tests.

### D2 — EnvForge-Bench v1

120 benchmark tasks and constraint annotations.

### D3 — EnvForge DSL v1

Documented Pydantic/JSON schema.

### D4 — Dataset

1,500–2,500 description-to-DSL training pairs if the fine-tuning experiment is completed.

### D5 — Baseline results

Direct code, structured DSL, structured + repair, and fine-tuned method if available.

### D6 — Failure taxonomy

Definitions plus labeled examples from the benchmark.

### D7 — Reproducible result package

Raw JSONL, aggregate CSVs, tables, and figures.

### D8 — Research paper / technical report

Methods, experiments, limitations, results, case studies, and conclusions.

### D9 — Local demo

Generate → validate → train → visualize one environment end-to-end.

---

## 49. Paper / Report Structure

Recommended final research-paper structure:

1. Abstract
2. Introduction
3. Motivation and Problem Definition
4. Related Work
5. EnvForge DSL
6. EnvForge-Bench Design
7. Validation Framework
8. RL-Based Evaluation Method
9. Baseline Generation Methods
10. Fine-Tuning Method, if used
11. Experimental Setup
12. Quantitative Results
13. Failure Taxonomy
14. Qualitative Case Studies
15. Discussion
16. Limitations
17. Reproducibility / Open-Source Artifacts
18. Conclusion

---

## 50. Success Criteria

### Minimum viable research project

The project succeeds if:

- EnvForge DSL v1 is defined,
- all 3 environment families compile to Gymnasium,
- structural/execution/reachability validators work,
- at least 60 benchmark prompts are finalized,
- direct-code and structured-DSL baselines are evaluated,
- RL smoke testing works end-to-end,
- a failure taxonomy is produced,
- raw per-example results are published.

### Target full project

Target completion includes:

- 120 benchmark prompts,
- 3 generation baselines + optional fine-tuned fourth arm,
- reward/observation/termination diagnostics,
- validation repair loop,
- PPO/DQN evaluation,
- multiple final RL seeds where feasible,
- complete result tables,
- at least 5 qualitative case studies,
- local demo,
- pip-installable repository,
- final research paper/report.

---

## 51. Target Performance Goals

These are engineering/research targets, not assumed outcomes.

| Metric | Target |
|---|---:|
| DSL schema validity after repair | > 90% |
| Gymnasium execution success after repair | > 90% |
| Solvability among compiled environments | > 90% |
| Deterministic prompt-constraint satisfaction | > 85% |
| Environments showing measurable learning | > 70% |
| Benchmark result records reproducible from released configuration | 100% |

If the actual results are lower, they remain valid research findings and must be reported rather than hidden.

---

## 52. Risks and Mitigations

### Risk 1 — Project becomes mostly software engineering

**Mitigation:** freeze benchmark questions, hypotheses, metrics, and baselines early. Treat the framework as infrastructure for experiments rather than the final contribution.

### Risk 2 — Short RL training gives noisy learnability labels

**Mitigation:** call it a smoke-test/proxy, use repeated seeds on final results, report raw curves, and clearly state this limitation.

### Risk 3 — Reward analyzer overclaims

**Mitigation:** label it heuristic and evaluate it against synthetic known cases.

### Risk 4 — LLM judge introduces subjectivity

**Mitigation:** encode deterministic benchmark constraints and use an LLM judge only for residual semantic criteria.

### Risk 5 — Fine-tuning adds too much work

**Mitigation:** design the paper so Arms A–C already answer useful research questions; treat fine-tuning as an extension.

### Risk 6 — API costs prevent long-term use

**Mitigation:** model-swappable adapters, user-provided credentials, local-model support, and no required hosted backend.

### Risk 7 — RL compute becomes excessive

**Mitigation:** small discrete tasks, limited training budgets, cheap graph checks before training, parallelizable offline runs, and stronger multi-seed testing only for final experiments.

### Risk 8 — Benchmark tasks leak into training data

**Mitigation:** hand-author benchmark tasks after dataset pipeline design and enforce separate directories/checksums.

---

## 53. Development Plan

### Phase 0 — Research Freeze

- finalize research questions,
- finalize v1 task families,
- define benchmark metrics,
- define success/learnability criteria,
- freeze DSL goals.

### Phase 1 — DSL + Templates

- implement Pydantic DSL,
- implement navigation template,
- implement collection/delivery template,
- implement resource-constrained composition,
- add deterministic rendering.

### Phase 2 — Core Validators

- schema validation,
- Gymnasium execution validation,
- reachability validation,
- termination validation,
- baseline reward diagnostics.

### Phase 3 — RL Evaluator

- PPO smoke test,
- DQN optional/secondary evaluator,
- metrics collection,
- learning curves,
- trained rollout rendering.

### Phase 4 — Benchmark v1

- author 120 prompts,
- add constraint annotations,
- review difficulty balance,
- freeze benchmark v1.

### Phase 5 — Generation Baselines

- direct-code baseline,
- structured DSL baseline,
- repair loop,
- standardized model adapter.

### Phase 6 — Initial Benchmark Run

- run all baseline methods,
- inspect failures,
- finalize failure taxonomy,
- fix evaluator bugs only; do not manually fix model outputs.

### Phase 7 — Fine-Tuning Extension

- generate DSL-first dataset,
- create description pairs,
- train QLoRA model,
- evaluate on untouched EnvForge-Bench v1.

### Phase 8 — Final Experiments

- freeze code/config,
- run final benchmark,
- run multi-seed RL evaluation where feasible,
- generate tables and figures,
- write qualitative case studies.

### Phase 9 — Release

- package CLI,
- add local demo,
- complete README,
- publish raw results,
- write report/paper,
- tag benchmark/repository release.

---

## 54. Final End-to-End Example

User / benchmark prompt:

> Create a 10x10 warehouse where a robot must collect three packages, deliver them to an exit, avoid obstacles, and avoid wasting steps.

### Step 1 — Generation

The selected LLM method generates an EnvForge DSL.

### Step 2 — Structural Validation

Schema and logical field checks run.

### Step 3 — Compilation

The DSL becomes a Gymnasium collection/delivery environment.

### Step 4 — Execution Validation

Random rollouts check API correctness and numerical validity.

### Step 5 — Solvability

Graph search verifies that the robot can reach all packages and the delivery zone.

### Step 6 — Reward Diagnostics

The evaluator checks that movement cost does not dominate task reward and that no obvious positive reward loop exists.

### Step 7 — Constraint Matching

The benchmark checks:

- 3+ packages,
- delivery goal,
- obstacles,
- step-efficiency incentive.

### Step 8 — RL Evaluation

PPO trains for the configured smoke-test budget.

### Step 9 — Research Record

The benchmark stores:

- generated DSL/code,
- validator results,
- repair history,
- RL metrics,
- failure labels,
- plots/rollout artifacts.

This result becomes one row in the model-comparison study.

---

## 55. Final Project Definition

EnvForge-Bench is complete when a new model can be evaluated by running a documented local command against a frozen benchmark, and the framework automatically produces per-task evidence answering:

1. Did the model formulate a valid environment?
2. Did it execute correctly?
3. Was the requested task actually implemented?
4. Was the task solvable?
5. Did the reward/termination design contain detectable issues?
6. Could a standard RL algorithm learn meaningful behavior within the benchmark budget?
7. If the environment failed, what category of failure occurred?
8. If repair was enabled, did repair fix the problem or introduce a regression?

The final repository must allow another researcher or student to reproduce the published tables from the raw benchmark outputs without requiring a permanently hosted EnvForge service.

---

## 56. Final Positioning

Do **not** present the project as:

> "An LLM that generates Gymnasium environments."

Present it as:

> **EnvForge-Bench is an open-source benchmark and evaluation framework for studying LLMs as reinforcement-learning environment designers. It measures whether models can translate natural-language tasks into structured RL problems that are valid, aligned, solvable, and empirically learnable, while exposing the failure modes that ordinary code-generation metrics miss.**

The lasting research contribution is not a website. It is the combination of:

```text
Benchmark tasks
+ Environment DSL
+ Deterministic compiler
+ Validators
+ RL-based evaluation
+ Failure taxonomy
+ Baselines
+ Dataset
+ Reproducible results
```

That combination allows EnvForge-Bench to remain useful as new LLMs appear, because future models can be tested against the same benchmark and compared with the original results.
