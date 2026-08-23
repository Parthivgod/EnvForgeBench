# Related Work — Literature Review

**EnvForge-Bench: Benchmarking LLMs as Reinforcement Learning Environment Designers.**
Compiled 2026-08-24 via web survey (arXiv, OpenReview, ACM DL, NeurIPS/AAAI
proceedings); links verified at compile time. This review is maintained as
a living document — additions require a citation and a one-line relevance
note.

---

## 1. Scope and method

We review work relevant to *evaluating whether LLMs can design RL
environments*: (a) formal task/environment specification languages, (b)
automatic environment design before LLMs, (c) LLM generation of RL
components (rewards, curricula), (d) LLM generation of whole environments,
(e) evaluation of NL→formal-specification translation, and (f) the adjacent
but inverted field of LLM *agent* benchmarks. Inclusion criterion: the work
either generates executable RL/task artifacts from specifications, provides
a specification formalism we inherit from, or evaluates such generation.
Excluded: pure procedural content generation without learning or
specifications, and world-model video generation (e.g. diffusion-based
interactive worlds), which do not produce executable RL interfaces.

## 2. Formal task and environment specification languages

EnvForge's DSL descends from a long line of game/task description
languages. The **Video Game Description Language (VGDL)** and the **General
Video Game AI (GVGAI)** framework ([overview](https://www.emergentmind.com/topics/video-game-description-language-vgdl),
[book chapter](https://gaigresearch.github.io/gvgaibook/PDF/chapters/ch02.pdf?raw=true),
[Pérez-Liébana's GVGAI page](http://diego-perez.net/projects/gvgai/))
demonstrated that a compact DSL lets new games be created quickly behind a
common AI interface — the same argument behind our three template families.
**Ludii**'s game description language was proven
[universal for finite deterministic games](https://arxiv.org/html/2205.00451v3)
([portal](https://ludii.games/)) — a reminder that expressiveness and
*evaluability* trade off: Ludii can express almost anything, which makes
deterministic validation of generated artifacts correspondingly harder. We
made the opposite choice: a deliberately **restricted** typed DSL (no raw
code, no expressions) so that every generated artifact is checkable by
deterministic validators. In the practitioner literature, Martin Fowler's
essay [*DSLs enable reliable use of LLMs*](https://martinfowler.com/articles/llm-and-dsls.html)
argues exactly this: constrained output languages make LLM generation
reliable because the output is boundary-checked — EnvForge-Bench is, in
part, an empirical test of that claim at the level of whole RL environments
(Arm B vs Arm A).

Standard RL substrate libraries — Gymnasium, MiniGrid, Procgen, Meta-World
— define the *interface* contract our compiler targets (reset/step/spaces),
and Procgen in particular motivates distribution-level thinking about
environment families; our benchmark controls the distribution explicitly
(3 families × 4 tiers).

## 3. Automatic environment design before LLMs (UED)

**Unsupervised Environment Design (UED)** generates environments *for*
training robust agents. **PAIRED** ([project](https://natashamjaques.github.io/publication/paired/))
trains an adversarial teacher to maximize regret between agent pairs;
**ACCEL** ([arXiv:2203.01302](https://arxiv.org/abs/2203.01302),
[project](https://accelagent.github.io/)) evolves curricula by editing
high-regret levels; **Dual Curriculum Design** ([code](https://github.com/facebookresearch/dcd))
and work on [stabilizing UED](https://proceedings.mlr.press/v232/mediratta23a/mediratta23a.pdf)
refine the objective ([topic overview](https://www.emergentmind.com/topics/unsupervised-environment-design-ued)).
The relationship to EnvForge-Bench is complementary and inverted: UED's
generator is *trained* with a regret objective and evaluated by downstream
agent robustness; our generators are *general-purpose LLMs* evaluated as
designers, with generation driven by natural-language fidelity rather than
an adversarial objective. UED's core insight — that environment difficulty
and solvability must be measured, not assumed — reappears in our
reachability validator and measured-difficulty index. Our finding that
requested difficulty barely correlates with measured difficulty
(Spearman ρ ≈ 0.2) is precisely the kind of claim UED's regret machinery
was built to avoid making by hand.

## 4. LLMs designing RL components: rewards and curricula

The component-level version of our problem is well studied. **Eureka**
([project](https://eureka-research.github.io/),
[arXiv:2310.12931](https://huggingface.co/papers/2310.12931)) evolves
populations of LLM-written reward functions and evaluates them by downstream
RL performance, outperforming human experts on most tasks;
**Text2Reward** ([project](https://text-to-reward.github.io/)) generates
dense reward code from natural language using structured environment
representations; **LaRes** ([NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/21b5d3a17aa5525f30bfd2bc59ac3a48-Paper-Conference.pdf))
combines both ideas; a recent framework paper surveys LLM-driven reward
design ([arXiv:2410.14660](https://arxiv.org/html/2410.14660v1)). These
works establish the *validation-by-downstream-RL* pattern EnvForge shares —
but they fix the environment and vary the reward. EnvForge-Bench asks the
harder, fully-compositional question (state, actions, transitions, rewards,
termination together) and, crucially, treats the *generator* as the object
of study rather than optimizing it away into a tool.

## 5. LLMs generating whole environments (closest works)

This is the closest cluster, and no prior work evaluates LLM environment
designers the way we do:

- **EnvGen** ([arXiv:2403.12014](https://arxiv.org/html/2403.12014v2)) —
  LLMs generate and iteratively adapt training environment configurations,
  validated by agent performance gains (32.2% vs 26.8%). Goal: *use* the
  generated environments to train better agents; no decomposition of
  validity/solvability/alignment, no failure taxonomy.
- **Eurekaverse** ([arXiv:2411.01775](https://arxiv.org/html/2411.01775v1),
  [project](https://eureka-research.github.io/eurekaverse/)) — LLM-driven
  UED producing progressively harder environments (quadruped parkour).
  Again generation-as-training-method; the LLM is not the subject of
  evaluation.
- **Agent World Model** ([arXiv:2602.10090](https://arxiv.org/html/2602.10090v2),
  Snowflake) — a pipeline scaling to 1,000 synthetic *executable* tool-use
  environments for agentic RL. Emphasizes executability and validation
  oracles; targets LLM-agent tool-use tasks rather than RL problem
  formulation, and evaluates environments by training utility.
- **EnvTrustBench** ([arXiv:2605.08828](https://arxiv.org/html/2605.08828v2))
  — generate→execute→validate agent tasks from scenario definitions with
  validation oracles. Shares our validation-first philosophy in the
  LLM-agent (not RL-environment) domain.
- **Game Generation via Large Language Models** (Hu & Zhao,
  [Semantic Scholar](https://www.semanticscholar.org/paper/Game-Generation-via-Large-Language-Models-Hu-Zhao/7394ce8882ccc0d4f621e7343ac60f301090b7e6))
  — LLMs generate VGDL rules and levels simultaneously; the closest prior
  use of a game DSL as LLM output target. Evaluation focuses on
  playability/generation quality rather than a decomposed validity
  taxonomy with RL-based learnability measurement.
- **WorldCoder** ([NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/820c61a0cd419163ccbd2c33b268816e-Paper-Conference.pdf),
  [arXiv:2402.12275](https://arxiv.org/abs/2402.12275)) — an *agent* that
  writes Python world models from interaction; the code-as-world-model idea
  is our Arm A's epistemology, but inverted (agent learns the environment
  vs designer creates it).
- Related infrastructure: procedural tool-use environments
  ([RandomWorld](https://coli-saar.github.io/randomworld)) and
  trajectory-level evaluation of environment-configuration agents
  ([arXiv:2510.25694](https://arxiv.org/html/2510.25694v1)).

**Gap this cluster leaves open:** every system above either (a) evaluates
generated environments by downstream utility only, (b) skips solvability/
learnability decomposition, or (c) treats generation as a means rather than
a measured capability. EnvForge-Bench is, to our knowledge, the first
benchmark that fixes a frozen NL prompt set and scores *any model* on five
separated properties — schema validity, executability, solvability,
constraint alignment, and empirical learnability under a frozen RL budget —
with deterministic checks gated before RL compute, a 16-category failure
taxonomy, and repair-effectiveness accounting.

## 6. Evaluating NL → formal-specification translation

A parallel literature evaluates LLMs translating natural language into
formal artifacts: reliable DSL generation with LLMs
([Kogler 2024](https://dl.gi.de/bitstreams/be711e36-9cd7-4949-8c11-ca927cdfe96c/download)),
NL-to-formal-specification translation
([ACM TSEM](https://dl.acm.org/doi/10.1145/3660791)), a generic framework
for assessing DSL code generation from textual specifications
([arXiv:2603.05278](https://arxiv.org/html/2603.05278v1)), and
constraint-formalizer pipelines
([MO2RE](https://mo2re.github.io/assets/preprints/BCM-LLMsForStringRequirments-MO2RE25.pdf))
([topic overview](https://www.emergentmind.com/topics/natural-language-to-dsl-pipelines)).
These stop at *specification correctness* (parse/type-check/satisfy
constraints). EnvForge-Bench inherits the constraint-checking evaluation
style — our annotations are exactly such checkable constraints — but adds
everything that makes environments harder than specifications: the artifact
must *execute*, must be *solvable* under its own transition rules, must
provide a *learnable* signal, and must not reward the wrong behavior.

## 7. The inverted mirror: LLM agent benchmarks

AgentBench, WebArena, AgentGym
([arXiv:2406.04151](https://arxiv.org/abs/2406.04151)), Gaia2, and the
surveys of agent evaluation
([arXiv:2507.21504](https://arxiv.org/html/2507.21504v1)) fix environments
and evaluate models *acting* in them. EnvForge-Bench inverts the
relationship: models *produce* the environment and deterministic validators
plus a standard RL algorithm act as the evaluator. The two are methodological
mirror images; our contribution lives on the designer side, which the agent
benchmarking literature explicitly does not cover. Work on
[ecologically valid benchmark design](https://arxiv.org/html/2511.05501v1)
informs our annotation and freezing discipline.

## 8. Position summary

| Dimension | UED (PAIRED/ACCEL) | Eureka/Text2Reward | EnvGen/Eurekaverse/AWM | EnvForge-Bench |
|---|---|---|---|---|
| Generator | trained teacher | LLM (component) | LLM (whole env, as tool) | **any LLM (as subject)** |
| Driven by | regret objective | NL reward description | NL task + performance feedback | **frozen NL benchmark prompts** |
| Validity checks | feasibility filters | none (end reward) | executability, some oracles | **schema+execution+BFS solvability+termination+constraints** |
| Learnability | downstream robustness | downstream return | downstream return | **frozen-budget PPO smoke test + 4-condition criterion** |
| Failure analysis | — | qualitative | qualitative | **deterministic F1–F16 taxonomy** |
| Repair study | — | evolutionary refinement | iterative adaptation | **measured arm (max 3, regression-flagged)** |

## 9. Annotated reading list

- Eureka — [project](https://eureka-research.github.io/) ·
  [paper](https://huggingface.co/papers/2310.12931)
- Text2Reward — [project](https://text-to-reward.github.io/)
- LaRes — [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/21b5d3a17aa5525f30bfd2bc59ac3a48-Paper-Conference.pdf)
- LLM reward-design framework — [arXiv:2410.14660](https://arxiv.org/html/2410.14660v1)
- PAIRED — [project](https://natashamjaques.github.io/publication/paired/)
- ACCEL — [arXiv:2203.01302](https://arxiv.org/abs/2203.01302) · [project](https://accelagent.github.io/)
- DCD — [code](https://github.com/facebookresearch/dcd)
- Stabilizing UED — [PMLR](https://proceedings.mlr.press/v232/mediratta23a/mediratta23a.pdf)
- EnvGen — [arXiv:2403.12014](https://arxiv.org/html/2403.12014v2)
- Eurekaverse — [arXiv:2411.01775](https://arxiv.org/html/2411.01775v1) · [project](https://eureka-research.github.io/eurekaverse/)
- Agent World Model — [arXiv:2602.10090](https://arxiv.org/html/2602.10090v2)
- EnvTrustBench — [arXiv:2605.08828](https://arxiv.org/html/2605.08828v2)
- WorldCoder — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/820c61a0cd419163ccbd2c33b268816e-Paper-Conference.pdf)
- Game Generation via LLMs — [Semantic Scholar](https://www.semanticscholar.org/paper/Game-Generation-via-Large-Language-Models-Hu-Zhao/7394ce8882ccc0d4f621e7343ac60f301090b7e6)
- Ludii GDL universality — [arXiv:2205.00451](https://arxiv.org/html/2205.00451v3) · [portal](https://ludii.games/)
- GVGAI/VGDL — [chapter](https://gaigresearch.github.io/gvgaibook/PDF/chapters/ch02.pdf?raw=true) · [overview](http://diego-perez.net/projects/gvgai/)
- Fowler on DSLs + LLMs — [essay](https://martinfowler.com/articles/llm-and-dsls.html)
- NL→formal specs — [ACM](https://dl.acm.org/doi/10.1145/3660791) · [Kogler 2024](https://dl.gi.de/bitstreams/be711e36-9cd7-4949-8c11-ca927cdfe96c/download) · [arXiv:2603.05278](https://arxiv.org/html/2603.05278v1)
- Agent-eval surveys — [arXiv:2507.21504](https://arxiv.org/html/2507.21504v1) · [AgentGym](https://arxiv.org/abs/2406.04151)
