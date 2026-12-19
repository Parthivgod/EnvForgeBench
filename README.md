# EnvForge-Bench

**Benchmarking LLMs as Reinforcement Learning Environment Designers.**

EnvForge-Bench is an open-source research benchmark and evaluation framework
that tests whether LLMs can translate natural-language task descriptions into
RL environments that are **valid, aligned, solvable, and empirically
learnable** — and exposes the failure modes that ordinary code-generation
metrics miss.

Compare direct Python generation, a typed DSL, and the DSL with iterative
repair on a frozen set of 120 tasks across three environment families.

[Benchmark tasks](benchmark/v1/) · [Results tables](results/tables/) ·
[Per-arm metrics](results/processed/summary_by_arm.csv) · [Kaggle tasks](kaggle/)

## What's inside

| Artifact | Where |
|---|---|
| EnvForge DSL (typed, versioned, no raw-code escape hatches) | `envforge/dsl/` |
| Deterministic DSL → Gymnasium compiler (3 template families) | `envforge/compiler/`, `envforge/templates/` |
| Validators: schema, execution, reachability (BFS), termination, reward (heuristic diagnostics), constraints | `envforge/validators/` |
| RL evaluator: PPO default, DQN secondary, frozen learnability thresholds | `envforge/rl_eval/`, `benchmark/v1/benchmark_config.yaml` |
| Generation arms: direct code (sandboxed), structured DSL, DSL + repair | `envforge/generation/` |
| Frozen benchmark v1: 120 prompts + deterministic annotations | `benchmark/v1/` |
| Failure taxonomy F1–F16 labeling | `envforge/taxonomy.py` |
| Raw results (append-only), regenerated tables + figures | `results/` |
| Kaggle benchmark tasks (incl. the GridNav PoC) | `kaggle/` |

## Quick start

Use Python 3.11 or newer. From the repository root, install the project and
launch the optional local demo:

```bash
python -m pip install -e ".[dev]" streamlit
python -m streamlit run demo/app.py
```

The demo starts with a built-in grid navigation spec. Validate it, inspect a
text rollout, or run a short PPO smoke test. This workflow requires no model
provider credentials.

Run the test suite with `python -m pytest`. To use a saved DSL file from the
command line:

```bash
envforge validate my_spec.json
envforge render my_spec.json
envforge evaluate my_spec.json --steps 15000
```

## Running the benchmark

```bash
# one arm against one model (resumable; appends to results/raw/)
python experiments/run_benchmark.py --arm structured --model <model-slug>

# all three arms with hourly credential refresh
python experiments/run_all_arms.py --all --model <model-slug>

# regenerate every table and figure from raw records
python experiments/aggregate.py
```

The LLM layer is model-swappable (`envforge/generation/backends.py`): any
OpenAI-compatible endpoint works, including the Kaggle Model Proxy, vLLM, or
llama.cpp servers. No provider is hard-coded.

## Metrics

Every run reports the full component breakdown — schema validity, execution,
reachability/solvability, constraint match, learnability under the frozen
budget, repair effectiveness, and the F1–F16 failure taxonomy distribution.
No single aggregate score replaces these (see `results/processed/`).

The RL evaluator reports **measurable learning under a fixed budget**
(a smoke test) — never "proof of learnability" or convergence. The reward
analyzer is a **heuristic diagnostic**, not a reward-hacking proof.

## Scope boundaries

- v1 covers small, discrete grid-based environments in three families
  (Grid Navigation, Collection & Delivery, Resource-Constrained). No
  continuous control, physics, image observations, multi-agent, or 3D worlds.
- Arm D (fine-tuned model) is intentionally **excluded** from the Kaggle
  benchmark flow: a single fine-tuned checkpoint doesn't fit Kaggle's
  "any model against a fixed task" leaderboard model. It remains a separate
  research notebook path under `finetuning/` (out of scope until explicitly
  requested).
- Direct-code (Arm A) generated Python first runs in an isolated subprocess
  with a hard timeout and a scrubbed environment (no credentials);
  memory limits and network isolation are documented limitations on
  Windows (see [sandbox details](envforge/generation/sandbox.py)). Use an
  isolated environment when running the direct-code arm on untrusted output.

## Documentation

- `docs/PRD.md` — full product/research requirements document.
- `docs/RESEARCH_FREEZE.md` — frozen research questions, families, metrics,
  learnability-criterion structure.
- `docs/DEVELOPMENT_LOG.md` — per-phase build log, honest checkpoints.
- `docs/KAGGLE_IMPLEMENTATION_PROMPT.md` + `kaggle/README.md` — the
  Kaggle-hosted Arms A–C implementation and the GridNav PoC.

## License

MIT.
