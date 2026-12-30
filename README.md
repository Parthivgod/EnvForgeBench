# EnvForge-Bench

**Can an LLM design a reinforcement learning task that an agent can solve?**

EnvForge-Bench evaluates model-generated Gymnasium environments against 120 natural-language tasks. It checks whether each design runs, respects the requested constraints and has a reachable objective. A PPO smoke test then measures learning under a fixed budget.

**Only 88 of 804 environments that passed validation met the PPO criterion on all five seeds.** Another 113 changed outcome across seeds. Each run used 8,000 training steps.

[Open demo](https://parthivgod.github.io/EnvForgeBench/) · [Results](results/README.md) · [Methods](paper/METHODOLOGY.md)

## Try the demo

For offline use, open [demo/index.html](demo/index.html) from a local clone in your browser. The demo needs no installation, server or API key.

1. **Warehouse detour** shows the shortest route around the walls. Replay all 16 moves.
2. **Sealed bay** blocks every path to the goal.
3. **Rush delivery** restores the route but cuts the limit to 12 moves. The episode ends four moves short.

The browser replays a precomputed breadth-first search (BFS) route and recorded Gymnasium steps. The demo adds its own step-budget check. The replay uses no trained policy.

[![EnvForge demo](docs/demo.png)](https://parthivgod.github.io/EnvForgeBench/)

To run the [example route](demo/examples/route.json) through the Python implementation, use Python 3.11+ in a virtual environment from the repository root.

```bash
python -m pip install -e ".[dev]"
envforge validate demo/examples/route.json
envforge render demo/examples/route.json
python -m pytest
```

**Optional PPO training.** Run `envforge evaluate demo/examples/route.json --algo ppo --steps 15000` for a 15,000-step smoke test. The study below used a separate 8,000-step protocol.

Run `python -m demo.build_demo` to rebuild the offline page. For the live Streamlit editor, install `python -m pip install -e ".[demo]"` and run `python -m streamlit run demo/app.py`.

## How the evaluator works

- **Specify.** The [typed JSON DSL](envforge/dsl/) describes grid navigation, collection and delivery, and resource-limited tasks. The [compiler](envforge/compiler/) configures Gymnasium templates using a fixed seed.
- **Check.** [Validators](envforge/validators/) test execution and termination. Breadth-first search checks reachability before training. Execution checks observations against the declared space. Reward checks are heuristic diagnostics.
- **Compare.** [Benchmark annotations](benchmark/v1/) encode requirements such as target counts and movement costs. Multiple designs can meet the same prompt.
- **Repair.** The [runner](benchmark/runner.py) records first-pass results, validator feedback and up to three repairs separately.
- **Measure.** The [RL evaluator](envforge/rl_eval/) compares trained performance with a random baseline using return and task success.

## Five-seed study

Gemini 3 Flash, Gemini 3.1 Flash Lite and GPT-5.4 Nano each attempted 120 prompts using three generation methods. The table pools the models. Each row covers 360 designs. The final columns count designs that passed the full gate and met the PPO criterion on all, some or none of the five seeds.

| Method | Schema | Execution | Reachability | Full gate | All five | Some | None |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct Python | 355 | 347 | 207 | 207 | 28 | 35 | 144 |
| Structured DSL | 268 | 268 | 249 | 249 | 25 | 33 | 191 |
| DSL + repair (final) | 356 | 353 | 351 | 348 | 35 | 45 | 268 |

The full gate requires schema, execution and reachability passes. Constraint match is scored separately. The [per-model table](results/processed/consolidated_stress_test.csv) includes mean constraint match for DSL designs. Direct Python lacks that metric and uses structural checks and a bounded random rollout that counts termination as a proxy for reaching the goal. DSL designs use graph search.

The [frozen-input repair study](results/processed/repair_ablation_overall.csv) tracks the same designs from first pass through repair. For GPT-5.4 Nano, 38 of 120 passed initially, 96 passed with one repair allowed and 106 passed with up to three. The final row above uses independently generated inputs.

## Limitations

- **Scope.** The benchmark covers small, discrete gridworlds. It leaves continuous control and multi-agent tasks outside the study.
- **Diagnostics.** Reward heuristics can miss strategies that earn points without completing the task.
- **Learning.** PPO results depend on the seed and the 8,000-step budget. A failed smoke test leaves open whether more training would help.
- **Direct Python.** The [baseline](envforge/generation/direct_code.py) imports generated code into the host process after the initial subprocess check. Avoid running it on untrusted output.

[Study notes](paper/OBSERVATIONS_STRESS_TEST.md) · [Claim ledger](paper/CLAIM_LEDGER.md)

## Reproduce the headline

From the repository root, run this Python snippet against the [raw PPO records](results/raw/five_seed_ppo/v1/). It needs only the standard library.

```python
from pathlib import Path
import json

root = Path("results/raw/five_seed_ppo/v1")
folders = [folder for folder in root.glob("*/*/*") if folder.is_dir()]
if len(folders) != 804:
    raise ValueError(f"Expected 804 environments, found {len(folders)}")

hits = []
for folder in folders:
    runs = [json.loads((folder / f"seed-{seed}.json").read_text(encoding="utf-8"))
            for seed in range(5)]
    hits.append(sum(run["metrics"]["learnable"] for run in runs))
print(hits.count(5), sum(0 < n < 5 for n in hits), hits.count(0))
# 88 113 603
```

Run `python experiments/consolidate_stress_test.py` to rebuild the study tables and notes from the stored inputs.

For plots from the separate local runs, install `python -m pip install -e ".[analysis]"` and run `python experiments/aggregate.py`.

## Evaluate a new model

Install `python -m pip install -e ".[generation]"`. Set `OPENAI_BASE_URL` to your OpenAI-compatible API base URL and `MODEL_PROXY_API_KEY` to its credential. If you use `MODEL_PROXY_URL`, the adapter appends `/openapi` unless the URL already ends in `/openapi` or `/genai`.

This example sends one prompt to the configured endpoint and runs PPO for eligible designs. Replace the model ID with one your endpoint supports.

```bash
python experiments/run_benchmark.py --arm structured --model my-model --limit 1
```

Omit `--limit 1` for all 120 prompts. The runner writes records under `results/raw/` and skips existing attempts.

[Benchmark tasks](benchmark/v1/) · [Kaggle tasks](kaggle/) · [Technical report](paper/REPORT.md) · [Case studies](paper/notes/case_studies.md) · [Related work](paper/RELATED_WORK.md) · [MIT license](LICENSE)
