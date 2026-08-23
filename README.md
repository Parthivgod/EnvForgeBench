# EnvForge-Bench

**Benchmarking LLMs as Reinforcement Learning Environment Designers.**

EnvForge-Bench is an open-source research benchmark and evaluation framework that tests
whether LLMs can translate natural-language task descriptions into RL environments that
are **valid, aligned, solvable, and empirically learnable** — and exposes the failure
modes that ordinary code-generation metrics miss.

See `docs/PRD.md` for the full requirements document and `AGENTS.md` for development rules.

## Status

Phase 0 (Research Freeze) and the first Phase 1 vertical slice (DSL schema + Grid
Navigation template) are in progress. See `docs/DEVELOPMENT_LOG.md`.

## Install

```bash
pip install -e ".[dev]"
```

## Test

```bash
pytest
```
