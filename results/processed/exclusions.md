# Exclusions from results/raw

Per AGENTS.md §6, failed generations are data and are never silently
removed. The only permitted removals are records caused by known evaluator
or infrastructure bugs (not model failures), each documented here.

| Date | Records | Reason |
|---|---|---|
| 2026-08-24 | `structured_anthropic-claude-sonnet-5-default_GN-A-001_0.json`, `structured_anthropic-claude-sonnet-5-default_GN-A-002_0.json` | Pilot records produced before the model was ever contacted: the backend called the Kaggle Model Proxy at its bare URL instead of `/openapi`, so every call returned 405 Method Not Allowed. Runner bug fixed in `envforge/generation/backends.py`; both tasks were immediately re-run with identical configuration and the replacement records retained. |
