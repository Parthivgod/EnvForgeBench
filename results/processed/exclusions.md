# Exclusions from results/raw

Per AGENTS.md §6, failed generations are data and are never silently
removed. The only permitted removals are records caused by known evaluator
or infrastructure bugs (not model failures), each documented here.

| Date | Records | Reason |
|---|---|---|
| 2026-08-24 | `structured_anthropic-claude-sonnet-5-default_GN-A-001_0.json`, `structured_anthropic-claude-sonnet-5-default_GN-A-002_0.json` | Pilot records produced before the model was ever contacted: the backend called the Kaggle Model Proxy at its bare URL instead of `/openapi`, so every call returned 405 Method Not Allowed. Runner bug fixed in `envforge/generation/backends.py`; both tasks were immediately re-run with identical configuration and the replacement records retained. |
| 2026-08-27 | `structured_repair_google-gemini-3-flash-preview_CD-C-010_0.json`, `structured_repair_google-gemini-3-flash-preview_GN-D-001_0.json`, `structured_repair_openai-gpt-5-4-nano-2026-03-17_CD-C-010_0.json` | Excluded only from the five-seed PPO stress-test workload. Each raw record reports `solvable=true` while also reporting `execution_valid=false`; the required schema → execution → solvability gate therefore fails. The records remain unchanged in the original raw results. This explains the difference between 807 standalone `solvable` flags and 804 fully gated environments. |
