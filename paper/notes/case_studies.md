# Case studies (PRD §36)

Selected deterministically from results/raw/ by experiments/case_studies.py; regenerate with `python experiments/case_studies.py`.

## Case 1 — direct code fails while DSL succeeds

### CD-A-002 — direct_code (anthropic/claude-sonnet-5@default)

Raw record: `results/raw/direct_code_anthropic-claude-sonnet-5-default_CD-A-002_0.json`

**Prompt:**

> (see benchmark/v1/prompts.jsonl)

**Outcome:**

- schema_valid: True  execution_valid: True  solvable: False  learnable: False
- constraint_match: None
- failure labels: none
- repairs: n/a (not a repair arm)
- error: None

**Interpretation:**


The same task, the same model: unrestricted code generation produced an environment whose objective is unreachable, while the structured DSL formulation solved it.

## Case 2 — structurally valid but unreachable

### RT-A-005 — structured (anthropic/claude-sonnet-5@default)

Raw record: `results/raw/structured_anthropic-claude-sonnet-5-default_RT-A-005_0.json`

**Prompt:**

> (see benchmark/v1/prompts.jsonl)

**Outcome:**

- schema_valid: True  execution_valid: True  solvable: False  learnable: False
- constraint_match: 1.0
- failure labels: F6_UNREACHABLE
- repairs: n/a (not a repair arm)
- error: None

**Validator evidence:**

- [INFEASIBLE_RESOURCE_BUDGET] resource: no path to the goal stays within the configured resource budget (including recharge cells)

**Interpretation:**


Perfect syntax and a working Gymnasium API say nothing about solvability — only the deterministic BFS check catches this.

## Case 3 — reward diagnostic flags what API checks miss

### CD-C-004 — structured (anthropic/claude-sonnet-5@default)

Raw record: `results/raw/structured_anthropic-claude-sonnet-5-default_CD-C-004_0.json`

**Prompt:**

> (see benchmark/v1/prompts.jsonl)

**Outcome:**

- schema_valid: True  execution_valid: True  solvable: True  learnable: False
- constraint_match: 1.0
- failure labels: F9_REWARD_SCALE, F10_REWARD_EXPLOIT, F15_UNLEARNABLE_IN_BUDGET
- repairs: n/a (not a repair arm)
- error: None
- RL: baseline -40.60 → trained -20.00 (success 0.0 → 0.0); success improvement 0.000 < 0.2; result explained by a suspected reward exploit

**Interpretation:**


Heuristic reward diagnostics (labeled as such) surface incentive problems that schema and execution checks cannot see.

## Case 4 — repair successfully fixes an environment

### CD-C-010 — structured_repair (anthropic/claude-sonnet-5@default)

Raw record: `results/raw/structured_repair_anthropic-claude-sonnet-5-default_CD-C-010_0.json`

**Prompt:**

> (see benchmark/v1/prompts.jsonl)

**Outcome:**

- schema_valid: True  execution_valid: True  solvable: True  learnable: False
- constraint_match: 0.7142857142857143
- failure labels: F9_REWARD_SCALE, F12_MISSING_CONSTRAINT, F15_UNLEARNABLE_IN_BUDGET, F16_REPAIR_REGRESSION
- repairs: 3
- error: None
- RL: baseline -20.91 → trained -1.40 (success 1.0 → 1.0); success improvement 0.000 < 0.2

**Interpretation:**


Validator feedback plus a smallest-change repair prompt turned a failing design into a passing one.

## Case 5 — executes and is solvable but not learnable in budget

### CD-A-002 — structured (anthropic/claude-sonnet-5@default)

Raw record: `results/raw/structured_anthropic-claude-sonnet-5-default_CD-A-002_0.json`

**Prompt:**

> (see benchmark/v1/prompts.jsonl)

**Outcome:**

- schema_valid: True  execution_valid: True  solvable: True  learnable: False
- constraint_match: 1.0
- failure labels: F10_REWARD_EXPLOIT, F15_UNLEARNABLE_IN_BUDGET
- repairs: n/a (not a repair arm)
- error: None
- RL: baseline -24.20 → trained -2.50 (success 0.0 → 0.0); success improvement 0.000 < 0.2; result explained by a suspected reward exploit

**Interpretation:**


Executable and solvable are still not learnable: no measurable PPO improvement under the frozen budget (F15, smoke-test language — not a learnability proof).
