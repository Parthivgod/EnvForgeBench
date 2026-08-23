"""Generation arms: structured, direct-code sandbox, repair loop, taxonomy,
constraint checks, and prompt-freeze integrity (AGENTS.md §3, PRD §44, §47)."""

from __future__ import annotations

import json

import pytest

from envforge.generation.backends import EchoBackend
from envforge.generation.direct_code import extract_code_block, generate_and_check
from envforge.generation.repair import run_full_validation, run_repair_loop
from envforge.generation.structured import extract_json, generate_dsl
from envforge.generation.prompt_templates import (
    DIRECT_CODE_FEW_SHOT,
    STRUCTURED_FEW_SHOT,
    direct_code_prompt,
    structured_prompt,
)
from envforge.taxonomy import label_failures
from envforge.validators.constraints import check_constraints
from envforge.dsl.schema import load_spec

GOOD_DSL = {
    "version": "1.0", "environment_type": "grid_navigation", "seed": 0,
    "grid": {"width": 6, "height": 6},
    "agent": {"start_mode": "fixed", "start_position": [0, 0]},
    "objects": {"obstacles": {"count": 3},
                "goal": {"type": "single_target"}},
    "action_space": {"type": "discrete",
                     "actions": ["up", "down", "left", "right"]},
    "observation": {"encoding": "vector"},
    "reward": {"goal_reached": 10.0, "step_cost": -0.1},
    "termination": {"success_condition": "goal_reached", "max_steps": 100},
}

GOOD_CODE = '''```python
import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Env(gym.Env):
    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0.0, 5.0, shape=(4,), dtype=np.float64)
        self.start = (0, 0)
        self.goal = (4, 4)
        self.obstacles = {(2, 1), (3, 3)}
        self.max_steps = 100
        self._moves = ((0, -1), (0, 1), (-1, 0), (1, 0))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._pos = self.start
        self._steps = 0
        return self._obs(), {}

    def step(self, action):
        dx, dy = self._moves[int(action)]
        x, y = self._pos
        nx, ny = x + dx, y + dy
        reward = -0.1
        terminated = False
        if 0 <= nx < 5 and 0 <= ny < 5 and (nx, ny) not in self.obstacles:
            self._pos = (nx, ny)
        else:
            reward -= 1.0
        if self._pos == self.goal:
            reward += 10.0
            terminated = True
        self._steps += 1
        truncated = (not terminated) and self._steps >= self.max_steps
        return self._obs(), float(reward), terminated, truncated, {}

    def _obs(self):
        return np.array([self._pos[0], self._pos[1], self.goal[0], self.goal[1]],
                        dtype=np.float64)
```'''


class TestStructured:
    def test_extract_json_plain_and_fenced(self):
        assert extract_json('{"a": 1}') == {"a": 1}
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
        assert extract_json("prefix {\"a\": [1,2]} suffix") == {"a": [1, 2]}
        assert extract_json("no json here") is None

    def test_generate_dsl_uses_backend(self):
        backend = EchoBackend([json.dumps(GOOD_DSL)])
        dsl, raw = generate_dsl(backend, "make a grid task")
        assert dsl == GOOD_DSL
        assert "Return only the JSON object" in backend.calls[0]


class TestDirectCode:
    def test_extract_code_block(self):
        assert "class Env" in (extract_code_block(GOOD_CODE) or "")
        assert extract_code_block("just text") is None

    def test_sandbox_passes_on_good_code(self):
        backend = EchoBackend([GOOD_CODE])
        record = generate_and_check(backend, "tiny grid task")
        assert record["structural_valid"] is True
        assert record["sandbox"]["ok"] is True, record["sandbox"]
        assert record["env_class"] is not None
        env = record["env_class"]()
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        env.close()

    def test_sandbox_rejects_infinite_loop(self):
        hostile = "```python\nwhile True:\n    pass\n```"
        backend = EchoBackend([hostile])
        record = generate_and_check(backend, "task")
        assert record["structural_valid"] is False  # no Env structure

    def test_sandbox_times_out_structured_hostile_code(self):
        # structurally valid-looking code that hangs inside step()
        hostile = extract_code_block(GOOD_CODE).replace(
            "dx, dy = self._moves[int(action)]",
            "while True:\n            pass\n        dx, dy = 0, 0",
            1,
        )
        from envforge.generation.sandbox import run_code_in_sandbox

        report = run_code_in_sandbox(hostile, timeout=8)
        assert report["ok"] is False
        assert report["stage"] == "timeout"


class TestRepairLoop:
    def test_no_repair_needed_when_valid(self):
        backend = EchoBackend([])
        outcome = run_repair_loop(backend, "task", GOOD_DSL)
        assert outcome.first_pass_errors == []
        assert outcome.repairs == []
        assert outcome.final_errors == []
        assert outcome.final_dsl == GOOD_DSL
        assert backend.calls == []  # no wasted LLM calls

    def test_repair_fixes_missing_termination(self):
        bad = json.loads(json.dumps(GOOD_DSL))
        del bad["termination"]
        fixed = json.loads(json.dumps(GOOD_DSL))
        backend = EchoBackend([json.dumps(fixed)])
        outcome = run_repair_loop(backend, "task", bad)
        assert outcome.first_pass_errors, "missing field must fail first pass"
        assert any(e["code"] == "MISSING_FIELD"
                   for e in outcome.first_pass_errors)
        assert outcome.final_errors == []
        assert outcome.repairs[0]["result"] == "fixed"
        assert len(backend.calls) == 1

    def test_regression_detected(self):
        bad = json.loads(json.dumps(GOOD_DSL))
        bad["grid"] = {"width": 2, "height": 2}  # too small for objects
        worse = json.loads(json.dumps(bad))
        worse["version"] = "9.9"  # breaks a different thing (version)
        fine = json.loads(json.dumps(GOOD_DSL))
        backend = EchoBackend([json.dumps(worse), json.dumps(fine)])
        outcome = run_repair_loop(backend, "task", bad)
        assert any(r.get("introduced") for r in outcome.repairs)
        assert outcome.regression_detected is True
        assert outcome.final_errors == []  # second repair fixed everything


class TestConstraints:
    def test_all_satisfied(self):
        spec = load_spec(GOOD_DSL)
        fraction, failed = check_constraints(spec, {
            "grid": {"min_side": 5, "max_side": 8},
            "exact_obstacles": 3,
            "step_efficiency_incentive": True,
        })
        assert fraction == 1.0 and failed == []

    def test_violations_reported(self):
        spec = load_spec(GOOD_DSL)
        fraction, failed = check_constraints(spec, {
            "grid": {"min_side": 8, "max_side": 12},
            "exact_obstacles": 5,
            "requires_interact": True,
        })
        assert fraction < 1.0
        names = {f["check"] for f in failed}
        assert "grid.min_side" in names
        assert "exact_obstacles" in names
        assert "requires_interact" in names


class TestTaxonomy:
    def test_clean_example_has_no_labels(self):
        assert label_failures({
            "schema_valid": True, "execution_valid": True,
            "solvable": True, "learnable": True, "constraint_match": 1.0,
        }) == []

    def test_schema_failure_maps_to_f1(self):
        labels = label_failures({"schema_valid": False})
        assert "F1_SCHEMA_SYNTAX" in labels

    def test_unreachable_maps_to_f6(self):
        labels = label_failures({
            "schema_valid": True, "execution_valid": True, "solvable": False,
            "validator_errors": [{"code": "UNREACHABLE_GOAL"}],
        })
        assert "F6_UNREACHABLE" in labels

    def test_unlearnable_maps_to_f15(self):
        labels = label_failures({
            "schema_valid": True, "execution_valid": True, "solvable": True,
            "learnable": False, "constraint_match": 1.0,
        })
        assert "F15_UNLEARNABLE_IN_BUDGET" in labels

    def test_constraint_mismatch_maps_to_f12(self):
        labels = label_failures({
            "schema_valid": True, "execution_valid": True, "solvable": True,
            "learnable": True, "constraint_match": 0.5,
        })
        assert "F12_MISSING_CONSTRAINT" in labels

    def test_regression_maps_to_f16(self):
        labels = label_failures({
            "schema_valid": True, "solvable": True, "learnable": True,
            "constraint_match": 1.0,
            "repairs": [{"attempt": 1, "introduced": ["MISSING_FIELD"]}],
        })
        assert "F16_REPAIR_REGRESSION" in labels


class TestPromptFreezeIntegrity:
    def test_few_shots_do_not_leak_benchmark_prompts(self):
        """PRD §47 / AGENTS.md §3: benchmark prompts never appear in
        generation few-shot examples."""
        import pathlib

        bench = pathlib.Path(__file__).parents[1] / "benchmark" / "v1"
        prompts = [json.loads(line)["prompt"]
                   for line in (bench / "prompts.jsonl").read_text(
                       encoding="utf-8").splitlines() if line.strip()]
        for template_text in (STRUCTURED_FEW_SHOT, DIRECT_CODE_FEW_SHOT):
            for prompt in prompts:
                head = " ".join(prompt.split()[:8])
                assert head not in template_text, (
                    f"benchmark prompt fragment leaked into few-shot: {head!r}"
                )

    def test_templates_are_versioned(self):
        from envforge.generation.prompt_templates import PROMPT_TEMPLATE_VERSION

        assert PROMPT_TEMPLATE_VERSION == "1.0"
        assert "Return only the JSON object" in structured_prompt("task")
        assert "Now write the environment" in direct_code_prompt("task")
