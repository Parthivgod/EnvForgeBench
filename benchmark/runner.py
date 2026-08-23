"""Benchmark runner: one (task, method, model) -> raw JSON record (PRD §45).

Records are append-only files under results/raw/ named
``{arm}_{model_slug}_{task_id}_{seed}.json``. Failed generations are data —
they are never deleted or patched (AGENTS.md §6).
"""

from __future__ import annotations

import json
import pathlib
import re
import time
from typing import Any

from envforge.compiler.compiler import compile_environment
from envforge.dsl.schema import load_spec
from envforge.generation.backends import (
    EchoBackend,
    GeneratorBackend,
    OpenAICompatibleBackend,
)
from envforge.generation.direct_code import generate_and_check
from envforge.generation.prompt_templates import PROMPT_TEMPLATE_VERSION
from envforge.generation.repair import run_full_validation, run_repair_loop
from envforge.generation.structured import generate_dsl
from envforge.rl_eval.ppo import run_ppo_smoke_test
from envforge.rl_eval.thresholds import default_thresholds
from envforge.taxonomy import label_failures
from envforge.validators.constraints import check_constraints
from envforge.validators.execution import validate_execution
from envforge.validators.reachability import validate_reachability
from envforge.validators.reward import validate_reward
from envforge.validators.termination import validate_termination

ARMS = ("direct_code", "structured", "structured_repair")

_INFRA_MARKERS = ("401", "403", "429", "unauthorized", "forbidden",
                  "rate limit", "ratelimit", "quota", "expired")


def _is_infra_error(exc: Exception) -> bool:
    """Auth/quota/rate failures are infrastructure, not model failures.

    Such errors must not be recorded as (F1) generation failures; the
    runner skips the task so a later resumable pass can retry it.
    """
    name = type(exc).__name__.lower()
    if any(m in name for m in ("apistatuserror", "rate", "auth", "quota")):
        return True
    text = str(exc).lower()
    return any(m in text for m in _INFRA_MARKERS)


def make_backend(model: str) -> GeneratorBackend:
    return OpenAICompatibleBackend(model=model)


def _slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def _random_probe_reaches_success(env, max_steps: int) -> bool:
    """Arm A solvability approximation (no DSL layout to BFS over).

    A bounded random rollout counts as solvable-evidence if any episode
    terminates (not truncates) — documented approximation, labeled in the
    record as ``solvable_probe``.
    """
    env.reset(seed=0)
    for _ in range(max(200, 2 * max_steps)):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated:
            return True
        if truncated:
            env.reset()
    return False


def run_dsl_arm(
    backend: GeneratorBackend,
    arm: str,
    task: dict[str, Any],
    annotation: dict[str, Any],
    timesteps: int,
    seed: int = 0,
    thresholds=None,
) -> dict[str, Any]:
    """Run structured (B) or structured+repair (C) for one task."""
    record: dict[str, Any] = {
        "benchmark_version": "1.0",
        "task_id": task["id"],
        "family": task["family"],
        "difficulty_tier": task["difficulty_tier"],
        "method": arm,
        "model": backend.name,
        "generation_seed": seed,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "dsl_version": "1.0",
        "first_pass": {},
        "repairs": [],
        "final": {},
        "rl": None,
        "failure_labels": [],
        "validator_reports": {},
        "reward_warnings": [],
        "constraint_details": [],
        "goal_distance": None,
        "error": None,
        "timing": {},
    }
    started = time.time()

    try:
        dsl, raw = generate_dsl(backend, task["prompt"])
        record["generated_raw"] = raw[:4000]
        if dsl is None:
            record["error"] = "no JSON object in response"
            record["first_pass"] = {"schema_valid": False}
            record["final"] = dict(record["first_pass"])
        else:
            first_reports = run_full_validation(dsl)
            record["validator_reports"]["first_pass"] = first_reports
            record["first_pass"] = {
                "schema_valid": first_reports["schema"]["passed"],
                "execution_valid": bool(
                    first_reports["execution"]
                    and first_reports["execution"]["passed"]
                ),
                "solvable": bool(
                    first_reports["reachability"]
                    and first_reports["reachability"]["passed"]
                ),
            }
            current_dsl = dsl
            if arm == "structured_repair" and _has_failures(first_reports):
                outcome = run_repair_loop(backend, task["prompt"], dsl)
                current_dsl = outcome.final_dsl or dsl
                record["repairs"] = outcome.repairs
                record["repair_regression"] = outcome.regression_detected
                final_reports = run_full_validation(current_dsl)
            else:
                final_reports = first_reports

            record["validator_reports"]["final"] = final_reports
            record["final_dsl"] = current_dsl
            spec = None
            try:
                from envforge.validators.schema import validate_schema

                spec, _ = validate_schema(current_dsl)
            except Exception:  # noqa: BLE001
                spec = None
            record["final"] = {
                "schema_valid": final_reports["schema"]["passed"],
                "execution_valid": bool(
                    final_reports["execution"]
                    and final_reports["execution"]["passed"]
                ),
                "solvable": bool(
                    final_reports["reachability"]
                    and final_reports["reachability"]["passed"]
                ),
            }
            if spec is not None:
                match, details = check_constraints(
                    spec, annotation["required_constraints"]
                )
                record["final"]["constraint_match"] = match
                record["constraint_details"] = details
                reach = final_reports.get("reachability") or {}
                record["goal_distance"] = reach.get("info", {}).get(
                    "goal_distance"
                )
                reward_report = validate_reward(spec, record["goal_distance"])
                record["reward_warnings"] = [
                    {"code": w.code, "message": w.message}
                    for w in reward_report.warnings
                ]
                record["reward_heuristic_banner"] = reward_report.info["banner"]

            # RL only when everything cheap passed (AGENTS.md §3)
            if (record["final"].get("schema_valid")
                    and record["final"].get("execution_valid")
                    and record["final"].get("solvable") and spec is not None):
                env = compile_environment(spec)
                try:
                    metrics = run_ppo_smoke_test(
                        env, timesteps=timesteps, seed=seed,
                        thresholds=thresholds or default_thresholds(),
                    )
                    record["rl"] = metrics.to_dict()
                    record["final"]["learnable"] = metrics.learnable
                finally:
                    env.close()
            else:
                record["final"]["learnable"] = False

            record["validator_errors"] = [
                {"code": e["code"], "path": e["path"], "message": e["message"]}
                for stage in final_reports.values() if stage
                for e in stage.get("errors", [])
            ]
            record["exploit_suspected"] = bool(
                (record.get("rl") or {}).get("exploit_suspected")
            )
    except Exception as exc:  # noqa: BLE001 — a failed generation is data
        if _is_infra_error(exc):
            raise  # auth/quota problems are runner-infra, not model failures
        record["error"] = f"{type(exc).__name__}: {exc}"[:1000]

    record["timing"]["seconds"] = round(time.time() - started, 2)
    record["failure_labels"] = label_failures(record)
    return record


def _has_failures(reports: dict[str, Any]) -> bool:
    return any(
        stage and stage.get("errors")
        for stage in reports.values()
    )


def run_direct_code_arm(
    backend: GeneratorBackend,
    task: dict[str, Any],
    timesteps: int,
    seed: int = 0,
    thresholds=None,
) -> dict[str, Any]:
    """Run Arm A (direct code) for one task.

    By design (PRD §16 B0) this arm has no DSL: schema-level validation is
    replaced by a structural check, constraint matching is not
    deterministically computable (recorded as null), and solvability uses a
    labeled random-probe approximation since there is no layout to BFS over.
    """
    record: dict[str, Any] = {
        "benchmark_version": "1.0",
        "task_id": task["id"],
        "family": task["family"],
        "difficulty_tier": task["difficulty_tier"],
        "method": "direct_code",
        "model": backend.name,
        "generation_seed": seed,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "first_pass": {},
        "repairs": [],
        "final": {},
        "rl": None,
        "failure_labels": [],
        "validator_reports": {},
        "reward_warnings": [],
        "constraint_details": None,
        "goal_distance": None,
        "error": None,
        "timing": {},
        "solvable_probe": True,
    }
    started = time.time()
    try:
        outcome = generate_and_check(backend, task["prompt"])
        record["code"] = outcome["code"]
        structural = outcome["structural_valid"]
        sandbox_ok = bool((outcome.get("sandbox") or {}).get("ok"))
        record["first_pass"] = {"schema_valid": structural}
        record["final"] = {"schema_valid": structural,
                           "execution_valid": sandbox_ok}
        record["sandbox_report"] = outcome["sandbox"]
        record["error"] = outcome["error"]
        if sandbox_ok and outcome["env_class"] is not None:
            env = outcome["env_class"]()
            try:
                exec_report = validate_execution(env)
                record["validator_reports"]["execution"] = exec_report.to_dict()
                record["final"]["execution_valid"] = exec_report.passed
                if exec_report.passed:
                    probe = _random_probe_reaches_success(env, 200)
                    record["final"]["solvable"] = probe
                    record["solvable_probe"] = probe
                    if probe:
                        metrics = run_ppo_smoke_test(
                            env, timesteps=timesteps, seed=seed,
                            thresholds=thresholds or default_thresholds(),
                        )
                        record["rl"] = metrics.to_dict()
                        record["final"]["learnable"] = metrics.learnable
                        record["exploit_suspected"] = metrics.exploit_suspected
                    else:
                        record["final"]["learnable"] = False
                else:
                    record["final"]["solvable"] = False
                    record["final"]["learnable"] = False
            finally:
                env.close()
    except Exception as exc:  # noqa: BLE001
        if _is_infra_error(exc):
            raise  # auth/quota problems are runner-infra, not model failures
        record["error"] = f"{type(exc).__name__}: {exc}"[:1000]

    record["validator_errors"] = [
        {"code": e["code"], "path": e["path"], "message": e["message"]}
        for stage in record["validator_reports"].values() if stage
        for e in stage.get("errors", [])
    ]
    record["timing"]["seconds"] = round(time.time() - started, 2)
    record["failure_labels"] = label_failures(record)
    return record


def run_one(
    backend: GeneratorBackend,
    arm: str,
    task: dict[str, Any],
    annotation: dict[str, Any],
    timesteps: int,
    seed: int = 0,
    thresholds=None,
) -> dict[str, Any]:
    if arm == "direct_code":
        return run_direct_code_arm(backend, task, timesteps, seed,
                                   thresholds=thresholds)
    if arm in ("structured", "structured_repair"):
        return run_dsl_arm(backend, arm, task, annotation, timesteps, seed,
                           thresholds=thresholds)
    raise ValueError(f"unknown arm {arm!r}")


def record_path(out_dir: pathlib.Path, arm: str, model: str, task_id: str,
                seed: int) -> pathlib.Path:
    return out_dir / f"{arm}_{_slug(model)}_{task_id}_{seed}.json"


def save_record(out_dir: pathlib.Path, record: dict[str, Any]) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = record_path(
        out_dir, record["method"], record["model"],
        record["task_id"], record["generation_seed"],
    )
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, default=str)
    return path


def load_benchmark(bench_dir: pathlib.Path) -> tuple[list[dict], dict[str, dict]]:
    prompts = [
        json.loads(line)
        for line in (bench_dir / "prompts.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()
    ]
    annotations = {
        json.loads(line)["id"]: json.loads(line)
        for line in (bench_dir / "annotations.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()
    }
    return prompts, annotations
