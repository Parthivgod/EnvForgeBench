"""EnvForge local CLI (PRD §39).

The benchmark is fully usable without any hosted service:

    envforge validate spec.json
    envforge evaluate spec.json --algo ppo --steps 15000
    envforge render spec.json
    envforge version
"""

from __future__ import annotations

import json
from typing import Optional

import typer

app = typer.Typer(help="EnvForge: generate, validate, and evaluate RL "
                       "environment designs (local-first).")
bench_app = typer.Typer(help="Run the EnvForge-Bench benchmark locally.")
app.add_typer(bench_app, name="bench")


@app.command()
def version() -> None:
    """Print the EnvForge DSL version supported by this build."""
    from envforge.dsl.versions.v1 import DSL_VERSION

    typer.echo(f"EnvForge DSL {DSL_VERSION}")


@app.command()
def validate(spec_file: str) -> None:
    """Structurally validate a DSL JSON file (PRD §17)."""
    from envforge.validators.schema import validate_schema

    with open(spec_file, encoding="utf-8") as fh:
        data = json.load(fh)
    spec, report = validate_schema(data)
    typer.echo(json.dumps(report.to_dict(), indent=2))
    raise typer.Exit(0 if report.passed else 1)


@app.command()
def evaluate(
    spec_file: str,
    algo: str = typer.Option("ppo", help="ppo or dqn (PPO is the default "
                                         "evaluator)"),
    steps: int = typer.Option(15_000, help="smoke-test budget "
                                           "(frozen range 15000-30000)"),
) -> None:
    """Compile, validate, and RL-smoke-test a DSL spec (PRD §23).

    Reachability runs before any RL compute; unsolvable environments are
    rejected first (AGENTS.md §3).
    """
    from envforge.compiler.compiler import compile_environment
    from envforge.rl_eval.thresholds import default_thresholds
    from envforge.validators.execution import validate_execution
    from envforge.validators.reachability import validate_reachability
    from envforge.validators.schema import validate_schema

    if algo not in ("ppo", "dqn"):
        raise typer.BadParameter("algo must be 'ppo' or 'dqn'")
    thresholds = default_thresholds()
    if not thresholds.min_timesteps <= steps <= thresholds.max_timesteps:
        raise typer.BadParameter(
            f"steps outside the frozen budget "
            f"[{thresholds.min_timesteps}, {thresholds.max_timesteps}]"
        )

    with open(spec_file, encoding="utf-8") as fh:
        data = json.load(fh)
    spec, schema_report = validate_schema(data)
    if not schema_report.passed:
        typer.echo(json.dumps(schema_report.to_dict(), indent=2))
        raise typer.Exit(1)
    env = compile_environment(spec, render_mode="ansi")
    try:
        exec_report = validate_execution(env)
        reach_report = validate_reachability(env)
        typer.echo(f"schema: {'PASS' if schema_report.passed else 'FAIL'}")
        typer.echo(f"execution: {'PASS' if exec_report.passed else 'FAIL'}")
        typer.echo(f"reachability: {'PASS' if reach_report.passed else 'FAIL'}")
        for report in (exec_report, reach_report):
            for issue in report.errors:
                typer.echo(f"  [{issue.code}] {issue.path}: {issue.message}")
        if not (exec_report.passed and reach_report.passed):
            raise typer.Exit(1)
        if algo == "ppo":
            from envforge.rl_eval.ppo import run_ppo_smoke_test

            metrics = run_ppo_smoke_test(env, timesteps=steps,
                                         thresholds=thresholds)
        else:
            from envforge.rl_eval.dqn import run_dqn_smoke_test

            metrics = run_dqn_smoke_test(env, timesteps=steps,
                                         thresholds=thresholds)
        typer.echo(json.dumps(metrics.to_dict(), indent=2))
    finally:
        env.close()


@app.command()
def render(spec_file: str, steps: int = 20) -> None:
    """Compile a spec and render a short random rollout as text."""
    from envforge.compiler.compiler import compile_environment
    from envforge.validators.schema import validate_schema

    with open(spec_file, encoding="utf-8") as fh:
        data = json.load(fh)
    spec, report = validate_schema(data)
    if not report.passed:
        typer.echo(json.dumps(report.to_dict(), indent=2))
        raise typer.Exit(1)
    env = compile_environment(spec, render_mode="ansi")
    try:
        env.reset(seed=0)
        typer.echo(env.render() or "(no renderer)")
        for _ in range(steps):
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            if terminated or truncated:
                env.reset()
        typer.echo("--- after random rollout ---")
        typer.echo(env.render() or "(no renderer)")
    finally:
        env.close()


@bench_app.command("run")
def bench_run(
    method: str = typer.Option(..., help="direct_code | structured | "
                                         "structured_repair"),
    model: str = typer.Option(..., help="model slug for the backend"),
    limit: Optional[int] = typer.Option(None, help="run only first N tasks"),
    steps: int = typer.Option(15_000),
) -> None:
    """Run the benchmark for one method (wraps experiments/run_benchmark.py)."""
    import pathlib
    import subprocess
    import sys

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(repo_root / "experiments" / "run_benchmark.py"),
           "--arm", method, "--model", model, "--timesteps", str(steps)]
    if limit:
        cmd += ["--limit", str(limit)]
    raise typer.Exit(subprocess.run(cmd).returncode)


@bench_app.command("report")
def bench_report(raw_dir: str = "results/raw") -> None:
    """Aggregate raw records into tables + figures (experiments/aggregate.py)."""
    import pathlib
    import subprocess
    import sys

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    script = repo_root / "experiments" / "aggregate.py"
    env = dict(**__import__("os").environ)
    raise typer.Exit(subprocess.run(
        [sys.executable, str(script)], env=env).returncode)


if __name__ == "__main__":
    app()
