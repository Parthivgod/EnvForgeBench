"""Minimal local demo UI (PRD §40) — optional, not a core dependency.

Runs with Streamlit if installed (``pip install streamlit``):

    streamlit run demo/app.py

Shows the local pipeline on one DSL spec: validation, reachability, a text
render, and (optionally) a short PPO smoke test. No hosted backend, no
credentials required unless an LLM generation step is added by the user.
"""

from __future__ import annotations

import json

import streamlit as st

st.set_page_config(page_title="EnvForge demo", layout="wide")
st.title("EnvForge — local demo")
st.caption(
    "Generate → validate → compile → (optional) RL smoke test, entirely "
    "local. This demo is not a core dependency of the benchmark."
)

DEFAULT_SPEC = {
    "version": "1.0",
    "environment_type": "grid_navigation",
    "seed": 42,
    "grid": {"width": 8, "height": 8},
    "agent": {"start_mode": "fixed", "start_position": [0, 0]},
    "objects": {"obstacles": {"count": 5},
                "goal": {"type": "single_target"}},
    "action_space": {"type": "discrete",
                     "actions": ["up", "down", "left", "right"]},
    "observation": {"encoding": "vector"},
    "reward": {"goal_reached": 10.0, "step_cost": -0.1},
    "termination": {"success_condition": "goal_reached", "max_steps": 120},
}

spec_text = st.text_area("DSL spec (JSON)", value=json.dumps(
    DEFAULT_SPEC, indent=2), height=300)

if st.button("Validate + render"):
    from envforge.compiler.compiler import compile_environment
    from envforge.validators.execution import validate_execution
    from envforge.validators.reachability import validate_reachability
    from envforge.validators.schema import validate_schema

    try:
        data = json.loads(spec_text)
    except json.JSONDecodeError as exc:
        st.error(f"invalid JSON: {exc}")
        st.stop()
    spec, schema_report = validate_schema(data)
    if not schema_report.passed:
        st.json(schema_report.to_dict())
        st.stop()
    env = compile_environment(spec, render_mode="ansi")
    try:
        exec_report = validate_execution(env)
        reach_report = validate_reachability(env)
        col1, col2, col3 = st.columns(3)
        col1.metric("Schema", "PASS" if schema_report.passed else "FAIL")
        col2.metric("Execution", "PASS" if exec_report.passed else "FAIL")
        col3.metric("Reachability", "PASS" if reach_report.passed else "FAIL")
        for report in (exec_report, reach_report):
            for issue in report.errors:
                st.warning(f"[{issue.code}] {issue.path}: {issue.message}")
        env.reset(seed=0)
        st.code(env.render() or "(no renderer)", language="text")
    finally:
        env.close()

st.info(
    "RL smoke tests run from the CLI: "
    "`envforge evaluate spec.json --steps 15000`"
)
