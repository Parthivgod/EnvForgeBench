"""Local DSL editor. Run with streamlit run demo/app.py."""

import json
from pathlib import Path

import streamlit as st

from envforge.compiler.compiler import compile_environment
from envforge.validators.execution import validate_execution
from envforge.validators.reachability import validate_reachability
from envforge.validators.reward import validate_reward
from envforge.validators.schema import validate_schema
from envforge.validators.termination import validate_termination

PRESETS = {"Warehouse detour": "route", "Sealed bay": "blocked", "Rush delivery": "budget"}

st.set_page_config(page_title="EnvForge DSL editor")
st.title("EnvForge DSL editor")
st.caption("Edit a local example and validate it. Prompt alignment and RL learning are unmeasured.")
name = st.selectbox("Example", list(PRESETS))
source = Path(__file__).with_name("examples") / f"{PRESETS[name]}.json"
text = st.text_area("DSL (JSON)", source.read_text(encoding="utf-8"), height=420, key=name)

try:
    data = json.loads(text)
except json.JSONDecodeError as exc:
    st.error(f"Invalid JSON at line {exc.lineno}, column {exc.colno}. {exc.msg}")
    st.stop()
if not isinstance(data, dict):
    st.error("Expected a JSON object at the root.")
    st.stop()

spec, schema = validate_schema(data)
if spec is None:
    for issue in schema.errors:
        st.error(f"{issue.path} · {issue.message}")
    st.stop()
st.success("Schema passed")
try:
    env = compile_environment(spec, render_mode="ansi")
except (ValueError, IndexError, AssertionError) as exc:
    st.error(f"Compilation failed. {exc}")
    st.stop()

try:
    env.action_space.seed(spec.seed)
    execution = validate_execution(env, seed=spec.seed)
    reach = validate_reachability(env)
    distance = reach.info.get("goal_distance")
    reports = [
        ("Execution", execution),
        ("Reachability", reach),
        ("Termination", validate_termination(spec, env, seed=spec.seed)),
        ("Reward heuristic diagnostic", validate_reward(spec, distance)),
    ]
    for label, report in reports:
        st.write(f"**{label}** · {'Passed' if report.passed else 'Failed'}")
        for issue in report.errors:
            st.error(f"{issue.code} · {issue.message}")
        for issue in report.warnings:
            st.warning(f"{issue.code} · {issue.message}")
    if distance is not None and spec.environment_type.value == "grid_navigation":
        limit = spec.termination.max_steps
        message = f"Demo step budget · Shortest route takes {distance} moves. Limit is {limit}."
        if distance > limit:
            st.error(message)
        else:
            st.success(message)
    env.reset(seed=spec.seed)
    st.code(env.render() or "No renderer available", language="text")
finally:
    env.close()
