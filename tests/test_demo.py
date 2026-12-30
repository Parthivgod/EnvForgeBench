"""Check the committed offline demo against the compiler and validators."""

import json

from demo.build_demo import ROOT, build_data
from envforge.compiler.compiler import compile_from_dict
from envforge.validators.reachability import validate_reachability


def test_demo_replay():
    """Verify generated data, graph connectivity, and recorded episode outcomes."""
    data = (ROOT / "data.js").read_text(encoding="utf-8")
    assert data == build_data()
    cases = json.loads(data.removeprefix("window.ENVFORGE_DEMO = ").removesuffix(";\n"))
    route, blocked, budget = cases
    assert route["passed"] and route["shortest"] == 16
    assert route["steps"][-1]["terminated"]
    assert not blocked["passed"] and blocked["shortest"] is None
    assert blocked["path"] == blocked["steps"] == []
    assert not budget["passed"] and budget["steps"][-1]["truncated"]
    assert budget["path"] == route["path"]
    assert len(budget["steps"]) == budget["limit"] == 12
    for case in cases:
        env = compile_from_dict(case["spec"])
        try:
            report = validate_reachability(env)
            assert report.info["goal_distance"] == case["shortest"]
            assert report.passed == (case is not blocked)
            env.reset(seed=case["spec"]["seed"])
            actions = case["spec"]["action_space"]["actions"]
            for index, step in enumerate(case["steps"], 1):
                _, reward, terminated, truncated, info = env.step(actions.index(step["action"]))
                assert list(info["agent"]) == step["position"] == case["path"][index]
                assert (reward, terminated, truncated) == (
                    step["reward"],
                    step["terminated"],
                    step["truncated"],
                )
        finally:
            env.close()
