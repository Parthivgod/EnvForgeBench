"""Deterministic tests for stress-test consolidation classifications."""

from experiments.consolidate_stress_test import sensitivity_driver, terminal_pattern


def test_terminal_pattern_distinguishes_persistence_and_replacement() -> None:
    assert terminal_pattern({"schema:A:$"}, {"schema:A:$"}) == "persistent_same_failure_ids"
    assert (
        terminal_pattern({"schema:A:$", "schema:B:x"}, {"schema:A:$", "schema:C:y"})
        == "persistent_with_changes"
    )
    assert terminal_pattern({"schema:A:$"}, {"reachability:B:$"}) == "replaced_by_new_failure"
    assert terminal_pattern({"schema:A:$"}, set()) == "cleared"


def test_sensitivity_driver_reports_each_flipping_component() -> None:
    assert (
        sensitivity_driver(
            [False, True, True, True, True],
            [False, False, True, True, True],
            [False, False, False, False, False],
        )
        == "return_threshold+success_threshold"
    )
    assert (
        sensitivity_driver(
            [True, True, True, True, True],
            [True, True, True, True, True],
            [False, False, True, True, True],
        )
        == "exploit_flag"
    )
