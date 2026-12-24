"""Pure parts of scripts/p6_v2_diagnose.py."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("p6_v2_diagnose", Path(__file__).resolve().parents[1] / "scripts/p6_v2_diagnose.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


@pytest.mark.parametrize("plan,executed,brake,label", [
    (.5, .5, .1, "accepted"), (.5, .5, .9, "brake_also_high"), (.1, .5, .9, "plan_optimistic"), (.1, .1, .9, "unseen")])
def test_classify(plan, executed, brake, label):
    assert d.classify(plan, executed, brake) == label


def test_branch_steps_keep_calm_steps_away_from_the_incident():
    s = d.branch_steps(100, True)
    assert {t: k for t, k in s.items() if k != "safe"} == {85: "pre15", 90: "pre10", 95: "pre5"}
    calm = [t for t, k in s.items() if k == "safe"]
    assert len(calm) == 4 and min(calm) == 10 and max(calm) < 75  # the 10 held steps end before the last 15
    assert set(d.branch_steps(100, False).values()) == {"safe"}
    assert d.branch_steps(8, False) == {}


def test_branch_actions_brake():
    assert d.branch_action("brake", 0.4) == (0.0, -1.0)
    assert d.branch_action("brake_steer", 0.4) == (0.4, -1.0)
    assert d.branch_action("mild", 0.4)[1] == -0.3


def test_ranking_ignores_a_common_shift_but_sees_a_wrong_order():
    def row(kind, action, result, p_branch, p_own):
        return {"run": "p10", "seed": 1, "kind": kind, "action": action, "result": result, "s0": {"p": [p_branch, 0.0, p_own]}}

    wrong = [row("pre10", "brake", "none", .9, .2), row("pre10", "mild", "none", .5, .2)]
    right = [row("pre10", "brake", "none", .1, .2), row("pre10", "mild", "crash_vehicle", .3, .2)]
    assert d.ranking(wrong, "s0") == {"auroc": 0.0, "incidents": 1, "safe": 2, "own_riskier": 0, "states": 1}
    assert d.ranking(right, "s0") == {"auroc": 1.0, "incidents": 2, "safe": 1, "own_riskier": 1, "states": 1}
