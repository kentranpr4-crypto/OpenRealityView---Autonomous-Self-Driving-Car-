"""Rules of scripts/p6_v4_collect.py (docs/P6_V4_PLAN.md, step 1). No model, no GPU, no simulator."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts")]
import p6_v4_collect as c  # noqa: E402


def seeds(spec):
    return set(range(spec["seeds"][0], spec["seeds"][1] + 1))


def test_config_differs_from_the_collection_config_only_in_the_maps():
    from openrealityview.closed_loop.config import load_splits, load_yaml

    assert load_yaml(c.CONFIG)["env"] == load_yaml(c.branches.CONFIG)["env"]
    mine = load_splits(c.CONFIG)
    assert {g: set(r) for g, r in c.SEEDS.items()} == {g: seeds(s) for g, s in mine.items()}
    assert not set(c.SEEDS["train"]) & set(c.SEEDS["gate1"])
    others = [load_splits(REPO / f) for f in ("configs/p6_metadrive.yaml", "configs/p6_metadrive_v4.yaml")]
    used = set().union(*(seeds(s) for o in others for s in o.values())) | set(range(6000, 6070))  # and gates 2 and 3
    assert not used & set().union(*map(set, c.SEEDS.values()))


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "WORK", tmp_path)
    monkeypatch.setattr(c.v2drive, "LEDGER", tmp_path / "ledger.tsv")
    monkeypatch.setattr(c.step0, "finished", lambda: {i: {"collision": True, "offroad": False, "steps": 50} for i in range(31)})
    return tmp_path


def drove(group, seed, incident=True):
    d = c.WORK / group
    (d / "drive/episodes").mkdir(parents=True, exist_ok=True)
    (d / f"drive/episodes/{group}_{seed}_wm.json").write_text(json.dumps({"collision": incident, "offroad": False, "steps": 50}))
    np.savez(d / f"record_{seed}.npz", x=0)


def test_driving_stops_at_100_training_incidents_with_step_0_and_at_40_for_gate_1(work):
    for group, n in (("train", 69), ("gate1", 40)):
        k = 0
        while (s := c.next_map(group)) is not None:
            drove(group, s)
            k += 1
        assert k == n and c.incidents(group) == c.WANTED[group]


def test_the_caps_count_step_0_for_training_only(work):
    (work / "ledger.tsv").write_text("p6_eval\tv4_step0_4000\t0\t3600\np6_eval\tv4_train_4500\t0\t1800\np6_eval\tv4_gate1_6100\t0\t7200\np6_eval\tother\t0\t9999\n")
    assert c.hours_used("train") == 1.5 and c.hours_used("gate1") == 2.0


def test_command_goes_to_the_recorder_of_this_script_with_the_right_maps():
    cmd = c.command("gate1", 6103)
    assert cmd[1:3] == [c.__file__, "planner"] and cmd[cmd.index("--split") + 1] == "gate1" and cmd[cmd.index("--seed-start") + 1] == "6103"
    assert cmd[cmd.index("--out") + 1].endswith("collect/gate1/drive") and "w_prior=10" in cmd and "w_prior=3" in c.command("train", 4500)


def test_the_planner_reaches_only_the_new_maps(monkeypatch):
    from openrealityview.closed_loop import config

    monkeypatch.setattr(config, "load_eval_config", config.load_eval_config)
    monkeypatch.setattr(c.v2, "_load", c.v2._load)
    monkeypatch.setattr(c.v2, "record", lambda argv: 0)
    c.planner(["x"])
    assert set(config.load_splits(Path(config.load_eval_config(REPO / "configs/p6_eval.yaml")["_paths"]["metadrive"]))) == {"train", "gate1"}
    parser = c.v2._load("p6_closed_loop_eval").build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--policy", "wm", "--split", "test_v2", "--out", "x"])


def test_plan_adds_the_last_30_frames_of_the_own_course():
    p = c.plan(80, 0)
    assert p[:-1] == c.branches.plan(80, 0) and p[-1] == (52, "own", "own_course")
    assert 80 - (p[-1][0] - c.branches.LEAD_IN) == 30
    assert c.plan(20, 0)[-1][0] == c.branches.LEAD_IN


def test_jobs_skip_inexact_drives_and_stay_the_same_when_drives_are_added():
    def r(k, same=True):
        return {"same": same, "replay": {"k": k}, "termination": "crash_vehicle"}

    first = c.record_jobs({4001: r(60), 4002: r(70, False), 4500: r(80)})
    assert {j["seed"] for j in first} == {4001, 4500} and all(j["split"] == "train" for j in first)
    assert c.record_jobs({4001: r(60), 4002: r(70, False), 4500: r(80), 4501: r(50)})[:len(first)] == first
    assert "step0" in first[0]["record"] and "collect/train" in first[-1]["record"]
    ids = [c.branches.scene_id(j["scene"], j["t"], j["action"]) for j in first]
    assert len(set(ids)) == len(ids) and all("_wmv3_" in i for i in ids)  # p6v5 has branches of the same maps


def test_gate_1_drives_never_become_a_dataset():
    assert c.folder("gate1", 6100) == c.WORK / "gate1"
    assert all(j["seed"] < 6000 for j in c.record_jobs({4001: {"same": True, "replay": {"k": 60}, "termination": "crash_vehicle"}}))


def test_the_rule_is_the_one_of_the_plan():
    def ok(*a):
        return all(x["pass"] for x in c.verdict(*a).values())

    assert ok(80, 0.70, True, 30)
    assert not any(ok(*a) for a in ((79, 0.9, True, 40), (90, 0.69, True, 40), (90, 0.9, False, 40), (90, 0.9, True, 29)))
