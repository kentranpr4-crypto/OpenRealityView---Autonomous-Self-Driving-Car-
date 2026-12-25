"""Rules of scripts/p6_v4_step0.py (docs/P6_V4_PLAN.md, step 0). No model, no GPU, no simulator."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts")]
import p6_v4_step0 as s0  # noqa: E402


def fake_replay(tmp_path, monkeypatch):
    (tmp_path / "runs/p6/v3").mkdir(parents=True)
    rows = [{"seed": 4000 + i, "same": i % 5 != 0, "split": "train"} for i in range(300)] + [{"seed": 4400, "same": True, "split": "val"}]
    (tmp_path / "runs/p6/v3/replay.json").write_text(json.dumps(rows))
    monkeypatch.setattr(s0, "REPO", tmp_path)
    monkeypatch.setattr(s0, "OUT", tmp_path / "out")
    (tmp_path / "out/drive/episodes").mkdir(parents=True)


def drove(seed, incident=True, steps=50):
    (s0.OUT / f"drive/episodes/train_{seed}_wm.json").write_text(json.dumps({"collision": incident, "offroad": False, "steps": steps}))
    np.savez(s0.OUT / f"record_{seed}.npz", x=0)


def test_the_maps_are_fixed_training_maps_and_every_fourth_uses_the_judged_setting(tmp_path, monkeypatch):
    fake_replay(tmp_path, monkeypatch)
    m = s0.maps()
    assert m == s0.maps() and len({s for s, _ in m}) == len(m) == 60
    assert all(4000 <= s < 4400 and (s - 4000) % 5 for s, _ in m)  # replayable training maps only
    assert [w for _, w in m[:8]] == [3, 3, 3, 10, 3, 3, 3, 10]


@pytest.mark.parametrize("incidents, driven", [(25, 40), (0, 60)])
def test_more_than_40_maps_only_while_there_are_too_few_incidents(tmp_path, monkeypatch, incidents, driven):
    fake_replay(tmp_path, monkeypatch)
    n = 0
    while job := s0.next_map():
        drove(job[0], incident=n < incidents)
        n += 1
    assert n == driven


def test_a_short_drive_does_not_count():
    assert s0.usable({"collision": True, "offroad": False, "steps": 20}) and not s0.usable({"collision": True, "offroad": False, "steps": 19})


def test_the_rule_is_the_one_of_the_plan():
    assert [s0.verdict(a, n) for a, n in ((0.849, 20), (0.85, 20), (0.5, 19))] == ["GO ON", "STOP", "TOO FEW DRIVES"]


def test_the_recorder_reaches_the_training_maps_of_p6v4_only(monkeypatch, capsys):
    from openrealityview.closed_loop import config

    monkeypatch.setattr(config, "load_eval_config", config.load_eval_config)  # restored afterwards
    monkeypatch.setattr(s0.v2, "_load", s0.v2._load)
    seen = {}
    monkeypatch.setattr(s0.v2, "record", lambda argv: seen.update(argv=argv) or 0)
    assert s0.record(["x"]) == 0 and seen == {"argv": ["x"]}
    splits = config.load_splits(Path(config.load_eval_config(REPO / "configs/p6_eval.yaml")["_paths"]["metadrive"]))
    assert splits["train"]["seeds"] == (4000, 4399)
    parser = s0.v2._load("p6_closed_loop_eval").build_parser()
    assert parser.parse_args(["--policy", "wm", "--split", "train", "--out", "x"]).split == "train"
    with pytest.raises(SystemExit):
        parser.parse_args(["--policy", "wm", "--split", "test_v2", "--out", "x"])


def test_braking_holds_the_steering_as_in_p6v5():
    for name, (_, throttle) in s0.gate.ACTIONS.items():
        assert s0.branches.held_action(name, 0.2) == (0.2, throttle)
