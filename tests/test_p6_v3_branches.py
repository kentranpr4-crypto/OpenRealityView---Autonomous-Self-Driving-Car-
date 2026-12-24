"""Pure parts of scripts/p6_v3_branches.py, and what a branch scene needs from the writer and the window builder."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("p6_v3_branches", Path(__file__).resolve().parents[1] / "scripts/p6_v3_branches.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def test_plan_follows_the_document():
    for i in range(6):
        p = b.plan(80, i)
        assert [x for x in p if x[1] != "calm" and x[2] == "hard_brake"] == [(65, "pre15", "hard_brake"), (70, "pre10", "hard_brake"), (75, "pre5", "hard_brake")]
        assert (70, "pre10", "expert") in p and len(p) == 8
        assert {x[2] for x in p} == {"hard_brake", "gentle_brake", "brake_left", "brake_right", "expert"}
        calm = [x[0] for x in p if x[1] == "calm"]
        assert len(calm) == 1 and 10 <= calm[0] <= 55
        assert len({b.scene_id("s", x[0], x[2]) for x in p}) == 8
    assert len(b.plan(30, 0)) == 7  # too short for a calm state
    assert min(x[0] for x in b.plan(b.MIN_STEPS, 0)) >= b.LEAD_IN


def test_held_actions_keep_the_steering_and_stay_in_range():
    assert b.held_action("hard_brake", 0.2) == (0.2, -1.0)
    assert b.held_action("gentle_brake", 0.2) == (0.2, -0.3)
    assert b.held_action("brake_left", 0.9) == (1.0, -0.5)
    assert b.held_action("brake_right", -0.9) == (-1.0, -0.5)
    assert b.held_action("expert", 0.2) is None


def test_source_maps_of_the_splits_are_disjoint_from_evaluation_maps():
    from openrealityview.closed_loop.config import load_splits

    v4 = load_splits(b.CONFIG)
    ev = load_splits(b.REPO / "configs/p6_metadrive.yaml")

    def seeds(s):
        return set(range(s["seeds"][0], s["seeds"][1] + 1))

    train, val = seeds(v4["train"]), seeds(v4["val"])
    assert not train & val
    assert not (train | val) & set().union(*(seeds(s) for s in ev.values()))


def test_writer_accepts_a_scene_that_starts_in_the_middle(monkeypatch):
    from types import SimpleNamespace

    from openrealityview.sim import writer as w

    monkeypatch.setattr(w, "write_frame", lambda *a, **k: SimpleNamespace(bytes=1, write_s=0.0))
    monkeypatch.setattr(w, "rig_calibration_from_params", lambda rig: None)
    pw = object.__new__(w.P6EpisodeWriter)
    pw.writer = SimpleNamespace(begin_scene=lambda meta, calib: Path("x"))
    pw.rig = pw.bev = None
    pw.jpeg_quality = 90
    pw.begin(None, first_frame=68)
    pw.frame(SimpleNamespace(frame_id=68), None, 0.2, 0.0, False)
    pw.frame(SimpleNamespace(frame_id=69), None, 0.2, 0.0, False)
    with pytest.raises(ValueError):
        pw.frame(SimpleNamespace(frame_id=69), None, 0.2, 0.0, False)
    pw.begin(None)
    with pytest.raises(ValueError):
        pw.frame(SimpleNamespace(frame_id=1), None, 0.2, 0.0, False)


def test_a_window_of_a_branch_starts_at_the_change_of_action():
    """Frame t-2 is dropped by drop_first_frame; the first window then has t-1 and t as history and the held action after it."""
    from openrealityview.worldmodel.data import contiguous_window_starts

    ids = np.arange(68, 91)[1:]  # 22 written frames after drop_first_frame
    assert contiguous_window_starts(ids, 12)[0] == 0  # window 0: history t-1, t, then the held action


def test_sample_covers_every_kind_and_action():
    jobs = [{"scene": i, "kind": k, "action": a} for i in range(60) for _, k, a in b.plan(80, i)]
    assert {(j["kind"], j["action"]) for j in b.sample(jobs, 40)} == {(j["kind"], j["action"]) for j in jobs}
    assert len(b.sample(jobs, 40)) == 40 and len(b.sample(jobs, 10**6)) == len(jobs)
