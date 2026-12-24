"""Rules of scripts/p6_v3_gate.py, the gpu_v3 profile and the refusals of the v3 queue. No model, no GPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts")]
import p6_v3_gate as g  # noqa: E402


def test_gpu_v3_differs_from_gpu_v2_in_nothing():
    from openrealityview.worldmodel.trainer import load_config

    cfg = REPO / "configs/p6_worldmodel.yaml"
    v2, v3 = load_config(cfg, "gpu_v2"), load_config(cfg, "gpu_v3")
    drop = ("profile", "_profile")  # a recorded profile name, if any
    assert {k: v for k, v in v2.items() if k not in drop} == {k: v for k, v in v3.items() if k not in drop}


def row(kind, action, result, branch, own, seed=1):
    return {"run": "x", "seed": seed, "kind": kind, "action": action, "result": result, "p": {"p": [branch, own, own]}}


def test_a_model_that_knows_braking_passes_and_one_that_fears_it_fails():
    def rows(brake, own):
        return [row("pre10", "brake", "none", brake, own), row("pre10", "mild", "none", brake, own),
                row("pre5", "brake", "none", brake, own), row("pre5", "mild", "crash_vehicle", own, own)]

    good, bad = g.measures(rows(0.1, 0.8), "p"), g.measures(rows(0.8, 0.1), "p")
    assert good == {"auroc": 1.0, "incidents": 3, "safe": 3, "own_riskier": 1, "states": 1, "seen": 1, "seen_states": 1}
    assert all(c["pass"] for c in g.verdict(good).values())
    assert not any(c["pass"] for c in g.verdict(bad).values())


def test_the_thresholds_are_the_ones_of_the_plan():
    m = {"auroc": 0.80, "own_riskier": 32, "states": 40, "seen": 28, "seen_states": 40}
    assert all(c["pass"] for c in g.verdict(m).values())
    assert not g.verdict(dict(m, auroc=0.799))["b_order_auroc"]["pass"]
    assert not g.verdict(dict(m, own_riskier=31))["c_own_course_riskier"]["pass"]
    assert not g.verdict(dict(m, seen=27))["d_danger_seen"]["pass"]


def test_only_validation_branches_of_the_rule_are_used(tmp_path):
    def scene(sid, split, kind, action, incident_2s):
        d = tmp_path / "data/scenes" / sid
        d.mkdir(parents=True)
        (d / "episode_done.json").write_text(json.dumps({"branch": {
            "scene_id": sid, "seed": 4400, "kind": kind, "action": action, "source": "p6_val_04400", "t": 30, "reason": "crash_vehicle", "incident_2s": incident_2s}}))
        return sid, {"split": split, "start": 7, "stop": 29}

    where = dict([scene("p6_val_04400_t030_hard_brake", "val", "pre10", "hard_brake", False), scene("p6_val_04400_t035_gentle_brake", "val", "pre5", "gentle_brake", True),
                  scene("p6_val_04400_t030_expert", "val", "pre10", "expert", False), scene("p6_val_04400_t010_hard_brake", "val", "calm", "hard_brake", False),
                  scene("p6_train_04000_t030_hard_brake", "train", "pre10", "hard_brake", False)])
    (tmp_path / "pack.json").write_text(json.dumps({"scenes": where}))
    t = g.branch_table(tmp_path, tmp_path / "data")
    assert [(r["action"], r["result"]) for r in t] == [("brake", "none"), ("mild", "crash_vehicle")]  # an incident after 2 s counts as none
    where["p6_val_04400_t030_hard_brake"]["split"] = "train"
    (tmp_path / "pack.json").write_text(json.dumps({"scenes": where}))
    with pytest.raises(ValueError, match="not a validation scene"):
        g.branch_table(tmp_path, tmp_path / "data")


def test_logged_course_repeats_the_last_action():
    a = np.arange(24, dtype=np.float32).reshape(12, 2)
    assert np.array_equal(g.v2.logged(a, 1), a[1:11])
    assert np.array_equal(g.v2.logged(a, 7), np.concatenate([a[7:], np.repeat(a[-1:], 5, 0)]))


def test_the_queue_dry_run_plans_seed_0_and_the_gate_only(tmp_path):
    env = dict(os.environ, DRY_RUN="1", P6=str(tmp_path))
    out = subprocess.run(["bash", str(REPO / "scripts/p6_v3_local_queue.sh"), "run-start"], capture_output=True, text=True, env=env, cwd=REPO)
    if "already running" in out.stdout:
        pytest.skip("the queue is running")
    assert out.returncode == 0, out.stderr
    assert "wm_v3_s1" not in out.stdout and "bc_v3" not in out.stdout and "QUEUE_DONE" in out.stdout
