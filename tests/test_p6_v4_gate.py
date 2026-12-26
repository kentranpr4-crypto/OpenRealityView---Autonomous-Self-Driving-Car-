"""Rules of scripts/p6_v4_gate.py and the v4 mode of the training queue. No model, no GPU."""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts")]
import p6_v4_gate as g  # noqa: E402


def test_the_thresholds_are_the_ones_of_the_plan():
    m, val = {"auroc": 0.80, "own_riskier": 32, "states": 40, "seen": 28, "seen_states": 40}, {"auroc": 0.75}

    def failed(a=True, val=val, **k):
        return [n[0] for n, c in g.verdict(a, dict(m, **k), val).items() if not c["pass"]]

    assert failed() == []
    assert failed(a=False) == ["a"] and failed(auroc=0.799) == ["b"] and failed(own_riskier=31) == ["c"] and failed(seen=27) == ["d"]
    assert failed(val={"auroc": 0.749}) == ["e"]


def states(folder, n, same=True):
    (folder / "branch").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (folder / f"branch/{6100 + i + 50 * (not same)}.json").write_text(json.dumps({"same": same, "rows": [{"seed": 6100 + i}]}))


def test_drives_that_do_not_replay_exactly_do_not_count_and_30_are_needed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(g, "STATES", tmp_path)
    states(tmp_path, 29)
    states(tmp_path, 5, same=False)
    assert len(g.planner_states(tmp_path)) == 29
    assert g.main(["--checkpoint", "x", "--pack", "x", "--v2-pack", "x", "--out", str(tmp_path / "o.json")]) == 3
    assert "NOT SCORED" in capsys.readouterr().out and not (tmp_path / "o.json").exists()


def test_the_v4_queue_plans_seed_0_on_the_pack_with_p6v6_only(tmp_path):
    env = dict(os.environ, DRY_RUN="1", P6=str(tmp_path), V="4")
    out = subprocess.run(["bash", str(REPO / "scripts/p6_v3_local_queue.sh"), "run-start"], capture_output=True, text=True, env=env, cwd=REPO).stdout
    if "already running" not in out and "wm_v4_s0: done" not in out:
        assert "would encode runs/p6/data/p6v6" in out and "wm_v4_s0: gpu_v3 wm seed 0 on " + str(tmp_path / "pack_v4") in out
    assert "_v3_s" not in out and "wm_v4_s1" not in out and "bc_v4" not in out


def test_the_rest_of_v4_is_refused_before_gate_1():
    if (REPO / "runs/p6/v4/runs/wm_v4_s0/gate1.json").exists():
        return
    r = subprocess.run(["bash", str(REPO / "scripts/p6_v3_local_queue.sh"), "run-rest"], capture_output=True, text=True, env=dict(os.environ, DRY_RUN="1", V="4"), cwd=REPO)
    assert r.returncode == 3 and "has not passed" in r.stdout


def test_fit_check_split_counts_both_kinds_of_mistake():
    import p6_v4_fit_check as fit

    def row(kind, action, result, branch, own):
        return {"run": "planner", "seed": 1, "kind": kind, "action": action, "result": result, "p": {"p": [branch, 0.0, own]}}

    rows = [row(k, a, r, p, 0.9 if k == "pre5" else 0.1) for k, a, r, p in (
        ("pre10", "brake", "none", 0.8), ("pre10", "mild", "none", 0.05), ("pre5", "brake", "none", 0.05), ("pre5", "mild", "crash_vehicle", 0.2))]
    out = fit.split(rows)
    assert out["pre10_brake"] == {"safe": 1, "safe_called_incident": 1, "incident": 0, "incident_missed": 0}
    assert out["pre5_mild"] == {"safe": 0, "safe_called_incident": 0, "incident": 1, "incident_missed": 1}
    assert out["pre10_own_course"] == {"incident": 1, "incident_missed": 1} and out["pre5_own_course"]["incident_missed"] == 0
    assert out["auroc_1s"] == 1.0 and out["auroc_2s"] == 0.5
