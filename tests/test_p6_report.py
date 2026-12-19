"""P6 report: H1-H4 verdicts from synthetic eval outputs (no simulator, no torch)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("p6_report_under_test", REPO / "scripts" / "p6_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _episodes(d: Path, policy: str, collide_p: float, rc: float, rng, n=100, tag=""):
    (d / "episodes").mkdir(parents=True, exist_ok=True)
    for seed in range(2000, 2000 + n):
        col = bool(rng.random() < collide_p)
        e = {"seed": seed, "policy": policy, "split": "test_heldout", "termination": "crash_vehicle" if col else "max_steps",
             "collision": col, "offroad": False, "success": False, "route_completion": float(np.clip(rc + rng.normal(0, .05), 0, 1)),
             "distance_m": 10.0, "mean_abs_dsteer": 0.1}
        (d / "episodes" / f"test_heldout_{seed}_{policy}{tag}.json").write_text(json.dumps(e))


def _metrics(path: Path, z_last: float, erank0=20.0, erank_last=15.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"phase": "val", "step": 0, "val_z_mean_std": 1.0, "val_z_effective_rank": erank0},
            {"phase": "val", "step": 100, "val_z_mean_std": z_last, "val_z_effective_rank": erank_last}]
    path.write_text("\n".join(json.dumps(r) for r in rows))


def test_full_report_supports_h1_to_h4_when_the_data_says_so(tmp_path):
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    for g in ("s0", "s1", "s2"):
        _episodes(run / "eval" / g, "bc", 0.40, 0.60, rng)
        _episodes(run / "eval" / g, "wm", 0.10, 0.62, rng)
    _episodes(run / "eval" / "wm_nosafety_s0", "wm", 0.45, 0.62, rng)
    for p in ("expert", "random", "constant"):
        _episodes(run / "eval" / "refs", p, 0.3, 0.5, rng)
    for g in ("sub100", "sub300"):
        _episodes(run / "eval" / g, "bc", 0.5, 0.5, rng)
        _episodes(run / "eval" / g, "wm", 0.2, 0.55, rng)
    _metrics(run / "train_wm_main" / "metrics.jsonl", z_last=0.8)
    _metrics(run / "train_wm_none" / "metrics.jsonl", z_last=0.02)
    (run / "train_wm_main" / "run_manifest.json").write_text(json.dumps({"train_scenes": [f"s{i}" for i in range(1000)]}))
    (run / "offline" / "probe").mkdir(parents=True)
    (run / "offline" / "probe" / "probe_eval.json").write_text(json.dumps({"H4": {"verdict": "SUPPORTED"}}))

    assert _mod().main([str(run)]) == 0
    rep = json.loads((run / "report.json").read_text())
    assert rep["H1"]["verdict"] == "SUPPORTED" and rep["H1"]["training_seeds"] == 3 and rep["H1"]["complete"]
    assert rep["H1"]["pooled"]["collision"]["ci_hi"] < 0
    assert rep["H2"]["verdict"] == "SUPPORTED"
    assert rep["H3"]["verdict"] == "SUPPORTED"
    assert rep["H4"]["verdict"] == "SUPPORTED"
    assert [r["train_maps"] for r in rep["scaling"]] == [100, 300, 1000]
    assert set(rep["references"]) == {"expert", "random", "constant"}
    md = (run / "REPORT.md").read_text()
    assert "| H1 WM vs BC | SUPPORTED |" in md and "Data scaling" in md


def test_no_difference_is_not_supported_and_missing_inputs_are_not_run(tmp_path):
    rng = np.random.default_rng(1)
    run = tmp_path / "run"
    _episodes(run / "eval" / "s0", "bc", 0.3, 0.6, rng)
    _episodes(run / "eval" / "s0", "wm", 0.3, 0.6, rng)
    _metrics(run / "train_wm_main" / "metrics.jsonl", z_last=0.8)
    _metrics(run / "train_wm_none" / "metrics.jsonl", z_last=0.8)  # "none" did not collapse
    assert _mod().main([str(run)]) == 0
    rep = json.loads((run / "report.json").read_text())
    assert rep["H1"]["verdict"] == "NOT_SUPPORTED" and rep["H1"]["complete"] is False
    assert rep["H2"]["verdict"] == "NOT_RUN" and rep["H4"]["verdict"] == "NOT_RUN"
    assert rep["H3"]["verdict"] == "NOT_SUPPORTED"


def test_errored_episodes_are_excluded_from_pairs(tmp_path):
    rng = np.random.default_rng(2)
    run = tmp_path / "run"
    _episodes(run / "eval" / "s0", "bc", 0.4, 0.6, rng, n=10)
    _episodes(run / "eval" / "s0", "wm", 0.1, 0.6, rng, n=10)
    bad = run / "eval" / "s0" / "episodes" / "test_heldout_2003_wm.json"
    e = json.loads(bad.read_text())
    e["termination"] = "error"
    bad.write_text(json.dumps(e))
    assert _mod().main([str(run)]) == 0
    rep = json.loads((run / "report.json").read_text())
    assert rep["H1"]["pooled"]["collision"]["n_pairs"] == 9


def test_vn_stress_section_is_reported_when_its_group_exists(tmp_path):
    rng = np.random.default_rng(3)
    run = tmp_path / "run"
    _episodes(run / "eval" / "s0", "bc", 0.3, 0.6, rng)
    _episodes(run / "eval" / "s0", "wm", 0.2, 0.6, rng)
    for pol, p in (("bc", 0.6), ("wm", 0.4), ("expert", 0.3)):
        d = run / "eval" / "vn_s0"
        _episodes(d, pol, p, 0.4, rng)
        for f in (d / "episodes").glob(f"*_{pol}.json"):
            e = json.loads(f.read_text())
            e["split"] = "test_vn_stress"
            f.write_text(json.dumps(e))
    assert _mod().main([str(run)]) == 0
    rep = json.loads((run / "report.json").read_text())
    vn = rep["vn_stress"]
    assert vn["status"] == "RUN" and set(vn["policies"]) == {"bc", "wm", "expert"}
    assert vn["wm_minus_bc"]["collision"]["n_pairs"] == 100
    assert set(vn["collision_rate_default_vs_vn"]) == {"bc", "wm"}
    assert "Vietnam-style stress test" in (run / "REPORT.md").read_text()
    # without the group: NOT_RUN, and H1 is unaffected by vn episodes
    assert rep["H1"]["pooled"]["collision"]["n_pairs"] == 100


def test_baselines_section_pairs_law_and_tdmpc_with_the_seed0_runs(tmp_path):
    rng = np.random.default_rng(4)
    run = tmp_path / "run"
    _episodes(run / "eval" / "s0", "bc", 0.4, 0.6, rng)
    _episodes(run / "eval" / "s0", "wm", 0.2, 0.6, rng)
    _episodes(run / "eval" / "law_s0", "bc", 0.3, 0.6, rng)
    _episodes(run / "eval" / "tdmpc_s0", "wm", 0.25, 0.6, rng)
    assert _mod().main([str(run)]) == 0
    bl = json.loads((run / "report.json").read_text())["baselines"]
    assert bl["status"] == "RUN" and set(bl["policies"]) == {"law", "tdmpc"}
    assert set(bl["paired"]) == {"law_minus_bc", "wm_minus_law", "tdmpc_minus_wm"}
    assert bl["paired"]["wm_minus_law"]["collision"]["n_pairs"] == 100
    assert "Baselines" in (run / "REPORT.md").read_text()
