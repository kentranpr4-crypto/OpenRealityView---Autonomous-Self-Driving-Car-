"""Unit tests for the P25 benchmark metric math (scripts/benchmark_p25.py).

Toy data only: no pipeline run, no scene files. They check the arithmetic that the benchmark reports:
AbsRel / RMSE and their distance bins, one-to-one matching, MOTA / IDSW / fragmentation / IDF1 on
hand-computed sequences, the paired two-stage bootstrap (identical variants give exactly zero differences),
the verdict rules, the seed-split guard, and the package-provenance check of the worker.
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("benchmark_p25", REPO / "scripts" / "benchmark_p25.py")
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)


@pytest.fixture(scope="module")
def cfg():
    return bm.load_config(REPO / "configs" / "p25_bench.yaml")


# ----------------------------------------------------------------------------- assignment
def _brute_min(C):
    n, m = C.shape
    if n <= m:
        return min(sum(C[i, perm[i]] for i in range(n)) for perm in itertools.permutations(range(m), n))
    return min(sum(C[rows[k], perm[k]] for k in range(m))
               for rows in itertools.combinations(range(n), m) for perm in itertools.permutations(range(m)))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hungarian_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    for _ in range(60):
        n, m = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        C = rng.random((n, m))
        pairs = bm.hungarian(C)
        assert len(pairs) == min(n, m)
        assert len({i for i, _ in pairs}) == len(pairs) and len({j for _, j in pairs}) == len(pairs)
        got = sum(C[i, j] for i, j in pairs)
        assert got == pytest.approx(_brute_min(C), abs=1e-9)


def test_match_frame_gate_and_one_to_one():
    gt = [[0.0, 0.0], [10.0, 0.0], [30.0, 0.0]]
    hyp = [[0.5, 0.0], [10.2, 0.1], [40.0, 0.0]]          # third GT has no hypothesis within 4 m
    pairs, D = bm.match_frame(gt, hyp, gate=4.0)
    assert sorted(pairs) == [(0, 0), (1, 1)]
    assert D.shape == (3, 3)
    # two GT objects compete for one hypothesis: only one may match (one-to-one)
    pairs2, _ = bm.match_frame([[0.0, 0.0], [1.0, 0.0]], [[0.4, 0.0]], gate=4.0)
    assert len(pairs2) == 1
    assert bm.match_frame([], [[1.0, 1.0]], gate=4.0)[0] == []


def test_track_scorer_idsw_and_fragmentation_on_toy_sequence():
    ts = bm.TrackScorer(gate=4.0)
    # t0: GT 1 and 2 matched to hyp 10 and 20
    r0 = ts.update([1, 2], [[0.0, 0.0], [10.0, 0.0]], [10, 20], [[0.2, 0.0], [10.1, 0.0]])
    assert (r0["tp"], r0["fn"], r0["fp"], r0["idsw"], r0["frag"]) == (2, 0, 0, 0, 0)
    # t1: same association -> no switch
    r1 = ts.update([1, 2], [[0.3, 0.0], [10.2, 0.0]], [10, 20], [[0.5, 0.0], [10.3, 0.0]])
    assert (r1["tp"], r1["idsw"], r1["frag"]) == (2, 0, 0)
    # t2: GT 1 is now tracked as hyp 30 (ID switch); GT 2 has no hypothesis (fragmentation: matched -> unmatched)
    r2 = ts.update([1, 2], [[0.4, 0.0], [10.4, 0.0]], [30], [[0.4, 0.0]])
    assert r2["matches"] == [(1, 30)]
    assert (r2["idsw"], r2["frag"], r2["fn"], r2["fp"]) == (1, 1, 1, 0)
    # t3: GT 2 comes back as hyp 20: matched again, but it was unmatched at t2, so no new switch and no frag
    r3 = ts.update([1, 2], [[0.5, 0.0], [10.5, 0.0]], [30, 20], [[0.5, 0.0], [10.5, 0.0]])
    assert (r3["idsw"], r3["frag"]) == (0, 0)


def test_idf1_hand_computed():
    # GT A present 4x, B present 2x (n_gt = 6); hyps X present 3x, Y present 3x (n_hyp = 6)
    cooc = Counter({("A", "X"): 3, ("A", "Y"): 1, ("B", "Y"): 2})
    idtp, idfp, idfn = bm.idf1_from_cooc(cooc, n_gt=6, n_hyp=6)
    assert (idtp, idfp, idfn) == (5.0, 1.0, 1.0)
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn)
    assert idf1 == pytest.approx(10.0 / 12.0)
    assert bm.idf1_from_cooc(Counter(), n_gt=3, n_hyp=2) == (0.0, 2.0, 3.0)


def test_mota_formula_matches_clear_mot(cfg):
    specs = {s["id"]: s for s in bm.metric_specs({**cfg, "_cams": ["front"]})}
    S = {"trk|16|fn": 2.0, "trk|16|fp": 1.0, "trk|16|idsw": 1.0, "trk|16|ngt": 10.0}
    assert specs["trk.mota.r16"]["fn"](S) == pytest.approx(1.0 - 4.0 / 10.0)


# ----------------------------------------------------------------------------- depth and BEV counts
def test_depth_sums_toy_values(cfg):
    ref = np.array([[5.0, 15.0, 60.0], [0.0, 25.0, 45.0]], dtype=np.float32)
    pred = np.array([[5.5, 14.0, 30.0], [1.0, np.nan, 40.0]], dtype=np.float32)
    sem = np.array([[6, 6, 6], [1, 4, 6]], dtype=np.uint8)
    sums, med = bm.depth_sums({"front": pred}, {"front": ref}, {"front": sem}, cfg["depth"])
    # 60 m (beyond 50 m) and 0 m (not positive) are excluded everywhere
    assert sums["depth|obstacle|ALL|ALL|n_gt"] == 4          # 5 m veh, 15 m veh, 25 m building (no pred), 45 m veh
    assert sums["depth|obstacle|ALL|ALL|n_pred"] == 3
    assert sums["depth|vehicle|ALL|ALL|n_gt"] == 3
    assert sums["depth|vehicle|ALL|ALL|n_pred"] == 3
    assert sums["depth|ground|ALL|ALL|n_gt"] == 0            # the only road pixel has ref 0 -> excluded
    # pooled AbsRel for vehicles: (0.5/5 + 1/15 + 5/45) / 3
    ar_expected = (0.1 + 1.0 / 15.0 + 5.0 / 45.0)
    assert sums["depth|vehicle|ALL|ALL|ar"] == pytest.approx(ar_expected)
    # squared error: 0.25 + 1 + 25
    assert sums["depth|vehicle|ALL|ALL|se"] == pytest.approx(26.25)
    # distance bins: 5 m -> bin0, 15 m -> bin1, 25 m (building, no prediction) -> bin2, 45 m -> bin3
    assert sums["depth|obstacle|ALL|0|n_gt"] == 1 and sums["depth|obstacle|ALL|1|n_gt"] == 1
    assert sums["depth|obstacle|ALL|2|n_gt"] == 1 and sums["depth|obstacle|ALL|2|n_pred"] == 0
    assert sums["depth|obstacle|ALL|3|n_gt"] == 1
    assert sums["depth|vehicle|front|ALL|n_gt"] == 3
    assert med["vehicle"] == pytest.approx(float(np.median([0.1, 1 / 15, 5 / 45])))
    assert np.isnan(med["ground"])


def test_bev_counts_and_iou_definition():
    pred = np.array([[1, 1, 0, 0]], dtype=bool)
    gt = np.array([[1, 0, 1, 0]], dtype=bool)
    valid = np.array([[1, 1, 1, 0]], dtype=bool)
    tp, fp, fn = bm.bev_counts(pred, gt, valid)
    assert (tp, fp, fn) == (1, 1, 1)
    assert tp / (tp + fp + fn) == pytest.approx(1 / 3)   # IoU over observed cells only


# ----------------------------------------------------------------------------- statistics
def test_verdict_rules():
    assert bm.verdict_for("higher", 0.1, 0.2, 0.15) == "IMPROVED"
    assert bm.verdict_for("higher", -0.2, -0.1, -0.15) == "WORSE"
    assert bm.verdict_for("lower", 0.1, 0.2, 0.15) == "WORSE"
    assert bm.verdict_for("lower", -0.2, -0.1, -0.15) == "IMPROVED"
    assert bm.verdict_for("higher", -0.1, 0.1, 0.0) == "NO_SIGNIFICANT_CHANGE"
    assert bm.verdict_for("higher", 0.0, 0.0, 0.0) == "NO_SIGNIFICANT_CHANGE"   # exact zero stays no change
    assert bm.verdict_for("advisory", 1.0, 2.0, 1.5) == "ADVISORY"
    assert bm.verdict_for("none", 1.0, 2.0, 1.5) == "REPORT_ONLY"
    assert bm.verdict_for("lower", float("nan"), float("nan"), 0.0) == "NOT_COMPUTABLE"


def test_scene_block_bootstrap_draws_within_scene():
    scene_rows = [np.arange(0, 4), np.arange(4, 8), np.arange(8, 12)]
    seen = 0
    for groups in bm._cluster_bootstrap_rows(scene_rows, n_resamples=50, seed=7):
        assert len(groups) == 3
        for grp in groups:
            # each drawn group comes from exactly one scene
            assert any(set(grp.tolist()) <= set(rows.tolist()) for rows in scene_rows)
        seen += 1
    assert seen == 50
    a = [g[0].tolist() for g in bm._cluster_bootstrap_rows(scene_rows, 5, seed=7)]
    b = [g[0].tolist() for g in bm._cluster_bootstrap_rows(scene_rows, 5, seed=7)]
    assert a == b                     # fixed seed -> identical resamples (paired across variants)


def _toy_raw(shift_candidate: float, n_scenes=3, n_frames=4, seed=3):
    """Minimal raw structure with depth, dynamic, tracking and BEV keys for analyse()."""
    rng = np.random.default_rng(seed)
    scenes = [f"s{i}" for i in range(n_scenes)]
    base_vals = {s: [] for s in scenes}
    raw = {"split": "toy", "config": {"sha256": "x"}, "scene_order": scenes, "variants": {}}
    for name, shift in (("baseline", 0.0), ("candidate", shift_candidate)):
        raw["variants"][name] = {"code_sha256": "y", "src": "z", "scenes": {}}
    for s in scenes:
        frames_b, frames_c = [], []
        for f in range(n_frames):
            n = float(rng.integers(20, 40))
            ar = float(rng.random() * 0.2 * n)            # sum of |err|/z
            se = float(rng.random() * 10 * n)
            base_sums = {
                "n_frames": 1.0,
                "depth|ground|ALL|ALL|n_gt": n, "depth|ground|ALL|ALL|n_pred": n,
                "depth|ground|ALL|ALL|ar": ar, "depth|ground|ALL|ALL|se": se,
                "dyn|tp": 3.0, "dyn|fp": 1.0, "dyn|gt|16": 2.0, "dyn|hit|16": 1.0,
                "trk|16|ngt": 2.0, "trk|16|nhyp": 2.0, "trk|16|tp": 1.0, "trk|16|fn": 1.0,
                "trk|16|fp": 1.0, "trk|16|idsw": 0.0, "trk|16|frag": 0.0,
                "dyn|gt|25": 2.0, "dyn|hit|25": 1.0,
                "trk|25|ngt": 2.0, "trk|25|nhyp": 2.0, "trk|25|tp": 1.0, "trk|25|fn": 1.0,
                "trk|25|fp": 1.0, "trk|25|idsw": 0.0, "trk|25|frag": 0.0,
                "cov|cells": 100.0, "cov|A": 50.0, "cov|B": 0.0, "cov|C": 10.0, "cov|D": 40.0,
                "tmp|sflip|n": 0.0, "tmp|sflip|x": 0.0, "tmp|gflip|n": 0.0, "tmp|gflip|x": 0.0,
                "tmp|vel|n": 0.0, "tmp|vel|x": 0.0,
            }
            for lay in ("drivable", "static", "dynamic"):
                base_sums[f"bev|{lay}|tp"] = 5.0
                base_sums[f"bev|{lay}|fp"] = 2.0
                base_sums[f"bev|{lay}|fn"] = 3.0
            fr_b = {"frame_id": f, "latency_ms": 100.0 + f, "sums": dict(base_sums),
                    "median": {"ground": 0.01, "obstacle": 0.2, "vehicle": 0.4},
                    "iou": {"drivable": 0.5, "static": 0.2, "dynamic": 0.1}, "cooc": {"16": [[1, 10]], "25": [[1, 10]]},
                    "errors_frame": {}}
            fr_c = json.loads(json.dumps(fr_b))
            fr_c["sums"]["depth|ground|ALL|ALL|ar"] = ar + shift_candidate * n   # worse AbsRel
            frames_b.append(fr_b)
            frames_c.append(fr_c)
        raw["variants"]["baseline"]["scenes"][s] = {"frames": frames_b, "errors": {}}
        raw["variants"]["candidate"]["scenes"][s] = {"frames": frames_c, "errors": {}}
        base_vals[s] = frames_b
    return raw


def test_analyse_identical_variants_have_exactly_zero_paired_difference(cfg):
    raw = _toy_raw(shift_candidate=0.0)
    summ = bm.analyse(raw, cfg, ref="baseline", n_resamples=200)
    for mid, e in summ["metrics"].items():
        d = e["paired_vs_reference"]["candidate"]
        assert d["point_diff"] == 0.0 or not np.isfinite(d["point_diff"]), mid
        if np.isfinite(d["point_diff"]):
            assert d["ci95"] == [0.0, 0.0], mid
            assert d["verdict"] in ("NO_SIGNIFICANT_CHANGE", "REPORT_ONLY", "ADVISORY", "NOT_AVAILABLE_IN_BASELINE"), mid


def test_analyse_detects_a_worse_absrel_on_paired_frames(cfg):
    raw = _toy_raw(shift_candidate=0.01)
    summ = bm.analyse(raw, cfg, ref="baseline", n_resamples=300)
    e = summ["metrics"]["depth.absrel.ground"]["paired_vs_reference"]["candidate"]
    assert e["point_diff"] > 0
    assert e["ci95"][0] > 0                       # CI excludes zero
    assert e["verdict"] == "WORSE"                # lower is better, so higher AbsRel is worse
    assert summ["metrics"]["dyn.precision"]["paired_vs_reference"]["candidate"]["verdict"] == "NO_SIGNIFICANT_CHANGE"


def test_seed_split_guard_rejects_overlap(cfg):
    bad = json.loads(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    bad["scenes"]["eval"][0]["seed"] = 101          # a tune seed reused in eval
    with pytest.raises(ValueError):
        bm.check_seed_split(bad)
    ok = json.loads(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}))
    assert bm.check_seed_split(ok)["fixture"] == [1234]


def test_worker_refuses_a_src_root_that_is_not_loaded(tmp_path):
    """Provenance: if PYTHONPATH/--src does not provide the package, the worker must exit non-zero."""
    empty_src = tmp_path / "src_without_package"
    empty_src.mkdir()
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "benchmark_p25.py"), "worker", "--src", str(empty_src),
         "--scene-dir", str(tmp_path), "--scene-id", "x", "--split", "toy",
         "--config", str(REPO / "configs" / "p25_bench.yaml"), "--out-json", str(tmp_path / "o.json")],
        capture_output=True, text=True, timeout=120)
    assert res.returncode == 3, res.stderr[-500:]
    assert "expected under" in res.stderr


# ----------------------------------------------------------------------------- P25-AC3 candidate-only metrics
from types import SimpleNamespace  # noqa: E402


def test_signed_hist_median_recovers_known_bias(cfg):
    sb = cfg["signed_bias"]
    lo_r, step = float(sb["range_rel"][0]), float(sb["bin_step"])
    ref = np.array([[5.0] * 10 + [25.0] * 10], dtype=np.float64)
    pred = np.concatenate([ref[:, :10] * 1.2, ref[:, 10:] * 0.9], axis=1)   # +20 % at 5 m, -10 % at 25 m
    sem = np.full(ref.shape, 6, dtype=np.uint8)
    sums = bm.signed_hist_sums({"front": pred}, {"front": ref}, {"front": sem}, cfg["depth"], sb)
    K = int(round((float(sb["range_rel"][1]) - lo_r) / step))
    assert len([k for k in sums if k.startswith("sb|veh|")]) == 5 * K     # 4 bins + ALL, every key written
    h0 = [sums[f"sb|veh|0|h{j}"] for j in range(K)]
    h2 = [sums[f"sb|veh|2|h{j}"] for j in range(K)]
    hall = [sums[f"sb|veh|ALL|h{j}"] for j in range(K)]
    assert sum(h0) == 10 and sum(h2) == 10 and sum(hall) == 20
    assert bm.hist_median(h0, lo_r, step) == pytest.approx(0.2, abs=step)
    assert bm.hist_median(h2, lo_r, step) == pytest.approx(-0.1, abs=step)
    assert np.isnan(bm.hist_median([0.0] * K, lo_r, step))


def test_signed_hist_ignores_non_vehicle_and_out_of_range(cfg):
    sb = cfg["signed_bias"]
    ref = np.array([[5.0, 5.0, 60.0, 0.0]], dtype=np.float64)
    pred = np.array([[6.0, 6.0, 60.0, 1.0]], dtype=np.float64)
    sem = np.array([[6, 1, 6, 6]], dtype=np.uint8)           # 2nd: road (not vehicle); 3rd: beyond 50 m; 4th: z = 0
    sums = bm.signed_hist_sums({"front": pred}, {"front": ref}, {"front": sem}, cfg["depth"], sb)
    K = int(round((float(sb["range_rel"][1]) - float(sb["range_rel"][0])) / float(sb["bin_step"])))
    assert sum(sums[f"sb|veh|ALL|h{j}"] for j in range(K)) == 1      # only the first pixel counts


def test_candidate_mask_sums_exclusive_and_violations():
    obs = np.zeros((4, 4), dtype=bool)
    obs[0, :2] = True
    occ = np.zeros((4, 4), dtype=bool)
    occ[0, 2:] = True
    gen = np.zeros((4, 4), dtype=bool)
    gen[1:3, :] = True
    unk = ~(obs | occ | gen)                              # explicit exhaustive partition
    m = {"observed": obs, "occluded": occ, "generated": gen, "unknown": unk}
    s = bm.candidate_mask_sums(m, visible=obs)           # observed is a subset of visible (here equal)
    assert s["cov|m|cells"] == 16 and s["cov|m|bad"] == 0
    assert sum(s[f"cov|m|{k}"] for k in bm.MASK_KEYS_CAND) == 16
    assert s["cov|m|obs_not_vis"] == 0
    assert s["cov|m|generated"] == 8 and s["cov|m|unknown"] == 4
    m["observed"] = obs.copy()
    m["observed"][3, 3] = True                           # (3,3) is observed AND unknown -> not exclusive
    assert bm.candidate_mask_sums(m)["cov|m|bad"] > 0
    assert bm.candidate_mask_sums(m, visible=obs)["cov|m|obs_not_vis"] == 1
    assert bm.candidate_mask_sums({})  == {}                  # baseline: no masks -> no keys (NaN downstream)


def test_candidate_view_sums_and_inferred_subset():
    hit = np.zeros((3, 3), bool); hit[0, :] = True
    occ = np.zeros((3, 3), bool); occ[1, 0] = True
    gen = np.zeros((3, 3), bool); gen[1, 1] = True
    unk = ~(hit | occ | gen)
    inf = hit.copy(); inf[0, 0] = False
    res = SimpleNamespace(observed_mask=hit, occluded_mask=occ, generated_mask=gen, unknown_mask=unk,
                          depth_inferred_mask=inf)
    s = bm.candidate_view_sums(res, "chase_0")
    assert s["vir|chase_0|m_obs"] == 3 and s["vir|chase_0|m_occ"] == 1 and s["vir|chase_0|m_gen"] == 1
    assert s["vir|chase_0|m_unk"] == 4 and s["vir|chase_0|mbad"] == 0 and s["vir|chase_0|inf"] == 2
    assert bm.candidate_view_sums(SimpleNamespace(observed_mask=None), "x") == {}     # baseline view


def test_depth_provenance_sums_toy():
    depth = {"front": np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float32)}
    inf = {"front": np.array([[True, False], [False, True]])}
    out = SimpleNamespace(depth=depth, depth_inferred=inf, points=SimpleNamespace(depth_inferred=np.array([1, 0, 1])))
    s = bm.depth_provenance_sums(out)
    assert s["dep|pred_px"] == 3 and s["dep|inf_px"] == 2 and s["dep|inf_on_nan"] == 0
    assert s["pts|n"] == 3 and s["pts|inf"] == 2
    assert bm.depth_provenance_sums(SimpleNamespace(depth=depth, depth_inferred={}, points=None)) == {}


def test_candidate_metrics_declared_and_direction_none(cfg):
    specs = {s["id"]: s for s in bm.metric_specs({**cfg, "_cams": ["front"]})}
    for mid in ("cov.observed_now", "cov.occluded_now", "cov.generated_now", "cov.unknown_now",
                "vir.observed_fraction", "vir.occluded_fraction", "vir.generated_fraction", "vir.unknown_fraction",
                "vir.inferred_fraction", "depth.inferred_pixel_fraction", "bias.vehicle_signed_median.ALL",
                "bias.vehicle_signed_median.bin0"):
        assert mid in specs, mid
        assert specs[mid]["direction"] == "none" and specs[mid]["primary"] is False, mid
        assert specs[mid]["needs"], mid
    assert specs["vir.inferred_fraction"]["kind"] == "add"


def _inject_candidate_keys(raw, cfg):
    """Add the candidate-only keys to the candidate variant only (toy numbers, mimicking a real candidate frame)."""
    poses = [p["name"] for p in cfg["coverage_virtual_views"]["poses"]]
    for sc in raw["variants"]["candidate"]["scenes"].values():
        for fr in sc["frames"]:
            S = fr["sums"]
            S.update({"cov|m|cells": 100.0, "cov|m|observed": 30.0, "cov|m|occluded": 10.0,
                      "cov|m|generated": 20.0, "cov|m|unknown": 40.0, "cov|m|bad": 0.0})
            for p in poses:
                S[f"vir|{p}|hit"] = 10.0
                S[f"vir|{p}|n"] = 100.0
                S[f"vir|{p}|inf"] = 5.0 if p == poses[0] else 0.0
                S[f"vir|{p}|m_obs"] = 10.0
                S[f"vir|{p}|m_occ"] = 0.0
                S[f"vir|{p}|m_gen"] = 0.0
                S[f"vir|{p}|m_unk"] = 90.0
                S[f"vir|{p}|mbad"] = 0.0


def test_candidate_only_metrics_not_available_in_baseline_and_formulae(cfg):
    raw = _toy_raw(shift_candidate=0.0)
    _inject_candidate_keys(raw, cfg)
    summ = bm.analyse(raw, cfg, ref="baseline", n_resamples=50)
    m = summ["metrics"]["cov.observed_now"]
    assert m["per_variant"]["baseline"]["available"] is False
    assert m["per_variant"]["candidate"]["available"] is True
    assert m["paired_vs_reference"]["candidate"]["verdict"] == "NOT_AVAILABLE_IN_BASELINE"
    assert m["per_variant"]["candidate"]["point"] == pytest.approx(0.30)
    assert summ["metrics"]["cov.unknown_now"]["per_variant"]["candidate"]["point"] == pytest.approx(0.40)
    # inferred fraction = sum(inferred) / sum(observed), pooled over the four poses: 5 / 40 per frame
    assert summ["metrics"]["vir.inferred_fraction"]["per_variant"]["candidate"]["point"] == pytest.approx(0.125)
    assert summ["metrics"]["vir.inferred_fraction"]["paired_vs_reference"]["candidate"]["verdict"] == \
        "NOT_AVAILABLE_IN_BASELINE"
    # the old metrics are untouched by the additions
    assert summ["metrics"]["cov.D_unknown"]["per_variant"]["candidate"]["point"] == pytest.approx(0.40)


def test_compare_summaries_detects_and_accepts(cfg, tmp_path):
    raw = _toy_raw(shift_candidate=0.01)
    s1 = bm.analyse(raw, cfg, ref="baseline", n_resamples=40)
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    p1.write_text(json.dumps(s1, default=bm._json_default), encoding="utf-8")
    p2.write_text(json.dumps(s1, default=bm._json_default), encoding="utf-8")
    assert bm.cmd_compare_summaries(SimpleNamespace(old=str(p1), new=str(p2))) == 0
    s2 = json.loads(p2.read_text(encoding="utf-8"))
    s2["metrics"]["depth.absrel.ground"]["paired_vs_reference"]["candidate"]["point_diff"] += 1e-3
    p2.write_text(json.dumps(s2), encoding="utf-8")
    assert bm.cmd_compare_summaries(SimpleNamespace(old=str(p1), new=str(p2))) == 1


def test_parse_overrides_is_labelled_and_strict():
    assert bm.parse_overrides(["candidate={\"static_outside_vel_range\": true}"]) == \
        {"candidate": {"static_outside_vel_range": True}}
    assert bm.parse_overrides([]) == {}
    with pytest.raises(SystemExit):
        bm.parse_overrides(["candidate=[1,2]"])
    with pytest.raises(SystemExit):
        bm.parse_overrides(["candidate={bad json"])
