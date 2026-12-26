"""P26-B tests: split names from the config, seed / scene disjointness, the test-split guard, manifest and back-compat.

Nothing here runs perception or touches the p26_test scenes. The guard tests write only to a pytest tmp ledger
(``bm.P26_LEDGER`` is monkeypatched); the real ``runs/p26/TEST_RUN_LEDGER.jsonl`` must stay empty.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bm = _load("benchmark_p25", "scripts/benchmark_p25.py")
man = _load("p26_b_manifest", "scripts/p26_b_manifest.py")
abl = _load("p26_data_ablation", "scripts/p26_data_ablation.py")

P25_CFG = REPO / "configs" / "p25_bench.yaml"
P26_CFG = REPO / "configs" / "p26_bench.yaml"
BASELINE_SRC = REPO / "runs" / "baseline_p2" / "code" / "src"
FROZEN_SRC = REPO / "runs" / "p26" / "frozen" / "p25_candidate" / "src"
MANIFEST = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.json"
SIDECAR = REPO / "runs" / "p26" / "splits" / "SPLIT_MANIFEST.sha256"


def _copy(cfg: dict) -> dict:
    # default=str: the YAML manifest stamp is parsed as a datetime; the harness never serialises the config itself
    return json.loads(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, default=str))


@pytest.fixture(scope="module")
def p25():
    return bm.load_config(P25_CFG)


@pytest.fixture(scope="module")
def p26():
    return bm.load_config(P26_CFG)


# ----------------------------------------------------------------------------- back-compat of the P25 config
def test_p25_split_names_unchanged(p25):
    seeds = bm.check_seed_split(p25)
    assert sorted(seeds) == ["eval", "fixture", "tune"]
    assert seeds == {"fixture": [1234], "tune": [101, 102, 103], "eval": [201, 202, 203, 204, 205, 206]}
    assert bm._allowed_splits(p25) == {"fixture", "tune", "eval"}
    assert bm.split_dataset_dir(p25, "eval") == "eval"


def test_p25_scene_list_path_is_unchanged(p25, tmp_path):
    for sc in p25["scenes"]["eval"]:
        d = tmp_path / "eval" / "scenes" / sc["scene_id"]
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"seed": sc["seed"], "split": "eval"}), encoding="utf-8")
    out = bm.scene_list(p25, "eval", tmp_path)
    assert [s[0] for s in out] == [sc["scene_id"] for sc in p25["scenes"]["eval"]]
    assert all(d.parts[-3:-1] == ("eval", "scenes") for _, d, _ in out)


def test_p26_metric_sections_are_identical_to_p25(p25, p26):
    for key in ("depth", "dynamic", "tracking", "bev", "coverage_virtual_views", "temporal", "bootstrap", "latency",
                "signed_bias"):
        assert p26[key] == p25[key], f"metric section {key} differs from configs/p25_bench.yaml"


def test_p26_config_declares_the_final_test_split_and_dirs(p26):
    assert p26["final_test_splits"] == ["p26_test"]
    assert set(p26["scenes"]) == {"p26_tune", "p26_val", "p26_test", "p26_abl_legacygen", "p26_abl_fixedgen"}
    assert bm.split_dataset_dir(p26, "p26_test") == "test"
    assert bm.split_dataset_dir(p26, "p26_tune") == "tune"


# ----------------------------------------------------------------------------- seed and scene disjointness
def test_p26_seed_split_passes_with_declared_ablation_share(p26):
    seeds = bm.check_seed_split(p26)
    assert seeds["p26_abl_legacygen"] == seeds["p26_tune"] == [3101, 3102, 3103, 3104]


def test_undeclared_ablation_share_is_rejected(p26):
    bad = _copy(p26)
    for k in ("shares_seeds_with",):
        bad["seed_split"]["p26_abl_legacygen"].pop(k)
    with pytest.raises(ValueError, match="seed split overlap"):
        bm.check_seed_split(bad)


def test_scene_id_listed_in_two_unpaired_splits_is_rejected(p26):
    bad = _copy(p26)
    bad["scenes"]["p26_val"][0]["scene_id"] = bad["scenes"]["p26_tune"][0]["scene_id"]
    with pytest.raises(ValueError, match="listed twice"):
        bm.check_seed_split(bad)


def test_paired_ablation_scene_ids_are_allowed_to_repeat(p26):
    # the two generator copies list the same scene ids by design; the check must accept that
    ids_legacy = [s["scene_id"] for s in p26["scenes"]["p26_abl_legacygen"]]
    ids_fixed = [s["scene_id"] for s in p26["scenes"]["p26_abl_fixedgen"]]
    assert ids_legacy == ids_fixed
    bm.check_seed_split(p26)          # does not raise


def test_global_disjointness_p26_against_p25_passes(p25, p26):
    groups = bm.check_global_disjoint({"p26": p26, "p25": p25})
    assert "p25:eval" in groups and "p26:p26_test" in groups


@pytest.mark.parametrize("seed", [101, 201, 1234])
def test_global_disjointness_rejects_a_historical_seed_in_p26(p25, p26, seed):
    bad = _copy(p26)
    bad["seed_split"]["p26_test"]["seeds"] = [seed] + bad["seed_split"]["p26_test"]["seeds"][1:]
    bad["scenes"]["p26_test"][0]["seed"] = seed
    with pytest.raises(ValueError, match="overlap"):
        bm.check_global_disjoint({"p26": bad, "p25": p25})


def test_global_disjointness_rejects_a_historical_scene_id(p25, p26):
    bad = _copy(p26)
    bad["scenes"]["p26_val"][0]["scene_id"] = "p25_eval_201"
    with pytest.raises(ValueError, match="scene id overlap"):
        bm.check_global_disjoint({"p26": bad, "p25": p25})


# ----------------------------------------------------------------------------- manifest and config consistency
def test_manifest_sidecar_matches_the_manifest_file():
    assert MANIFEST.is_file() and SIDECAR.is_file()
    pinned = SIDECAR.read_text(encoding="utf-8").split()[0]
    h = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    assert pinned == h


def test_config_scenes_equal_manifest_scenes(p26):
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for split in ("p26_tune", "p26_val", "p26_test"):
        a = sorted((s["scene_id"], s["seed"], s["road_radius_m"], s["ego_v0_mps"], s["weather"])
                   for s in m["splits"][split]["scenes"])
        b = sorted((s["scene_id"], s["seed"], s["road_radius_m"], float(s["ego_v0_mps"]), s["weather"])
                   for s in p26["scenes"][split])
        assert a == b, split
    assert m["variation_ranges"]["vehicle_clearance_range_m"] == [0.12, 0.30]


def test_manifest_variation_is_within_generator_bounds():
    from openrealityview.datasets.synthetic import SyntheticConfig  # src/ is on pytest's path

    for k, v in man.VARIATION.items():
        lo_b, hi_b = SyntheticConfig.VARIATION_BOUNDS[k]
        vals = v if isinstance(v, list) else [v]
        assert all(lo_b <= x <= hi_b for x in vals), k


def test_ablation_is_variation_off_and_shares_tune_seeds(p26):
    assert p26["splits_meta"]["p26_abl_legacygen"]["variation"] is False
    assert p26["splits_meta"]["p26_abl_fixedgen"]["variation"] is False
    assert p26["splits_meta"]["p26_test"]["variation"] is True
    tune = {(s["seed"], s["road_radius_m"], s["ego_v0_mps"], s["weather"]) for s in p26["scenes"]["p26_tune"]}
    ablation = {(s["seed"], s["road_radius_m"], s["ego_v0_mps"], s["weather"]) for s in p26["scenes"]["p26_abl_fixedgen"]}
    assert tune == ablation


def test_draw_procedure_is_deterministic():
    a, _ = man.draw_scene_params()
    b, _ = man.draw_scene_params()
    assert a == b
    assert [s["road_radius_m"] for s in a["p26_test"] if s["group"] == "test_ood_radius"] == [220.0, 450.0]


# ----------------------------------------------------------------------------- test-split guard
def _freeze_for(cfg, manifest_sha: str, names_src) -> dict:
    return {
        "schema": bm.FREEZE_SCHEMA, "split": "p26_test", "config_sha256": cfg["_sha256"],
        "manifest_sha256": manifest_sha,
        "candidates": {n: {"src": str(s), "tree_sha256": bm.code_tree_sha256(s)} for n, s in names_src},
    }


def _variants():
    return [("baseline", BASELINE_SRC), ("p25cand", FROZEN_SRC)]


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    monkeypatch.setattr(bm, "P26_LEDGER", path)
    return path


@pytest.mark.requires_local_artifacts("runs/baseline_p2/code/src/openrealityview/__init__.py")
def test_run_refuses_test_split_without_final_test_flag(p26, tmp_path, ledger):
    a = argparse.Namespace(config=str(P26_CFG), split="p26_test", out=str(tmp_path / "o"),
                           scenes_root=str(tmp_path), variant=["baseline=" + str(BASELINE_SRC)],
                           variant_config=[], reference=None, n_resamples=None, all_metrics=False,
                           final_test=False, freeze_record=None)
    with pytest.raises(SystemExit, match="REFUSED"):
        bm.cmd_run(a)
    assert not ledger.exists() or ledger.read_text() == ""


def test_guard_refuses_missing_freeze_record_and_logs_the_attempt(p26, ledger):
    with pytest.raises(SystemExit, match="freeze record missing"):
        bm.final_test_authorise("p26_test", p26, _variants(), None, ["x"], ledger)
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["status"] == "REFUSED"


def test_guard_refuses_a_tree_hash_mismatch(p26, tmp_path, ledger):
    freeze = _freeze_for(p26, hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), _variants())
    freeze["candidates"]["p25cand"]["tree_sha256"] = "0" * 64
    fp = tmp_path / "freeze.json"
    fp.write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(SystemExit, match="tree_sha256"):
        bm.final_test_authorise("p26_test", p26, _variants(), fp, ["x"], ledger)


def test_guard_refuses_extra_or_missing_variant_names(p26, tmp_path, ledger):
    freeze = _freeze_for(p26, hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), _variants()[:1])
    fp = tmp_path / "freeze.json"
    fp.write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(SystemExit, match="candidates"):
        bm.final_test_authorise("p26_test", p26, _variants(), fp, ["x"], ledger)


def test_guard_refuses_a_config_or_manifest_mismatch(p26, tmp_path, ledger):
    freeze = _freeze_for(p26, "f" * 64, _variants())
    fp = tmp_path / "freeze.json"
    fp.write_text(json.dumps(freeze), encoding="utf-8")
    with pytest.raises(SystemExit, match="manifest_sha256"):
        bm.final_test_authorise("p26_test", p26, _variants(), fp, ["x"], ledger)


def test_guard_accepts_a_matching_freeze_and_logs_started(p26, tmp_path, ledger):
    freeze = _freeze_for(p26, hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), _variants())
    fp = tmp_path / "freeze.json"
    fp.write_text(json.dumps(freeze), encoding="utf-8")
    token = bm.final_test_authorise("p26_test", p26, _variants(), fp, ["x"], ledger)
    assert isinstance(token, str) and len(token) == 64
    lines = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(lines) == 1 and lines[0]["status"] == "STARTED" and lines[0]["split"] == "p26_test"
    assert set(lines[0]["variants"]) == {"baseline", "p25cand"}


def test_worker_refuses_a_final_test_split_without_the_token(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "P26_FINAL_TEST_TOKEN"}
    res = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "benchmark_p25.py"), "worker", "--src", str(REPO / "src"),
         "--scene-dir", str(tmp_path), "--scene-id", "p26_test_3301", "--split", "p26_test",
         "--config", str(P26_CFG), "--out-json", str(tmp_path / "o.json")],
        capture_output=True, text=True, timeout=180, env=env)
    assert res.returncode == 5, res.stderr[-500:]
    assert "final-test split" in res.stderr
    assert not (tmp_path / "o.json").exists()


# ----------------------------------------------------------------------------- ablation pairing
def _toy_raw(scale: float, scenes=("p26_abl_3101", "p26_abl_3102"), n_frames=3, seed=5):
    rng = np.random.default_rng(seed)
    raw = {"schema": "p25_raw/0.1", "split": "toy", "config": {"sha256": "cfg"}, "bootstrap": {},
           "scene_order": list(scenes), "variants": {"baseline": {"src": "x", "code_sha256": "y", "scenes": {}}}}
    for sid in scenes:
        frames = []
        for f in range(n_frames):
            n = float(rng.integers(20, 40))
            sums = {"n_frames": 1.0, "depth|ground|ALL|ALL|n_gt": n, "depth|ground|ALL|ALL|n_pred": n,
                    "depth|ground|ALL|ALL|ar": n * 0.1 * scale, "depth|ground|ALL|ALL|se": n * 0.5 * scale}
            for j in range(200):                      # 200 bins of the signed_bias histogram (range -1..1, step 0.01)
                sums[f"sb|veh|ALL|h{j}"] = float(j == 120) * 10.0 * (1.0 + scale)
            frames.append({"frame_id": f, "latency_ms": 10.0, "sums": sums, "median": {}, "iou": {}, "cooc": {}})
        raw["variants"]["baseline"]["scenes"][sid] = {"frames": frames, "errors": {}, "scene_dir": f"/x/{sid}"}
    return raw


def test_ablation_combine_rejects_mismatched_scene_order():
    a = _toy_raw(1.0)
    b = _toy_raw(1.0, scenes=("p26_abl_3101", "p26_abl_3103"))
    with pytest.raises(SystemExit):
        abl.combine(a, b)


def test_ablation_identical_datasets_give_exactly_zero_paired_difference(p26):
    a, b = _toy_raw(1.0), _toy_raw(1.0)
    s = abl.run_ablation(a, b, p26, n_resamples=30)
    e = s["metrics"]["depth.absrel.ground"]["paired_vs_reference"]["fixedgen"]
    assert e["exact_zero_point_diff"] is True and e["ci95"] == [0.0, 0.0]
    e2 = s["metrics"]["bias.vehicle_abs_signed_median.ALL"]["paired_vs_reference"]["fixedgen"]
    assert e2["exact_zero_point_diff"] is True


def test_derived_abs_bias_is_the_absolute_median(p26):
    specs = {sp["id"]: sp for sp in abl.derived_specs(p26)}
    sp = specs["bias.vehicle_abs_signed_median.ALL"]
    lo_r, step = float(p26["signed_bias"]["range_rel"][0]), float(p26["signed_bias"]["bin_step"])
    K = int(round((float(p26["signed_bias"]["range_rel"][1]) - lo_r) / step))
    S = {f"sb|veh|ALL|h{j}": 0.0 for j in range(K)}
    # all mass in the bin of relative error -0.2 (negative bias): |median| must be 0.2 (within one bin)
    j = int(round((-0.2 - lo_r) / step))
    S[f"sb|veh|ALL|h{j}"] = 100.0
    assert sp["fn"](S) == pytest.approx(abs(lo_r + (j + 0.5) * step), abs=1e-9)
    assert sp["fn"](S) == pytest.approx(0.2, abs=step)
