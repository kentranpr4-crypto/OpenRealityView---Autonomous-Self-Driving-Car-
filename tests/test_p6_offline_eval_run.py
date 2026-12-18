"""End-to-end offline evaluation (slice 3) on a tiny SYNTHETIC cache, dataset and checkpoints: scripts/p6_offline_eval.py
(latent, cost heads, BC) and scripts/p6_probe_eval.py (probe vs train prior, imagined steps). CPU only, no simulator."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_p6_cache_support import random_feats, random_nav, write_cache, write_scene  # noqa: E402

from openrealityview.worldmodel import load_config  # noqa: E402
from openrealityview.worldmodel.checkpoint import save_checkpoint, state_sha256  # noqa: E402
from openrealityview.worldmodel.data import P6WindowDataset  # noqa: E402
from openrealityview.worldmodel.encoders import StubEncoder  # noqa: E402
from openrealityview.worldmodel.trainer import WorldModelSystem, build_bc_policy, seed_everything  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs" / "p6_worldmodel.yaml"
LABEL = "CPU_SMOKE_PLUMBING_ONLY"
N_FRAMES = 16


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OFFLINE = _load("p6_offline_eval_run", REPO / "scripts" / "p6_offline_eval.py")
PROBE = _load("p6_probe_eval_run", REPO / "scripts" / "p6_probe_eval.py")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("offline")
    data = root / "data"
    rng = np.random.default_rng(0)
    scenes = {}
    for i, sp in enumerate(["train", "train", "train", "val", "val", "test_heldout"]):
        sid = f"p6_{sp}_{i}"
        crash = np.zeros(N_FRAMES, int)
        off = np.zeros(N_FRAMES, int)
        if sp == "train" and i == 0:
            crash[-1] = 1  # terminal flag on the last row (the collector's convention)
        if sp == "val":
            off[-1] = 1
        ex = rng.uniform(-0.5, 0.5, size=(N_FRAMES, 2))
        write_scene(data, sid, sp, list(range(N_FRAMES)), executed=ex, expert=ex * 0.5, crash_vehicle=crash,
                    out_of_road=off)
        scenes[sid] = dict(split=sp, frame_ids=list(range(N_FRAMES)), feats=random_feats(N_FRAMES, 32, i),
                           nav=random_nav(N_FRAMES, i))
    cache = write_cache(root / "cache", scenes)
    cfg = load_config(str(CONFIG), "cpu_eval")
    seed_everything(0)
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    meta = {"encoder": {"name": "stub", "kwargs": {"out_dim": 32, "seed": 0, "grid": [2, 4]}, "enc_dim": 32,
                        "grid": [2, 2], "cache_grid": [2, 4], "weights_sha256": state_sha256(enc)},
            "profile": "cpu_eval", "label": LABEL, "step": 0, "seed": 0}
    system = WorldModelSystem(cfg, encoder=None)
    wm_ck = save_checkpoint(root / "wm.pt", system, cfg, meta)
    bc_cfg = load_config(str(CONFIG), "cpu_eval")
    bc_ck = save_checkpoint(root / "bc.pt", build_bc_policy(bc_cfg, encoder=None), bc_cfg, dict(meta, label=LABEL))
    return {"root": root, "data": data, "cache": cache, "wm": wm_ck, "bc": bc_ck, "cfg": cfg}


def test_offline_eval_writes_labelled_latent_cost_and_bc_results(world, tmp_path):
    out = tmp_path / "offline"
    code = OFFLINE.main(["--checkpoint", str(world["wm"]), "--bc", str(world["bc"]), "--cache", str(world["cache"]),
                         "--data", str(world["data"]), "--split", "val", "--out", str(out), "--threads", "2"])
    assert code == 0
    res = json.loads((out / "offline_eval.json").read_text(encoding="utf-8"))
    assert res["schema"] == OFFLINE.SCHEMA and res["label"] == LABEL and res["split"] == "val"
    assert res["checkpoint"]["label"] == LABEL and len(res["checkpoint"]["file_sha256"]) == 64
    h, H = res["history"], res["horizon"]
    assert H == 3 and len(res["latent"]["per_step"]) == H
    for row in res["latent"]["per_step"]:
        assert np.isfinite(row["mse"]["point"]) and np.isfinite(row["persistence_mse"]["point"])
    assert res["n_scenes"] == 2 and res["n_windows"] > 0
    # the positive count of the offline evaluation is the dataset's own label count (same horizon k)
    ds = P6WindowDataset(world["cache"], world["data"], "val", history=h, horizon=H, k_grid=(2, 2), purpose="train",
                         expected_enc_dim=32, drop_first_frame=True, cost_label_horizon_k=5)
    bal = ds.label_balance()
    assert res["cost"]["cost_label_horizon_k"] == 5
    assert res["cost"]["collision"]["positives"] == bal["collision"]["pos"]
    assert res["cost"]["offroad"]["positives"] == bal["offroad"]["pos"]
    assert res["cost"]["offroad"]["positives"] > 0  # the val fixture has an off-road terminal flag
    assert res["cost"]["collision"]["ci_reliability"].startswith("CI_UNRELIABLE")  # 0 val crash scenes in the fixture
    assert res["bc"] is not None and np.isfinite(res["bc"]["mse_mean_over_dims"]["point"])
    assert res["bc"]["reference_zero_action_mse"]["point"] >= 0.0


def test_offline_eval_without_bc_reports_no_bc_block(world, tmp_path):
    out = tmp_path / "offline_nobc"
    assert OFFLINE.main(["--checkpoint", str(world["wm"]), "--cache", str(world["cache"]), "--data", str(world["data"]),
                         "--split", "val", "--out", str(out), "--threads", "2"]) == 0
    assert json.loads((out / "offline_eval.json").read_text(encoding="utf-8"))["bc"] is None


def test_offline_eval_refuses_a_non_empty_output_and_a_bc_checkpoint_as_wm(world, tmp_path, capsys):
    out = tmp_path / "exists"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert OFFLINE.main(["--checkpoint", str(world["wm"]), "--cache", str(world["cache"]), "--data", str(world["data"]),
                         "--out", str(out)]) == 2
    assert (out / "keep.txt").exists()
    assert OFFLINE.main(["--checkpoint", str(world["bc"]), "--cache", str(world["cache"]), "--data", str(world["data"]),
                         "--out", str(tmp_path / "bc_as_wm")]) == 2
    assert "world-model checkpoint" in capsys.readouterr().err


def test_probe_eval_uses_current_frame_latents_and_train_only_prior(world, tmp_path):
    out = tmp_path / "probe"
    code = PROBE.main(["--checkpoint", str(world["wm"]), "--cache", str(world["cache"]), "--data", str(world["data"]),
                       "--split", "val", "--out", str(out), "--threads", "2"])
    assert code == 0
    res = json.loads((out / "probe_eval.json").read_text(encoding="utf-8"))
    assert res["schema"] == PROBE.SCHEMA and res["label"] == LABEL
    # train prior: 3 train scenes x (16 frames - the dropped frame 0) = 45 frames (never the held-out or val frames)
    assert res["prior"]["train_frames"] == 3 * (N_FRAMES - 1)
    assert res["prior"]["train_scenes"] == 3
    # current frame: each val row except the first (L - 1 = 3) of each scene is the last state of one window
    # val scenes: 16 frames -> 15 kept rows -> windows of length 4 -> 12 windows, 12 current frames each
    assert res["current_frame"]["n_frames"] == 2 * 12 and res["current_frame"]["n_scenes"] == 2
    for tgt in ("dynamic", "drivable"):
        block = res["current_frame"]["targets"][tgt]
        assert "probe_iou" in block and "prior_best_train_threshold" in block and "prior_threshold_0.5" in block
        assert set(block["diff_probe_minus_prior_best_train_threshold"]) >= {"point", "ci_lo", "ci_hi", "n_scenes"}
    for tgt in ("dynamic", "drivable"):  # the fixture has non-empty targets in every frame: IoUs are finite
        assert np.isfinite(res["current_frame"]["targets"][tgt]["probe_iou"]["point"])
        assert np.isfinite(res["imagined"]["steps"]["10"][tgt]["point"])
    assert res["H4"]["verdict"] in ("SUPPORTED", "NOT_SUPPORTED", "NOT_ESTIMABLE")
    assert sorted(res["imagined"]["steps"], key=int) == [str(m) for m in range(1, 11)]
    assert res["imagined"]["n_windows"] > 0


def test_probe_eval_refuses_an_existing_output_directory(world, tmp_path):
    out = tmp_path / "taken"
    out.mkdir()
    (out / "x").write_text("y", encoding="utf-8")
    assert PROBE.main(["--checkpoint", str(world["wm"]), "--cache", str(world["cache"]), "--data", str(world["data"]),
                       "--out", str(out)]) == 2
