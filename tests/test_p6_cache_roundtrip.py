"""P6 feature cache: round trip (cache == in-memory encoder on the same frames), manifest fields, refusals.

Uses ONE real scene copied from runs/p6/data/tiny into tmp_path (skipped when that dataset is absent). The cache script
runs in-process (main(argv)); no MetaDrive, no downloads, no CUDA.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TINY = REPO / "runs" / "p6" / "data" / "tiny"
SCRIPT = REPO / "scripts" / "p6_cache_features.py"
SCENE = "p6_train_00001"  # 12 frames, train split


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_cache_features", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tiny_scene_dataset(tmp_path):
    if not (TINY / "scenes" / SCENE).is_dir():
        pytest.skip("runs/p6/data/tiny not present")
    data = tmp_path / "data"
    shutil.copytree(TINY / "scenes" / SCENE, data / "scenes" / SCENE)
    shutil.copy(TINY / "manifest.json", data / "manifest.json")
    return data


def test_cache_round_trip_matches_the_in_memory_encoder_and_the_replay_loader(tmp_path, tiny_scene_dataset):
    from openrealityview.datasets.p6_replay import P6ReplayLoader
    from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES
    from openrealityview.worldmodel.encoders import StubEncoder

    mod = _load_script()
    out = tmp_path / "cache"
    rc = mod.main(["--data", str(tiny_scene_dataset), "--encoder", "stub", "--out", str(out), "--batch", "5"])
    assert rc == 0
    z = np.load(out / f"{SCENE}.npz", allow_pickle=False)
    assert z["feats"].shape == (12, 6, 8, 32) and z["feats"].dtype == np.float16
    assert z["nav"].shape == (12, 11) and z["nav"].dtype == np.float32
    assert z["frame_ids"].tolist() == list(range(12))
    assert str(z["split"]) == "train"

    loader = P6ReplayLoader(tiny_scene_dataset / "scenes" / SCENE)
    enc = StubEncoder(out_dim=32, seed=0, grid=(2, 4))
    imgs = np.stack([np.stack([np.asarray(loader[i].inference.images[c]) for c in REQUIRED_CAMERA_NAMES])
                     for i in range(12)])  # (12, 6, H, W, 3)
    with torch.no_grad():
        ref = enc.encode(torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 1, 4, 2, 3)))).numpy()
    np.testing.assert_allclose(z["feats"].astype(np.float32), ref, atol=2e-3)  # float16 storage
    np.testing.assert_array_equal(z["nav"], np.stack([loader[i].nav for i in range(12)]))


def test_cache_manifest_has_the_required_fields_and_true_hashes(tmp_path, tiny_scene_dataset):
    from openrealityview.worldmodel.checkpoint import state_sha256
    from openrealityview.worldmodel.encoders import StubEncoder

    mod = _load_script()
    out = tmp_path / "cache"
    assert mod.main(["--data", str(tiny_scene_dataset), "--encoder", "stub", "--out", str(out)]) == 0
    m = json.loads((out / "cache_manifest.json").read_text(encoding="utf-8"))
    assert m["format"] == "orv-p6-feature-cache-v1"
    assert m["encoder"]["name"] == "stub" and m["encoder"]["kwargs"]["out_dim"] == 32
    assert m["encoder"]["weights_sha256"] == state_sha256(StubEncoder(out_dim=32, seed=0, grid=(2, 4)))
    assert m["encoder"]["weights_sha256"] and len(m["encoder"]["weights_sha256"]) == 64
    assert m["dataset_manifest_sha256"] == hashlib.sha256((tiny_scene_dataset / "manifest.json").read_bytes()).hexdigest()
    assert m["dtype"] == "float16" and m["k_grid"] == [2, 4] and m["n_tokens"] == 8 and m["enc_dim"] == 32
    assert m["totals"] == {"scenes": 1, "frames": 12, "images": 72}
    sc = m["scenes"][SCENE]
    assert sc["split"] == "train" and sc["n_frames"] == 12 and sc["feats_shape"] == [12, 6, 8, 32]
    assert sc["sha256"] == hashlib.sha256((out / sc["file"]).read_bytes()).hexdigest()
    st = m["feature_stats"]
    assert st["var_min"] > 0.0 and st["frac_dims_var_below_1e-10"] == 0.0 and len(st["per_camera_var_mean"]) == 6
    assert m["degenerate_features"] is False
    assert m["timing"]["wall_s"] > 0 and m["timing"]["images_per_s_wall"] > 0
    assert m["git"]["commit"] and isinstance(m["git"]["dirty"], bool)
    assert m["label"] == "CPU_SMOKE_PLUMBING_ONLY" and m["device"] == "cpu"


def test_cache_refuses_to_overwrite_and_refuses_trainable_encoders(tmp_path, tiny_scene_dataset):
    mod = _load_script()
    out = tmp_path / "cache"
    assert mod.main(["--data", str(tiny_scene_dataset), "--encoder", "stub", "--out", str(out)]) == 0
    assert mod.main(["--data", str(tiny_scene_dataset), "--encoder", "stub", "--out", str(out)]) == 2
    assert mod.main(["--data", str(tiny_scene_dataset), "--encoder", "stub", "--out", str(out), "--overwrite"]) == 0
    scratch_out = tmp_path / "scratch"
    assert mod.main(["--data", str(tiny_scene_dataset), "--encoder", "scratch_cnn", "--out", str(scratch_out)]) == 2
    assert not scratch_out.exists()


def test_cache_device_cuda_is_refused_without_approval_and_never_touches_cuda(tmp_path, monkeypatch):
    """Refusal happens before any encoder or CUDA call: no approval file, no token, no flag."""
    import torch as _torch

    def _boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("CUDA was touched")

    monkeypatch.setattr(_torch.cuda, "is_available", _boom)
    monkeypatch.setattr(_torch.cuda, "device_count", _boom)
    monkeypatch.setattr(_torch.cuda, "init", _boom)
    monkeypatch.delenv("ORV_GPU_APPROVAL_TOKEN", raising=False)
    monkeypatch.setenv("ORV_GPU_APPROVAL_FILE", str(tmp_path / "absent_approval.json"))
    mod = _load_script()
    out = tmp_path / "cache_cuda"
    rc = mod.main(["--data", str(tmp_path), "--encoder", "stub", "--out", str(out), "--device", "cuda"])
    assert rc == 3
    assert not out.exists()
