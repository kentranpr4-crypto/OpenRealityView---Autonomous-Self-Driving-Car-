"""P6 feature cache, slice 2: --threads, byte accounting, host load, preprocessing and weights provenance in the manifest.
The fast tests use the stub encoder. The slow test runs the REAL pinned DINOv2-small on one tiny scene, and skips when
the weights are not in the local HF cache (no download is attempted)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]
TINY = REPO / "runs" / "p6" / "data" / "tiny"
SCRIPT = REPO / "scripts" / "p6_cache_features.py"
SCENE = "p6_train_00001"


def _load_script():
    spec = importlib.util.spec_from_file_location("p6_cache_features_m", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def scene_dataset(tmp_path):
    if not (TINY / "scenes" / SCENE).is_dir():
        pytest.skip("runs/p6/data/tiny not present")
    data = tmp_path / "data"
    shutil.copytree(TINY / "scenes" / SCENE, data / "scenes" / SCENE)
    shutil.copy(TINY / "manifest.json", data / "manifest.json")
    return data


def test_threads_flag_sets_torch_threads_and_is_recorded(tmp_path, scene_dataset):
    mod = _load_script()
    out = tmp_path / "cache_t2"
    assert mod.main(["--data", str(scene_dataset), "--encoder", "stub", "--out", str(out), "--threads", "2"]) == 0
    m = json.loads((out / "cache_manifest.json").read_text(encoding="utf-8"))
    assert m["torch_threads"] == 2


def test_threads_zero_is_a_usage_error(tmp_path, scene_dataset):
    mod = _load_script()
    out = tmp_path / "cache_t0"
    assert mod.main(["--data", str(scene_dataset), "--encoder", "stub", "--out", str(out), "--threads", "0"]) == 2
    assert not out.exists()


def test_byte_accounting_host_and_preprocessing_are_recorded(tmp_path, scene_dataset):
    mod = _load_script()
    out = tmp_path / "cache_bytes"
    assert mod.main(["--data", str(scene_dataset), "--encoder", "stub", "--out", str(out), "--batch", "4"]) == 0
    m = json.loads((out / "cache_manifest.json").read_text(encoding="utf-8"))
    on_disk = sum(p.stat().st_size for p in out.glob("*.npz"))
    assert m["bytes"]["cache_total"] == on_disk
    assert m["bytes"]["cache_per_frame"] == pytest.approx(on_disk / 12, abs=0.1)
    # float16 feats of one frame: 6 cameras x 8 tokens x 32 dims x 2 bytes
    assert m["bytes"]["feats_per_frame"] == 6 * 8 * 32 * 2
    assert m["bytes"]["dtype"] == "float16"
    assert m["host"]["cpu_count"] and len(m["host"]["loadavg_start"]) == 3 and len(m["host"]["loadavg_end"]) == 3
    enc = m["encoder"]
    assert enc["weights_revision"] is None and enc["weights_file_sha256"] is None  # stub has no hub weights
    assert enc["preprocessing"]["pool"].startswith("adaptive avg")


@pytest.mark.slow
def test_real_dinov2_cache_records_the_pinned_revision_and_matches_the_encoder(tmp_path, scene_dataset):
    from openrealityview.datasets.p6_replay import P6ReplayLoader
    from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES
    from openrealityview.worldmodel.encoders import (
        DINOV2_SMALL_REVISION,
        DINOV2_SMALL_SAFETENSORS_SHA256,
        DinoV2Encoder,
        EncoderUnavailableError,
    )

    try:
        enc = DinoV2Encoder()
    except EncoderUnavailableError as exc:
        pytest.skip(f"DINOv2-small not in the local HF cache (no download attempted): {str(exc)[:120]}")
    mod = _load_script()
    out = tmp_path / "cache_dino"
    rc = mod.main(["--data", str(scene_dataset), "--encoder", "dinov2", "--device", "cpu", "--out", str(out),
                   "--batch", "4", "--threads", "4"])
    assert rc == 0
    m = json.loads((out / "cache_manifest.json").read_text(encoding="utf-8"))
    assert m["label"] == "PRETRAINED_FEATURES_CPU" and m["encoder"]["name"] == "dinov2"
    assert m["encoder"]["weights_revision"] == DINOV2_SMALL_REVISION
    assert m["encoder"]["weights_file_sha256"] == DINOV2_SMALL_SAFETENSORS_SHA256
    assert m["encoder"]["model_name"] == "facebook/dinov2-small" and m["encoder"]["input_hw"] == [224, 392]
    assert m["enc_dim"] == 384 and m["bytes"]["feats_per_frame"] == 6 * 8 * 384 * 2
    z = np.load(out / f"{SCENE}.npz", allow_pickle=False)
    assert z["feats"].shape == (12, 6, 8, 384) and z["feats"].dtype == np.float16
    loader = P6ReplayLoader(scene_dataset / "scenes" / SCENE)
    imgs = np.stack([np.stack([np.asarray(loader[i].inference.images[c]) for c in REQUIRED_CAMERA_NAMES])
                     for i in range(4)])
    with torch.no_grad():
        ref = enc.encode(torch.from_numpy(np.ascontiguousarray(imgs.transpose(0, 1, 4, 2, 3)))).numpy()
    # float16 storage: the cache run and this in-process call may use different thread counts, which change float32
    # reduction order; a value on a float16 rounding boundary then flips by one ulp (|x| < 16 -> ulp <= 2^-7 ~ 7.8e-3).
    # Tolerance: one float16 ulp (2^-9 absolute / relative for |x| >= 1).
    np.testing.assert_allclose(z["feats"][:4].astype(np.float32), ref, rtol=2.0 ** -9, atol=2.0 ** -9)
