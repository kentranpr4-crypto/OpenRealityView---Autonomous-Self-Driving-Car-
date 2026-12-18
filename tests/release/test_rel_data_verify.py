"""P3-G2 release data verification: positive and negative tests.

The negative tests build a TINY synthetic release in tmp_path (one train and one val scene, two frames each, 64x36
images, a 16x16 BEV grid) with the same on-disk layout as the P3 data. Each negative test breaks exactly one thing
and asserts that the matching check FAILS with the expected message. They never read runs/ except in the
real-data tests, which are marked and deselected (with a report) when the local P3 data is absent.

No GPU, no network, no holdout token (the .local/ directory is never touched).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from openrealityview.release import data_verify as DV

REPO = Path(__file__).resolve().parents[2]
W, H = 64, 36
VW, VH = 32, 18
GRID_CELLS = 16
FRAMES = 2
REQUIRED = DV.REQUIRED_CAMERAS

GRID = {"x_min": -2.0, "x_max": 2.0, "y_min": -2.0, "y_max": 2.0, "resolution": 0.25}
DATA_POLICY = {
    "inference_inputs": ["rgb", "calibration.json", "timestamp.json.ego"],
    "supervision_only": ["targets/depth", "targets/semantic", "targets/occupancy.npz", "targets/actors.json"],
    "oracle_forbidden_at_inference": ["targets/actors.json", "targets/virtual_rgb", "lidar"],
}
MOCK_TOKEN = "release-test-token-not-the-holdout"  # a stand-in value; the real holdout token is never used here


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _rot_for(cam: str) -> np.ndarray:
    """Optical (OpenCV) axes expressed in ego: front cameras look forward (+x), rear cameras backward (-x)."""
    if cam.startswith("front"):
        return np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    return np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def _T(R: np.ndarray, t) -> list:
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M.tolist()


def _cam_T(cam: str) -> list:
    x = 2.5 if cam.startswith("front") else -2.5
    y = 0.8 if cam.endswith("left") else (-0.8 if cam.endswith("right") else 0.0)
    return _T(_rot_for(cam), [x, y, 1.4])


def _write_scene(scene: Path, split: str, info: dict, rng: np.random.Generator) -> None:
    """``info`` is the manifest scene entry (ids, seed, radius, speed, weather, town): the files agree with it."""
    scene_id, seed = info["scene_id"], int(info["seed"])
    (scene / "frames").mkdir(parents=True, exist_ok=True)
    (scene / "metadata.json").write_text(json.dumps({
        "dataset_version": "0.1.0", "generator": "release-test", "is_synthetic_fixture": True,
        "scene_id": scene_id, "schema_version": "0.1.0", "seed": seed, "split": split,
        "town": info["town"], "weather": info["weather"],
    }, sort_keys=True), encoding="utf-8")
    cal = {"schema_version": "0.1.0", "axis_convention": "ego: x_forward,y_left,z_up; camera: opencv",
           "cameras": {}}
    for cam in REQUIRED:
        cal["cameras"][cam] = {
            "name": cam, "valid": True,
            "intrinsics": {"width": W, "height": H, "fx": 40.0, "fy": 40.0, "cx": (W - 1) / 2, "cy": (H - 1) / 2,
                           "distortion": {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "k3": 0.0}},
            "T_ego_camera": {"name": "T_ego_camera", "T": _cam_T(cam)},
        }
    (scene / "calibration.json").write_text(json.dumps(cal, sort_keys=True), encoding="utf-8")
    (scene / ".openrealityview_generated").write_text("release test\n", encoding="utf-8")
    for k in range(FRAMES):
        fdir = scene / "frames" / f"{k:06d}"
        for sub in ("rgb", "targets/depth", "targets/semantic", "targets/instance", "targets/part", "targets/virtual_rgb"):
            (fdir / sub).mkdir(parents=True, exist_ok=True)
        t = round(0.1 * k, 6)
        ts = {"schema_version": "0.1.0", "frame_id": k, "sim_time_s": t,
              "ego": {"T_world_ego": {"name": "T_world_ego", "T": _T(np.eye(3), [float(k), 0.0, 0.0])},
                      "velocity_ego_mps": [10.0, 0.0, 0.0], "yaw_rate_rps": 0.0},
              "cameras": {cam: {"frame_id": k, "capture_time_s": t} for cam in REQUIRED}}
        (fdir / "timestamp.json").write_text(json.dumps(ts, sort_keys=True), encoding="utf-8")
        for cam in REQUIRED:
            Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(fdir / "rgb" / f"{cam}.jpg", quality=90)
            depth = rng.uniform(5.0, 20.0, (H, W)).astype(np.float16)
            depth[0, :4] = np.float16(np.nan)
            np.savez_compressed(fdir / "targets/depth" / f"{cam}.npz", depth=depth)
            sem = rng.integers(0, 9, (H, W), dtype=np.uint8)
            prt = np.zeros((H, W), dtype=np.uint8)
            sem[:5, :5] = 6
            prt[:5, :5] = 1  # part pixels only on the vehicle class (checked by C7)
            ins = np.zeros((H, W), dtype=np.uint16)
            ins[:5, :5] = 1  # actor id 1 (the ego record in actors.json)
            Image.fromarray(sem).save(fdir / "targets/semantic" / f"{cam}.png")
            Image.fromarray(ins).save(fdir / "targets/instance" / f"{cam}.png")
            Image.fromarray(prt).save(fdir / "targets/part" / f"{cam}.png")
        poses = [{"pose_id": "tv00", "width": VW, "height": VH, "fov_h_deg": 60.0,
                  "T_world_virtual": {"name": "T_world_virtual", "T": _T(np.eye(3), [0.0, 0.0, 8.0])}}]
        (fdir / "targets/virtual_poses.json").write_text(json.dumps(poses, sort_keys=True), encoding="utf-8")
        Image.fromarray(rng.integers(0, 255, (VH, VW, 3), dtype=np.uint8)).save(fdir / "targets/virtual_rgb/tv00.jpg")
        actors = [{"actor_id": 1, "class_name": "ego_vehicle", "is_dynamic": True, "extent_m": [4.6, 1.9, 1.6],
                   "T_world_actor": {"name": "T_world_actor", "T": _T(np.eye(3), [float(k), 0.0, 0.0])},
                   "parts": []}]
        (fdir / "targets/actors.json").write_text(json.dumps(actors, sort_keys=True), encoding="utf-8")
        grid = np.zeros((2, GRID_CELLS, GRID_CELLS), dtype=np.uint8)
        grid[0] = rng.integers(0, 3, (GRID_CELLS, GRID_CELLS))
        grid[1] = rng.integers(0, 2, (GRID_CELLS, GRID_CELLS))
        np.savez_compressed(fdir / "targets/occupancy.npz", grid=grid,
                            extent=np.array([-2.0, 2.0, -2.0, 2.0, 0.25]))
    params = {"split": split, "label": "SYNTHETIC_BENCH", "scenes": [{
        "scene_id": scene_id, "seed": seed, "n_frames": FRAMES, "road_radius_m": info["road_radius_m"],
        "ego_v0_mps": info["ego_v0_mps"], "town": info["town"], "group": info["group"]}]}
    (scene.parent.parent / "SCENE_PARAMS.json").write_text(json.dumps(params, sort_keys=True), encoding="utf-8")


def _manifest(sha_holdout_token: str) -> dict:
    return {
        "schema": "p3_split_manifest/1", "version": "release-test", "label": "SYNTHETIC_BENCH",
        "splits": {
            "p3_train": {"role": "training", "allowed_purposes": ["generate", "train", "tune"],
                         "dataset_dir": "runs/p3g0/scenes/train", "seeds": [4101],
                         "scenes": [{"scene_id": "p3_train_4101", "seed": 4101, "road_radius_m": None,
                                     "ego_v0_mps": 12.0, "weather": "clear", "town": "synthetic_straight",
                                     "group": "train"}]},
            "p3_val": {"role": "validation_selection", "allowed_purposes": ["generate", "val", "select"],
                       "dataset_dir": "runs/p3g0/scenes/val", "seeds": [4201],
                       "scenes": [{"scene_id": "p3_val_4201", "seed": 4201, "road_radius_m": 150.0,
                                   "ego_v0_mps": 10.0, "weather": "clear", "town": "synthetic_arc_r150",
                                   "group": "val"}]},
            "p3_holdout": {"role": "final_eval_only", "allowed_purposes": ["final_eval"],
                           "dataset_dir": "runs/p3g0/scenes/holdout", "seeds": [4301], "requires_token": True,
                           "final_eval_token_sha256": sha_holdout_token,
                           "scenes": [{"scene_id": "p3_holdout_4301", "seed": 4301, "road_radius_m": 100.0,
                                       "ego_v0_mps": 12.0, "weather": "clear", "town": "synthetic_arc_r100",
                                       "group": "holdout_family"}]},
        },
        "previous_groups": {"p26_test": {"allowed_purposes": [], "dataset_dir": "runs/p26/scenes/test",
                                         "seeds": [3301], "scenes": [{"scene_id": "p26_test_3301", "seed": 3301}]}},
    }


def _write_lock_and_record(root: Path, manifest_sha: str) -> None:
    data = root / "data"
    lines = []
    for p in sorted(data.rglob("*")):
        if p.is_file() or p.is_symlink():
            lines.append((p.relative_to(data).as_posix(), _sha256_file(p)))
    lock = root / "manifests" / "DATA_LOCK.sha256"
    lock.write_text("".join(f"{sha}  {rel}\n" for rel, sha in sorted(lines)), encoding="utf-8")
    record = {"schema": "p3_data_lock/1", "lock_sha256": _sha256_file(lock), "lock_lines": len(lines),
              "manifest_sha256": manifest_sha, "label": "SYNTHETIC_BENCH"}
    (root / "manifests" / "P3_DATA_LOCK_RECORD.json").write_text(json.dumps(record, sort_keys=True), encoding="utf-8")


def build_release(root: Path, seed: int = 7) -> Path:
    """Tiny release under ``root``. Returns the config path. Everything is re-locked, so each negative test
    isolates the one defect it introduces."""
    rng = np.random.default_rng(seed)
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    manifest = _manifest(_sha256_bytes(MOCK_TOKEN.encode("utf-8")))
    tr = manifest["splits"]["p3_train"]["scenes"][0]
    va = manifest["splits"]["p3_val"]["scenes"][0]
    _write_scene(root / "data" / "train" / "scenes" / tr["scene_id"], "p3_train", tr, rng)
    _write_scene(root / "data" / "val" / "scenes" / va["scene_id"], "p3_val", va, rng)
    mpath = root / "manifests" / "P3_SPLIT_MANIFEST.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    msha = _sha256_file(mpath)
    (root / "manifests" / "P3_SPLIT_MANIFEST.sha256").write_text(f"{msha}  P3_SPLIT_MANIFEST.json\n", encoding="utf-8")
    _write_lock_and_record(root, msha)
    (root / "manifests" / "PROVENANCE.json").write_text(json.dumps({
        "schema": "p3_release_provenance/1", "label": DV.PROVENANCE_LABEL, "manifest_sha256": msha,
        "data_lock_sha256": _sha256_file(root / "manifests" / "DATA_LOCK.sha256"),
        "splits": {"p3_train": {"scene_ids": ["p3_train_4101"]}, "p3_val": {"scene_ids": ["p3_val_4201"]}},
        "holdout": {"generated": False, "shipped": False}, "no_real_or_external_data": True,
    }, sort_keys=True), encoding="utf-8")
    cfg = {
        "p3": {"manifest": "manifests/P3_SPLIT_MANIFEST.json", "manifest_sha256": msha,
               "scenes_root": "data", "data_lock": "manifests/DATA_LOCK.sha256",
               "data_lock_record": "manifests/P3_DATA_LOCK_RECORD.json",
               "dataset_dir_map": {"runs/p3g0/scenes/train": "data/train", "runs/p3g0/scenes/val": "data/val"},
               "expected_scene_counts": {"p3_train": 1, "p3_val": 1},
               "expected_frames_per_scene": FRAMES, "provenance": "manifests/PROVENANCE.json"},
        "grid": dict(GRID),
        "data": copy.deepcopy(DATA_POLICY),
    }
    cfg_path = root / "config" / "p3_mini.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _verify(root: Path, cfg_path: Path, quick: bool = False) -> dict:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return DV.verify_release(root, cfg, quick=quick)


def _check(report: dict, cid: str) -> dict:
    return next(c for c in report["checks"] if c["id"] == cid)


def _all_errors(report: dict, cid: str) -> str:
    return "\n".join(_check(report, cid)["errors"])


@pytest.fixture
def mini(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    return root, build_release(root)


# ------------------------------------------------------------------------------------------ positive

def test_mini_release_passes_every_check(mini):
    root, cfg = mini
    rep = _verify(root, cfg)
    failed = [(c["id"], c["errors"][:3]) for c in rep["checks"] if c["status"] != "PASS"]
    assert failed == []
    assert rep["overall"] == "PASS"
    assert rep["n_checks"] == 9


def test_quick_mode_passes_and_records_quick_scope(mini):
    root, cfg = mini
    rep = _verify(root, cfg, quick=True)
    assert rep["overall"] == "PASS"
    assert rep["mode"] == "quick"
    assert _check(rep, "C7")["measured"]["quick"] is True


def test_check_se3_accepts_rotation_and_rejects_reflection_and_bad_bottom_row():
    assert DV.check_se3(np.eye(4)) is None
    assert DV.check_se3(_cam_T("front")) is None
    reflect = np.eye(4)
    reflect[0, 0] = -1.0  # det -1
    assert "det" in DV.check_se3(reflect)
    bad_row = np.eye(4)
    bad_row[3, 0] = 0.5
    assert "bottom row" in DV.check_se3(bad_row)
    assert "non-finite" in DV.check_se3(np.where(np.eye(4) > 0, np.nan, 0.0))


def test_identical_rgb_bytes_in_two_scenes_fail_the_overlap_check(mini):
    root, cfg = mini
    src = root / "data/train/scenes/p3_train_4101/frames/000000/rgb/front.jpg"
    dst = root / "data/val/scenes/p3_val_4201/frames/000000/rgb/front.jpg"
    dst.write_bytes(src.read_bytes())
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C4")["status"] == "FAIL"
    assert "shared by scenes" in _all_errors(rep, "C4")


# ------------------------------------------------------------------------------------------ negative (C1-C3)

def test_corrupted_byte_fails_the_lock(mini):
    root, cfg = mini
    f = root / "data/train/scenes/p3_train_4101/frames/000000/rgb/front.jpg"
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF  # one flipped byte, lock NOT regenerated
    f.write_bytes(bytes(b))
    rep = _verify(root, cfg)
    assert _check(rep, "C2")["status"] == "FAIL"
    assert "corrupt: train/scenes/p3_train_4101/frames/000000/rgb/front.jpg" in _all_errors(rep, "C2")
    assert rep["overall"] == "FAIL"


def test_missing_file_fails_the_lock_and_the_presence_check(mini):
    root, cfg = mini
    (root / "data/train/scenes/p3_train_4101/frames/000001/targets/occupancy.npz").unlink()
    rep = _verify(root, cfg)
    assert _check(rep, "C2")["status"] == "FAIL"
    assert "missing: train/scenes/p3_train_4101/frames/000001/targets/occupancy.npz" in _all_errors(rep, "C2")
    assert _check(rep, "C7")["status"] == "FAIL"


def test_extra_unlisted_file_fails_the_lock(mini):
    root, cfg = mini
    (root / "data/train/scenes/p3_train_4101/frames/000000/rgb/extra.jpg").write_bytes(b"\xff\xd8 extra")
    rep = _verify(root, cfg)
    assert _check(rep, "C2")["status"] == "FAIL"
    assert "unlisted (extra) file: train/scenes/p3_train_4101/frames/000000/rgb/extra.jpg" in _all_errors(rep, "C2")


def test_scene_directory_named_like_the_holdout_fails_the_scene_check(mini):
    root, cfg = mini
    src = root / "data/train/scenes/p3_train_4101"
    dst = root / "data/train/scenes/p3_holdout_4301"
    dst.mkdir()
    for p in src.rglob("*"):
        target = dst / p.relative_to(src)
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C3")["status"] == "FAIL"
    text = _all_errors(rep, "C3")
    assert "p3_holdout_4301" in text
    assert "forbidden" in text or "not in the manifest" in text


def test_holdout_directory_at_the_data_root_fails_the_scene_check(mini):
    root, cfg = mini
    h = root / "data" / "holdout" / "scenes" / "p3_holdout_4301"
    h.mkdir(parents=True)
    (h / "metadata.json").write_text("{}", encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C3")["status"] == "FAIL"
    assert "unexpected entry at scenes root: holdout" in _all_errors(rep, "C3")


def test_manifest_content_changed_under_its_sidecar_fails_the_pin(mini):
    root, cfg = mini
    mpath = root / "manifests/P3_SPLIT_MANIFEST.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["splits"]["p3_train"]["scenes"][0]["town"] = "edited"
    mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n", encoding="utf-8")  # sidecar NOT updated
    rep = _verify(root, cfg)
    assert _check(rep, "C1")["status"] == "FAIL"
    assert "sha256" in _all_errors(rep, "C1")


def test_config_pin_disagreeing_with_the_manifest_fails_the_pin(mini):
    root, cfg = mini
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    raw["p3"]["manifest_sha256"] = "0" * 64
    cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    rep = _verify(root, cfg)
    assert _check(rep, "C1")["status"] == "FAIL"
    assert "config pin" in _all_errors(rep, "C1")


def test_lock_record_disagreeing_with_the_lock_fails_the_pin(mini):
    root, cfg = mini
    rec = root / "manifests/P3_DATA_LOCK_RECORD.json"
    r = json.loads(rec.read_text(encoding="utf-8"))
    r["lock_sha256"] = "f" * 64
    rec.write_text(json.dumps(r, sort_keys=True), encoding="utf-8")
    rep = _verify(root, cfg)
    assert _check(rep, "C1")["status"] == "FAIL"


def test_scene_metadata_seed_mismatch_fails_the_identity_check(mini):
    root, cfg = mini
    meta = root / "data/train/scenes/p3_train_4101/metadata.json"
    m = json.loads(meta.read_text(encoding="utf-8"))
    m["seed"] = 4199
    meta.write_text(json.dumps(m, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C3")["status"] == "FAIL"
    assert "seed 4199 != manifest 4101" in _all_errors(rep, "C3")


# ------------------------------------------------------------------------------------------ negative (C5-C9)

def test_desynced_camera_timestamp_fails_the_sync_check(mini):
    root, cfg = mini
    ts_path = root / "data/train/scenes/p3_train_4101/frames/000001/timestamp.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    ts["cameras"]["rear"]["capture_time_s"] = ts["sim_time_s"] + 0.02  # 20 ms late, tolerance 5 ms
    ts_path.write_text(json.dumps(ts, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    c5 = _check(rep, "C5")
    assert c5["status"] == "FAIL"
    assert "capture skew" in _all_errors(rep, "C5")
    assert c5["measured"]["max_capture_skew_s"] == pytest.approx(0.02, abs=1e-9)
    assert _check(rep, "C2")["status"] == "PASS"  # the lock was regenerated: only the sync check is broken


def test_camera_missing_from_a_frame_fails_the_sync_check(mini):
    root, cfg = mini
    ts_path = root / "data/val/scenes/p3_val_4201/frames/000000/timestamp.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    del ts["cameras"]["front_left"]
    ts_path.write_text(json.dumps(ts, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C5")["status"] == "FAIL"
    assert "front_left" in _all_errors(rep, "C5")


def test_bad_calibration_focal_length_fails_the_calibration_check(mini):
    root, cfg = mini
    cal_path = root / "data/train/scenes/p3_train_4101/calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    cal["cameras"]["front"]["intrinsics"]["fx"] = -40.0
    cal_path.write_text(json.dumps(cal, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C6")["status"] == "FAIL"
    assert "fx=-40.0 is not a positive finite focal length" in _all_errors(rep, "C6")


def test_non_orthonormal_extrinsic_rotation_fails_the_calibration_check(mini):
    root, cfg = mini
    cal_path = root / "data/val/scenes/p3_val_4201/calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    T = np.asarray(cal["cameras"]["rear"]["T_ego_camera"]["T"])
    T[:3, :3] *= 1.01  # scaled rotation: not orthonormal
    cal["cameras"]["rear"]["T_ego_camera"]["T"] = T.tolist()
    cal_path.write_text(json.dumps(cal, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C6")["status"] == "FAIL"
    assert "not orthonormal" in _all_errors(rep, "C6")


def test_front_camera_pointing_backwards_fails_the_calibration_check(mini):
    root, cfg = mini
    cal_path = root / "data/train/scenes/p3_train_4101/calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    cal["cameras"]["front"]["T_ego_camera"]["T"] = _T(_rot_for("rear"), [2.5, 0.0, 1.4])
    cal_path.write_text(json.dumps(cal, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C6")["status"] == "FAIL"
    assert "front camera must look forward" in _all_errors(rep, "C6")


def test_wrong_label_array_shape_fails_the_tensor_check(mini):
    root, cfg = mini
    occ = root / "data/train/scenes/p3_train_4101/frames/000000/targets/occupancy.npz"
    with np.load(occ) as z:
        grid = np.asarray(z["grid"])[:, :8, :]
        extent = np.asarray(z["extent"])
    np.savez_compressed(occ, grid=grid, extent=extent)
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C7")["status"] == "FAIL"
    assert "occupancy grid" in _all_errors(rep, "C7")


def test_oracle_key_in_timestamp_fails_the_separation_check(mini):
    root, cfg = mini
    ts_path = root / "data/train/scenes/p3_train_4101/frames/000000/timestamp.json"
    ts = json.loads(ts_path.read_text(encoding="utf-8"))
    ts["virtual_poses"] = []
    ts_path.write_text(json.dumps(ts, sort_keys=True), encoding="utf-8")
    _write_lock_and_record(root, _sha256_file(root / "manifests/P3_SPLIT_MANIFEST.json"))
    rep = _verify(root, cfg)
    assert _check(rep, "C8")["status"] == "FAIL"
    assert "virtual_poses" in _all_errors(rep, "C8")


def test_inference_input_overlapping_a_supervision_path_fails_the_separation_check(mini):
    root, cfg = mini
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    raw["data"]["inference_inputs"].append("targets/depth")
    cfg.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    rep = _verify(root, cfg)
    assert _check(rep, "C8")["status"] == "FAIL"
    assert "overlaps supervision_only" in _all_errors(rep, "C8")


def test_target_key_in_model_inputs_fails_the_separation_check(mini, monkeypatch):
    from openrealityview.training import baseline

    root, cfg = mini
    monkeypatch.setattr(baseline, "MODEL_INPUT_KEYS", ("images", "drivable"))
    rep = _verify(root, cfg)
    assert _check(rep, "C8")["status"] == "FAIL"
    assert "drivable" in _all_errors(rep, "C8")


def test_wrong_provenance_label_fails_the_provenance_check(mini):
    root, cfg = mini
    prov = root / "manifests/PROVENANCE.json"
    p = json.loads(prov.read_text(encoding="utf-8"))
    p["label"] = "CARLA_RECORDING"
    prov.write_text(json.dumps(p, sort_keys=True), encoding="utf-8")
    rep = _verify(root, cfg)
    assert _check(rep, "C9")["status"] == "FAIL"
    assert "label" in _all_errors(rep, "C9")


def test_holdout_marked_as_shipped_fails_the_provenance_check(mini):
    root, cfg = mini
    prov = root / "manifests/PROVENANCE.json"
    p = json.loads(prov.read_text(encoding="utf-8"))
    p["holdout"]["shipped"] = True
    prov.write_text(json.dumps(p, sort_keys=True), encoding="utf-8")
    rep = _verify(root, cfg)
    assert _check(rep, "C9")["status"] == "FAIL"


# ------------------------------------------------------------------------------------------ CLI and exit codes

def test_cli_exit_codes_pass_fail_and_config_error(mini, tmp_path, capsys):
    root, cfg = mini
    out = tmp_path / "report" / "r.json"
    assert DV.main(["--root", str(root), "--config", str(cfg), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["overall"] == "PASS"
    (root / "data/train/scenes/p3_train_4101/frames/000000/rgb/front.jpg").write_bytes(b"x")
    assert DV.main(["--root", str(root), "--config", str(cfg), "--out", str(out)]) == 1
    assert json.loads(out.read_text(encoding="utf-8"))["overall"] == "FAIL"
    bad = tmp_path / "bad.yaml"
    bad.write_text("p3: {}\n", encoding="utf-8")
    assert DV.main(["--root", str(root), "--config", str(bad), "--out", str(out)]) == 2


def test_report_lists_every_check_with_status_detail_and_runtime(mini):
    root, cfg = mini
    rep = _verify(root, cfg)
    assert [c["id"] for c in rep["checks"]] == [f"C{i}" for i in range(1, 10)]
    for c in rep["checks"]:
        assert c["status"] in ("PASS", "FAIL")
        assert c["detail"]
        assert c["seconds"] >= 0.0
    assert rep["runtime_s"] > 0.0


# ------------------------------------------------------------------------------------------ real data (local only)

@pytest.mark.slow
@pytest.mark.requires_p3_data
@pytest.mark.requires_local_artifacts("runs/p3g2/data/PROVENANCE.json")
def test_real_p3_data_passes_through_a_symlink_staging_root(tmp_path):
    """The shipped P3 data verifies through a staging root (data/train -> runs/p3g0/scenes/train, ...)."""
    stage = tmp_path / "stage"
    (stage / "manifests").mkdir(parents=True)
    (stage / "data").mkdir()
    (stage / "config").mkdir()
    links = {
        "manifests/P3_SPLIT_MANIFEST.json": "runs/p3g0/splits/P3_SPLIT_MANIFEST.json",
        "manifests/P3_SPLIT_MANIFEST.sha256": "runs/p3g0/splits/P3_SPLIT_MANIFEST.sha256",
        "manifests/P3_DATA_LOCK_RECORD.json": "runs/p3g0/splits/P3_DATA_LOCK_RECORD.json",
        "manifests/DATA_LOCK.sha256": "runs/p3g0/scenes/DATA_LOCK.sha256",
        "manifests/PROVENANCE.json": "runs/p3g2/data/PROVENANCE.json",
        "data/train": "runs/p3g0/scenes/train",
        "data/val": "runs/p3g0/scenes/val",
    }
    for rel, tgt in links.items():
        os.symlink(REPO / tgt, stage / rel)
    # The release ships config/p3_full.yaml; in the repository the closest source is configs/p3_full.yaml or the
    # pilot config. Never skip silently: if no candidate exists the test fails with the list it looked at.
    candidates = [REPO / "config" / "p3_full.yaml", REPO / "configs" / "p3_full.yaml", REPO / "configs" / "p3_pilot.yaml"]
    source = next((c for c in candidates if c.is_file()), None)
    if source is None:
        pytest.fail("no release config found; looked for: " + ", ".join(str(c.relative_to(REPO)) for c in candidates))
    base = yaml.safe_load(source.read_text(encoding="utf-8"))
    base["p3"] = {
        "manifest": "manifests/P3_SPLIT_MANIFEST.json",
        "manifest_sha256": "d2d1c3a2661827b2362a409e241a1afbc8c93a94b522227d78b740cf42ec23da",
        "scenes_root": "data", "data_lock": "manifests/DATA_LOCK.sha256",
        "data_lock_record": "manifests/P3_DATA_LOCK_RECORD.json",
        "dataset_dir_map": {"runs/p3g0/scenes/train": "data/train", "runs/p3g0/scenes/val": "data/val"},
        "provenance": "manifests/PROVENANCE.json",
    }
    cfg = stage / "config" / "p3_full.yaml"
    cfg.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    rep = _verify(stage, cfg)
    assert rep["overall"] == "PASS", [(c["id"], c["errors"][:2]) for c in rep["checks"] if c["status"] != "PASS"]
    assert _check(rep, "C2")["measured"]["files_verified_sha256"] == 13378


# ------------------------------------------------------------------------------------------ D1: name scan scope (P3-G2-FIX)

def test_venv_vendored_token_file_does_not_trip_the_name_scan(mini):
    """D1: the release virtualenv (.venv-release, created by setup_env.sh) vendors packages with files named token.py.
    The NAME scan must skip it; before the fix every real run failed stage C with exit 23."""
    root, cfg = mini
    vendored = root / ".venv-release/lib/python3.12/site-packages/pip/_vendor/pygments/token.py"
    vendored.parent.mkdir(parents=True)
    vendored.write_text("# vendored pygments token module\n", encoding="utf-8")
    (root / ".venv-release/RUN_PYTHON").write_text("/usr/bin/python3\n", encoding="utf-8")
    (root / "approval").mkdir()
    (root / "approval" / "gpu_approval.json").write_text('{"scope": "train_bev"}\n', encoding="utf-8")
    (root / "approval" / "APPROVAL_TEMPLATE.json").write_text('{"token": "USER_FILLS"}\n', encoding="utf-8")
    run = root / "outputs" / "p3full_20261124T000000Z"
    (run / "logs").mkdir(parents=True)
    (run / "logs" / "launcher.log").write_text("log\n", encoding="utf-8")
    (run / "smoke").mkdir()
    rep = _verify(root, cfg)
    c3 = _check(rep, "C3")
    assert c3["status"] == "PASS", c3["errors"]
    assert c3["measured"]["forbidden_name_hits"] == 0
    assert _all_errors(rep, "C3") == ""


def test_holdout_named_entries_still_fail_outside_the_excluded_dirs(mini):
    """D1 negative control: the exclusion is narrow. A holdout-named directory under data/ and a token-named file at
    the release root are still FAILS."""
    root, cfg = mini
    dump = root / "data" / "val" / "p3_holdout_dump"
    dump.mkdir()
    (dump / "frame.json").write_text("{}", encoding="utf-8")
    (root / "release_token_export.txt").write_text("not a token\n", encoding="utf-8")
    rep = _verify(root, cfg)
    assert _check(rep, "C3")["status"] == "FAIL"
    text = _all_errors(rep, "C3")
    assert "forbidden name in release: data/val/p3_holdout_dump" in text
    assert "forbidden name in release: release_token_export.txt" in text


def test_data_checks_stay_strict_inside_a_venv_shaped_tree(mini):
    """D1: excluding .venv-release from the NAME scan does not relax the data checks: a corrupted scene file next to a
    venv is still caught by C2."""
    root, cfg = mini
    (root / ".venv-release/lib").mkdir(parents=True)
    (root / ".venv-release/lib/token.py").write_text("x\n", encoding="utf-8")
    f = root / "data/train/scenes/p3_train_4101/frames/000000/rgb/front.jpg"
    b = bytearray(f.read_bytes())
    b[len(b) // 2] ^= 0xFF
    f.write_bytes(bytes(b))
    rep = _verify(root, cfg)
    assert _check(rep, "C2")["status"] == "FAIL"


# ------------------------------------------------------------------------------------------ D8: release-relative report

def test_cli_report_uses_release_relative_paths_only(mini, tmp_path):
    """D8: data_verify.json must not contain the host's absolute paths (root or config)."""
    root, cfg = mini
    out = tmp_path / "report" / "r.json"
    assert DV.main(["--root", str(root), "--config", str(cfg), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    rep = json.loads(text)
    assert rep["root"] == "."
    assert rep["config"] == "config/p3_mini.yaml"
    assert str(tmp_path) not in text and str(root) not in text
