"""P6 dataset validator: a valid synthetic dataset passes; each corruption is detected. No MetaDrive needed.

The synthetic dataset is written through the real writer (``sim/writer.py``) from synthetic observations and
supervision, so these tests also cover the file layout that the collector produces.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openrealityview.datasets.export import build_manifest, dump_json
from openrealityview.datasets.p6_schema import NAV_DIM, P6_DATASET_VERSION, nav_vector
from openrealityview.datasets.p6_validate import validate_p6_dataset
from openrealityview.datasets.schema import EgoState, Pose
from openrealityview.datasets.validate import validate_target
from openrealityview.geometry.warp import BevGridSpec
from openrealityview.sim.conventions import T_vehicle_ego
from openrealityview.sim.occupancy import box_polygon, build_occupancy
from openrealityview.sim.rig_config import load_p6_rig
from openrealityview.sim.types import P6Observation, P6Supervision
from openrealityview.sim.writer import P6EpisodeWriter, scene_metadata

REPO = Path(__file__).resolve().parents[1]
BEV = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")
DT = 0.2


def _synthetic_frame(rng: np.random.Generator, rig, fid: int):
    images = {n: rng.integers(0, 256, size=(cam.height, cam.width, 3), dtype=np.uint8) for n, cam in rig.cameras.items()}
    T = np.eye(4)
    T[0, 3] = 1.0 * fid
    ego = EgoState(T_world_ego=Pose.from_matrix(T, name="T_world_ego"), velocity_ego_mps=[5.0, 0.0, 0.0],
                   yaw_rate_rps=0.0)
    nav = nav_vector({"waypoints_ego_m": [[5.0 * k, 0.0] for k in range(1, 6)], "ego_speed_mps": 5.0})
    obs = P6Observation(frame_id=fid, sim_time_s=fid * DT, images=images, ego=ego, nav=nav)
    occ = build_occupancy(BEV, static_polys=[box_polygon(10.0, 0.0, 0.0, 4.0, 2.0)],
                          drivable_polys=[np.array([[-20, -2], [20, -2], [20, 2], [-20, 2]], float)])
    sup = P6Supervision(
        frame_id=fid, executed_action=np.array([0.1 * (fid % 3), -0.2]), expert_action=np.array([0.05, -0.2]),
        crash_vehicle=False, crash_object=False, out_of_road=False, arrive_dest=False,
        route_completion=0.01 * fid, progress_m=0.5, occupancy=occ, noise_sigma=0.1, noise_burst=False)
    return obs, sup


def build_p6_dataset(root: Path, plan=(("train", 0, 2),), seed: int = 0, gl: str = "synthetic-test") -> Path:
    """Write a synthetic P6 dataset: ``plan`` is a sequence of ``(split, map_seed, n_frames)``.

    ``gl`` is the renderer provenance string of the scenes (``generator``); the default names no GL renderer.
    """
    rig = load_p6_rig()
    rng = np.random.default_rng(seed)
    writer = P6EpisodeWriter(root, BEV, rig, jpeg_quality=90)
    for split, map_seed, n in plan:
        sid = f"p6_{split}_{map_seed:05d}"
        writer.begin(scene_metadata(sid, split, map_seed, 3, DT, gl))
        for fid in range(n):
            obs, sup = _synthetic_frame(rng, rig, fid)
            writer.frame(obs, sup, DT, 0.1, False)
        writer.finish_scene()
    writer.finish()
    return root


def _rewrite_manifest(root: Path) -> None:
    """Recompute manifest.json after a deliberate edit, so only the P6 checks are exercised."""
    m = build_manifest(root, "openrealityview-p6-metadrive", P6_DATASET_VERSION)
    dump_json(root / "manifest.json", m)


def _scene(root: Path) -> Path:
    return sorted((root / "scenes").iterdir())[0]


@pytest.fixture()
def good(tmp_path: Path) -> Path:
    return build_p6_dataset(tmp_path / "good")


def test_valid_synthetic_dataset_passes_both_checks(good: Path):
    rep = validate_p6_dataset(good)
    assert rep.ok, rep.to_text()
    assert rep.stats["p6_frames"] == 2 and rep.stats["p6_nav_dim"] == NAV_DIM
    orv = validate_target(good, check_targets=False)
    assert orv.ok, orv.to_text()


def test_writer_output_has_expected_files(good: Path):
    scene = _scene(good)
    f0 = scene / "frames" / "000000"
    for rel in ["timestamp.json", "nav.json", "targets/p6_step.json", "targets/occupancy.npz"]:
        assert (f0 / rel).is_file(), rel
    assert len(list((f0 / "rgb").glob("*.jpg"))) == 6
    assert (scene / "calibration.json").is_file() and (scene / "metadata.json").is_file()
    assert (good / "manifest.json").is_file()


def test_corrupted_action_is_detected(good: Path):
    step = _scene(good) / "frames" / "000001" / "targets" / "p6_step.json"
    raw = json.loads(step.read_text())
    raw["executed_action"] = [2.0, 0.0]
    dump_json(step, raw)
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert not rep.ok
    assert any(i.code == "P6_STEP_INVALID" for i in rep.errors), rep.to_text()


def test_nan_action_and_extra_key_are_detected(good: Path):
    step = _scene(good) / "frames" / "000000" / "targets" / "p6_step.json"
    raw = json.loads(step.read_text())
    raw["expert_action"] = [float("nan"), 0.0]
    raw["oracle_note"] = "extra"
    step.write_text(json.dumps(raw))
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_STEP_INVALID" for i in rep.errors)


def test_step_sim_time_mismatch_is_detected(good: Path):
    step = _scene(good) / "frames" / "000001" / "targets" / "p6_step.json"
    raw = json.loads(step.read_text())
    raw["sim_time_s"] = 99.0
    dump_json(step, raw)
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any("sim_time" in i.message for i in rep.errors)


def test_bad_occupancy_shape_is_detected(good: Path):
    occ = _scene(good) / "frames" / "000000" / "targets" / "occupancy.npz"
    grid = np.zeros((2, 240, 159), dtype=np.uint8)
    from openrealityview.datasets.export import save_npz_deterministic
    save_npz_deterministic(occ, {"grid": grid, "extent": np.array([-30, 30, -20, 20, 0.25])})
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_OCC_SHAPE" for i in rep.errors), rep.to_text()


def test_occupancy_value_out_of_range_is_detected(good: Path):
    occ = _scene(good) / "frames" / "000000" / "targets" / "occupancy.npz"
    grid = np.zeros((2, 240, 160), dtype=np.uint8)
    grid[0, 5, 5] = 3  # channel 0 may only hold 0,1,2
    grid[1, 5, 5] = 2  # channel 1 may only hold 0,1
    from openrealityview.datasets.export import save_npz_deterministic
    save_npz_deterministic(occ, {"grid": grid, "extent": np.array([-30, 30, -20, 20, 0.25])})
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert sum(1 for i in rep.errors if i.code == "P6_OCC_VALUES") == 2


def test_missing_nav_is_detected(good: Path):
    (_scene(good) / "frames" / "000001" / "nav.json").unlink()
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_NAV_MISSING" for i in rep.errors)


def test_wrong_nav_length_is_detected(good: Path):
    nav = _scene(good) / "frames" / "000001" / "nav.json"
    raw = json.loads(nav.read_text())
    raw["nav"] = raw["nav"][:-1]
    dump_json(nav, raw)
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_NAV_INVALID" for i in rep.errors)


def test_seed_leakage_across_splits_is_detected(tmp_path: Path):
    root = build_p6_dataset(tmp_path / "leak", plan=(("train", 7, 1), ("val", 7, 1)))
    rep = validate_p6_dataset(root)
    assert any(i.code == "SPLIT_LEAKAGE" for i in rep.errors), rep.to_text()


def test_unknown_split_name_is_detected(good: Path):
    meta = _scene(good) / "metadata.json"
    raw = json.loads(meta.read_text())
    raw["split"] = "dev"
    dump_json(meta, raw)
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_SPLIT" for i in rep.errors)


def test_missing_rgb_image_fails_the_orv_check(good: Path):
    (_scene(good) / "frames" / "000000" / "rgb" / "rear_left.jpg").unlink()
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert not rep.ok and any(i.code == "MISSING_FILE" for i in rep.errors)


def test_unlisted_file_fails_the_manifest_check(good: Path):
    (good / "scenes" / _scene(good).name / "stray.txt").write_text("x")
    rep = validate_p6_dataset(good)
    assert any(i.code == "UNLISTED_FILE" for i in rep.errors)


def test_checker_cli_exit_codes(good: Path, tmp_path: Path):
    script = REPO / "scripts" / "check_p6_dataset.py"
    ok = subprocess.run([sys.executable, str(script), str(good)], capture_output=True, text=True, timeout=300)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "RESULT: PASS" in ok.stdout
    bad_root = tmp_path / "bad_cli"
    shutil.copytree(good, bad_root)
    step = _scene(bad_root) / "frames" / "000000" / "targets" / "p6_step.json"
    raw = json.loads(step.read_text())
    raw["executed_action"] = [0.0, 5.0]
    dump_json(step, raw)
    _rewrite_manifest(bad_root)
    bad = subprocess.run([sys.executable, str(script), str(bad_root)], capture_output=True, text=True, timeout=300)
    assert bad.returncode == 1
    missing = subprocess.run([sys.executable, str(script), str(tmp_path / "nope")], capture_output=True, text=True,
                             timeout=300)
    assert missing.returncode == 2


# ----------------------------------------------------------------------------- p6-0.2 completion, versions, renderer
def _all_scenes(root: Path):
    return sorted((root / "scenes").iterdir())


def _set_meta(scene: Path, **kw) -> None:
    meta = scene / "metadata.json"
    raw = json.loads(meta.read_text())
    raw.update(kw)
    dump_json(meta, raw)


def test_writer_closes_every_scene_with_a_consistent_episode_done(good: Path):
    done = json.loads((_scene(good) / "episode_done.json").read_text())
    assert done["schema"] == "p6-episode-done/1" and done["n_frames"] == 2 and done["scene_id"] == _scene(good).name
    assert done["dataset_version"] == P6_DATASET_VERSION
    rep = validate_p6_dataset(good)
    assert rep.stats["p6_scenes_with_episode_done"] == 1 and rep.stats["p6_dataset_versions"] == [P6_DATASET_VERSION]


def test_legacy_p6_0_1_scene_without_episode_done_is_still_accepted(good: Path):
    for scene in _all_scenes(good):
        _set_meta(scene, dataset_version="p6-0.1")
        (scene / "episode_done.json").unlink()
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert rep.ok, rep.to_text()
    assert rep.stats["p6_dataset_versions"] == ["p6-0.1"]


def test_p6_0_2_scene_without_episode_done_is_flagged(good: Path):
    (_scene(good) / "episode_done.json").unlink()
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_SCENE_INCOMPLETE" for i in rep.errors), rep.to_text()


def test_episode_done_with_a_wrong_frame_count_is_flagged(good: Path):
    done = _scene(good) / "episode_done.json"
    raw = json.loads(done.read_text())
    raw["n_frames"] = 5
    dump_json(done, raw)
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_SCENE_INCOMPLETE" and "n_frames" in i.message for i in rep.errors), rep.to_text()


def test_mixed_dataset_versions_in_one_directory_are_flagged(tmp_path: Path):
    root = build_p6_dataset(tmp_path / "mixed", plan=(("train", 0, 2), ("train", 1, 2)))
    _set_meta(sorted((root / "scenes").iterdir())[1], dataset_version="p6-0.1")
    _rewrite_manifest(root)
    rep = validate_p6_dataset(root)
    assert any(i.code == "P6_MIXED_VERSION" for i in rep.errors), rep.to_text()


def test_an_unknown_dataset_version_is_flagged(good: Path):
    _set_meta(_scene(good), dataset_version="p6-0.3")
    _rewrite_manifest(good)
    rep = validate_p6_dataset(good)
    assert any(i.code == "P6_META" and "p6-0.3" in i.message for i in rep.errors), rep.to_text()


def test_renderer_regex_passes_for_the_intel_renderer_and_fails_otherwise(tmp_path: Path):
    from openrealityview.sim import gl_backend

    intel = gl_backend.gl_method_string("hardware", "Mesa Intel(R) Graphics (ADL GT2)", 0)
    root = build_p6_dataset(tmp_path / "intel", plan=(("train", 0, 2), ("train", 1, 2)), gl=intel)
    ok = validate_p6_dataset(root, require_renderer_regex="Intel")
    assert ok.ok, ok.to_text()
    assert ok.stats["p6_gl_renderers"] == ["Mesa Intel(R) Graphics (ADL GT2)"]
    bad = validate_p6_dataset(root, require_renderer_regex="NVIDIA")
    assert sum(1 for i in bad.errors if i.code == "P6_RENDERER") == 2, bad.to_text()


def test_renderer_regex_flags_a_scene_without_any_renderer_record(good: Path):
    rep = validate_p6_dataset(good, require_renderer_regex="Intel")
    assert any(i.code == "P6_RENDERER" and "no GL renderer" in i.message for i in rep.errors), rep.to_text()
    assert validate_p6_dataset(good).ok  # not required: no renderer check


def test_renderer_from_generator_parses_the_recorded_string():
    from openrealityview.datasets.p6_validate import renderer_from_generator

    assert renderer_from_generator("x, render headless-EGL p3headlessgl, render_backend=hardware, "
                                   "GL renderer='Mesa Intel(R) Graphics (ADL GT2)', scene MSAA 0") == \
        "Mesa Intel(R) Graphics (ADL GT2)"
    assert renderer_from_generator("GL renderer=NOT_QUERIED") is None
    assert renderer_from_generator("no renderer here") is None


def test_checker_cli_accepts_the_renderer_regex_flag(tmp_path: Path):
    from openrealityview.sim import gl_backend

    intel = gl_backend.gl_method_string("hardware", "Mesa Intel(R) Graphics (ADL GT2)", 0)
    root = build_p6_dataset(tmp_path / "cli_intel", gl=intel)
    script = REPO / "scripts" / "check_p6_dataset.py"
    ok = subprocess.run([sys.executable, str(script), str(root), "--require-renderer-regex", "Intel"],
                        capture_output=True, text=True, timeout=300)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    bad = subprocess.run([sys.executable, str(script), str(root), "--require-renderer-regex", "NVIDIA"],
                         capture_output=True, text=True, timeout=300)
    assert bad.returncode == 1 and "P6_RENDERER" in bad.stdout

