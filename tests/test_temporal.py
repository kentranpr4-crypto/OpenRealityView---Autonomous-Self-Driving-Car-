"""AC06: temporal BEV fusion is ego-motion compensated, causal, ghost-free for movers, and reports unknowns.

* ego-motion warp of a BEV cell (known translation + yaw);
* moving-car ghost test (synthetic world, real BlobTracker + TemporalBevFuser): the moving car leaves no
  static occupancy at its old positions, while a parked object accumulates static evidence;
* age_ms grows for cells that stay unobserved and resets when they are observed again;
* occlusion-aware visibility: cells behind a detected wall are NOT visible and are unknown;
* no future leakage: output at frame t is identical when later frames are corrupted or absent.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from openrealityview.geometry import BevGridSpec, relative_ego_transform, warp_bev
from openrealityview.geometry.frames import invert, make_T, pose_from_ypr
from openrealityview.perception.multiview import BevEvidence
from openrealityview.perception.temporal import TemporalBevFuser
from openrealityview.perception.tracks import BlobTracker

REPO = Path(__file__).resolve().parents[1]
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
SPEC = BevGridSpec()  # 0.25 m cells, X [-30, 30], Y [-20, 20]
H, W = SPEC.shape


# ---------------------------------------------------------------- helpers

def _cell_of(x: float, y: float):
    r, c, ins = SPEC.metric_to_index(np.array([x]), np.array([y]))
    assert bool(ins[0]), (x, y)
    return int(r[0]), int(c[0])


def _evidence(occ_count: np.ndarray, ground: np.ndarray | None = None, visible: np.ndarray | None = None) -> BevEvidence:
    ground = np.zeros((H, W), bool) if ground is None else ground
    visible = np.ones((H, W), bool) if visible is None else visible
    observed = (occ_count > 0) | ground
    return BevEvidence(
        occ_count=occ_count.astype(np.int32),
        occ_zmax=np.where(occ_count > 0, 1.0, 0.0).astype(np.float32),
        cam_occ=np.zeros((H, W), np.uint8),
        road_votes=np.zeros((H, W), np.int16),
        other_votes=np.zeros((H, W), np.int16),
        ground_obs=ground,
        visible=visible,
        observed=observed,
        cam_mask=np.zeros((H, W), np.uint8),
    )


def _rect_mask(x0, x1, y0, y1):
    C = SPEC.centers()
    return (C[..., 0] >= x0) & (C[..., 0] <= x1) & (C[..., 1] >= y0) & (C[..., 1] <= y1)


def _ego_rect(world_rect, T_we):
    """World rectangle (x0, x1, y0, y1) -> ego-frame axis-aligned rectangle (yaw of ego must be ~0 here)."""
    x0, x1, y0, y1 = world_rect
    T_ew = invert(T_we)
    corners = np.array([[x0, y0, 0, 1], [x1, y1, 0, 1], [x0, y1, 0, 1], [x1, y0, 0, 1]], dtype=float)
    ego = (T_ew @ corners.T).T
    return ego[:, 0].min(), ego[:, 0].max(), ego[:, 1].min(), ego[:, 1].max()


# ---------------------------------------------------------------- ego-motion warp

def test_ego_motion_warp_moves_a_cell_by_the_known_pose_change():
    """A landmark at prev-ego (x, y) must appear at the current-ego position of the same world point."""
    T_prev = pose_from_ypr([0.0, 0.0, 0.0], 0.0, 0.0, 0.0)
    T_cur = pose_from_ypr([1.0, 0.5, 0.0], np.deg2rad(10.0), 0.0, 0.0)  # moved 1 m forward, 0.5 m left, yawed 10 deg
    T_rel = relative_ego_transform(T_cur, T_prev)
    landmark_prev = np.array([12.0, 3.0, 0.0])
    p_world = (T_prev @ np.append(landmark_prev, 1.0))[:3]
    expected_cur = (invert(T_cur) @ np.append(p_world, 1.0))[:3]
    assert np.allclose(T_rel @ np.append(landmark_prev, 1.0), np.append(expected_cur, 1.0), atol=1e-9)

    grid = np.zeros((H, W), np.float32)
    r0, c0 = _cell_of(*landmark_prev[:2])
    grid[r0, c0] = 1.0
    out, ok = warp_bev(grid, SPEC, T_rel, valid=None, mode="nearest")
    r_exp, c_exp, ins = SPEC.metric_to_index(np.array([expected_cur[0]]), np.array([expected_cur[1]]))
    assert ins[0]
    peak = np.unravel_index(int(np.argmax(out)), out.shape)
    assert abs(peak[0] - r_exp[0]) <= 1 and abs(peak[1] - c_exp[0]) <= 1
    assert out.max() == 1.0


def test_fuser_applies_the_same_warp_to_static_state():
    fuser = TemporalBevFuser(SPEC)
    occ = np.zeros((H, W), np.int32)
    r, c = _cell_of(15.0, 0.0)
    occ[r, c] = 5
    static_gate = np.zeros((H, W), bool)
    static_gate[r, c] = True
    fuser.step(make_T(np.eye(3), [0, 0, 0]), 0.0, occ_static=static_gate, free=np.zeros((H, W), bool),
               road=np.zeros((H, W), bool), other=np.zeros((H, W), bool), occ_any=occ > 0,
               observed_static=static_gate, clear=np.zeros((H, W), bool))
    # ego moves 2 m forward: the obstacle must now be 2 m closer (row moves by 8 cells)
    T_now = make_T(np.eye(3), [2.0, 0.0, 0.0])
    z = np.zeros((H, W), bool)
    layers = fuser.step(T_now, 0.1, occ_static=z, free=z, road=z, other=z, occ_any=z,
                        observed_static=z, clear=z)
    peak = np.unravel_index(int(np.argmax(layers["static_occupancy"])), (H, W))
    assert abs(peak[0] - (r + 8)) <= 1 and abs(peak[1] - c) <= 1   # row grows towards -X
    assert layers["static_occupancy"].max() > 0.5


# ---------------------------------------------------------------- ghost test

def _run_ghost_world(n_frames: int = 8, ego_speed: float = 10.0):
    """Ego drives at ego_speed. A parked car is static in the world, a second car moves at 8 m/s in +x."""
    tracker = BlobTracker(SPEC, {}, cam_names=["front"])
    fuser = TemporalBevFuser(SPEC)
    # World rectangle, static. Inside vel_max_range_m (16 m): a static state can only be confirmed where a
    # one-pixel row motion per frame is resolvable (see tracks.py); beyond it objects stay tentative.
    parked = (10.0, 14.0, -8.0, -6.0)
    mover0 = (5.0, 9.6, 6.0, 8.0)         # world rectangle at t=0
    mover_v = 8.0
    trail_cells = []                       # ego-current cell masks of the mover's past footprints
    last = None
    for k in range(n_frames):
        t = 0.1 * k
        T_we = make_T(np.eye(3), [ego_speed * t, 0.0, 0.0])
        mover = (mover0[0] + mover_v * t, mover0[1] + mover_v * t, mover0[2], mover0[3])
        occ = np.zeros((H, W), np.int32)
        for rect in (parked, mover):
            ex0, ex1, ey0, ey1 = _ego_rect(rect, T_we)
            occ[_rect_mask(ex0, ex1, ey0, ey1)] += 3
        ground = (occ == 0)               # everything not occupied is observed ground (free space)
        ev = _evidence(occ, ground=ground)
        tr = tracker.update(ev, T_we, t)
        occ_cells = occ >= 2
        occ_static = occ_cells & tr.static_gate
        layers = fuser.step(T_we, t, occ_static=occ_static, free=ground & ~occ_cells,
                            road=np.zeros((H, W), bool), other=np.zeros((H, W), bool), occ_any=occ > 0,
                            observed_static=ground | occ_static, clear=tr.clear_mask)
        last = (T_we, occ, layers, tr)
        if k < n_frames - 1:
            trail_cells.append(_rect_mask(*_ego_rect(mover, T_we)))
    return last, trail_cells, parked


def test_moving_car_leaves_no_static_trail_and_parked_car_accumulates():
    (T_we, occ, layers, tr), trail, parked = _run_ghost_world(n_frames=8)
    static = layers["static_occupancy"]
    cur_mover = occ >= 2
    parked_ego = _rect_mask(*_ego_rect(parked, T_we))
    # Parked object: static evidence accumulates over its footprint.
    parked_vals = static[parked_ego & (occ >= 2)]
    assert parked_vals.size > 0
    assert float(np.median(parked_vals)) > 0.5, f"parked car static median {np.median(parked_vals):.3f}"

    # Moving car: its past footprints (transported to the current ego frame) must not be static.
    past_only = np.zeros((H, W), bool)
    for m in trail:
        past_only |= m
    past_only &= ~cur_mover
    past_only &= ~_rect_mask(*_ego_rect((10.0, 14.0, -8.0, -6.0), T_we))
    assert past_only.sum() > 0
    worst = float(static[past_only].max())
    assert worst < 0.5, f"static ghost trail of the moving car: max {worst:.3f}"
    assert float(np.mean(static[past_only] > 0.5)) < 0.02


def test_tracker_marks_moving_car_dynamic_and_parked_car_static():
    (_, _, _, tr), _, _ = _run_ghost_world(n_frames=8)
    statuses = [(t.velocity_ego[0], t.is_dynamic) for t in tr.tracks]
    assert any(d for _, d in statuses), statuses
    dyn_speeds = [v for v, d in statuses if d]
    assert any(abs(v - 8.0) < 2.0 for v in dyn_speeds), dyn_speeds   # world velocity 8 m/s in ego axes
    assert tr.static_gate.any()  # the parked car is accepted as static


# ---------------------------------------------------------------- age and unknown

def test_age_grows_for_unobserved_cells_and_resets_on_observation():
    fuser = TemporalBevFuser(SPEC)
    z = np.zeros((H, W), bool)
    seen = np.zeros((H, W), bool)
    r, c = _cell_of(10.0, 2.0)
    seen[r, c] = True
    T = make_T(np.eye(3), [0, 0, 0])
    fuser.step(T, 0.0, occ_static=z, free=seen, road=z, other=z, occ_any=z, observed_static=seen, clear=z)
    ages = []
    for k in range(1, 5):
        out = fuser.step(make_T(np.eye(3), [0.0, 0, 0]), 0.1 * k, occ_static=z, free=z, road=z, other=z,
                         occ_any=z, observed_static=z, clear=z)
        ages.append(float(out["age_ms"][r, c]))
    assert ages == pytest.approx([100.0, 200.0, 300.0, 400.0], abs=1e-3)
    out = fuser.step(make_T(np.eye(3), [0.0, 0, 0]), 0.5, occ_static=z, free=seen, road=z, other=z,
                     occ_any=z, observed_static=seen, clear=z)
    assert float(out["age_ms"][r, c]) == 0.0
    assert not bool(out["unknown"][r, c])


def test_never_observed_cells_are_unknown_with_infinite_age():
    fuser = TemporalBevFuser(SPEC)
    z = np.zeros((H, W), bool)
    seen = np.zeros((H, W), bool)
    seen[100:110, 50:60] = True
    out = fuser.step(make_T(np.eye(3), [0.0, 0, 0]), 0.0, occ_static=z, free=seen, road=z, other=z,
                     occ_any=z, observed_static=seen, clear=z)
    assert np.array_equal(out["unknown"], ~np.isfinite(out["age_ms"]))
    assert np.all(out["unknown"][~seen])
    assert out["static_occupancy"][~seen].max() == 0.0


def test_occluded_cells_behind_a_wall_are_not_visible_or_observed():
    """Occlusion-aware visibility: a predicted wall at 6 m in the front camera hides the cells behind it."""
    from openrealityview.geometry import load_rig
    from openrealityview.perception.bev_grid import build_cell_maps
    from openrealityview.perception.multiview import compute_bev_evidence
    from openrealityview.perception.contracts import PointCloud
    from openrealityview.perception.segmentation import LABEL_OBSTACLE, LABEL_ROAD

    rig = load_rig(REPO / "configs" / "cameras_6.yaml")
    maps = build_cell_maps(rig, SPEC, max_range_m=50.0)
    names = list(rig.names)
    cam = rig["front"]
    h, w = cam.height, cam.width
    labels = {n: np.full((h, w), LABEL_ROAD, np.uint8) for n in names}
    depth = {n: np.full((h, w), np.nan, np.float32) for n in names}
    # Front camera: a wall (obstacle) across the image at 6 m; ground label elsewhere is irrelevant here.
    labels["front"][:, :] = LABEL_OBSTACLE
    depth["front"][:, :] = 6.0
    empty = PointCloud(points_ego=np.zeros((0, 3), np.float32), colors=np.zeros((0, 3), np.uint8),
                       camera_index=np.zeros((0,), np.uint8), confidence=np.zeros((0,), np.float32),
                       kind=np.zeros((0,), np.uint8))
    ev = compute_bev_evidence(SPEC, maps, names, ["front"], labels, depth, empty)
    # cells behind the wall (x in [11, 20], |y| < 1) along the front camera axis are occluded
    # (cells at x ~ 9.4 m sit at the wall's own depth and are correctly visible)
    behind = _rect_mask(11.0, 20.0, -1.0, 1.0)
    assert not ev.visible[behind].any()
    assert not ev.ground_obs[behind].any()
    # cells in front of the wall are visible
    front = _rect_mask(6.0, 8.0, -1.0, 1.0)   # between camera (x=3.2) and wall (~9 m)
    assert ev.visible[front].all()


def test_unknown_fraction_is_reported_and_meaningful_on_fixture():
    """On the first frame only ground observations create evidence, so unknown == not ground-observed.
    Every cell that no camera can see in that frame (outside coverage or occluded) must be unknown."""
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(FIXTURE_SCENE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], SPEC)
    out = pipe.process(loader[0])
    unknown = out.bev["unknown"]
    visible = out.bev["visibility"]
    frac = float(unknown.mean())
    assert 0.2 < frac < 0.95, frac
    assert np.array_equal(unknown, ~np.isfinite(out.bev["age_ms"]))
    assert unknown[~visible].all(), "a cell that no camera sees in this frame must be unknown"
    assert float(np.mean(visible)) > 0.5
    print(f"\nUNKNOWN_FRACTION frame {out.frame_id}: {frac:.3f}; visible fraction {float(visible.mean()):.3f}")


# ---------------------------------------------------------------- causality

def _truncated_copy(src: Path, dst: Path, keep_ids, corrupt_ids=()):
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "metadata.json", dst / "metadata.json")
    shutil.copy(src / "calibration.json", dst / "calibration.json")
    rng = np.random.default_rng(7)
    import cv2
    for fid in keep_ids:
        fs = src / "frames" / f"{fid:06d}"
        fd = dst / "frames" / f"{fid:06d}"
        fd.mkdir(parents=True, exist_ok=True)
        shutil.copy(fs / "timestamp.json", fd / "timestamp.json")
        (fd / "rgb").mkdir(exist_ok=True)
        for cam in ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]:
            if fid in corrupt_ids:
                img = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
                cv2.imwrite(str(fd / "rgb" / f"{cam}.jpg"), img[..., ::-1])
            else:
                shutil.copy(fs / "rgb" / f"{cam}.jpg", fd / "rgb" / f"{cam}.jpg")
    return dst


def test_no_future_leakage_output_at_t_ignores_later_frames(tmp_path: Path):
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    clean = _truncated_copy(FIXTURE_SCENE, tmp_path / "clean", [0, 1, 2, 3])
    short = _truncated_copy(FIXTURE_SCENE, tmp_path / "short", [0, 1, 2])
    corrupt = _truncated_copy(FIXTURE_SCENE, tmp_path / "corrupt", [0, 1, 2, 3], corrupt_ids=(3,))

    def run(scene):
        loader = ReplayInferenceLoader(scene)
        pipe = CameraGeometryPipeline.from_frame_rig(loader[0], SPEC)
        return [pipe.process(loader[i]) for i in range(len(loader))]

    a, b, c = run(clean), run(short), run(corrupt)
    for k in range(3):
        for other in (b, c):
            assert a[k].frame_id == other[k].frame_id
            for layer in ("drivable", "static_occupancy", "dynamic_occupancy", "confidence", "age_ms", "unknown"):
                assert np.array_equal(a[k].bev[layer], other[k].bev[layer], equal_nan=True), (k, layer)
            assert np.array_equal(a[k].points.points_ego, other[k].points.points_ego)
    # frame 3 differs when its own image is corrupted: the output at frame 3 is allowed to change,
    # the outputs at frames 0..2 (already computed) must not.
    assert not np.array_equal(a[3].points.points_ego, c[3].points.points_ego)
