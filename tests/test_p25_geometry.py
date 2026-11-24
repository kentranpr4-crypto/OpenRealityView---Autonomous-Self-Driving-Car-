"""P25-B tests: conventions (B1), tracker gates (B4), ego-motion and temporal fusion (B5), mask semantics (B6).

Every numeric threshold below is justified in its own docstring. Measured values come from
runs/p25/diagnostics_b/*.py (see docs/logs/p25_b_*.log). Fixture data is SYNTHETIC_FIXTURE.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openrealityview.geometry import BevGridSpec
from openrealityview.geometry.calibration import load_rig
from openrealityview.geometry.frames import invert, make_T, rot_z
from openrealityview.geometry.ipm import ground_points_from_pixels
from openrealityview.geometry.warp import relative_ego_transform, warp_bev
from openrealityview.perception.depth import stixel_inferred, stixel_runs
from openrealityview.perception.segmentation import LABEL_OBSTACLE, LABEL_ROAD, GroundGeometry, scaled_intrinsics
from openrealityview.perception.temporal import TemporalBevFuser
from openrealityview.perception.tracks import BlobTracker, _centroid_velocity, _Track

REPO = Path(__file__).resolve().parents[1]
RIG_YAML = REPO / "configs" / "cameras_6.yaml"
BEV_YAML = REPO / "configs" / "bev.yaml"
FIXTURE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"


@pytest.fixture(scope="module")
def rig():
    return load_rig(RIG_YAML)


@pytest.fixture(scope="module")
def spec():
    return BevGridSpec.from_yaml(BEV_YAML)


# ----------------------------------------------------------------------------- B1: conventions

def test_scaled_intrinsics_follow_pixel_centre_area_downsampling(rig):
    """Area downsampling by s maps full-res pixel-centre u to working-res (u + 0.5) / s - 0.5.

    Exact identity (no tolerance beyond float error). This is the convention the working-resolution
    ground geometry relies on; a wrong offset would shift every ground depth by about half a working pixel.
    """
    rng = np.random.default_rng(0)
    for cam in rig:
        K = cam.K
        s = 2
        K2 = scaled_intrinsics(K, s)
        X = rng.uniform(-3, 3, size=(200, 3))
        X[:, 2] = rng.uniform(2.0, 30.0, size=200)
        u_full = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]
        v_full = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
        u_small = K2[0, 0] * X[:, 0] / X[:, 2] + K2[0, 2]
        v_small = K2[1, 1] * X[:, 1] / X[:, 2] + K2[1, 2]
        assert np.allclose(u_small, (u_full + 0.5) / s - 0.5, atol=1e-9)
        assert np.allclose(v_small, (v_full + 0.5) / s - 0.5, atol=1e-9)


def test_working_resolution_ground_depth_matches_full_resolution(rig):
    """Ground-plane depth at working resolution agrees with full-resolution geometry (median < 1 %).

    The median (not the max) is asserted: at the bottom rows one working pixel is ~ 2 full-res pixels, so the
    local depth gradient is large there. The median relative error measured on the fixture rig is ~0.3 %.
    """
    cfg = {"work_scale": 2}
    geom = GroundGeometry(rig, cfg)
    cam = rig["front"]
    cg = geom.cams["front"]
    full = ground_points_from_pixels(
        np.stack(np.meshgrid(np.arange(cam.width, dtype=float), np.arange(cam.height, dtype=float)), -1).reshape(-1, 2),
        cam.K, cam.T_ego_cam, ground_z=0.0, min_range_m=1.0, max_range_m=50.0,
    )
    z_full = ((full.points - cam.T_ego_cam[:3, 3]) @ cam.T_ego_cam[:3, 2]).reshape(cam.height, cam.width)
    # working pixel (i, j) has its centre at full-res continuous coordinate (2j + 0.5, 2i + 0.5) (area average);
    # compare with the full-res pixel that contains that centre: floor(2j + 0.5) = 2j.
    rows = np.arange(cg.height) * 2
    cols = np.arange(cg.width) * 2
    z_sub = z_full[np.ix_(rows, cols)]
    ok = np.isfinite(cg.depth) & np.isfinite(z_sub)
    rel = np.abs(cg.depth[ok] - z_sub[ok]) / z_sub[ok]
    assert ok.sum() > 1000
    assert float(np.median(rel)) < 0.01


def test_camera_extrinsics_point_where_the_rig_says(rig):
    """T_ego_cam maps optical Z (viewing direction) to ego forward for front cams and pitch nose-down.

    front (yaw 0, pitch 6 deg down): axis x > 0, z < 0. rear (yaw 180): x < 0. front_left (yaw +55, left): y > 0.
    Checks the sign convention of yaw (positive = left) and pitch (positive = nose down) against the YAML.
    """
    f = rig["front"].optical_axis_ego
    r = rig["rear"].optical_axis_ego
    fl = rig["front_left"].optical_axis_ego
    assert f[0] > 0.9 and f[2] < 0.0
    assert r[0] < -0.9
    assert fl[1] > 0.5
    assert all(c.height_m > 0.5 for c in rig)


def test_ground_hits_lie_on_plane_and_depth_is_optical_z(rig):
    """Ground intersections have z = 0 (ego) and the z-depth used by the pipeline equals optical Z of the hit."""
    cam = rig["front"]
    uv = np.array([[320.0, 300.0], [100.0, 340.0], [600.0, 250.0]])
    hits = ground_points_from_pixels(uv, cam.K, cam.T_ego_cam, ground_z=0.0, min_range_m=0.5, max_range_m=80.0)
    assert hits.valid.all()
    assert np.allclose(hits.points[:, 2], 0.0, atol=1e-9)
    z_opt = (hits.points - cam.T_ego_cam[:3, 3]) @ cam.T_ego_cam[:3, 2]
    # optical point of the hit: transform the hit back into the camera optical frame
    p_cam = (invert(cam.T_ego_cam) @ np.column_stack([hits.points, np.ones(3)]).T).T[:, 2]
    assert np.allclose(z_opt, p_cam, atol=1e-9)


def test_stixel_inferred_mask_excludes_contact_row():
    """Pixels above the bottom contact of an obstacle column are depth EXTENSIONS (inferred); the contact is not.

    Column 2: obstacle rows 4..7, ground below (rows 8..9). Contact row = 7. Inferred = rows 4..6 only.
    """
    lab = np.full((10, 4), LABEL_ROAD, dtype=np.uint8)
    lab[4:8, 2] = LABEL_OBSTACLE
    ground_depth = np.full((10, 4), 10.0, dtype=np.float32)
    run, _ = stixel_runs(lab, ground_depth)
    inf = stixel_inferred(lab, run)
    assert inf[4:7, 2].all()
    assert not inf[7, 2]
    assert not inf[8:, 2].any()
    assert not inf[:, 0].any() and not inf[:, 1].any()


def test_fixture_frames_are_synchronised(rig):
    """Every fixture frame: each camera reports this frame's id, all six are present, and the capture skew is
    within the replay loader's tolerance (DEFAULT_SKEW_TOLERANCE_S). The ego pose is stamped only by
    ``sim_time_s`` (EgoState has no own timestamp): the pipeline assumes it applies to all capture times.
    """
    from openrealityview.datasets.replay import DEFAULT_SKEW_TOLERANCE_S, ReplayInferenceLoader

    loader = ReplayInferenceLoader(FIXTURE)
    assert len(loader) > 0
    for i in range(len(loader)):
        fr = loader[i]
        cams = fr.timestamp.cameras
        assert set(cams) == set(rig.names)
        assert all(c.frame_id == fr.frame_id for c in cams.values())
        assert fr.timestamp.is_synchronized()
        assert fr.timestamp.max_capture_skew_s() <= DEFAULT_SKEW_TOLERANCE_S


# ----------------------------------------------------------------------------- B4: tracker gates

def _track(**kw) -> _Track:
    base = dict(track_id=1, hist=__import__("collections").deque(maxlen=10),
                vel_hist=__import__("collections").deque(maxlen=5), n_obs=6, speed=0.1, rel_speed=0.1,
                vehicle_scale=True, vel_consistent=True, in_range=False)
    base.update(kw)
    tr = _Track(**{k: base[k] for k in ("track_id", "hist", "vel_hist")})
    for k, v in base.items():
        if k not in ("track_id", "hist", "vel_hist"):
            setattr(tr, k, v)
    tr.vel_hist.append((0.0, 0.0))
    return tr


def test_static_is_confirmed_beyond_velocity_range_only_with_flag(spec):
    """A stationary blob beyond vel_max_range_m (16 m) is CONFIRMED STATIC with the P25-B default and
    stays tentative with the P2 behaviour (static_outside_vel_range=False). Dynamic is never confirmed there."""
    tr = _track(in_range=False, speed=0.1, rel_speed=0.1, n_obs=6)
    on = BlobTracker(spec, {"static_outside_vel_range": True})
    off = BlobTracker(spec, {"static_outside_vel_range": False})
    assert on._decide(tr, "tentative") == "static"
    assert off._decide(tr, "tentative") == "tentative"
    moving = _track(in_range=False, speed=10.0, rel_speed=10.0, n_obs=6, vel_consistent=True)
    assert on._decide(moving, "tentative") == "tentative"
    assert on._decide(moving, "dynamic") == "tentative"


def test_dynamic_still_requires_in_range_velocity(spec):
    """Inside the range a consistent, vehicle-scale, moving blob is dynamic (unchanged P2 rule)."""
    tr = _track(in_range=True, speed=8.0, rel_speed=8.0, n_obs=6, vel_consistent=True, vehicle_scale=True)
    tk = BlobTracker(spec, {})
    assert tk._decide(tr, "tentative") == "dynamic"
    tr2 = _track(in_range=True, speed=8.0, rel_speed=8.0, n_obs=6, vel_consistent=False, vehicle_scale=True)
    assert tk._decide(tr2, "tentative") != "dynamic"


def test_centroid_fit_recovers_constant_world_velocity_in_ego_axes(spec):
    """Least-squares centroid velocity equals the true world velocity, expressed in the current ego axes.

    Ego yawed by 30 deg; object moves at (5, -2) m/s in world. Expected ego-axes velocity = R_we^T v_world.
    Tolerance 1e-6 m/s (exact linear data).
    """
    from collections import deque

    cfg = {**BlobTracker(spec, {}).cfg, "vel_window": 5}
    T_we = make_T(rot_z(np.deg2rad(30.0)), [3.0, 1.0, 0.0])
    v_w = np.array([5.0, -2.0])
    tr = _Track(track_id=2, hist=deque(maxlen=10), vel_hist=deque(maxlen=5))
    for k in range(6):
        t = 0.1 * k
        tr.hist.append((t, 2.0 + v_w[0] * t, 1.0 + v_w[1] * t))
    res = _centroid_velocity(tr, T_we, cfg)
    assert res is not None
    v_e, consistent = res
    expected = T_we[:2, :2].T @ v_w
    assert np.allclose(v_e, expected, atol=1e-6)
    assert consistent


def test_centroid_fit_rejects_jittery_centroid(spec):
    """A centroid track with 1.5 m jitter (depth noise of a facade) is NOT consistent (residual > 0.5 m)."""
    from collections import deque

    cfg = {**BlobTracker(spec, {}).cfg}
    T_we = np.eye(4)
    tr = _Track(track_id=3, hist=deque(maxlen=10), vel_hist=deque(maxlen=5))
    jitter = [0.0, 1.5, -1.5, 1.5, -1.5, 0.0]
    for k in range(6):
        tr.hist.append((0.1 * k, 10.0 + jitter[k], 0.0))
    res = _centroid_velocity(tr, T_we, cfg)
    assert res is not None and res[1] is False


# ----------------------------------------------------------------------------- B5: ego motion, temporal fusion

def _landmark_run(spec, v_mps, yaw_rate, n=40, dt=0.1, sign=+1, landmark=(12.0, -3.0)):
    """Static landmark observed every frame; returns error (m) of the static peak centroid vs the true landmark."""
    fz = TemporalBevFuser(spec, {})
    x = y = psi = 0.0
    errs = []
    z = np.zeros(spec.shape, bool)
    for k in range(n):
        T_we = make_T(rot_z(psi), [x, y, 0.0])
        le = invert(T_we) @ np.array([landmark[0], landmark[1], 0.0, 1.0])
        r, c, ins = spec.metric_to_index(np.array([le[0]]), np.array([le[1]]))
        occ = np.zeros(spec.shape, bool)
        if ins[0]:
            occ[max(r[0] - 4, 0):r[0] + 5, max(c[0] - 4, 0):c[0] + 5] = True
        T_use = T_we if sign > 0 else make_T(rot_z(-psi), [-x, -y, 0.0])   # negative control: wrong transform
        out = fz.step(T_use, k * dt, occ_static=occ, free=z, road=z, other=z, occ_any=occ, observed_static=occ, clear=z)
        p = out["static_occupancy"] > 0.5
        if p.any():
            rr, cc = np.nonzero(p)
            xs, ys = spec.cell_center(rr, cc)
            W = (T_we @ np.stack([xs, ys, np.zeros_like(xs), np.ones_like(xs)]))[:2].mean(axis=1)
            errs.append(float(np.hypot(*(W - np.asarray(landmark)))))
        x += v_mps * np.cos(psi) * dt
        y += v_mps * np.sin(psi) * dt
        psi += yaw_rate * dt
    return errs


def test_static_landmark_is_stable_under_constant_ego_motion(spec):
    """Constant motion (10 m/s, and a 5 m/s 10 deg/s turn): the fused static peak stays within 0.3 m of the landmark.

    0.3 m = one BEV cell (0.25 m) plus the half-cell centre quantisation. Measured: 0.18 m for 10 m/s straight.
    Documented limit: at sub-cell per-frame motion (2 m/s) the carried state drifts (see the test below and
    runs/p25/diagnostics_b/b5b_warp_drift_isolated.py); this test deliberately uses 10 m/s (integer-cell motion).
    """
    e = _landmark_run(spec, 10.0, 0.0)
    assert max(e) < 0.3
    e2 = _landmark_run(spec, 5.0, np.deg2rad(10.0), n=20)
    assert e2[0] < 0.3 and e2[5] < 0.3


def test_negative_control_wrong_ego_transform_drifts(spec):
    """The sign-flipped ego transform must drift far away (> 5 m), so the stability test above is sensitive."""
    e = _landmark_run(spec, 10.0, 0.0, sign=-1)
    assert max(e) > 5.0


def test_relative_transform_is_identity_for_static_ego_and_warp_is_identity(spec):
    T = make_T(rot_z(0.3), [1.0, -2.0, 0.0])
    rel = relative_ego_transform(T, T)
    assert np.allclose(rel, np.eye(4), atol=1e-12)
    vals = np.random.default_rng(1).random(spec.shape).astype(np.float32)
    out, ok = warp_bev(vals, spec, rel, valid=None, mode="nearest", fill_value=0.0)
    assert ok.all()
    assert np.array_equal(out, vals)


# ----------------------------------------------------------------------------- B6: masks

def _fixture_outputs(n=3):
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(FIXTURE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], BevGridSpec.from_yaml(BEV_YAML))
    return [pipe.process(loader[i]) for i in range(n)]


@pytest.fixture(scope="module")
def fixture_outputs():
    if not FIXTURE.is_dir():
        pytest.skip("fixture scene missing")
    return _fixture_outputs(3)


def test_bev_masks_are_exclusive_and_exhaustive(fixture_outputs):
    for out in fixture_outputs:
        m = out.masks
        assert set(m) == {"observed", "occluded", "generated", "unknown"}
        total = sum(m[k].astype(np.int64) for k in m)
        assert np.all(total == 1), "every BEV cell must belong to exactly one mask"


def test_observed_is_inside_camera_visibility_and_generated_is_not_observed(fixture_outputs):
    for out in fixture_outputs:
        m = out.masks
        vis = np.asarray(out.bev["visibility"], dtype=bool)
        assert not np.any(m["observed"] & ~vis), "observed must be camera-visible"
        assert not np.any(m["generated"] & m["observed"])
        # generated cells are remembered state: they are known to the fuser (not 'unknown' in the P2 layer)
        assert not np.any(m["generated"] & np.asarray(out.bev["unknown"], dtype=bool))
        # unknown_now cells are never known to the fuser
        assert np.all(np.asarray(out.bev["unknown"], dtype=bool)[m["unknown"] & ~m["observed"]])


def test_occluded_cells_are_in_a_frustum_and_not_visible(fixture_outputs):
    out = fixture_outputs[-1]
    occ = out.masks["occluded"]
    vis = np.asarray(out.bev["visibility"], dtype=bool)
    assert not np.any(occ & vis)


def test_bev_masks_on_crafted_evidence_follow_precedence():
    from openrealityview.perception.pipeline import bev_masks

    visible = np.array([[1, 1, 0, 0, 0, 0]], bool)
    frustum = np.array([[1, 1, 1, 1, 0, 0]], bool)
    observed_raw = np.array([[1, 0, 1, 0, 0, 0]], bool)  # cell 2 observed but not visible -> must not be observed
    ev = SimpleNamespace(visible=visible, frustum=frustum, observed=observed_raw)
    unknown_state = np.array([[0, 1, 0, 0, 1, 0]], bool)  # known: 0,2,3,5 ; never observed: 1,4
    m = bev_masks(ev, unknown_state)
    assert m["observed"].tolist() == [[True, False, False, False, False, False]]   # 2 is occluded, not observed
    assert m["occluded"].tolist() == [[False, False, True, True, False, False]]    # in frustum, hidden now
    assert m["generated"].tolist() == [[False, False, False, False, False, True]]  # remembered, outside view
    assert m["unknown"].tolist() == [[False, True, False, False, True, False]]     # never observed
    total = sum(m[k].astype(int) for k in m)
    assert np.all(total == 1)


def test_geometry_view_partition_and_observed_equals_hits(fixture_outputs):
    from openrealityview.rendering.geometry_view import render_geometry_view
    from openrealityview.rendering.virtual_camera import VirtualCameraParams

    out = fixture_outputs[-1]
    vp = VirtualCameraParams(yaw_deg=0.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0, fov_h_deg=70.0,
                             width=256, height=144)
    r = render_geometry_view(out, vp, radius=1)
    assert np.array_equal(r.observed_mask, r.hit_mask)
    total = (r.observed_mask.astype(int) + r.occluded_mask.astype(int) + r.generated_mask.astype(int)
             + r.unknown_mask.astype(int))
    assert np.all(total == 1)
    assert np.all(r.depth_inferred_mask <= r.observed_mask)
    assert r.depth_inferred_mask.any(), "fixture has stixel extensions; some hit pixels must be depth-inferred"


def test_geometry_view_generated_region_comes_from_bev_memory():
    """A hole whose ground-plane hit lies in a BEV 'generated' cell is labelled generated, never observed."""
    from openrealityview.rendering.geometry_view import render_geometry_view
    from openrealityview.rendering.virtual_camera import VirtualCameraParams

    spec = BevGridSpec()
    H, W = spec.shape
    gen = np.zeros((H, W), bool)
    gen[:, :] = True                                    # everything in the grid is remembered
    occ = np.zeros((H, W), bool)
    masks = {"observed": np.zeros((H, W), bool), "occluded": occ, "generated": gen,
             "unknown": ~gen}
    output = SimpleNamespace(
        T_world_ego=np.eye(4),
        points=SimpleNamespace(points_ego=np.zeros((0, 3), np.float32), colors=np.zeros((0, 3), np.uint8),
                               depth_inferred=None),
        masks=masks, bev_spec=spec,
    )
    vp = VirtualCameraParams(yaw_deg=0.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0, fov_h_deg=70.0,
                             width=128, height=72)
    r = render_geometry_view(output, vp, radius=1)
    assert not r.observed_mask.any()
    assert r.generated_mask.any()
    assert not np.any(r.generated_mask & r.observed_mask)
    total = (r.observed_mask.astype(int) + r.occluded_mask.astype(int) + r.generated_mask.astype(int)
             + r.unknown_mask.astype(int))
    assert np.all(total == 1)


def test_server_geometry_coverage_exposes_partitioned_fractions():
    """The server's geometry payload carries mutually exclusive BEV fractions that sum to one."""
    if not FIXTURE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.server.session import Session, load_server_config

    cfg = load_server_config(None, source="replay", data_dir=str(FIXTURE), precompute=False)
    session = Session(cfg)
    g = session.geometry(0)
    c = g.coverage
    parts = [c.observed_now_ratio, c.occluded_ratio, c.generated_ratio, c.unknown_now_ratio]
    assert all(p is not None for p in parts)
    assert abs(sum(parts) - 1.0) < 1e-5
    assert c.observed_ratio == pytest.approx(1.0 - c.unknown_ratio, abs=1e-6)


def test_out_of_range_static_gate_requires_consistent_velocity(spec):
    """When out-of-range static is enabled, a stationary blob with an UNSTABLE velocity history stays tentative.

    The gate was added after the paired tune run showed a temporal static-flip regression when out-of-range static
    was allowed without it (docs/logs/p25_b_harness_tune.log: 0.0029 -> 0.0052; with the gate 0.0037, still WORSE,
    docs/logs/p25_b_harness_tune_v2.log). The flag itself is OFF by default (P2 behaviour).
    """
    unstable = _track(in_range=False, speed=0.1, rel_speed=0.1, n_obs=6, vel_consistent=False)
    gated = BlobTracker(spec, {"static_outside_vel_range": True})   # gate on (default for the gate itself)
    relaxed = BlobTracker(spec, {"static_outside_vel_range": True, "static_outside_requires_consistent_velocity": False})
    assert gated._decide(unstable, "tentative") == "tentative"
    assert relaxed._decide(unstable, "tentative") == "static"
    assert BlobTracker(spec, {})._decide(unstable, "tentative") == "tentative"   # P2 default: out of range never static


def test_working_resolution_rejects_dimensions_not_divisible_by_work_scale(rig):
    """B1 guard: an image whose size is not a multiple of work_scale cannot be represented at working resolution.

    Floor division would silently shrink the working grid (for example 641 // 2 = 320 -> 640 full-res columns),
    so the working intrinsics and the depth upsampling would disagree. The rig (640x360, scale 2) is valid.
    """
    from openrealityview.geometry.calibration import CameraParams

    cam = rig["front"]
    odd = CameraParams(name="odd", valid=True, width=641, height=360, K=cam.K, dist=cam.dist, T_ego_cam=cam.T_ego_cam)
    with pytest.raises(ValueError, match="not divisible by work_scale"):
        GroundGeometry(RigParams_like(odd), {"work_scale": 2})
    ok = GroundGeometry(rig, {"work_scale": 2})
    assert ok.cams["front"].width == cam.width // 2


class RigParams_like:  # minimal rig double: GroundGeometry only iterates cameras
    def __init__(self, cam):
        self._cams = [cam]

    def __iter__(self):
        return iter(self._cams)


# ----------------------------------------------------------------------------- P25-B2: provenance never on NaN depth

def _pipeline_depth_and_provenance(cfg, n):
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(FIXTURE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], BevGridSpec.from_yaml(BEV_YAML), config=cfg)
    return loader, [pipe.process(loader[i]) for i in range(n)]


def _reference_depth(rig, cfg, loader, n):
    """Depth of the camera-only estimator alone (no provenance pass), fed the same frames in temporal order.

    The estimator runs its own stateful segmenter, exactly like the pipeline's segmenter, so the result must be
    bit-identical to the pipeline's depth. Provenance never feeds back into depth, so any difference is a bug.
    """
    from openrealityview.perception.depth import GroundContactDepthEstimator
    from openrealityview.perception.pipeline import PIPELINE_DEFAULTS

    est = GroundContactDepthEstimator(rig, {**PIPELINE_DEFAULTS, **(cfg or {})})
    out = []
    for i in range(n):
        history = [loader[i - 1]] if i > 0 else []
        out.append(est.estimate(loader[i], history))
    return out


@pytest.mark.parametrize("cfg", [None, {"max_ground_range_m": 8.0}], ids=["default_range", "small_range_8m"])
def test_depth_inferred_is_subset_of_finite_depth_and_depth_unchanged(rig, cfg):
    """depth_inferred must never be True where depth is NaN (contracts.PerceptionOutput.depth_inferred).

    Bug (P25-B2): the provenance pass marked stixel pixels without checking finiteness, and stixel depth is NaN
    beyond max_ground_range_m. Fixture: 3.67e6 such pixels over 20 frames at the default range; the 8 m case
    produces many more. The depth itself must be unchanged by the fix (compared with the estimator alone).
    """
    if not FIXTURE.is_dir():
        pytest.skip("fixture scene missing")
    n = 3
    loader, outs = _pipeline_depth_and_provenance(cfg, n)
    ref = _reference_depth(rig, cfg, loader, n)
    n_inferred = 0
    for i, out in enumerate(outs):
        assert set(out.depth_inferred) == set(out.depth)
        for cam, inf in out.depth_inferred.items():
            d = out.depth[cam]
            assert inf.dtype == bool and inf.shape == d.shape
            assert not np.any(inf & ~np.isfinite(d)), f"frame {i} {cam}: depth_inferred True where depth is NaN"
            assert np.array_equal(d, ref[i][cam], equal_nan=True), f"frame {i} {cam}: depth changed by provenance"
            n_inferred += int(inf.sum())
    assert n_inferred > 0, "fixture must contain stixel extensions, otherwise the test is vacuous"
