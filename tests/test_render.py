"""AC07: the geometry view changes with the virtual camera, projects known points correctly, respects
z-buffer occlusion, marks holes as unknown, and its latency is measured.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from openrealityview.geometry import BevGridSpec
from openrealityview.geometry.frames import invert, make_T, transform_points
from openrealityview.geometry.projection import project
from openrealityview.perception.contracts import CONTRACT_VERSION, PerceptionOutput, PointCloud
from openrealityview.rendering.geometry_view import HOLE_COLOR_A, HOLE_COLOR_B, render_geometry_view
from openrealityview.rendering.virtual_camera import VirtualCameraParams, virtual_camera_from_params

REPO = Path(__file__).resolve().parents[1]
FIXTURE_SCENE = REPO / "examples" / "fixture" / "scenes" / "scene_0000"
SPEC = BevGridSpec.from_yaml(REPO / "configs" / "bev.yaml")


def _output(points_ego, colors, T_world_ego=None) -> PerceptionOutput:
    pts = np.asarray(points_ego, dtype=np.float32).reshape(-1, 3)
    n = pts.shape[0]
    cols = np.asarray(colors, dtype=np.uint8).reshape(n, 3)
    H, W = SPEC.shape
    bev = {
        "drivable": np.zeros((H, W), np.float32),
        "static_occupancy": np.zeros((H, W), np.float32),
        "dynamic_occupancy": np.zeros((H, W), np.float32),
        "visibility": np.zeros((H, W), bool),
        "confidence": np.zeros((H, W), np.float32),
        "age_ms": np.full((H, W), np.inf, np.float32),
        "source_cameras": np.zeros((H, W), np.uint8),
        "unknown": np.ones((H, W), bool),
    }
    return PerceptionOutput(
        contract_version=CONTRACT_VERSION,
        mode="CAMERA_GEOMETRY",
        frame_id=0,
        sim_time_s=0.0,
        T_world_ego=np.eye(4) if T_world_ego is None else np.asarray(T_world_ego, float),
        camera_names=["front"],
        bev=bev,
        tracks=[],
        points=PointCloud(points_ego=pts, colors=cols, camera_index=np.zeros(n, np.uint8),
                          confidence=np.ones(n, np.float32), kind=np.zeros(n, np.uint8)),
        depth={},
        depth_source="test",
        timings_ms={},
        notes=[],
    )


def _virtual_to_ego(params: VirtualCameraParams, T_world_ego):
    """Return (T_ego_virtual, K): virtual optical -> ego, and the intrinsics."""
    T_wv, K = virtual_camera_from_params(params, T_world_ego)
    return invert(T_world_ego) @ T_wv, K


def test_virtual_camera_params_validation_and_pose_changes():
    T = make_T(np.eye(3), [5.0, 0.0, 0.0])
    a, Ka = virtual_camera_from_params(VirtualCameraParams(), T)
    b, _ = virtual_camera_from_params(VirtualCameraParams(yaw_deg=90.0), T)
    c, _ = virtual_camera_from_params(VirtualCameraParams(height_m=9.0, pitch_deg=50.0), T)
    assert a.shape == (4, 4) and Ka.shape == (3, 3)
    assert not np.allclose(a, b) and not np.allclose(a, c)
    # optical axis of the virtual camera points forward from its position (+z optical -> world)
    assert np.allclose(np.linalg.norm(a[:3, 2]), 1.0)
    with pytest.raises(ValueError):
        VirtualCameraParams(pitch_deg=90.0)
    with pytest.raises(ValueError):
        VirtualCameraParams(fov_h_deg=0.0)


def test_known_point_projects_to_the_expected_pixel():
    T_we = make_T(np.eye(3), [3.0, -1.0, 0.0])
    params = VirtualCameraParams(yaw_deg=0.0, pitch_deg=float(np.degrees(np.arctan2(8.0, 10.0))),
                                 height_m=8.0, follow_distance_m=10.0)
    P_ego = np.array([[8.0, 2.0, 1.2]])
    T_ev, K = _virtual_to_ego(params, T_we)
    p_v = transform_points(invert(T_ev), P_ego)
    proj = project(p_v, K, image_size=(params.width, params.height))
    assert proj.valid[0], "test point must be inside the virtual image"
    u, v = proj.uv[0]
    out = _output(P_ego, [[255, 0, 0]], T_world_ego=T_we)
    res = render_geometry_view(out, params, radius=0)
    ys, xs = np.nonzero(res.hit_mask)
    assert len(xs) == 1
    assert abs(xs[0] - u) <= 1.0 and abs(ys[0] - v) <= 1.0, ((xs[0], ys[0]), (u, v))
    assert tuple(res.rgb[ys[0], xs[0]]) == (255, 0, 0)
    assert np.isclose(res.depth[ys[0], xs[0]], p_v[0, 2], atol=1e-3)


def test_z_buffer_occlusion_keeps_the_nearest_point_on_a_ray():
    T_we = np.eye(4)
    params = VirtualCameraParams(yaw_deg=0.0, pitch_deg=float(np.degrees(np.arctan2(7.0, 12.0))),
                                 height_m=7.0, follow_distance_m=12.0)
    T_ev, K = _virtual_to_ego(params, T_we)
    # the virtual camera looks at the ego origin; put two points on the same ray from the camera centre
    centre = T_ev[:3, 3].copy()
    target = np.array([0.0, 0.0, 0.0])
    d = (target - centre) / np.linalg.norm(target - centre)
    near = centre + 9.0 * d
    far = centre + 14.0 * d
    out = _output(np.vstack([far, near]), [[0, 255, 0], [255, 0, 0]], T_world_ego=T_we)
    res = render_geometry_view(out, params, radius=0)
    pr = project(transform_points(invert(T_ev), target[None]), K, image_size=(params.width, params.height))
    assert pr.valid[0], "target must be inside the virtual image"
    u, v = int(round(pr.uv[0, 0])), int(round(pr.uv[0, 1]))
    assert res.hit_mask[v, u]
    assert tuple(res.rgb[v, u]) == (255, 0, 0), res.rgb[v, u]
    assert np.isclose(res.depth[v, u], 9.0, atol=1e-2)


def test_holes_are_marked_unknown_not_empty():
    T_we = np.eye(4)
    params = VirtualCameraParams()
    pts = np.array([[6.0, 0.0, 0.5]])
    out = _output(pts, [[10, 200, 10]], T_world_ego=T_we)
    res = render_geometry_view(out, params, radius=0)
    holes = ~res.hit_mask
    assert holes.sum() > 0.9 * res.hit_mask.size
    assert np.all(np.isnan(res.depth[holes]))
    assert np.all(np.isfinite(res.depth[res.hit_mask]))
    hole_rgb = res.rgb[holes]
    allowed = {tuple(HOLE_COLOR_A), tuple(HOLE_COLOR_B)}
    assert set(map(tuple, np.unique(hole_rgb, axis=0))) <= allowed
    assert res.coverage_ratio == pytest.approx(res.hit_mask.mean())


def test_different_virtual_viewpoints_give_different_images_on_real_output():
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(FIXTURE_SCENE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], SPEC)
    out = None
    for i in range(3):
        out = pipe.process(loader[i])
    views = [
        VirtualCameraParams(),
        VirtualCameraParams(yaw_deg=60.0, pitch_deg=50.0, height_m=9.0, follow_distance_m=18.0),
        VirtualCameraParams(yaw_deg=-120.0, pitch_deg=25.0, height_m=5.0, follow_distance_m=8.0),
    ]
    imgs = [render_geometry_view(out, v, radius=1) for v in views]
    for i in range(len(imgs)):
        for j in range(i + 1, len(imgs)):
            diff = np.abs(imgs[i].rgb.astype(float) - imgs[j].rgb.astype(float)).mean()
            assert diff > 5.0, (i, j, diff)
    assert all(r.label == "CAMERA_GEOMETRY" for r in imgs)
    assert all(0.0 < r.coverage_ratio < 1.0 for r in imgs)


def test_render_latency_is_measured_on_real_output():
    if not FIXTURE_SCENE.is_dir():
        pytest.skip("fixture scene missing")
    from openrealityview.datasets.replay import ReplayInferenceLoader
    from openrealityview.perception.pipeline import CameraGeometryPipeline

    loader = ReplayInferenceLoader(FIXTURE_SCENE)
    pipe = CameraGeometryPipeline.from_frame_rig(loader[0], SPEC)
    out = pipe.process(loader[0])
    lat = []
    rng = np.random.default_rng(3)
    for k in range(12):
        params = VirtualCameraParams(yaw_deg=float(rng.uniform(-180, 180)), pitch_deg=float(rng.uniform(20, 60)),
                                     height_m=float(rng.uniform(5, 9)), follow_distance_m=float(rng.uniform(6, 25)))
        t0 = time.perf_counter()
        res = render_geometry_view(out, params, radius=1)
        lat.append((time.perf_counter() - t0) * 1000.0)
        assert res.latency_ms > 0
    p50, p95 = np.percentile(lat, 50), np.percentile(lat, 95)
    print(f"\nRENDER_LATENCY_MS p50={p50:.1f} p95={p95:.1f} (n={len(lat)}, {out.points.points_ego.shape[0]} points, 512x288)")
    assert np.isfinite(p95) and p95 < 2000.0
