"""Projection, the camera->virtual chain, IPM, ego-motion warp and z-buffer numeric tests.

Note: the work package listed five test files. IPM, warp and z-buffer tests live here in
clearly named sections so that the foundation keeps the agreed file set; they can be split
into test_ipm.py / test_warp.py / test_zbuffer.py later without changing any assertion.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from openrealityview.geometry import (
    T_BODY_OPTICAL,
    BevGridSpec,
    compose,
    K_from_fov,
    bev_coverage,
    chain_pixels_to_virtual,
    chase_camera_pose,
    camera_pixels_to_frame,
    frame_points_to_pixels,
    ground_points_from_pixels,
    invert,
    ipm_sample_image,
    make_K,
    pixel_grid,
    pose_from_ypr,
    project,
    project_distorted,
    relative_ego_transform,
    splat_points,
    transform_points,
    undistort_pixels,
    unproject,
    unproject_depth_map,
    warp_bev,
)

VIRTUAL_SIZE = (512, 288)


def _camera_world_pose(rig_cam, T_world_ego):
    return T_world_ego @ rig_cam.T_ego_cam


def _random_pixels_inside(rng, cam, n, margin=20):
    u = rng.uniform(margin, cam.width - margin, n)
    v = rng.uniform(margin, cam.height - margin, n)
    return np.column_stack([u, v])


# ---------------------------------------------------------------------------
# Pinhole basics
# ---------------------------------------------------------------------------


def test_k_from_fov_and_pixel_grid():
    K = K_from_fov(640, 360, 90.0)
    assert np.isclose(K[0, 0], 320.0) and np.isclose(K[1, 1], 320.0)
    assert np.isclose(K[0, 2], 319.5) and np.isclose(K[1, 2], 179.5)
    grid = pixel_grid(640, 360)
    assert grid.shape == (360, 640, 2)
    assert np.allclose(grid[0, 0], [0, 0]) and np.allclose(grid[-1, -1], [639, 359])
    with pytest.raises(ValueError):
        K_from_fov(640, 360, 200.0)


def test_unproject_project_round_trip_landmarks_all_cameras(rig, rng):
    """Synthetic 3D landmarks: project, unproject with the known depth, re-project. Error < 1e-6 px and m."""
    for cam in rig:
        uv = _random_pixels_inside(rng, cam, 200)
        depth = rng.uniform(1.0, 40.0, 200)
        pts = unproject(uv, depth, cam.K)
        proj = project(pts, cam.K, image_size=cam.image_size)
        assert proj.valid.all(), cam.name
        np.testing.assert_allclose(proj.depth, depth, atol=1e-9)  # depth round trip
        np.testing.assert_allclose(proj.uv, uv, atol=1e-6)  # reprojection error in px
        # Re-lift using only the projected pixel and its depth must give back the same 3D point.
        np.testing.assert_allclose(unproject(proj.uv, proj.depth, cam.K), pts, atol=1e-9)


def test_front_camera_sees_point_ahead_and_rejects_point_behind(rig):
    cam = rig["front"]
    ahead = np.array([[10.0, 0.0, 0.0]])  # ego frame, 10 m ahead on the ground
    behind = np.array([[-5.0, 0.0, 0.0]])
    p_ahead = frame_points_to_pixels(ahead, cam.T_ego_cam, cam.K, image_size=cam.image_size)
    p_behind = frame_points_to_pixels(behind, cam.T_ego_cam, cam.K, image_size=cam.image_size)
    assert p_ahead.valid[0] and p_ahead.depth[0] > 0
    assert not p_behind.valid[0] and p_behind.depth[0] < 0
    assert np.isnan(p_behind.uv[0]).all()
    # ahead point is below the optical centre row (ground seen by a pitched-down camera)
    assert p_ahead.uv[0, 1] > cam.cy


def test_left_camera_sees_points_with_positive_y(rig):
    cam = rig["front_left"]  # mount yaw +55 deg (left of forward)
    cam_xy = cam.position_ego
    # ground point 10 m straight to the left of the camera (ego +Y), still inside the FOV
    target = cam_xy + np.array([0.0, 10.0, -cam_xy[2]])
    p = frame_points_to_pixels(target[None, :], cam.T_ego_cam, cam.K, image_size=cam.image_size)
    assert p.valid[0], "left-side ground point must be visible to the left camera"
    assert target[1] > cam_xy[1]  # the point is on the +Y (left) side
    # a point 10 m to the RIGHT of the camera (-Y) is outside its horizontal FOV
    right = cam_xy + np.array([0.0, -10.0, -cam_xy[2]])
    pr = frame_points_to_pixels(right[None, :], cam.T_ego_cam, cam.K, image_size=cam.image_size)
    assert not pr.valid[0]


def test_rear_camera_sees_negative_x(rig):
    cam = rig["rear"]  # mount yaw 180 deg
    behind_ego = np.array([[-10.0, 0.0, 0.0]])
    ahead_ego = np.array([[10.0, 0.0, 0.0]])
    pb = frame_points_to_pixels(behind_ego, cam.T_ego_cam, cam.K, image_size=cam.image_size)
    pa = frame_points_to_pixels(ahead_ego, cam.T_ego_cam, cam.K, image_size=cam.image_size)
    assert pb.valid[0] and pb.depth[0] > 0
    assert not pa.valid[0]
    # optical axis of the rear camera points towards -X (and downward, pitch 8 deg)
    assert cam.optical_axis_ego[0] < 0.0 and cam.optical_axis_ego[2] < 0.0


def test_points_behind_camera_and_outside_image_are_invalid():
    K = make_K(400.0, 400.0, 319.5, 179.5)
    pts = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0], [0.0, 0.0, 0.0], [100.0, 0.0, 1.0]])
    p = project(pts, K, image_size=(640, 360))
    assert p.valid.tolist() == [True, False, False, False]
    assert np.isnan(p.uv[1]).all() and np.isnan(p.uv[2]).all()


def test_depth_map_unprojection_matches_point_unprojection(rig, rng):
    cam = rig["front"]
    depth = rng.uniform(2.0, 20.0, (36, 64)).astype(float)
    cloud = unproject_depth_map(depth, cam.K)
    assert cloud.shape == (36, 64, 3)
    np.testing.assert_allclose(cloud[..., 2], depth)
    uv = pixel_grid(64, 36).reshape(-1, 2)
    np.testing.assert_allclose(cloud.reshape(-1, 3), unproject(uv, depth.reshape(-1), cam.K), atol=1e-12)


def test_distorted_projection_is_consistent_with_undistortion(rng):
    K = make_K(420.0, 420.0, 319.5, 179.5)
    dist = np.array([-0.12, 0.02, 0.001, -0.0008, 0.0])
    pts = np.column_stack([rng.uniform(-3, 3, 100), rng.uniform(-2, 2, 100), rng.uniform(4, 30, 100)])
    ideal = project(pts, K)
    distorted = project_distorted(pts, K, dist)
    back = undistort_pixels(distorted.uv, K, dist)
    # cv2.undistortPoints inverts the distortion iteratively; residual ~1e-4 px observed, far below 1 px.
    np.testing.assert_allclose(back, ideal.uv, atol=1e-3)
    # zero distortion reproduces the ideal pinhole result exactly
    zero = project_distorted(pts, K, np.zeros(5))
    np.testing.assert_allclose(zero.uv, ideal.uv, atol=1e-9)


# ---------------------------------------------------------------------------
# Full chain: camera pixel -> ego -> world -> virtual -> pixel
# ---------------------------------------------------------------------------


def test_full_chain_is_consistent_within_one_pixel(rig, ego_pose, rng):
    """Landmarks lifted from every camera, moved to the virtual camera, compared with an explicit formula."""
    K_v = K_from_fov(*VIRTUAL_SIZE, 60.0)
    T_wv = chase_camera_pose(ego_pose, yaw_deg=30.0, pitch_deg=40.0, height_m=8.0, follow_distance_m=14.0)
    for cam in rig:
        uv = _random_pixels_inside(rng, cam, 150)
        depth = rng.uniform(3.0, 25.0, 150)
        T_wc = _camera_world_pose(cam, ego_pose)

        # Step by step through the documented chain.
        q_c = unproject(uv, depth, cam.K)  # q_c = z * inv(K) [u, v, 1]
        q_e = transform_points(cam.T_ego_cam, q_c)  # q_e = T_ego_cam q_c
        q_w = transform_points(ego_pose, q_e)  # q_w = T_world_ego q_e
        # Explicit virtual formula from the spec: q_v = R_vw (q_w - t_vw)
        R_vw = T_wv[:3, :3].T
        q_v = (q_w - T_wv[:3, 3]) @ R_vw.T
        uv_v_explicit = (K_v @ (q_v / q_v[:, 2:3]).T).T[:, :2]
        valid_explicit = q_v[:, 2] > 1e-6

        chain = chain_pixels_to_virtual(uv, depth, cam.K, cam.T_ego_cam, ego_pose, T_wv, K_v, VIRTUAL_SIZE)
        in_front = chain.depth > 0
        sel = valid_explicit & in_front
        assert sel.any()
        np.testing.assert_allclose(chain.uv[sel], uv_v_explicit[sel], atol=1e-6)
        # world points recovered from the camera pixels must project back into that camera
        back = frame_points_to_pixels(q_w, T_wc, cam.K, image_size=cam.image_size)
        np.testing.assert_allclose(back.uv, uv, atol=1e-6)
        np.testing.assert_allclose(camera_pixels_to_frame(uv, depth, cam.K, T_wc), q_w, atol=1e-9)


def test_chain_flags_points_behind_virtual_camera(rig, ego_pose):
    """A lifted point behind the virtual optical plane must get negative depth and be invalid."""
    cam = rig["rear"]  # looks towards -X, so its rays cross the area behind the ego
    K_v = K_from_fov(*VIRTUAL_SIZE, 60.0)
    T_wv = chase_camera_pose(ego_pose, yaw_deg=0.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0)
    uv = np.array([[cam.cx, cam.cy]])  # optical centre ray of the rear camera
    near = chain_pixels_to_virtual(uv, 5.0, cam.K, cam.T_ego_cam, ego_pose, T_wv, K_v, VIRTUAL_SIZE)
    far = chain_pixels_to_virtual(uv, 30.0, cam.K, cam.T_ego_cam, ego_pose, T_wv, K_v, VIRTUAL_SIZE)
    assert near.depth[0] > 0.0  # 5 m along the rear ray is still in front of the chase camera (12 m behind ego)
    assert far.depth[0] < 0.0  # 30 m along the rear ray is behind the chase camera's optical plane
    assert not far.valid[0]


def test_three_virtual_poses_give_different_projections(ego_pose):
    K_v = K_from_fov(*VIRTUAL_SIZE, 60.0)
    poses = [
        chase_camera_pose(ego_pose, yaw_deg=0.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0),
        chase_camera_pose(ego_pose, yaw_deg=90.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0),
        chase_camera_pose(ego_pose, yaw_deg=0.0, pitch_deg=60.0, height_m=5.0, follow_distance_m=8.0),
    ]
    # landmark ~5 m in front of the ego and 1.5 m high
    landmark_ego = np.array([[-4.0, 0.0, 0.0]])  # ground point 4 m behind the ego, inside all three views
    landmark_world = transform_points(ego_pose, landmark_ego)
    uvs = []
    for T in poses:
        p = project(transform_points(invert(T), landmark_world), K_v, image_size=VIRTUAL_SIZE)
        assert p.valid[0], "landmark must be visible in every chase pose"
        uvs.append(p.uv[0])
    uvs = np.array(uvs)
    for a, b in itertools.combinations(range(3), 2):
        assert np.linalg.norm(uvs[a] - uvs[b]) > 10.0, (a, b, uvs)


def test_virtual_view_changes_continuously_with_yaw(ego_pose):
    K_v = K_from_fov(*VIRTUAL_SIZE, 60.0)
    landmark_world = transform_points(ego_pose, np.array([[3.0, -2.0, 0.5]]))
    base = None
    shifts = []
    for yaw in np.arange(0.0, 46.0, 1.0):
        T = chase_camera_pose(ego_pose, yaw_deg=yaw, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0)
        p = project(transform_points(invert(T), landmark_world), K_v, image_size=VIRTUAL_SIZE)
        assert p.valid[0]
        if base is not None:
            shifts.append(np.linalg.norm(p.uv[0] - base))
        base = p.uv[0]
    shifts = np.array(shifts)
    assert shifts.max() < 25.0, "1 deg orbit step should not jump the image by more than ~25 px"
    assert shifts.min() > 0.0, "the view must actually change"


def test_chase_camera_centres_ego_horizontally_when_facing_it(ego_pose):
    K_v = K_from_fov(*VIRTUAL_SIZE, 60.0)
    T = chase_camera_pose(ego_pose, yaw_deg=0.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0)
    ego_origin_world = ego_pose[:3, 3]
    p = project(transform_points(invert(T), ego_origin_world), K_v, image_size=VIRTUAL_SIZE)
    assert p.valid[0]
    assert abs(p.uv[0, 0] - K_v[0, 2]) < 1e-6  # the ego origin lies on the vertical centre line


# ---------------------------------------------------------------------------
# Ground-plane IPM (FLAT_ROAD_ASSUMPTION)
# ---------------------------------------------------------------------------


def test_ground_points_reproject_within_one_pixel_for_all_cameras(rig, rng):
    for cam in rig:
        # Random points on the ground plane z=0 (ego frame) that are seen by this camera.
        ground = np.column_stack([rng.uniform(-30, 30, 4000), rng.uniform(-20, 20, 4000), np.zeros(4000)])
        pc = transform_points(invert(cam.T_ego_cam), ground)
        proj = project(pc, cam.K, image_size=cam.image_size)
        sel = proj.valid & (proj.depth > 2.0) & (proj.depth < 50.0)
        assert sel.sum() > 50, cam.name
        uv = proj.uv[sel][:200]
        hits = ground_points_from_pixels(uv, cam.K, cam.T_ego_cam, max_range_m=200.0)
        assert hits.valid.all(), cam.name
        np.testing.assert_allclose(hits.points[:, 2], 0.0, atol=1e-9)
        np.testing.assert_allclose(hits.points, ground[sel][:200], atol=1e-6)
        re = project(transform_points(invert(cam.T_ego_cam), hits.points), cam.K, image_size=cam.image_size)
        assert np.max(np.abs(re.uv - uv)) < 1.0, cam.name


def test_rays_above_horizon_are_invalid():
    # Level camera at 1.5 m height: rays above the image centre row point upward and must be invalid.
    K = make_K(400.0, 400.0, 319.5, 179.5)
    T = compose(pose_from_ypr([0.0, 0.0, 1.5], 0.0, 0.0, 0.0), T_BODY_OPTICAL)  # level camera, optical z = +X
    uv = np.array([[319.5, 0.0], [319.5, 179.5], [319.5, 359.0], [319.5, 179.5 - 5.0]])
    hits = ground_points_from_pixels(uv, K, T)
    assert hits.valid.tolist() == [False, False, True, False]
    # the top row (above centre) is exactly the case that must NOT hit the ground
    assert np.isnan(hits.points[0]).all()
    assert hits.valid[2] and np.isclose(hits.points[2, 0], 1.5 * 400.0 / (359.0 - 179.5), atol=1e-9)


def test_ground_range_limits_are_enforced():
    K = make_K(400.0, 400.0, 319.5, 179.5)
    T = compose(pose_from_ypr([0.0, 0.0, 1.5], 0.0, math.radians(2.0), 0.0), T_BODY_OPTICAL)  # 2 deg nose down
    uv = np.array([[319.5, 350.0]])
    near = ground_points_from_pixels(uv, K, T, max_range_m=3.0)  # hit is ~3.5 m away
    far = ground_points_from_pixels(uv, K, T, max_range_m=500.0)
    assert not near.valid[0] and far.valid[0]


def test_bev_coverage_is_directional_and_leaves_a_meaningful_unknown_region(rig, bev_spec):
    cov = bev_coverage(bev_spec, rig)
    assert cov.count.shape == bev_spec.shape
    # Cell at 10 m ahead on the ground (ego frame) is seen by front-ish cameras.
    r, c, inside = bev_spec.metric_to_index(np.array([10.0]), np.array([0.0]))
    assert inside[0] and cov.mask[r[0], c[0]]
    assert cov.per_camera["front"][r[0], c[0]]
    # Cell 10 m behind is seen by the rear camera but not the front.
    r, c, _ = bev_spec.metric_to_index(np.array([-10.0]), np.array([0.0]))
    assert cov.per_camera["rear"][r[0], c[0]]
    assert not cov.per_camera["front"][r[0], c[0]]
    # Ego footprint and the region right under the vehicle are not observed (no ground in the view).
    r, c, _ = bev_spec.metric_to_index(np.array([0.0]), np.array([0.0]))
    assert not cov.mask[r[0], c[0]]
    # Regression bound on coverage inside a 15 m radius (measured 0.927 with configs/cameras_6.yaml).
    centers = bev_spec.centers()
    radius = np.hypot(centers[..., 0], centers[..., 1])
    near = radius <= 15.0
    frac = cov.mask[near].mean()
    assert frac >= 0.9, frac
    # The unknown mask must be non-trivial: some cells are unknown even inside the grid.
    assert (~cov.mask).sum() > 0


def test_ipm_sample_image_copies_pixel_colour_and_matches_coverage(rig, bev_spec):
    cam = rig["front"]
    image = np.full((cam.height, cam.width, 3), 173, dtype=np.uint8)
    bev_rgb, valid = ipm_sample_image(image, bev_spec, cam)
    assert bev_rgb.shape == bev_spec.shape + (3,) and bev_rgb.dtype == np.uint8
    assert valid.sum() > 0
    assert np.all(bev_rgb[valid] == 173) and np.all(bev_rgb[~valid] == 0)
    cov = bev_coverage(bev_spec, [cam])
    np.testing.assert_array_equal(valid, cov.per_camera["front"])


# ---------------------------------------------------------------------------
# BEV grid convention and ego-motion compensation (warp)
# ---------------------------------------------------------------------------


def test_bev_default_grid_shape_and_convention(bev_spec):
    assert bev_spec.shape == (240, 160)  # 60 m / 0.25 by 40 m / 0.25
    x0, y0 = bev_spec.cell_center(0, 0)
    assert x0 > 29.0 and y0 > 19.0  # row 0 = front edge, col 0 = left (+Y) edge
    r, c, inside = bev_spec.metric_to_index(np.array([0.0]), np.array([0.0]))
    assert inside[0] and (r[0], c[0]) == (120, 80)
    rows, cols = np.meshgrid(np.arange(bev_spec.rows), np.arange(bev_spec.cols), indexing="ij")
    x, y = bev_spec.cell_center(rows, cols)
    rr, cc, ins = bev_spec.metric_to_index(x, y)
    assert ins.all() and np.array_equal(rr, rows) and np.array_equal(cc, cols)
    with pytest.raises(ValueError):
        BevGridSpec(x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, resolution=0.3)


def test_static_world_point_stays_put_under_ego_motion(bev_spec):
    """Translation AND rotation between two ego poses. A static landmark must not move in the world."""
    T_prev = pose_from_ypr([10.0, 5.0, 0.0], 0.3, 0.0, 0.0)
    T_now = pose_from_ypr([11.4, 5.9, 0.0], 0.5, 0.0, 0.0)  # moved ~1.5 m and turned 0.2 rad
    row0, col0 = 100, 90
    x_prev, y_prev = bev_spec.cell_center(row0, col0)
    W = transform_points(T_prev, np.array([float(x_prev), float(y_prev), 0.0]))  # static world point
    grid = np.zeros(bev_spec.shape)
    grid[row0, col0] = 1.0
    T_rel = relative_ego_transform(T_now, T_prev)
    out, ok = warp_bev(grid, bev_spec, T_rel, mode="nearest")
    hits = np.argwhere((out > 0.5) & ok)
    assert len(hits) == 1, "one marker must survive the warp (no duplicated ghost)"
    r, c = hits[0]
    cx, cy = bev_spec.cell_center(r, c)
    back_to_world = transform_points(T_now, np.array([float(cx), float(cy), 0.0]))
    # Nearest-cell sampling: the recovered cell centre is within half a cell diagonal of W.
    assert np.linalg.norm(back_to_world[:2] - W[:2]) <= bev_spec.resolution / math.sqrt(2) + 1e-9
    # And the cell agrees with the analytic ego-frame location of W within one cell.
    expected = transform_points(invert(T_now), W)
    er, ec, _ = bev_spec.metric_to_index(np.array([expected[0]]), np.array([expected[1]]))
    assert abs(r - er[0]) <= 1 and abs(c - ec[0]) <= 1


def test_pure_translation_shift_is_exact_in_cells(bev_spec):
    T_prev = np.eye(4)
    T_now = pose_from_ypr([1.0, -0.5, 0.0], 0.0, 0.0, 0.0)  # ego moved +1 m forward, +0.5 m left
    row0, col0 = 99, 90
    grid = np.zeros(bev_spec.shape)
    grid[row0, col0] = 1.0
    out, ok = warp_bev(grid, bev_spec, relative_ego_transform(T_now, T_prev))
    hits = np.argwhere((out > 0.5) & ok)
    assert hits.tolist() == [[row0 + 4, col0 - 2]]  # +1 m forward = 4 rows up, +0.5 m left = 2 cols left


def test_identity_motion_leaves_grid_unchanged(bev_spec, rng):
    grid = rng.uniform(0, 1, bev_spec.shape)
    out, ok = warp_bev(grid, bev_spec, np.eye(4))
    np.testing.assert_allclose(out, grid)
    assert ok.all()


def test_bilinear_constant_field_and_out_of_grid_unknown(bev_spec):
    grid = np.full(bev_spec.shape, 3.0)
    T_rel = relative_ego_transform(pose_from_ypr([0.3, 0.2, 0.0], 0.05, 0, 0), np.eye(4))
    out, ok = warp_bev(grid, bev_spec, T_rel, mode="bilinear")
    np.testing.assert_allclose(out[ok], 3.0, atol=1e-9)
    # a 150 m jump moves every cell outside the previous grid: everything becomes unknown
    far, ok_far = warp_bev(grid, bev_spec, relative_ego_transform(pose_from_ypr([150.0, 0, 0], 0, 0, 0), np.eye(4)))
    assert ok_far.sum() == 0 and np.all(far == 0.0)


def test_warp_preserves_integer_dtype_and_channels(bev_spec):
    img = np.zeros(bev_spec.shape + (3,), dtype=np.uint8)
    img[100, 80] = (255, 10, 0)
    T_rel = relative_ego_transform(pose_from_ypr([0.0, 0.0, 0.0], 0.0, 0, 0), np.eye(4))
    out, ok = warp_bev(img, bev_spec, T_rel)
    assert out.dtype == np.uint8 and out.shape == img.shape
    np.testing.assert_array_equal(out[100, 80], [255, 10, 0])


# ---------------------------------------------------------------------------
# Z-buffer splatting
# ---------------------------------------------------------------------------


def test_near_point_hides_far_point_regardless_of_input_order():
    K = make_K(400.0, 400.0, 319.5, 179.5)
    near = unproject([[200.0, 100.0]], 2.0, K)[0]
    far = unproject([[200.0, 100.0]], 9.0, K)[0]
    pts = np.stack([near, far])
    cols = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)  # red near, blue far
    ref = splat_points(pts, cols, K, 640, 360)
    assert ref.hit[100, 200] and np.isclose(ref.depth[100, 200], 2.0, atol=1e-5)
    np.testing.assert_array_equal(ref.rgb[100, 200], [255, 0, 0])
    for perm in itertools.permutations(range(2)):
        res = splat_points(pts[list(perm)], cols[list(perm)], K, 640, 360)
        np.testing.assert_array_equal(res.rgb, ref.rgb)
        np.testing.assert_array_equal(res.depth, ref.depth)
        np.testing.assert_array_equal(res.hit, ref.hit)


def test_holes_are_unknown_not_empty_space():
    K = make_K(400.0, 400.0, 319.5, 179.5)
    pts = unproject([[10.0, 10.0]], 5.0, K)
    res = splat_points(pts, np.array([[1, 2, 3]], np.uint8), K, 640, 360)
    assert res.hit.sum() == 1
    assert np.isinf(res.depth[~res.hit]).all()
    assert (res.rgb[~res.hit] == 0).all()


def test_splat_radius_fills_neighbouring_pixels_and_keeps_colours():
    K = make_K(400.0, 400.0, 319.5, 179.5)
    pts = unproject([[50.0, 50.0]], 4.0, K)
    res = splat_points(pts, np.array([[9, 8, 7]], np.uint8), K, 640, 360, radius=2)
    assert res.hit.sum() == 13  # disk of radius 2 in pixels (1 + 4 + 8 pixels)
    np.testing.assert_array_equal(res.rgb[50, 50], [9, 8, 7])
    np.testing.assert_array_equal(res.rgb[52, 50], [9, 8, 7])


def test_zbuffer_respects_image_bounds_and_positive_depth():
    K = make_K(400.0, 400.0, 319.5, 179.5)
    pts = np.array([[0.0, 0.0, -3.0], [1000.0, 0.0, 1.0], [0.0, 0.0, 3.0]])
    cols = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]], np.uint8)
    res = splat_points(pts, cols, K, 640, 360)
    assert res.hit.sum() == 1
    # principal point (319.5, 179.5) lies on a pixel boundary; round-half-up gives pixel (320, 180)
    np.testing.assert_array_equal(res.rgb[180, 320], [3, 3, 3])
