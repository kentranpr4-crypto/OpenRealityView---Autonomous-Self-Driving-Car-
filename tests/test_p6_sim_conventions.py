"""P6 sim conventions: rig scaling, FOV/intrinsics, ego<->vehicle<->camera transforms. Pure numpy (no MetaDrive)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from openrealityview.datasets.schema import RigCalibration, rig_calibration_from_params
from openrealityview.geometry.frames import check_se3, rotation_from_ypr
from openrealityview.geometry.projection import K_from_fov
from openrealityview.sim.conventions import (
    M_EGO_FROM_VEHICLE,
    P_PANDA_FROM_OPTICAL,
    T_PANDA_FROM_OPTICAL,
    T_from_panda_rows,
    T_vehicle_camera_node,
    T_vehicle_ego,
    T_world_ego_from_vehicle,
    ego_planar_pose,
    ego_twist,
    orthonormal_rotation,
    panda_rows_from_T,
    project_pinhole,
    vfov_for_hfov,
)
from openrealityview.sim.rig_config import load_p6_rig

REPO = Path(__file__).resolve().parents[1]


def _panda_yaw_matrix(H_deg: float) -> np.ndarray:
    """Rotation of a Panda node with heading H (about +Z, positive = counter-clockwise from above)."""
    return rotation_from_ypr(math.radians(H_deg), 0.0, 0.0)


def test_panda_optical_mapping_matches_camera_axes():
    # optical forward (+Z) is Panda +Y (view direction); optical right (+X) is Panda +X; optical down (+Y) is Panda -Z
    assert np.allclose(P_PANDA_FROM_OPTICAL @ [0, 0, 1], [0, 1, 0])
    assert np.allclose(P_PANDA_FROM_OPTICAL @ [1, 0, 0], [1, 0, 0])
    assert np.allclose(P_PANDA_FROM_OPTICAL @ [0, 1, 0], [0, 0, -1])
    assert abs(np.linalg.det(P_PANDA_FROM_OPTICAL) - 1.0) < 1e-12


def test_ego_from_vehicle_is_proper_and_maps_forward_to_x():
    assert abs(np.linalg.det(M_EGO_FROM_VEHICLE) - 1.0) < 1e-12
    # vehicle forward (Panda +Y) is ego +X; vehicle right (+X) is ego -Y (left is +Y)
    assert np.allclose(M_EGO_FROM_VEHICLE @ [0, 1, 0], [1, 0, 0])
    assert np.allclose(M_EGO_FROM_VEHICLE @ [1, 0, 0], [0, -1, 0])


def test_ego_origin_is_rear_axle_ground_point():
    rw, drop = 1.4166, 0.5372
    T = T_vehicle_ego(rw, drop)
    check_se3(T)
    # ego origin in vehicle-local coordinates: behind the vehicle origin by the rear wheelbase, below by drop
    assert np.allclose(T[:3, 3], [0.0, -rw, -drop])
    # the inverse (vehicle -> ego) sends the vehicle origin to ahead of the ego origin by rw
    inv = np.linalg.inv(T)
    assert np.allclose((inv @ [0, 0, 0, 1])[:3], [rw, 0.0, drop])


def test_vehicle_heading_convention_matches_metadrive_heading_theta():
    # MetaDrive: heading_theta = panda H + 90 deg, and forward = (cos heading_theta, sin heading_theta).
    theta = math.radians(37.0)
    H = math.degrees(theta) - 90.0
    T_world_vehicle = np.eye(4)
    T_world_vehicle[:3, :3] = _panda_yaw_matrix(H)
    T_world_vehicle[:3, 3] = [5.0, -2.0, 0.6]
    T_we = T_world_ego_from_vehicle(T_world_vehicle, T_vehicle_ego(1.4166, 0.5372))
    fwd = T_we[:2, 0]
    left = T_we[:2, 1]
    assert np.allclose(fwd, [math.cos(theta), math.sin(theta)], atol=1e-9)
    assert np.allclose(left, [-math.sin(theta), math.cos(theta)], atol=1e-9)
    x, y, yaw = ego_planar_pose(T_we)
    assert abs(yaw - theta) < 1e-9
    # the rear-axle ground point is 1.4166 m behind the vehicle origin
    assert np.allclose([x, y], np.array([5.0, -2.0]) - 1.4166 * np.array([math.cos(theta), math.sin(theta)]), atol=1e-9)


def test_world_ego_is_orthonormal_even_from_float32_input():
    rng = np.random.default_rng(0)
    T = np.eye(4)
    T[:3, :3] = _panda_yaw_matrix(12.0) + rng.normal(0, 1e-4, (3, 3))  # float32-level noise
    T[:3, 3] = [1.0, 2.0, 0.3]
    out = T_world_ego_from_vehicle(T, T_vehicle_ego(1.4, 0.54))
    check_se3(out)  # raises if not a proper rotation within 1e-6
    assert abs(np.linalg.det(out[:3, :3]) - 1.0) < 1e-12


def test_orthonormal_rotation_fixes_reflection():
    R = np.diag([1.0, 1.0, -1.0])
    Q = orthonormal_rotation(R)
    assert abs(np.linalg.det(Q) - 1.0) < 1e-12


def test_panda_row_matrix_round_trip():
    T = np.eye(4)
    T[:3, :3] = rotation_from_ypr(0.3, -0.2, 0.1)
    T[:3, 3] = [1.0, -2.0, 3.0]
    rows = panda_rows_from_T(T)
    back = T_from_panda_rows(np.array(rows).reshape(4, 4))
    assert np.allclose(back, T)
    # Panda row-vector convention: translation lives in the last row of the flattened matrix
    assert np.allclose(np.array(rows).reshape(4, 4)[3, :3], [1.0, -2.0, 3.0])


def test_camera_node_round_trip_to_optical_axis():
    rig = load_p6_rig()
    T_ve = T_vehicle_ego(1.4166, 0.5372)
    p_opt = np.array([0.3, -0.2, 5.0, 1.0])  # a point in the optical frame of each camera
    for name, cam in rig.cameras.items():
        T_node = T_vehicle_camera_node(T_ve, cam.T_ego_cam)  # camera-node-local -> vehicle-local
        q_node = T_PANDA_FROM_OPTICAL @ p_opt  # the same point in the Panda camera-node frame
        # optical +Z (forward) becomes Panda +Y (view direction)
        assert np.allclose((T_PANDA_FROM_OPTICAL @ [0, 0, 5, 1])[:3], [0, 5, 0], atol=1e-12), name
        # round trip: node -> vehicle equals ego -> vehicle applied to the ego point
        p_ego = cam.T_ego_cam @ p_opt
        assert np.allclose(T_node @ q_node, T_ve @ p_ego, atol=1e-9), name


def test_vfov_gives_square_pixels():
    for hfov in (80.0, 90.0, 100.0):
        W, H = 256, 144
        vfov = vfov_for_hfov(hfov, W, H)
        fx = (W / 2) / math.tan(math.radians(hfov) / 2)
        fy = (H / 2) / math.tan(math.radians(vfov) / 2)
        assert abs(fx - fy) < 1e-9
    # full-size 640x360 case gives the same vertical FOV (scale invariant)
    assert abs(vfov_for_hfov(80.0, 256, 144) - vfov_for_hfov(80.0, 640, 360)) < 1e-9


def test_scaled_rig_has_256x144_intrinsics_from_the_yaml():
    rig = load_p6_rig()
    for name, cam in rig.cameras.items():
        assert (cam.width, cam.height) == (256, 144)
        K = K_from_fov(256, 144, cam.fov_h_deg)
        assert np.allclose(cam.K, K), name
        assert cam.cx == pytest.approx(127.5) and cam.cy == pytest.approx(71.5)
        assert cam.fx == pytest.approx(cam.fy)
    # extrinsics are unchanged by the scale: compare with the full-size rig
    full = load_p6_rig(width=640, height=360)
    for name in rig.cameras:
        assert np.allclose(rig.cameras[name].T_ego_cam, full.cameras[name].T_ego_cam)
    assert rig.cameras["front"].fov_h_deg == pytest.approx(80.0)


def test_rig_calibration_round_trip_validates():
    rig = load_p6_rig()
    cal = rig_calibration_from_params(rig)
    assert isinstance(cal, RigCalibration)
    assert set(cal.cameras) == {"front", "front_left", "front_right", "rear", "rear_left", "rear_right"}
    dumped = cal.model_dump_json()
    RigCalibration.model_validate_json(dumped)


def test_project_pinhole_centre_and_offset():
    K = K_from_fov(256, 144, 80.0)
    uv, z = project_pinhole(K, np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 10.0]]))
    assert np.allclose(uv[0], [127.5, 71.5])
    assert z[0] == pytest.approx(10.0)
    assert uv[1, 0] == pytest.approx(127.5 + K[0, 0] * 0.1)


def test_ego_twist_yaw_rate_and_speed_frame():
    theta = math.radians(30.0)
    T = np.eye(4)
    T[:3, :3] = rotation_from_ypr(theta, 0.0, 0.0)
    v_world = np.array([10.0 * math.cos(theta), 10.0 * math.sin(theta), 0.0])
    v_ego, yaw_rate = ego_twist(T, v_world, [0.0, 0.0, 0.25])
    assert np.allclose(v_ego, [10.0, 0.0, 0.0], atol=1e-9)
    assert yaw_rate == pytest.approx(0.25)


def test_ego_planar_speed_is_the_norm_of_the_ego_frame_vx_vy():
    from openrealityview.sim.conventions import ego_planar_speed

    assert ego_planar_speed([3.0, 4.0, 0.0]) == pytest.approx(5.0)
    # the vertical component (chassis bounce) does not count; the 3-D norm would be sqrt(3^2 + 4^2 + 0.2^2)
    assert ego_planar_speed([3.0, 4.0, 0.2]) == pytest.approx(5.0)
    assert ego_planar_speed([0.0, 0.0, 0.2]) == pytest.approx(0.0)
    assert ego_planar_speed([-2.0, 0.0, 0.0]) == pytest.approx(2.0)  # reversing still has a positive speed
