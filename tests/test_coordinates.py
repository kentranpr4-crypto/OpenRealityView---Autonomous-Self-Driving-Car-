"""Frame handedness, rotation conventions, and transform algebra."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openrealityview.geometry import (
    R_BODY_OPTICAL,
    T_BODY_OPTICAL,
    chase_camera_pose,
    check_se3,
    compose,
    invert,
    is_rotation,
    is_se3,
    look_at_pose,
    make_T,
    pose_from_ypr,
    rot_x,
    rot_y,
    rot_z,
    rotation_from_ypr,
    rotation_error,
    transform_points,
    ypr_from_rotation,
)

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


def _random_rotation(rng) -> np.ndarray:
    yaw, pitch, roll = rng.uniform(-math.pi, math.pi, 3)
    return rotation_from_ypr(yaw, pitch, roll)


def test_ego_frame_handedness_x_fwd_cross_y_left_is_z_up():
    # REP-103-like ego/world: X forward, Y left, Z up, right-handed.
    np.testing.assert_allclose(np.cross(X, Y), Z, atol=1e-15)


def test_optical_frame_handedness_x_right_cross_y_down_is_z_forward():
    # OpenCV optical: x right, y down, z forward. Right-handed as well.
    x_right, y_down, z_fwd = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    np.testing.assert_allclose(np.cross(x_right, y_down), z_fwd, atol=1e-15)


def test_body_optical_rotation_is_proper_and_maps_axes_correctly():
    assert np.isclose(np.linalg.det(R_BODY_OPTICAL), 1.0)
    assert is_rotation(R_BODY_OPTICAL)
    # optical forward (z) -> body +X (forward); optical right (x) -> body -Y; optical down (y) -> body -Z
    np.testing.assert_allclose(R_BODY_OPTICAL @ Z, X, atol=1e-15)
    np.testing.assert_allclose(R_BODY_OPTICAL @ X, -Y, atol=1e-15)
    np.testing.assert_allclose(R_BODY_OPTICAL @ Y, -Z, atol=1e-15)
    np.testing.assert_allclose(T_BODY_OPTICAL[:3, :3], R_BODY_OPTICAL)
    np.testing.assert_allclose(T_BODY_OPTICAL[:3, 3], 0.0)


def test_rotation_from_ypr_is_proper_rotation_for_random_angles(rng):
    for _ in range(50):
        R = _random_rotation(rng)
        assert rotation_error(R) < 1e-12
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_ypr_round_trip(rng):
    for _ in range(50):
        yaw, pitch, roll = rng.uniform(-1.2, 1.2, 3)  # avoid gimbal lock
        y2, p2, r2 = ypr_from_rotation(rotation_from_ypr(yaw, pitch, roll))
        assert np.allclose([y2, p2, r2], [yaw, pitch, roll], atol=1e-10)


def test_positive_yaw_turns_left_positive_pitch_nose_down_positive_roll_right_side_down():
    # yaw +90 deg: forward (+X) becomes left (+Y)
    np.testing.assert_allclose(rot_z(math.pi / 2) @ X, Y, atol=1e-12)
    # pitch +10 deg: forward tips DOWN (negative Z)
    assert (rot_y(math.radians(10)) @ X)[2] < 0.0
    # roll +10 deg: the right side (-Y) goes DOWN (negative Z)
    assert (rot_x(math.radians(10)) @ (-Y))[2] < 0.0


def test_rotation_from_ypr_matches_explicit_zyx_product():
    yaw, pitch, roll = 0.3, -0.2, 0.7
    expected = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)
    np.testing.assert_allclose(rotation_from_ypr(yaw, pitch, roll), expected, atol=1e-15)
    np.testing.assert_allclose(
        rotation_from_ypr(math.degrees(yaw), math.degrees(pitch), math.degrees(roll), degrees=True),
        expected,
        atol=1e-12,
    )


def test_invert_is_closed_form_inverse_and_round_trips(rng):
    for _ in range(20):
        T = make_T(_random_rotation(rng), rng.normal(size=3) * 10)
        Ti = invert(T)
        np.testing.assert_allclose(Ti @ T, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(T @ Ti, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(Ti, np.linalg.inv(T), atol=1e-10)  # agrees with the general inverse
        np.testing.assert_allclose(invert(Ti), T, atol=1e-12)


def test_compose_chains_frames_in_naming_order(rng):
    T_w_e = make_T(_random_rotation(rng), [1.0, 2.0, 0.0])
    T_e_c = make_T(_random_rotation(rng), [0.5, -0.2, 1.4])
    T_w_c = compose(T_w_e, T_e_c)
    p_c = rng.normal(size=3)
    # p_w = T_w_e @ (T_e_c @ p_c) must equal T_w_c @ p_c
    np.testing.assert_allclose(T_w_c @ np.append(p_c, 1.0), T_w_e @ (T_e_c @ np.append(p_c, 1.0)), atol=1e-12)
    # compose with the inverse gives identity
    np.testing.assert_allclose(compose(T_e_c, invert(T_e_c)), np.eye(4), atol=1e-12)


def test_transform_points_is_batched_and_preserves_shape(rng):
    T = make_T(_random_rotation(rng), [3.0, -1.0, 0.5])
    pts = rng.normal(size=(7, 3))
    batched = transform_points(T, pts)
    looped = np.array([(T @ np.append(p, 1.0))[:3] for p in pts])
    np.testing.assert_allclose(batched, looped, atol=1e-12)
    grid = rng.normal(size=(4, 5, 3))
    assert transform_points(T, grid).shape == (4, 5, 3)
    np.testing.assert_allclose(transform_points(T, pts[0]), looped[0], atol=1e-12)


def test_check_se3_rejects_reflection_and_bad_shape():
    reflect = np.eye(4)
    reflect[0, 0] = -1.0  # det -1
    with pytest.raises(ValueError):
        check_se3(reflect)
    assert not is_se3(reflect)
    with pytest.raises(ValueError):
        check_se3(np.eye(3))
    check_se3(np.eye(4))


def test_look_at_optical_axis_points_at_target_and_frame_is_right_handed():
    T = look_at_pose([0.0, 0.0, 5.0], [10.0, 0.0, 0.0])  # looking forward and down
    R = T[:3, :3]
    assert is_rotation(R)
    fwd = R[:, 2]
    np.testing.assert_allclose(fwd, (np.array([10.0, 0, -5.0]) / np.linalg.norm([10.0, 0, -5.0])), atol=1e-12)
    # level case: optical right is -Y (vehicle right), optical down is -Z
    T_level = look_at_pose([0.0, 0.0, 0.0], [5.0, 0.0, 0.0])
    np.testing.assert_allclose(T_level[:3, 0], -Y, atol=1e-12)
    np.testing.assert_allclose(T_level[:3, 1], -Z, atol=1e-12)
    np.testing.assert_allclose(T_level[:3, 2], X, atol=1e-12)


def test_look_at_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        look_at_pose([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        look_at_pose([0.0, 0.0, 0.0], [0.0, 0.0, 5.0])  # straight up, parallel to up vector


def test_chase_camera_geometry_behind_left_front_and_faces_ego():
    T_ego = pose_from_ypr([0.0, 0.0, 0.0], 0.0, 0.0, 0.0)  # heading +X at origin
    back = chase_camera_pose(T_ego, yaw_deg=0.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0)
    left = chase_camera_pose(T_ego, yaw_deg=90.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0)
    front = chase_camera_pose(T_ego, yaw_deg=180.0, pitch_deg=35.0, height_m=7.0, follow_distance_m=12.0)
    assert np.isclose(back[0, 3], -12.0) and np.isclose(back[2, 3], 7.0)
    assert np.isclose(left[1, 3], 12.0) and np.isclose(left[2, 3], 7.0)
    assert np.isclose(front[0, 3], 12.0)
    # each camera's optical axis points towards the ego origin horizontally and down
    for T in (back, left, front):
        fwd = T[:3, 2]
        assert fwd[2] < 0.0
        to_ego = -T[:3, 3]
        to_ego[2] = 0.0
        to_ego /= np.linalg.norm(to_ego)
        np.testing.assert_allclose(fwd[:2] / np.linalg.norm(fwd[:2]), to_ego[:2], atol=1e-12)
        assert np.isclose(-fwd[2], math.sin(math.radians(35.0)), atol=1e-12)


def test_chase_camera_follows_ego_heading():
    T_ego = pose_from_ypr([0.0, 0.0, 0.0], math.pi / 2, 0.0, 0.0)  # heading +Y
    T_v = chase_camera_pose(T_ego, yaw_deg=0.0, pitch_deg=30.0, height_m=6.0, follow_distance_m=10.0)
    np.testing.assert_allclose(T_v[:2, 3], [0.0, -10.0], atol=1e-9)  # behind a +Y heading vehicle


def test_chase_camera_rejects_bad_pitch():
    with pytest.raises(ValueError):
        chase_camera_pose(np.eye(4), pitch_deg=90.0)
