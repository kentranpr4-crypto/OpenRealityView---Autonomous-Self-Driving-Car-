"""Rig calibration: YAML loading, derived matrices, sanity checks and corruption detection."""

from __future__ import annotations

import math

import numpy as np
import pydantic
import pytest

from openrealityview.geometry import (
    REQUIRED_CAMERA_NAMES,
    T_BODY_OPTICAL,
    CalibrationError,
    K_from_fov,
    check_rig,
    load_rig,
    rig_from_dict,
    validate_rig,
)


def test_loads_all_six_required_cameras_in_yaml_order(rig):
    assert set(REQUIRED_CAMERA_NAMES) <= set(rig.names)
    assert len(rig) == 6
    assert rig.names == ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
    assert rig.valid_names == rig.names


def test_camera_sizes_and_intrinsics_are_sane(rig):
    for cam in rig:
        assert (cam.width, cam.height) == (640, 360)
        assert cam.fx > 0 and cam.fy > 0
        assert np.isclose(cam.fx, cam.fy)  # square pixels
        assert 0 <= cam.cx <= cam.width - 1 and 0 <= cam.cy <= cam.height - 1
        assert np.isclose(cam.cx, (640 - 1) / 2) and np.isclose(cam.cy, (360 - 1) / 2)
        np.testing.assert_allclose(cam.K[2], [0, 0, 1])


def test_fov_roundtrip_matches_configured_value(rig, rig_yaml_dict):
    by_name = {c["name"]: c for c in rig_yaml_dict["cameras"]}
    for cam in rig:
        assert math.isclose(cam.fov_h_deg, by_name[cam.name]["fov_h_deg"], rel_tol=1e-9)


def test_extrinsic_rotations_are_proper_and_composed_with_optical_convention(rig):
    for cam in rig:
        R = cam.T_ego_cam[:3, :3]
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9), cam.name
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        # T_ego_cam = T_ego_body @ T_BODY_OPTICAL, so the optical +Z axis is the body +X axis rotated by mount
        assert np.allclose(T_BODY_OPTICAL[:3, 2], [1, 0, 0])


def test_front_camera_pose_matches_mount_yaw_and_pitch(rig):
    cam = rig["front"]
    fwd = cam.optical_axis_ego
    p = math.radians(6.0)  # front mount pitch (nose down) from configs/cameras_6.yaml
    np.testing.assert_allclose(fwd, [math.cos(p), 0.0, -math.sin(p)], atol=1e-9)
    np.testing.assert_allclose(cam.position_ego, [3.2, 0.0, 1.4], atol=1e-12)


def test_mount_heights_are_plausible_and_sanity_check_passes(rig):
    for cam in rig:
        assert 0.3 <= cam.height_m <= 4.0
    assert check_rig(rig) == []
    validate_rig(rig)  # must not raise


def test_load_rig_with_validation_default(repo_root):
    rig = load_rig(repo_root / "configs" / "cameras_6.yaml")
    assert len(rig) == 6


def test_six_cameras_cover_full_horizontal_ring_with_overlap(rig):
    # Each camera's horizontal interval in ego yaw (degrees): camera heading +/- half FOV.
    intervals = []
    for cam in rig:
        yaw = math.degrees(math.atan2(cam.optical_axis_ego[1], cam.optical_axis_ego[0]))
        half = cam.fov_h_deg / 2.0
        intervals.append((yaw - half, yaw + half, cam.name))
    # Sample the full ring and require every direction to be seen by >= 1 camera.
    angles = np.arange(0.0, 360.0, 0.5)
    covered_by = np.zeros(angles.shape, dtype=int)
    for lo, hi, _ in intervals:
        for k in (-360.0, 0.0, 360.0):
            covered_by += ((angles + k >= lo) & (angles + k <= hi)).astype(int)
    assert np.all(covered_by >= 1), "gap in the 360 deg ring"
    assert np.mean(covered_by >= 2) > 0.3, "expected meaningful overlap between neighbouring cameras"


def test_corrupted_reflection_rotation_fails(rig_dict_copy):
    # det = -1 reflection supplied through rotation_matrix must be rejected
    rig_dict_copy["cameras"][0]["mount"]["rotation_matrix"] = [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],  # flipped third row: det -1
    ]
    with pytest.raises(CalibrationError, match="det"):
        rig_from_dict(rig_dict_copy)


def test_corrupted_negative_focal_fails(rig_dict_copy):
    cam = rig_dict_copy["cameras"][1]
    cam.pop("fov_h_deg")
    cam.update({"fx": -400.0, "fy": 400.0, "cx": 319.5, "cy": 179.5})
    with pytest.raises(CalibrationError, match="focal"):
        rig_from_dict(rig_dict_copy)


def test_principal_point_outside_image_fails(rig_dict_copy):
    cam = rig_dict_copy["cameras"][2]
    cam.pop("fov_h_deg")
    cam.update({"fx": 400.0, "fy": 400.0, "cx": 900.0, "cy": 179.5})
    with pytest.raises(CalibrationError, match="principal point"):
        rig_from_dict(rig_dict_copy)


def test_missing_required_camera_fails(rig_dict_copy):
    rig_dict_copy["cameras"] = [c for c in rig_dict_copy["cameras"] if c["name"] != "rear_left"]
    with pytest.raises(pydantic.ValidationError, match="missing required cameras"):
        rig_from_dict(rig_dict_copy)


def test_unknown_camera_name_fails(rig_dict_copy):
    rig_dict_copy["cameras"][0]["name"] = "roof"
    with pytest.raises(pydantic.ValidationError):
        rig_from_dict(rig_dict_copy)


def test_fov_and_explicit_intrinsics_together_fail(rig_dict_copy):
    cam = rig_dict_copy["cameras"][0]
    cam.update({"fx": 400.0, "fy": 400.0, "cx": 319.5, "cy": 179.5})  # fov_h_deg still present
    with pytest.raises(pydantic.ValidationError):
        rig_from_dict(rig_dict_copy)


def test_unknown_yaml_key_is_rejected(rig_dict_copy):
    rig_dict_copy["cameras"][0]["mount"]["yaw_degrees"] = 10.0  # typo of yaw_deg
    with pytest.raises(pydantic.ValidationError):
        rig_from_dict(rig_dict_copy)


def test_implausible_mount_height_fails(rig_dict_copy):
    rig_dict_copy["cameras"][0]["mount"]["xyz"] = [3.2, 0.0, 12.0]
    with pytest.raises(CalibrationError, match="mount height"):
        rig_from_dict(rig_dict_copy)


def test_fov_out_of_range_fails_at_build(rig_dict_copy):
    rig_dict_copy["cameras"][0]["fov_h_deg"] = 200.0
    with pytest.raises(CalibrationError):
        rig_from_dict(rig_dict_copy)


def test_optional_side_cameras_are_accepted(rig_dict_copy):
    side = {
        "name": "side_left",
        "valid": True,
        "width": 640,
        "height": 360,
        "fov_h_deg": 100.0,
        "mount": {"xyz": [0.0, 1.0, 1.3], "yaw_deg": 90.0, "pitch_deg": 0.0, "roll_deg": 0.0},
    }
    rig_dict_copy["cameras"].append(side)
    rig = rig_from_dict(rig_dict_copy)
    assert "side_left" in rig
    assert len(rig) == 7


def test_k_from_fov_formula():
    K = K_from_fov(640, 360, 90.0)
    assert np.isclose(K[0, 0], 320.0)  # tan(45 deg) = 1 -> f = 320
