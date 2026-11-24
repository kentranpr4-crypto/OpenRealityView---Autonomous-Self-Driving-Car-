"""Dataset / inference contract: JSON round-trips, InferenceFrame validation, and the oracle leak guard."""

from __future__ import annotations

import dataclasses

import numpy as np
import pydantic
import pytest

from openrealityview.datasets.oracle_schema import ActorRecord, OracleTargets
from openrealityview.datasets.schema import (
    FORBIDDEN_INFERENCE_FIELDS,
    FORBIDDEN_PATH_TOKENS,
    SCHEMA_VERSION,
    CameraStamp,
    EgoState,
    FrameTimestamp,
    InferenceFrame,
    Pose,
    RigCalibration,
    SceneMetadata,
    VirtualCameraPose,
    ViewMode,
    forbidden_fields_in,
    is_forbidden_inference_path,
    rig_calibration_from_params,
)
from openrealityview.geometry import make_T, pose_from_ypr, rot_z


def _ego_state() -> EgoState:
    return EgoState(
        T_world_ego=Pose.from_matrix(pose_from_ypr([5.0, 2.0, 0.0], 0.2, 0.0, 0.0), name="T_world_ego"),
        velocity_ego_mps=[8.0, 0.0, 0.0],
        yaw_rate_rps=0.01,
    )


def _timestamp(frame_id: int = 7) -> FrameTimestamp:
    cams = {n: CameraStamp(frame_id=frame_id, capture_time_s=0.7 + 0.0001 * i) for i, n in enumerate(
        ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]
    )}
    return FrameTimestamp(frame_id=frame_id, sim_time_s=0.7, ego=_ego_state(), cameras=cams)


def test_schema_version_constant():
    assert SCHEMA_VERSION == "0.1.0"


def test_pose_round_trip_and_validation():
    T = pose_from_ypr([1.0, 2.0, 3.0], 0.4, -0.1, 0.05)
    p = Pose.from_matrix(T, name="T_world_ego")
    again = Pose.model_validate_json(p.model_dump_json())
    np.testing.assert_allclose(again.matrix(), T, atol=1e-12)
    reflect = make_T(np.diag([1.0, 1.0, -1.0]) @ rot_z(0.1))  # det -1
    with pytest.raises(pydantic.ValidationError):
        Pose.from_matrix(reflect)
    with pytest.raises(pydantic.ValidationError):
        Pose(T=[[1.0, 0.0, 0.0, 0.0]] * 3)  # not 4x4


def test_rig_calibration_round_trips_json(rig):
    rig_cal = rig_calibration_from_params(rig)
    text = rig_cal.model_dump_json()
    back = RigCalibration.model_validate_json(text)
    assert back == rig_cal
    assert set(back.cameras) == set(rig.names)
    cam = back.cameras["front_left"]
    np.testing.assert_allclose(cam.intrinsics.K(), rig["front_left"].K, atol=1e-9)
    np.testing.assert_allclose(cam.T_ego_camera.matrix(), rig["front_left"].T_ego_cam, atol=1e-12)
    assert cam.intrinsics.distortion.as_array().tolist() == [0.0] * 5


def test_rig_calibration_rejects_missing_required_camera(rig):
    rig_cal = rig_calibration_from_params(rig).model_dump()
    del rig_cal["cameras"]["rear"]
    with pytest.raises(pydantic.ValidationError):
        RigCalibration.model_validate(rig_cal)


def test_frame_timestamp_sync_and_skew():
    ts = _timestamp(12)
    assert ts.is_synchronized()
    assert ts.max_capture_skew_s() == pytest.approx(0.0005, abs=1e-9)
    ts.cameras["rear"].frame_id = 13
    assert not ts.is_synchronized()


def test_frame_timestamp_round_trip_json():
    ts = _timestamp(3)
    again = FrameTimestamp.model_validate_json(ts.model_dump_json())
    assert again == ts


def test_timestamp_rejects_unknown_keys():
    # Target virtual poses must NOT be accepted in the inference timestamp (they belong to OracleTargets).
    data = _timestamp(1).model_dump()
    data["target_virtual_poses"] = [{"pose_id": "t0"}]
    with pytest.raises(pydantic.ValidationError):
        FrameTimestamp.model_validate(data)


def test_virtual_camera_pose_and_scene_metadata_round_trip():
    vp = VirtualCameraPose(
        pose_id="chase_0",
        yaw_deg=0.0,
        pitch_deg=35.0,
        height_m=7.0,
        follow_distance_m=12.0,
        fov_h_deg=60.0,
        T_world_virtual=Pose.from_matrix(np.eye(4), name="T_world_virtual"),
    )
    assert (vp.width, vp.height) == (512, 288)
    assert VirtualCameraPose.model_validate_json(vp.model_dump_json()) == vp
    meta = SceneMetadata(
        dataset_version="fixture-0.1",
        scene_id="fx_000",
        split="fixture",
        weather="clear",
        town="synthetic_town",
        seed=1234,
        generator="generate_fixture",
        is_synthetic_fixture=True,
    )
    assert SceneMetadata.model_validate_json(meta.model_dump_json()) == meta


def test_actor_record_validates_extent():
    with pytest.raises(pydantic.ValidationError):
        ActorRecord(
            actor_id=1,
            class_name="vehicle",
            is_dynamic=True,
            T_world_actor=Pose.from_matrix(np.eye(4)),
            extent_m=[4.5, 1.8],
        )


def _inference_frame(rig, frame_id: int = 7) -> InferenceFrame:
    rig_cal = rig_calibration_from_params(rig)
    images = {}
    for cam in rig:
        images[cam.name] = np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
    return InferenceFrame(frame_id=frame_id, timestamp=_timestamp(frame_id), rig=rig_cal, images=images)


def test_inference_frame_has_no_forbidden_fields():
    names = [f.name for f in dataclasses.fields(InferenceFrame)]
    assert names == ["frame_id", "timestamp", "rig", "images"]
    assert forbidden_fields_in(names) == []
    # every oracle field name is also forbidden on the inference side
    payload_names = {"actors", "virtual_rgb", "depth", "semantic", "instance", "occupancy"}
    oracle_names = {f.name for f in dataclasses.fields(OracleTargets)}
    assert payload_names <= oracle_names
    assert payload_names <= set(forbidden_fields_in(oracle_names))


def test_inference_frame_accepts_valid_images_and_exposes_ego(rig):
    frame = _inference_frame(rig)
    assert frame.ego.velocity_ego_mps == [8.0, 0.0, 0.0]
    assert frame.sim_time_s == pytest.approx(0.7)
    assert set(frame.images) == set(rig.names)


def test_inference_frame_rejects_wrong_image_shape_dtype_and_missing_camera(rig):
    frame_kwargs = dict(frame_id=7, timestamp=_timestamp(7), rig=rig_calibration_from_params(rig))
    good = {c.name: np.zeros((c.height, c.width, 3), np.uint8) for c in rig}

    bad_shape = dict(good)
    bad_shape["front"] = np.zeros((10, 10, 3), np.uint8)
    with pytest.raises(ValueError, match="does not match calibration"):
        InferenceFrame(images=bad_shape, **frame_kwargs)

    bad_dtype = dict(good)
    bad_dtype["front"] = np.zeros((360, 640, 3), np.float32)
    with pytest.raises(ValueError, match="uint8"):
        InferenceFrame(images=bad_dtype, **frame_kwargs)

    missing = dict(good)
    del missing["rear_left"]
    with pytest.raises(ValueError, match="missing required camera"):
        InferenceFrame(images=missing, **frame_kwargs)

    with pytest.raises(ValueError, match="frame_id"):
        InferenceFrame(frame_id=8, timestamp=_timestamp(7), rig=rig_calibration_from_params(rig), images=good)


def test_oracle_targets_are_labelled_oracle_debug_only():
    ot = OracleTargets(frame_id=7)
    assert ot.mode is ViewMode.ORACLE_DEBUG
    with pytest.raises(ValueError):
        OracleTargets(frame_id=7, mode=ViewMode.CAMERA_GEOMETRY)
    vp = VirtualCameraPose(
        pose_id="t0",
        yaw_deg=0.0,
        pitch_deg=30.0,
        height_m=6.0,
        follow_distance_m=10.0,
        fov_h_deg=60.0,
        T_world_virtual=Pose.from_matrix(np.eye(4)),
    )
    with pytest.raises(ValueError):
        OracleTargets(frame_id=7, virtual_rgb={"t0": np.zeros((288, 512, 3), np.uint8)})  # no matching pose
    OracleTargets(frame_id=7, virtual_poses=[vp], virtual_rgb={"t0": np.zeros((288, 512, 3), np.uint8)})


def test_forbidden_field_tokens_are_detected():
    assert forbidden_fields_in(["frame_id", "depth_gt", "actors", "virtual_rgb", "images"]) == [
        "depth_gt",
        "actors",
        "virtual_rgb",
    ]
    for token in FORBIDDEN_INFERENCE_FIELDS:
        assert forbidden_fields_in([f"x_{token}_y"]), token


@pytest.mark.parametrize(
    "path,expected",
    [
        ("fixture/scenes/s0/frames/0001/targets/actors.json", True),
        ("fixture/scenes/s0/frames/0001/targets/virtual_rgb/p1.jpg", True),
        ("fixture/scenes/s0/frames/0001/targets/depth/front.npy", True),
        ("fixture/scenes/s0/frames/0001/targets/occupancy.npz", True),
        ("fixture/scenes/s0/frames/0001/rgb/front.jpg", False),
        ("fixture/scenes/s0/frames/0001/timestamp.json", False),
        ("fixture/scenes/s0/calibration.json", False),
    ],
)
def test_forbidden_path_detection(path, expected):
    assert is_forbidden_inference_path(path) is expected


def test_forbidden_token_constants_cover_required_items():
    for tok in ["targets/", "actors", "virtual_rgb", "target_rgb", "depth_gt", "semantic_gt", "occupancy"]:
        assert tok in FORBIDDEN_PATH_TOKENS
