"""Dataset and inference data contract (schema version ``SCHEMA_VERSION``).

Two strictly separate families live here:

1. INFERENCE inputs (what perception and rendering may consume):
   ``Pose``, ``CameraIntrinsics``, ``CameraCalibration``, ``RigCalibration``, ``EgoState``,
   ``CameraStamp``, ``FrameTimestamp``, ``SceneMetadata``, and the dataclass
   ``InferenceFrame`` (frame id, timestamp, ego, rig calibration, six RGB images).

2. ORACLE / TEACHER / EVALUATION data (``oracle_schema.py``): ``OracleTargets``. It holds
   actors, depth, semantics, instances, virtual teacher RGB and occupancy. It must never be
   read by the inference path.

RULE: perception, geometry-based reconstruction and rendering code may only consume
``InferenceFrame`` (plus the virtual camera request, which is a pose, not an image).
``InferenceFrame`` has NO field for any oracle or target data, and
``FORBIDDEN_INFERENCE_FIELDS`` / ``FORBIDDEN_PATH_TOKENS`` define what a leak test checks.

Pose serialization: a 4x4 row-major list ``T``; ``T`` maps the frame named in ``name``
(e.g. ``T_world_ego``: ego points -> world). Rotation validity is checked on load.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..geometry.calibration import REQUIRED_CAMERA_NAMES, ALLOWED_CAMERA_NAMES, RigParams
from ..geometry.frames import AXIS_CONVENTION, check_se3

__all__ = [
    "SCHEMA_VERSION",
    "AXIS_CONVENTION",
    "ViewMode",
    "FORBIDDEN_INFERENCE_FIELDS",
    "FORBIDDEN_PATH_TOKENS",
    "forbidden_fields_in",
    "is_forbidden_inference_path",
    "StrictModel",
    "Pose",
    "Distortion",
    "CameraIntrinsics",
    "CameraCalibration",
    "RigCalibration",
    "rig_calibration_from_params",
    "EgoState",
    "CameraStamp",
    "FrameTimestamp",
    "VirtualCameraPose",
    "SceneMetadata",
    "InferenceFrame",
]

#: Version of this data contract. Bump the minor version on additive changes.
SCHEMA_VERSION = "0.1.0"


class ViewMode(str, Enum):
    """Labels that every visualization or result must carry. Never mix them silently."""

    SYNTHETIC_FIXTURE = "SYNTHETIC_FIXTURE"
    ORACLE_DEBUG = "ORACLE_DEBUG"
    CAMERA_GEOMETRY = "CAMERA_GEOMETRY"
    NEURAL_UNTRAINED = "NEURAL_UNTRAINED"
    NEURAL_PREDICTED = "NEURAL_PREDICTED"


#: Field names an ``InferenceFrame`` (or any inference-side container) must NOT contain.
#: Matching is case-insensitive substring on the field name.
FORBIDDEN_INFERENCE_FIELDS: tuple = (
    "targets",
    "actors",
    "virtual_rgb",
    "target_rgb",
    "depth_gt",
    "semantic_gt",
    "instance_gt",
    "occupancy",
    "oracle",
    "depth",
    "semantic",
    "instance",
    "lidar",
    "collision",
    "road_map",
    "teacher",
)

#: Path fragments that must never be opened by the inference data loader.
FORBIDDEN_PATH_TOKENS: tuple = (
    "targets/",
    "actors",
    "virtual_rgb",
    "target_rgb",
    "depth_gt",
    "semantic_gt",
    "instance_gt",
    "occupancy",
    "oracle",
    "teacher",
    "lidar",
)


def forbidden_fields_in(names: Iterable[str]) -> List[str]:
    """Return the names that match any entry of ``FORBIDDEN_INFERENCE_FIELDS`` (substring, case-insensitive)."""
    bad: List[str] = []
    for n in names:
        low = str(n).lower()
        if any(tok in low for tok in FORBIDDEN_INFERENCE_FIELDS):
            bad.append(str(n))
    return bad


def is_forbidden_inference_path(path: str) -> bool:
    """True if a file path contains an oracle/target token and must not be read at inference.

    Expects a path RELATIVE to the scene directory (substring match): absolute paths whose
    parent directories happen to contain a token (e.g. ``/data/lidar_runs``) would be
    rejected. Predicted (camera-only) depth/semantics live in perception output types,
    never in :class:`InferenceFrame`, so the substring policy does not block them.
    """
    low = str(path).replace("\\", "/").lower()
    return any(tok in low for tok in FORBIDDEN_PATH_TOKENS)


class StrictModel(BaseModel):
    """Base for all contract models: unknown keys are rejected."""

    model_config = ConfigDict(extra="forbid")


class Pose(StrictModel):
    """Rigid transform ``T`` (4x4 row-major list). ``name`` documents direction, e.g. ``T_world_ego``."""

    T: List[List[float]]
    name: str = ""

    @field_validator("T")
    @classmethod
    def _valid_se3(cls, v: List[List[float]]) -> List[List[float]]:
        arr = np.asarray(v, dtype=float)
        if arr.shape != (4, 4):
            raise ValueError(f"Pose.T must be 4x4, got {arr.shape}")
        check_se3(arr)
        return v

    @classmethod
    def from_matrix(cls, T: np.ndarray, name: str = "") -> "Pose":
        """Build from a numpy 4x4 array."""
        return cls(T=np.asarray(T, dtype=float).tolist(), name=name)

    def matrix(self) -> np.ndarray:
        """Return ``T`` as a (4, 4) float64 numpy array."""
        return np.asarray(self.T, dtype=float)


class Distortion(StrictModel):
    """OpenCV distortion (k1, k2, p1, p2, k3). Zeros for synthetic data."""

    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=float)


class CameraIntrinsics(StrictModel):
    """Pinhole intrinsics and image size in pixels (pixel-centre convention)."""

    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: Distortion = Field(default_factory=Distortion)

    def K(self) -> np.ndarray:
        """3x3 intrinsic matrix."""
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=float)


class CameraCalibration(StrictModel):
    """Calibration of one camera: intrinsics, validity flag and ``T_ego_camera`` (optical -> ego)."""

    name: str
    valid: bool = True
    intrinsics: CameraIntrinsics
    T_ego_camera: Pose


class RigCalibration(StrictModel):
    """Calibration of all cameras of one ego vehicle (``calibration.json`` in a dataset)."""

    schema_version: str = SCHEMA_VERSION
    axis_convention: str = AXIS_CONVENTION
    cameras: Dict[str, CameraCalibration]

    @model_validator(mode="after")
    def _check(self) -> "RigCalibration":
        if self.axis_convention != AXIS_CONVENTION:
            raise ValueError(f"axis_convention must be {AXIS_CONVENTION!r}")
        for key, cam in self.cameras.items():
            if key != cam.name:
                raise ValueError(f"camera key {key!r} != camera name {cam.name!r}")
        missing = set(REQUIRED_CAMERA_NAMES) - set(self.cameras)
        if missing:
            raise ValueError(f"missing required cameras: {sorted(missing)}")
        unknown = set(self.cameras) - set(ALLOWED_CAMERA_NAMES)
        if unknown:
            raise ValueError(f"unknown cameras: {sorted(unknown)}")
        return self


def rig_calibration_from_params(rig: RigParams) -> RigCalibration:
    """Serialize runtime :class:`~openrealityview.geometry.calibration.RigParams` to the dataset contract."""
    cams: Dict[str, CameraCalibration] = {}
    for cam in rig:
        d = cam.dist
        intr = CameraIntrinsics(
            width=cam.width,
            height=cam.height,
            fx=cam.fx,
            fy=cam.fy,
            cx=cam.cx,
            cy=cam.cy,
            distortion=Distortion(k1=d[0], k2=d[1], p1=d[2], p2=d[3], k3=d[4]),
        )
        cams[cam.name] = CameraCalibration(
            name=cam.name,
            valid=cam.valid,
            intrinsics=intr,
            T_ego_camera=Pose.from_matrix(cam.T_ego_cam, name="T_ego_camera"),
        )
    return RigCalibration(axis_convention=rig.axis_convention, cameras=cams)


class EgoState(StrictModel):
    """Localization state of the ego vehicle at a frame (inference-safe)."""

    T_world_ego: Pose
    velocity_ego_mps: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    yaw_rate_rps: float = 0.0

    @field_validator("velocity_ego_mps")
    @classmethod
    def _vel3(cls, v: List[float]) -> List[float]:
        if len(v) != 3:
            raise ValueError("velocity_ego_mps must have 3 components (ego frame)")
        return v


class CameraStamp(StrictModel):
    """Per-camera capture metadata. ``frame_id`` is the simulator/collector frame id."""

    frame_id: int
    capture_time_s: float


class FrameTimestamp(StrictModel):
    """Timing and ego state for one synchronized frame.

    Virtual target poses are NOT stored here: they belong to the oracle side
    (``OracleTargets.virtual_poses``) so that inference metadata stays target-free.
    """

    schema_version: str = SCHEMA_VERSION
    frame_id: int
    sim_time_s: float
    ego: EgoState
    cameras: Dict[str, CameraStamp]

    def is_synchronized(self) -> bool:
        """True if every camera reports exactly this frame's ``frame_id``."""
        return all(c.frame_id == self.frame_id for c in self.cameras.values())

    def max_capture_skew_s(self) -> float:
        """Max minus min capture time across cameras (0 for an empty set)."""
        if not self.cameras:
            return 0.0
        times = [c.capture_time_s for c in self.cameras.values()]
        return float(max(times) - min(times))


class VirtualCameraPose(StrictModel):
    """Virtual (elevated chase) camera request or target pose.

    Used as a render REQUEST (by UI/renderer) or as an ORACLE teacher pose. Not inference data.
    """

    pose_id: str
    yaw_deg: float
    pitch_deg: float
    height_m: float
    follow_distance_m: float
    fov_h_deg: float
    width: int = 512
    height: int = 288
    T_world_virtual: Pose


class SceneMetadata(StrictModel):
    """Scene-level metadata. ``is_synthetic_fixture`` must be True for generated fixtures."""

    schema_version: str = SCHEMA_VERSION
    dataset_version: str
    scene_id: str
    split: str
    weather: str
    town: str
    seed: int
    generator: str
    is_synthetic_fixture: bool


@dataclass
class InferenceFrame:
    """Everything the camera-only pipeline is allowed to see for one synchronized frame.

    Fields:
        frame_id: simulator/collector frame id (must equal ``timestamp.frame_id``).
        timestamp: :class:`FrameTimestamp` (sim time, per-camera stamps, ego state).
        rig: :class:`RigCalibration` used to interpret the images.
        images: camera name -> (H, W, 3) uint8 RGB array, sized per the rig. All required
            cameras must be present.

    Contains NO oracle, target, depth-GT, semantic-GT, actor or teacher-view data by design.
    Perception code must consume only this class.
    """

    frame_id: int
    timestamp: FrameTimestamp
    rig: RigCalibration
    images: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def ego(self) -> EgoState:
        """Ego localization state (shortcut for ``timestamp.ego``)."""
        return self.timestamp.ego

    @property
    def sim_time_s(self) -> float:
        return self.timestamp.sim_time_s

    def __post_init__(self) -> None:
        if int(self.frame_id) != int(self.timestamp.frame_id):
            raise ValueError("frame_id must equal timestamp.frame_id")
        missing = set(REQUIRED_CAMERA_NAMES) - set(self.images)
        if missing:
            raise ValueError(f"InferenceFrame is missing required camera images: {sorted(missing)}")
        unknown = set(self.images) - set(self.rig.cameras)
        if unknown:
            raise ValueError(f"images for cameras not in rig: {sorted(unknown)}")
        for name, img in self.images.items():
            arr = np.asarray(img)
            cal = self.rig.cameras[name].intrinsics
            if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"image {name!r} must be HxWx3 uint8, got {arr.dtype} {arr.shape}")
            if arr.shape[:2] != (cal.height, cal.width):
                raise ValueError(
                    f"image {name!r} shape {arr.shape[:2]} does not match calibration {(cal.height, cal.width)}"
                )
        bad = forbidden_fields_in(name for name in self.__dataclass_fields__)
        if bad:  # defensive: guards future edits to this class
            raise RuntimeError(f"InferenceFrame must not define forbidden fields: {bad}")
