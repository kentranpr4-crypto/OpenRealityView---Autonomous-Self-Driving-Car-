"""Rig calibration: YAML -> Pydantic config models -> runtime camera parameters.

Per camera the YAML provides:

* ``name``, ``valid`` (bool), ``width``, ``height`` (pixels);
* intrinsics EITHER ``fov_h_deg`` (square pixels, principal point at pixel-center midpoint)
  OR explicit ``fx, fy, cx, cy``;
* ``distortion``: OpenCV ``k1, k2, p1, p2, k3`` (zeros for synthetic data);
* ``mount``: ``xyz`` position of the camera body origin in the ego frame (metres), and
  ``yaw_deg / pitch_deg / roll_deg`` of the camera BODY frame in the ego frame. The body
  frame has +X along the viewing direction (REP-103 style). Optionally
  ``rotation_matrix`` (3x3, row-major) may replace the three angles; it is validated.

The optical pose is composed as ``T_ego_cam = T_ego_body(mount) @ T_BODY_OPTICAL``, where
``T_BODY_OPTICAL`` is the fixed OpenCV-optical-to-body rotation from ``frames.py``.

Geometry modules never hardcode poses: everything comes from the YAML file loaded here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .frames import AXIS_CONVENTION, T_BODY_OPTICAL, check_se3, make_T, rotation_from_ypr
from .projection import K_from_fov, make_K

__all__ = [
    "CalibrationError",
    "REQUIRED_CAMERA_NAMES",
    "OPTIONAL_CAMERA_NAMES",
    "ALLOWED_CAMERA_NAMES",
    "DistortionConfig",
    "MountConfig",
    "CameraConfig",
    "RigConfig",
    "CameraParams",
    "RigParams",
    "build_camera",
    "rig_from_config",
    "rig_from_dict",
    "load_rig",
    "mount_to_T_ego_cam",
    "check_camera",
    "check_rig",
    "validate_rig",
]

REQUIRED_CAMERA_NAMES = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
OPTIONAL_CAMERA_NAMES = ("side_left", "side_right")
ALLOWED_CAMERA_NAMES = REQUIRED_CAMERA_NAMES + OPTIONAL_CAMERA_NAMES

#: Plausible camera mount height range above the ground plane (metres).
MOUNT_HEIGHT_RANGE_M = (0.3, 4.0)
#: Plausible horizontal FOV range (degrees) for a camera in this rig.
HFOV_RANGE_DEG = (5.0, 170.0)


class CalibrationError(ValueError):
    """Raised when a calibration is malformed or fails a sanity check."""


# ---------------------------------------------------------------------------
# YAML / config models (Pydantic v2). Unknown keys are rejected to catch typos.
# ---------------------------------------------------------------------------


class DistortionConfig(BaseModel):
    """OpenCV distortion coefficients (k1, k2, p1, p2, k3). All zero = no distortion."""

    model_config = ConfigDict(extra="forbid")

    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def as_array(self) -> np.ndarray:
        """Coefficients in OpenCV order ``(k1, k2, p1, p2, k3)``."""
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3], dtype=float)


class MountConfig(BaseModel):
    """Camera body pose in the ego frame. Angles in DEGREES in the YAML file."""

    model_config = ConfigDict(extra="forbid")

    xyz: List[float] = Field(..., description="Camera body origin in ego frame [x, y, z] metres.")
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    rotation_matrix: Optional[List[List[float]]] = Field(
        default=None,
        description="Optional 3x3 rotation (body->ego) replacing yaw/pitch/roll. Validated for det +1.",
    )

    @field_validator("xyz")
    @classmethod
    def _xyz_len3(cls, v: List[float]) -> List[float]:
        if len(v) != 3:
            raise ValueError("mount.xyz must have exactly 3 values")
        return v

    @field_validator("rotation_matrix")
    @classmethod
    def _rot_shape(cls, v: Optional[List[List[float]]]) -> Optional[List[List[float]]]:
        if v is not None and (len(v) != 3 or any(len(r) != 3 for r in v)):
            raise ValueError("mount.rotation_matrix must be 3x3")
        return v


class CameraConfig(BaseModel):
    """One camera entry of the rig YAML."""

    model_config = ConfigDict(extra="forbid")

    name: str
    valid: bool = True
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    fov_h_deg: Optional[float] = None
    fx: Optional[float] = None
    fy: Optional[float] = None
    cx: Optional[float] = None
    cy: Optional[float] = None
    distortion: DistortionConfig = Field(default_factory=DistortionConfig)
    mount: MountConfig

    @model_validator(mode="after")
    def _intrinsics_one_way(self) -> "CameraConfig":
        explicit = [self.fx, self.fy, self.cx, self.cy]
        if self.fov_h_deg is not None and any(v is not None for v in explicit):
            raise ValueError(f"camera {self.name!r}: give fov_h_deg OR fx/fy/cx/cy, not both")
        if self.fov_h_deg is None and any(v is None for v in explicit):
            raise ValueError(f"camera {self.name!r}: need fov_h_deg or all of fx, fy, cx, cy")
        return self

    def intrinsics(self) -> tuple:
        """Return ``(fx, fy, cx, cy)`` resolved from FOV or explicit values."""
        if self.fov_h_deg is not None:
            K = K_from_fov(self.width, self.height, self.fov_h_deg)
            return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        return float(self.fx), float(self.fy), float(self.cx), float(self.cy)


class RigConfig(BaseModel):
    """Top-level rig YAML (``configs/cameras_6.yaml``)."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = "0.1.0"
    name: str = "unnamed_rig"
    axis_convention: str = AXIS_CONVENTION
    cameras: List[CameraConfig]

    @model_validator(mode="after")
    def _names(self) -> "RigConfig":
        names = [c.name for c in self.cameras]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate camera names: {sorted(dupes)}")
        unknown = set(names) - set(ALLOWED_CAMERA_NAMES)
        if unknown:
            raise ValueError(f"unknown camera names {sorted(unknown)}; allowed {ALLOWED_CAMERA_NAMES}")
        missing = set(REQUIRED_CAMERA_NAMES) - set(names)
        if missing:
            raise ValueError(f"missing required cameras: {sorted(missing)}")
        return self


# ---------------------------------------------------------------------------
# Runtime parameters (numpy). These are what geometry and rendering code use.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CameraParams:
    """Validated runtime parameters of one camera.

    Attributes:
        name: camera name, e.g. ``"front_left"``.
        valid: calibration validity flag from the YAML.
        width, height: image size in pixels.
        K: (3, 3) intrinsics.
        dist: (5,) OpenCV distortion ``(k1, k2, p1, p2, k3)``.
        T_ego_cam: (4, 4) ``T_ego_camera`` (optical camera frame -> ego frame).
    """

    name: str
    valid: bool
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray
    T_ego_cam: np.ndarray

    @property
    def image_size(self) -> tuple:
        """``(width, height)``."""
        return (self.width, self.height)

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def fov_h_deg(self) -> float:
        """Horizontal field of view implied by ``fx`` and ``width`` (degrees)."""
        return math.degrees(2.0 * math.atan((self.width / 2.0) / self.fx))

    @property
    def position_ego(self) -> np.ndarray:
        """Camera optical centre in the ego frame (metres)."""
        return np.array(self.T_ego_cam[:3, 3])

    @property
    def height_m(self) -> float:
        """Optical-centre height above the ego ground plane (z=0)."""
        return float(self.T_ego_cam[2, 3])

    @property
    def optical_axis_ego(self) -> np.ndarray:
        """Unit optical (+Z) axis expressed in the ego frame."""
        return np.array(self.T_ego_cam[:3, 2])


@dataclass(frozen=True)
class RigParams:
    """Validated rig: ordered mapping camera name -> :class:`CameraParams`.

    Iteration and ``names`` follow the order in the YAML file.
    """

    name: str
    schema_version: str
    axis_convention: str
    cameras: Dict[str, CameraParams]

    @property
    def names(self) -> tuple:
        return tuple(self.cameras.keys())

    @property
    def valid_names(self) -> tuple:
        return tuple(n for n, c in self.cameras.items() if c.valid)

    def __getitem__(self, name: str) -> CameraParams:
        try:
            return self.cameras[name]
        except KeyError as exc:
            raise KeyError(f"unknown camera {name!r}; available: {self.names}") from exc

    def __contains__(self, name: object) -> bool:
        return name in self.cameras

    def __iter__(self) -> Iterator[CameraParams]:
        return iter(self.cameras.values())

    def __len__(self) -> int:
        return len(self.cameras)


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def mount_to_T_ego_cam(mount: MountConfig) -> np.ndarray:
    """``T_ego_cam = T_ego_body(mount) @ T_BODY_OPTICAL`` as a 4x4 matrix."""
    if mount.rotation_matrix is not None:
        R_body = np.asarray(mount.rotation_matrix, dtype=float)
    else:
        R_body = rotation_from_ypr(mount.yaw_deg, mount.pitch_deg, mount.roll_deg, degrees=True)
    T_ego_body = make_T(R_body, mount.xyz)
    return T_ego_body @ T_BODY_OPTICAL


def build_camera(cfg: CameraConfig) -> CameraParams:
    """Build :class:`CameraParams` from a validated :class:`CameraConfig`.

    Does NOT run the sanity checks; call :func:`check_camera` or :func:`validate_rig`.
    """
    if cfg.fov_h_deg is not None and not (0.0 < cfg.fov_h_deg < 180.0):
        raise CalibrationError(f"camera {cfg.name!r}: fov_h_deg must be in (0, 180), got {cfg.fov_h_deg}")
    fx, fy, cx, cy = cfg.intrinsics()
    K = make_K(fx, fy, cx, cy)
    T = mount_to_T_ego_cam(cfg.mount)
    return CameraParams(
        name=cfg.name,
        valid=cfg.valid,
        width=cfg.width,
        height=cfg.height,
        K=K,
        dist=cfg.distortion.as_array(),
        T_ego_cam=T,
    )


def rig_from_config(cfg: RigConfig, validate: bool = True) -> RigParams:
    """Convert a :class:`RigConfig` into :class:`RigParams`; optionally validate."""
    cams = {c.name: build_camera(c) for c in cfg.cameras}
    rig = RigParams(
        name=cfg.name,
        schema_version=cfg.schema_version,
        axis_convention=cfg.axis_convention,
        cameras=cams,
    )
    if validate:
        validate_rig(rig)
    return rig


def rig_from_dict(data: dict, validate: bool = True) -> RigParams:
    """Build a rig from an already-parsed mapping (same layout as the YAML file).

    Raises:
        pydantic.ValidationError: structural/schema problems.
        CalibrationError: geometric sanity-check failures (when ``validate=True``).
    """
    return rig_from_config(RigConfig.model_validate(data), validate=validate)


def load_rig(path: Union[str, Path], validate: bool = True) -> RigParams:
    """Load and (by default) sanity-check a rig calibration YAML file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise CalibrationError(f"{p}: top level must be a mapping")
    return rig_from_dict(data, validate=validate)


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------


def check_camera(cam: CameraParams) -> List[str]:
    """Return a list of human-readable problems for one camera (empty = OK)."""
    problems: List[str] = []
    n = cam.name
    if cam.width <= 0 or cam.height <= 0:
        problems.append(f"{n}: non-positive image size {cam.width}x{cam.height}")
    if not np.all(np.isfinite(cam.K)):
        problems.append(f"{n}: intrinsics contain non-finite values")
    if not (cam.fx > 0 and cam.fy > 0):
        problems.append(f"{n}: focal lengths must be positive (fx={cam.fx}, fy={cam.fy})")
    if not (0.0 <= cam.cx <= cam.width - 1 and 0.0 <= cam.cy <= cam.height - 1):
        problems.append(
            f"{n}: principal point ({cam.cx}, {cam.cy}) outside image {cam.width}x{cam.height}"
        )
    if cam.fx > 0 and not (HFOV_RANGE_DEG[0] <= cam.fov_h_deg <= HFOV_RANGE_DEG[1]):
        problems.append(f"{n}: horizontal FOV {cam.fov_h_deg:.1f} deg outside {HFOV_RANGE_DEG}")
    if not np.all(np.isfinite(cam.dist)):
        problems.append(f"{n}: distortion coefficients not finite")
    T = cam.T_ego_cam
    try:
        check_se3(T)
    except ValueError as exc:
        problems.append(f"{n}: T_ego_cam invalid: {exc}")
    det = float(np.linalg.det(T[:3, :3]))
    if abs(det - 1.0) > 1e-6:
        problems.append(f"{n}: det(R_ego_cam) = {det:+.6f}, expected +1 (reflection or scale)")
    lo, hi = MOUNT_HEIGHT_RANGE_M
    if not (lo <= cam.height_m <= hi):
        problems.append(f"{n}: mount height {cam.height_m:.2f} m outside plausible range [{lo}, {hi}] m")
    return problems


def check_rig(rig: RigParams) -> List[str]:
    """Collect all sanity-check problems for a rig (empty list = passes)."""
    problems: List[str] = []
    missing = set(REQUIRED_CAMERA_NAMES) - set(rig.names)
    if missing:
        problems.append(f"missing required cameras: {sorted(missing)}")
    if rig.axis_convention != AXIS_CONVENTION:
        problems.append(
            f"axis_convention {rig.axis_convention!r} != expected {AXIS_CONVENTION!r}"
        )
    for cam in rig:
        problems.extend(check_camera(cam))
    return problems


def validate_rig(rig: RigParams) -> None:
    """Raise :class:`CalibrationError` listing every problem found by :func:`check_rig`."""
    problems = check_rig(rig)
    if problems:
        raise CalibrationError("calibration sanity check failed:\n  - " + "\n  - ".join(problems))
