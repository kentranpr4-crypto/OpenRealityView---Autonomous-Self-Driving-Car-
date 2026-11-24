"""Procedural synthetic world and vectorized ray-casting renderer (SIMULATOR side).

LABEL: ``SYNTHETIC_FIXTURE``. Everything produced here is a procedural illustration. It is not
real perception evidence.

Role separation
    This module is the *simulator*. It owns a world state (road, lane markings, sidewalks,
    static buildings and poles, moving and parked vehicles, the ego vehicle) and uses that
    state to RENDER camera images and oracle targets. The inference path never sees this
    state: it only receives the ``InferenceFrame`` returned by :meth:`SyntheticSimulator.render`
    / :meth:`SyntheticSimulator.step`, which contains RGB images, calibration and ego
    localization. The oracle half of each pair is an ``OracleTargets`` object. The two objects
    share no arrays; this is asserted in the tests.

Coordinates
    Ego/world frame: X forward, Y left, Z up (metres, radians). Camera optical frame: OpenCV.
    ``T_world_ego`` maps ego points into the world frame. The world frame is a flat plane at
    z = 0 (the road surface). A road centreline is either straight or an arc of radius
    ``road_radius_m`` (a gentle left curve). Road coordinates ``(s, d)`` are arc length along the
    centreline and signed lateral offset (positive = left). They convert to and from world
    ``(x, y)`` through :class:`RoadGeometry`.

Rendering
    Each pixel casts one ray with ``depth = ray parameter`` (the ray direction is
    ``R @ [(u-cx)/fx, (v-cy)/fy, 1]``, so the parameter equals z-depth). The renderer intersects
    the ground plane z = 0 analytically and oriented boxes (slab test) for vehicles, buildings,
    poles and (teacher views only) the ego vehicle. The nearest hit wins. Shading is Lambert
    with a fixed sun direction and no shadows. At night a headlight glow is added in front of the
    ego vehicle. Mild Gaussian noise is optional. Ground texture: asphalt noise, lane markings,
    sidewalks with joints, and terrain.

Vehicles
    Each vehicle (and the ego vehicle) is a body box, a cabin box and four wheel boxes. The wheel
    boxes touch the road (bottom at z = 0) and the body sill floats ``BODY_CLEARANCE_M`` above it
    (drawn per vehicle when ``SyntheticConfig.vehicle_clearance_range_m`` is set; the ego keeps the default). The
    oracle actor frame origin is the box centre and the oracle box is the union of these primitives
    (see ``VEHICLE_EXTENT_M``, ``CAR_CENTRE_Z_M``), so the oracle bottom is the road. P26 fixed the
    earlier floating-body geometry (docs/P26_SIM_FIDELITY.md).

Known simplifications (see docs/DATASET_SCHEMA.md, "Synthetic limitations")
    no shadows, no occlusion by the ego body in rig cameras (the ego body is excluded from its
    own cameras), wheels are boxes (no cylinders, no tyre tread), flat ground, rain is cosmetic,
    and static world geometry is shared by all cameras.

Public API
    ``SyntheticConfig``, ``RoadGeometry``, ``RenderSettings``, ``render_view``,
    ``make_rig``, ``SyntheticSimulator``, ``SEMANTIC_CLASSES``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

from ..geometry.calibration import RigParams, rig_from_dict
from ..geometry.frames import T_BODY_OPTICAL, invert, make_T, rot_z, rotation_from_ypr
from ..geometry.projection import K_from_fov, chase_camera_pose, pixel_grid
from ..geometry.warp import BevGridSpec
from .oracle_schema import PART_CODE_OF, PART_NONE, ActorRecord, OracleTargets
from .schema import (
    CameraStamp,
    EgoState,
    FrameTimestamp,
    InferenceFrame,
    Pose,
    RigCalibration,
    SceneMetadata,
    SCHEMA_VERSION,
    VirtualCameraPose,
    ViewMode,
    rig_calibration_from_params,
)

__all__ = [
    "SYNTHETIC_LABEL",
    "SEMANTIC_CLASSES",
    "SEM_UNLABELED",
    "SEM_ROAD",
    "SEM_LANE",
    "SEM_SIDEWALK",
    "SEM_BUILDING",
    "SEM_POLE",
    "SEM_VEHICLE",
    "SEM_TERRAIN",
    "SEM_CURB",
    "EGO_ACTOR_ID",
    "SyntheticConfig",
    "RoadGeometry",
    "RenderSettings",
    "RenderOutput",
    "PrimSet",
    "render_view",
    "make_rig",
    "default_paths",
    "SyntheticSimulator",
]

SYNTHETIC_LABEL = "SYNTHETIC_FIXTURE"

SEM_UNLABELED = 0
SEM_ROAD = 1
SEM_LANE = 2
SEM_SIDEWALK = 3
SEM_BUILDING = 4
SEM_POLE = 5
SEM_VEHICLE = 6
SEM_TERRAIN = 7
SEM_CURB = 8

SEMANTIC_CLASSES: Dict[int, str] = {
    SEM_UNLABELED: "unlabeled_sky",
    SEM_ROAD: "road",
    SEM_LANE: "lane_marking",
    SEM_SIDEWALK: "sidewalk",
    SEM_BUILDING: "building",
    SEM_POLE: "pole",
    SEM_VEHICLE: "vehicle",
    SEM_TERRAIN: "terrain",
    SEM_CURB: "curb",
}

EGO_ACTOR_ID = 1
_BUILDING_ID_BASE = 1000
_POLE_ID_BASE = 2000

ROAD_HALF_M = 9.0  # asphalt |d| <= 9
CURB_OUTER_M = 9.2  # curb strip 9.0 < |d| <= 9.2
SIDEWALK_OUTER_M = 12.0  # sidewalk 9.2 < |d| <= 12; terrain beyond
LANE_CENTRES_M = {"right_1": -1.75, "right_2": -5.25, "left_1": 1.75, "left_2": 5.25}
PARKED_D_M = -8.0

#: Vehicle geometry. The actor frame origin is the BOX CENTRE. The oracle box (ActorRecord, full size
#: ``VEHICLE_EXTENT_M`` centred on the origin) spans z in [0, 1.6]: its bottom is the road (z = 0), i.e. the
#: box runs from the road to the roof, wheels included. Full bbox 4.6 x 1.9 x 1.6 m.
VEHICLE_EXTENT_M = (4.6, 1.9, 1.6)
#: Box-centre height above the road = half the full height, so the bbox bottom is exactly z = 0.
CAR_CENTRE_Z_M = VEHICLE_EXTENT_M[2] / 2.0  # 0.8
#: Wheels are boxes of half size (WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M, WHEEL_RADIUS_M) centred on the
#: axle, so their bottom is at z = 0 (road contact). Wheelbase 2.7 m, track 1.6 m (real passenger car).
WHEEL_RADIUS_M = 0.33
WHEEL_HALF_WIDTH_M = 0.11
WHEELBASE_M = 2.7
TRACK_M = 1.6
#: Default body clearance: the sill is 0.3 m above the road. Real cars rest on the wheels, so the wheels bridge
#: this gap. The body is the only part that floats, and only by this clearance. Moving and parked vehicles draw
#: their own clearance from ``SyntheticConfig.vehicle_clearance_range_m`` (default range = this value).
BODY_CLEARANCE_M = 0.3
#: Allowed range of the per-vehicle clearance (validated in ``SyntheticConfig``).
CLEARANCE_BOUNDS_M = (0.10, 0.40)
#: Body spans from the sill (road z = BODY_CLEARANCE_M) up to the cabin floor (rel. z 0.2, road z 1.0);
#: the cabin spans from there to the roof (rel. z 0.8, road z 1.6). Relative to the box centre.
_BODY_TOP_REL = 0.2
_BODY_BOTTOM_REL = BODY_CLEARANCE_M - CAR_CENTRE_Z_M  # -0.5 for the default clearance
_BODY_C = (0.0, 0.0, (_BODY_TOP_REL + _BODY_BOTTOM_REL) / 2.0)
_BODY_H = (2.3, 0.95, (_BODY_TOP_REL - _BODY_BOTTOM_REL) / 2.0)
_CABIN_C = (-0.5, 0.0, 0.5)
_CABIN_H = (1.1, 0.8, 0.3)
_WHEEL_C_Z = WHEEL_RADIUS_M - CAR_CENTRE_Z_M  # -0.47 rel. to box centre (bottom at -0.8 = road)
_WHEEL_H = (WHEEL_RADIUS_M, WHEEL_HALF_WIDTH_M, WHEEL_RADIUS_M)
#: Ego box centre in the ego frame. The ego origin is the ground point below the REAR axle, so the rear
#: wheels sit at ego x = 0 and the front wheels at x = WHEELBASE_M.
EGO_BOX_IN_EGO = (WHEELBASE_M / 2.0, 0.0, CAR_CENTRE_Z_M)
#: Largest lateral jitter that keeps a moving vehicle inside its lane (lane half width 1.75 - car half width 0.95)
#: and a parked vehicle inside the curb (outer edge at -9.2 m).
_LANE_SLACK_M = 0.8
_PARKED_SLACK_M = 0.25

#: Teacher chase templates: (yaw_deg, pitch_deg, height_m, follow_m). Jittered per frame.
TEACHER_TEMPLATES: Tuple[Tuple[float, float, float, float], ...] = (
    (0.0, 35.0, 7.0, 12.0),
    (25.0, 22.0, 5.5, 9.0),
    (-40.0, 50.0, 8.5, 16.0),
    (150.0, 15.0, 6.0, 10.0),
)
TEACHER_LIMITS = {"height_m": (5.0, 9.0), "pitch_deg": (10.0, 80.0), "follow_m": (6.0, 25.0)}

_PALETTE = np.array(
    [
        [0.75, 0.10, 0.10],  # red
        [0.10, 0.25, 0.70],  # blue
        [0.90, 0.90, 0.90],  # white
        [0.08, 0.08, 0.09],  # black
        [0.60, 0.62, 0.65],  # silver
        [0.90, 0.75, 0.10],  # yellow
        [0.10, 0.50, 0.20],  # green
        [0.90, 0.45, 0.10],  # orange
    ]
)
_EGO_COLOUR = (0.55, 0.58, 0.62)

_SUN = np.array([0.35, 0.25, 0.9])
_SUN = _SUN / np.linalg.norm(_SUN)
_ASPHALT = np.array([0.32, 0.32, 0.34])
_CONCRETE = np.array([0.56, 0.55, 0.53])
_TERRAIN = np.array([0.27, 0.34, 0.19])
_CURB_COL = np.array([0.62, 0.60, 0.58])
_WHITE = np.array([0.92, 0.92, 0.90])
_YELLOW = np.array([0.95, 0.78, 0.20])
_GLASS = np.array([0.07, 0.09, 0.12])
_ROOF = np.array([0.12, 0.12, 0.13])
_WINDOW = np.array([0.12, 0.15, 0.20])
_FOG = np.array([0.55, 0.57, 0.60])
_TYRE = (0.05, 0.05, 0.05)

_EPS_T = 1e-6
_LATTICE_N = 256
_LATTICE_CELL_M = 0.3


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticConfig:
    """Generator parameters. Defaults match ``configs/synthetic.yaml``."""

    seed: int = 1234
    n_frames: int = 20
    dt_s: float = 0.1
    town: str = "synthetic_arc_r300"
    ego_v0_mps: float = 10.0
    ego_speed_amp_mps: float = 1.5
    ego_speed_period_s: float = 25.0
    ego_lane_offset_m: float = -1.75
    road_radius_m: Optional[float] = 300.0
    lighting: str = "day"
    weather: str = "clear"
    noise_std: float = 2.0
    max_depth_m: float = 120.0
    jpeg_quality: int = 90
    teacher_views: int = 3
    teacher_width: int = 512
    teacher_height: int = 288
    teacher_fov_h_deg: float = 60.0
    # ---- Optional per-scene variation (P26). Every default reproduces the unvaried scene. ----
    # Each group draws from its own seeded RNG stream (vehicles: [seed, 3], rig: [seed, 4],
    # lighting: [seed, 5], vehicle clearance: [seed, 6]), so enabling one group does not change the others. Resolved values are
    # returned by SyntheticSimulator.variation_record() for the scene record.
    #: per-vehicle, per-axis (length, width, height) multiplicative scale range. Extent follows the geometry.
    vehicle_scale_range: Tuple[float, float] = (1.0, 1.0)
    #: uniform +-jitter (m) added to each vehicle's initial arc length s0.
    vehicle_s_jitter_m: float = 0.0
    #: uniform +-jitter (m) added to each vehicle's lateral offset d; clamped to stay in its lane / on the kerb.
    vehicle_lateral_jitter_m: float = 0.0
    #: uniform +-rotation (deg) of the sun direction about the vertical axis (day only).
    sun_azimuth_jitter_deg: float = 0.0
    #: range of a scalar on the day ambient term (0.40 nominal).
    ambient_scale_range: Tuple[float, float] = (1.0, 1.0)
    #: range of a scalar on the day Lambert term (0.55 nominal).
    diffuse_scale_range: Tuple[float, float] = (1.0, 1.0)
    #: per camera, uniform +-yaw/pitch/roll (deg) of the mount, composed in the camera body frame.
    #: Applied BEFORE the calibration is stored, so calibration.json is the rig the images were rendered with.
    rig_rotation_jitter_deg: float = 0.0
    #: per camera, uniform +-x/y/z (m) of the mount position in the ego frame.
    rig_translation_jitter_m: float = 0.0
    #: per-vehicle body clearance (sill height above the road, m): one uniform draw per moving and parked
    #: vehicle from this [lo, hi] range. The wheels stay on the road and the roof stays at the bbox top.
    #: The ego keeps BODY_CLEARANCE_M (no existing group varies the ego; its rig cameras never see its body).
    vehicle_clearance_range_m: Tuple[float, float] = (BODY_CLEARANCE_M, BODY_CLEARANCE_M)
    # ---- P3-G0 export options (opt-in; default False reproduces the pre-P3-G0 dataset byte for byte). ----
    #: Write the optional vehicle part geometry: ``targets/part/<camera>.png`` (uint8 part codes, see
    #: ``oracle_schema.PART_*``) and, in ``actors.json``, per vehicle ``body_clearance_m`` and ``parts``
    #: (body, cabin, four wheels in the actor frame). The rendered RGB/depth/semantic/instance are unchanged.
    export_part_geometry: bool = False

    #: Bounds for the variation parameters (validated in __post_init__).
    VARIATION_BOUNDS = {
        "vehicle_scale_range": (0.8, 1.25),
        "vehicle_s_jitter_m": (0.0, 10.0),
        "vehicle_lateral_jitter_m": (0.0, _LANE_SLACK_M),
        "sun_azimuth_jitter_deg": (0.0, 30.0),
        "ambient_scale_range": (0.5, 1.5),
        "diffuse_scale_range": (0.5, 1.5),
        "rig_rotation_jitter_deg": (0.0, 3.0),
        "rig_translation_jitter_m": (0.0, 0.1),
        "vehicle_clearance_range_m": CLEARANCE_BOUNDS_M,
    }

    def __post_init__(self) -> None:
        if self.lighting not in ("day", "night"):
            raise ValueError("lighting must be 'day' or 'night'")
        if self.weather not in ("clear", "rain"):
            raise ValueError("weather must be 'clear' or 'rain'")
        if not (2 <= self.teacher_views <= 4):
            raise ValueError("teacher_views must be in 2..4 (or the generator is misconfigured)")
        if self.n_frames < 1:
            raise ValueError("n_frames must be >= 1")
        if self.dt_s <= 0:
            raise ValueError("dt_s must be positive")
        if not (1.0 <= self.jpeg_quality <= 100):
            raise ValueError("jpeg_quality must be in 1..100")
        for name in ("vehicle_scale_range", "ambient_scale_range", "diffuse_scale_range", "vehicle_clearance_range_m"):
            pair = tuple(float(v) for v in getattr(self, name))
            object.__setattr__(self, name, pair)
        for name, (lo_b, hi_b) in self.VARIATION_BOUNDS.items():
            val = getattr(self, name)
            if isinstance(val, tuple):
                lo, hi = val
                if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                    raise ValueError(f"{name} must be a finite [lo, hi] with lo <= hi, got {val}")
                if lo < lo_b or hi > hi_b:
                    raise ValueError(f"{name} must lie within [{lo_b}, {hi_b}], got {val}")
            else:
                if not (math.isfinite(val) and lo_b <= val <= hi_b):
                    raise ValueError(f"{name} must be within [{lo_b}, {hi_b}], got {val}")

    @classmethod
    def from_dict(cls, data: dict) -> "SyntheticConfig":
        sc = data.get("scenario", {})
        eg = data.get("ego", {})
        rd = data.get("road", {})
        rn = data.get("render", {})
        tc = data.get("teacher", {})
        va = data.get("variation", {}) or {}
        ex = data.get("export", {}) or {}

        def _pair(key: str, default: Tuple[float, float]) -> Tuple[float, float]:
            if key not in va:
                return default
            v = va[key]
            if not isinstance(v, (list, tuple)) or len(v) != 2:
                raise ValueError(f"variation.{key} must be [lo, hi]")
            return (float(v[0]), float(v[1]))

        return cls(
            seed=int(sc.get("seed", 1234)),
            n_frames=int(sc.get("n_frames", 20)),
            dt_s=float(sc.get("dt_s", 0.1)),
            town=str(sc.get("town", "synthetic_arc_r300")),
            ego_v0_mps=float(eg.get("v0_mps", 10.0)),
            ego_speed_amp_mps=float(eg.get("speed_amp_mps", 1.5)),
            ego_speed_period_s=float(eg.get("speed_period_s", 25.0)),
            ego_lane_offset_m=float(eg.get("lane_offset_m", -1.75)),
            road_radius_m=(None if rd.get("radius_m") is None else float(rd["radius_m"])),
            lighting=str(rn.get("lighting", "day")),
            weather=str(rn.get("weather", "clear")),
            noise_std=float(rn.get("noise_std", 2.0)),
            max_depth_m=float(rn.get("max_depth_m", 120.0)),
            jpeg_quality=int(rn.get("jpeg_quality", 90)),
            teacher_views=int(tc.get("n_views", 3)),
            teacher_width=int(tc.get("width", 512)),
            teacher_height=int(tc.get("height", 288)),
            teacher_fov_h_deg=float(tc.get("fov_h_deg", 60.0)),
            vehicle_scale_range=_pair("vehicle_scale_range", (1.0, 1.0)),
            vehicle_s_jitter_m=float(va.get("vehicle_s_jitter_m", 0.0)),
            vehicle_lateral_jitter_m=float(va.get("vehicle_lateral_jitter_m", 0.0)),
            sun_azimuth_jitter_deg=float(va.get("sun_azimuth_jitter_deg", 0.0)),
            ambient_scale_range=_pair("ambient_scale_range", (1.0, 1.0)),
            diffuse_scale_range=_pair("diffuse_scale_range", (1.0, 1.0)),
            rig_rotation_jitter_deg=float(va.get("rig_rotation_jitter_deg", 0.0)),
            rig_translation_jitter_m=float(va.get("rig_translation_jitter_m", 0.0)),
            vehicle_clearance_range_m=_pair("vehicle_clearance_range_m", (BODY_CLEARANCE_M, BODY_CLEARANCE_M)),
            export_part_geometry=bool(ex.get("part_geometry", False)),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "SyntheticConfig":
        with Path(path).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)


def default_paths() -> Dict[str, Path]:
    """Repo-relative default config paths (works for an editable install from ``src/``)."""
    root = Path(__file__).resolve().parents[3]
    return {
        "synthetic": root / "configs" / "synthetic.yaml",
        "rig": root / "configs" / "cameras_6.yaml",
        "bev": root / "configs" / "bev.yaml",
    }


def make_rig(rig_yaml: Union[str, Path], scale: float = 1.0) -> RigParams:
    """Load the rig YAML, optionally scaling image sizes (intrinsics follow the FOV).

    ``scale`` < 1 is used by tests to keep fixtures small. Scaled sizes must be integers.
    """
    with Path(rig_yaml).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if scale != 1.0:
        for cam in data["cameras"]:
            w, h = cam["width"] * scale, cam["height"] * scale
            if abs(w - round(w)) > 1e-9 or abs(h - round(h)) > 1e-9:
                raise ValueError("scaled image size must be integral")
            cam["width"], cam["height"] = int(round(w)), int(round(h))
    return rig_from_dict(data)


# ---------------------------------------------------------------------------
# Road geometry (arc or straight) and ego/vehicle motion
# ---------------------------------------------------------------------------


class RoadGeometry:
    """Centreline in world (x, y) with road coordinates ``(s, d)``.

    Straight road: ``s = x``, ``d = y``. Arc of radius ``R`` (left curve, centre at ``(0, R)``):
    ``phi = s / R``, ``centre(s) = (R sin phi, R (1 - cos phi))``, and the left normal is
    ``(-sin phi, cos phi)``. Heading of the tangent is ``phi``.
    """

    def __init__(self, radius_m: Optional[float]):
        if radius_m is not None and (not math.isfinite(radius_m) or radius_m <= 0):
            raise ValueError("road radius must be positive or None")
        self.radius = None if radius_m is None else float(radius_m)

    def to_world(self, s, d) -> Tuple[np.ndarray, np.ndarray]:
        s = np.asarray(s, dtype=float)
        d = np.asarray(d, dtype=float)
        if self.radius is None:
            return s + 0.0 * d, d + 0.0 * s
        R = self.radius
        phi = s / R
        x = (R - d) * np.sin(phi)
        y = R - (R - d) * np.cos(phi)
        return x, y

    def to_road(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.radius is None:
            return x + 0.0 * y, y + 0.0 * x
        R = self.radius
        phi = np.arctan2(x, R - y)
        d = R - np.hypot(x, R - y)
        return R * phi, d

    def heading(self, s) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        if self.radius is None:
            return np.zeros_like(s)
        return s / self.radius


@dataclass(frozen=True)
class _EgoMotion:
    v0: float
    amp: float
    period: float
    lane_d: float

    @property
    def omega(self) -> float:
        return 2.0 * math.pi / self.period

    def s(self, t: float) -> float:
        w = self.omega
        return self.v0 * t + (self.amp / w) * (1.0 - math.cos(w * t))

    def v(self, t: float) -> float:
        return self.v0 + self.amp * math.sin(self.omega * t)


@dataclass(frozen=True)
class _VehicleSpec:
    actor_id: int
    name: str
    s0: float
    d: float
    speed: float
    direction: int  # +1 same as ego, -1 oncoming, 0 parked
    colour: Tuple[float, float, float]
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # per-axis (L, W, H) scale of the template
    clearance_m: float = BODY_CLEARANCE_M  # body sill height above the road (m)

    @property
    def dynamic(self) -> bool:
        return self.direction != 0

    def s(self, t: float) -> float:
        return self.s0 + self.direction * self.speed * t


# ---------------------------------------------------------------------------
# Primitive sets (oriented boxes) and renderer
# ---------------------------------------------------------------------------


@dataclass
class PrimSet:
    """Oriented boxes. ``centres`` and ``halves`` are in the world frame / box-local frame.

    ``style``: 0 plain, 1 building facade with windows, 2 vehicle body, 3 vehicle cabin (glass).
    ``instance``: instance id written into the instance map (actor id; 0 is reserved for stuff).
    ``dynamic``: True for vehicles that move (or the ego vehicle), used for occupancy class.
    ``part``: vehicle part code per box (``oracle_schema.PART_*``: 0 none, 1 body, 2 cabin, 3 wheel).
    It is carried to the render output only; it does not change any pixel value.
    """

    centres: np.ndarray
    yaws: np.ndarray
    halves: np.ndarray
    colours: np.ndarray
    semantic: np.ndarray
    instance: np.ndarray
    style: np.ndarray
    dynamic: np.ndarray
    part: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.part is None:
            self.part = np.zeros(self.yaws.shape[0], dtype=np.uint8)

    @classmethod
    def empty(cls) -> "PrimSet":
        return cls(
            centres=np.zeros((0, 3)),
            yaws=np.zeros((0,)),
            halves=np.zeros((0, 3)),
            colours=np.zeros((0, 3)),
            semantic=np.zeros((0,), dtype=np.uint8),
            instance=np.zeros((0,), dtype=np.int32),
            style=np.zeros((0,), dtype=np.int8),
            dynamic=np.zeros((0,), dtype=bool),
            part=np.zeros((0,), dtype=np.uint8),
        )

    @classmethod
    def from_items(cls, items: Sequence[dict]) -> "PrimSet":
        if not items:
            return cls.empty()
        return cls(
            centres=np.array([it["centre"] for it in items], dtype=float),
            yaws=np.array([it["yaw"] for it in items], dtype=float),
            halves=np.array([it["half"] for it in items], dtype=float),
            colours=np.array([it["colour"] for it in items], dtype=float),
            semantic=np.array([it["semantic"] for it in items], dtype=np.uint8),
            instance=np.array([it["instance"] for it in items], dtype=np.int32),
            style=np.array([it["style"] for it in items], dtype=np.int8),
            dynamic=np.array([it["dynamic"] for it in items], dtype=bool),
            part=np.array([int(it.get("part_code", PART_NONE)) for it in items], dtype=np.uint8),
        )

    @classmethod
    def concat(cls, sets: Sequence["PrimSet"]) -> "PrimSet":
        sets = [s for s in sets if len(s)]
        if not sets:
            return cls.empty()
        return cls(
            centres=np.concatenate([s.centres for s in sets]),
            yaws=np.concatenate([s.yaws for s in sets]),
            halves=np.concatenate([s.halves for s in sets]),
            colours=np.concatenate([s.colours for s in sets]),
            semantic=np.concatenate([s.semantic for s in sets]),
            instance=np.concatenate([s.instance for s in sets]),
            style=np.concatenate([s.style for s in sets]),
            dynamic=np.concatenate([s.dynamic for s in sets]),
            part=np.concatenate([s.part for s in sets]),
        )

    def __len__(self) -> int:
        return int(self.yaws.shape[0])


@dataclass(frozen=True)
class RenderSettings:
    lighting: str = "day"
    weather: str = "clear"
    noise_std: float = 2.0
    max_depth_m: float = 120.0
    #: Unit sun direction (world frame, towards the sun). None = the fixed module sun.
    sun_dir: Optional[Tuple[float, float, float]] = None
    #: Scalars on the day ambient (0.40) and Lambert (0.55) terms. 1.0 = unvaried.
    ambient_scale: float = 1.0
    diffuse_scale: float = 1.0


@dataclass
class RenderOutput:
    """Per-view render result. ``depth`` is z-depth in metres, NaN where no valid surface."""

    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32
    semantic: np.ndarray  # (H, W) uint8
    instance: np.ndarray  # (H, W) int32
    #: (H, W) uint8 vehicle part code of the visible surface (``oracle_schema.PART_*``); 0 for non-vehicle surfaces.
    part: Optional[np.ndarray] = None


def _pixel_bbox(c, yaw, half, o, Rwc, K, W, H):
    """Conservative pixel bounding box ``(u0, u1, v0, v1)`` of an oriented box, or None."""
    R = rot_z(float(yaw))
    signs = np.array([[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)])
    corners = c[None, :] + (signs * half[None, :]) @ R.T
    pc = (corners - o[None, :]) @ Rwc
    z = pc[:, 2]
    if np.all(z <= 0.0):
        return None
    if np.any(z < 0.05):
        return (0, W, 0, H)  # straddles the image plane: scan the full image
    u = K[0, 0] * pc[:, 0] / z + K[0, 2]
    v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    u0 = max(0, int(math.floor(u.min())) - 1)
    u1 = min(W, int(math.ceil(u.max())) + 2)
    v0 = max(0, int(math.floor(v.min())) - 1)
    v1 = min(H, int(math.ceil(v.max())) + 2)
    if u0 >= u1 or v0 >= v1:
        return None
    return u0, u1, v0, v1


def _ground_material(x: np.ndarray, y: np.ndarray, road: RoadGeometry, lattice: np.ndarray):
    """Albedo (n, 3) and semantic id (n,) of ground points at world (x, y)."""
    s, d = road.to_road(x, y)
    ad = np.abs(d)
    n = x.shape[0]
    ix = np.mod(np.floor(x / _LATTICE_CELL_M).astype(np.int64), _LATTICE_N)
    iy = np.mod(np.floor(y / _LATTICE_CELL_M).astype(np.int64), _LATTICE_N)
    noise = lattice[ix, iy]  # in [0.9, 1.1]

    alb = np.empty((n, 3))
    sem = np.full(n, SEM_TERRAIN, dtype=np.uint8)
    alb[:] = _TERRAIN * noise[:, None]

    m_curb = (ad > ROAD_HALF_M) & (ad <= CURB_OUTER_M)
    alb[m_curb] = _CURB_COL
    sem[m_curb] = SEM_CURB

    m_walk = (ad > CURB_OUTER_M) & (ad <= SIDEWALK_OUTER_M)
    joint = (np.mod(s, 1.5) < 0.05) | (np.mod(d, 1.5) < 0.05)
    walk_col = _CONCRETE[None, :] * noise[m_walk, None] * np.where(joint[m_walk], 0.7, 1.0)[:, None]
    alb[m_walk] = walk_col
    sem[m_walk] = SEM_SIDEWALK

    m_road = ad <= ROAD_HALF_M
    alb[m_road] = _ASPHALT * noise[m_road, None]
    sem[m_road] = SEM_ROAD

    # Lane markings (only inside the road).
    centre_dash = m_road & (ad < 0.09) & (np.mod(s, 12.0) < 6.0)
    lane_dash = m_road & (np.abs(ad - 3.5) < 0.07) & (np.mod(s, 6.0) < 3.0)
    edge_solid = m_road & (np.abs(ad - 8.7) < 0.08)
    alb[centre_dash] = _YELLOW
    sem[centre_dash] = SEM_LANE
    alb[lane_dash | edge_solid] = _WHITE
    sem[lane_dash | edge_solid] = SEM_LANE
    return alb, sem


def render_view(
    prims: PrimSet,
    road: RoadGeometry,
    lattice: np.ndarray,
    T_world_cam: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    settings: RenderSettings,
    T_world_ego: np.ndarray,
    rng: np.random.Generator,
) -> RenderOutput:
    """Render one pinhole view of the world by ray casting.

    Args:
        prims: oriented boxes visible to this view (caller decides whether the ego body is included).
        road: road geometry (for ground texture).
        lattice: (256, 256) ground noise lattice.
        T_world_cam: ``T_world_camera`` (optical frame -> world).
        K: 3x3 intrinsics. Pixel centres are integers (matches ``geometry.projection``).
        width, height: image size.
        settings: lighting, weather, noise and depth-cutoff settings.
        T_world_ego: ego pose (for headlights at night).
        rng: noise generator.
    """
    o = np.asarray(T_world_cam, dtype=float)[:3, 3]
    Rwc = np.asarray(T_world_cam, dtype=float)[:3, :3]
    uv = pixel_grid(width, height)
    dc = np.empty((height, width, 3))
    dc[..., 0] = (uv[..., 0] - K[0, 2]) / K[0, 0]
    dc[..., 1] = (uv[..., 1] - K[1, 2]) / K[1, 1]
    dc[..., 2] = 1.0
    dw = dc @ Rwc.T  # (H, W, 3) world-space ray directions, parameter t == z-depth

    best_t = np.full((height, width), np.inf)
    best_p = np.full((height, width), -1, dtype=np.int32)
    best_n = np.zeros((height, width, 3))

    for i in range(len(prims)):
        bb = _pixel_bbox(prims.centres[i], prims.yaws[i], prims.halves[i], o, Rwc, K, width, height)
        if bb is None:
            continue
        u0, u1, v0, v1 = bb
        Rl = rot_z(float(prims.yaws[i]))
        dl = dw[v0:v1, u0:u1] @ Rl  # direction in the box frame
        ol = (o - prims.centres[i]) @ Rl
        h = prims.halves[i]
        safe = np.where(np.abs(dl) < 1e-12, np.where(dl < 0, -1e-12, 1e-12), dl)
        inv = 1.0 / safe
        t1 = (-h - ol) * inv
        t2 = (h - ol) * inv
        tmin3 = np.minimum(t1, t2)
        tmax3 = np.maximum(t1, t2)
        t_enter = tmin3.max(axis=-1)
        k_axis = tmin3.argmax(axis=-1)
        t_exit = tmax3.min(axis=-1)
        hit = (t_exit >= t_enter) & (t_enter > _EPS_T)
        cur = best_t[v0:v1, u0:u1]
        better = hit & (t_enter < cur)
        if not np.any(better):
            continue
        cur[better] = t_enter[better]
        best_p[v0:v1, u0:u1][better] = i
        sign_k = -np.sign(np.take_along_axis(dl, k_axis[..., None], axis=-1))  # entering face normal
        n_l = np.zeros(dl.shape)
        np.put_along_axis(n_l, k_axis[..., None], sign_k, axis=-1)
        n_w = n_l @ Rl.T
        best_n[v0:v1, u0:u1][better] = n_w[better]

    # Ground plane z = 0.
    dz = dw[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(dz < -1e-12, -o[2] / dz, np.inf)
    tg = np.where(tg > _EPS_T, tg, np.inf)

    t_flat = np.where(tg < best_t, tg, best_t).reshape(-1)
    is_ground = (tg < best_t).reshape(-1)
    pid = np.where(is_ground, -1, best_p.reshape(-1))
    normal = best_n.reshape(-1, 3).copy()
    normal[is_ground] = (0.0, 0.0, 1.0)
    dwf = dw.reshape(-1, 3)
    N = t_flat.shape[0]

    hit_idx = np.flatnonzero(np.isfinite(t_flat))
    albedo = np.zeros((N, 3))
    semantic = np.zeros(N, dtype=np.uint8)
    instance = np.zeros(N, dtype=np.int32)
    part_out = np.zeros(N, dtype=np.uint8)
    colour_out = np.zeros((N, 3))

    if hit_idx.size:
        g_idx = hit_idx[is_ground[hit_idx]]
        p_idx = hit_idx[~is_ground[hit_idx]]
        if g_idx.size:
            Pg = o[None, :] + t_flat[g_idx, None] * dwf[g_idx]
            alb_g, sem_g = _ground_material(Pg[:, 0], Pg[:, 1], road, lattice)
            albedo[g_idx] = alb_g
            semantic[g_idx] = sem_g
            normal[g_idx] = (0.0, 0.0, 1.0)
        if p_idx.size:
            p = pid[p_idx]
            alb_p = prims.colours[p].copy()
            Pp = o[None, :] + t_flat[p_idx, None] * dwf[p_idx]
            style = prims.style[p]
            semantic[p_idx] = prims.semantic[p]
            instance[p_idx] = prims.instance[p]
            part_out[p_idx] = prims.part[p]
            # Local coordinates for facade and glass patterns.
            ctr = prims.centres[p]
            yaw = prims.yaws[p]
            hh = prims.halves[p]
            cs, sn = np.cos(yaw), np.sin(yaw)
            rel = Pp - ctr
            lx = cs * rel[:, 0] + sn * rel[:, 1]
            ly = -sn * rel[:, 0] + cs * rel[:, 1]
            lz = rel[:, 2]
            nrm = normal[p_idx]
            m_b = style == 1
            if np.any(m_b):
                win = (np.mod(lz[m_b] + hh[m_b, 2], 3.2) > 0.8) & (np.mod(lx[m_b] + ly[m_b] + 500.0, 3.0) > 0.6)
                col_b = alb_p[m_b]
                col_b[win] = _WINDOW
                alb_p[m_b] = col_b
            m_c = (style == 3) & (np.abs(nrm[:, 2]) < 0.5)
            alb_p[m_c] = _GLASS
            m_roof = (style == 3) & (np.abs(nrm[:, 2]) >= 0.5)
            alb_p[m_roof] = _ROOF
            albedo[p_idx] = alb_p
            normal[p_idx] = nrm

        # Lighting on hit pixels.
        sun = _SUN if settings.sun_dir is None else np.asarray(settings.sun_dir, dtype=float)
        diff = np.clip(normal[hit_idx] @ sun, 0.0, None)
        alb_h = albedo[hit_idx]
        if settings.weather == "rain":
            alb_h = alb_h * 0.85
        if settings.lighting == "day":
            lit = alb_h * (0.40 * settings.ambient_scale + (0.55 * diff) * settings.diffuse_scale)[:, None]
        else:
            # Dim ambient + headlight glow in front of the ego vehicle.
            T_we = np.asarray(T_world_ego, dtype=float)
            Pw = o[None, :] + t_flat[hit_idx, None] * dwf[hit_idx]
            pe = (Pw - T_we[:3, 3]) @ T_we[:3, :3]
            xe, ye = pe[:, 0], pe[:, 1]
            glow = 1.1 * np.exp(-(((xe - 8.0) / 9.0) ** 2) - (ye / 3.2) ** 2) * (xe > -2.0)
            lit = alb_h * (0.10 + 0.04 * diff)[:, None] + alb_h * glow[:, None]
        t_h = t_flat[hit_idx]
        if settings.weather == "rain":
            f = (1.0 - np.exp(-t_h / 220.0)) * 0.4
            lit = lit * (1.0 - f)[:, None] + _FOG[None, :] * f[:, None]
        colour_out[hit_idx] = lit

    # Sky for rays with no surface.
    sky_idx = np.flatnonzero(~np.isfinite(t_flat))
    if sky_idx.size:
        e = dwf[sky_idx, 2] / np.linalg.norm(dwf[sky_idx], axis=-1)
        tt = np.clip(e * 2.5, 0.0, 1.0)[:, None]
        horizon = np.array([0.75, 0.84, 0.93])
        zenith = np.array([0.25, 0.45, 0.82])
        col = horizon[None, :] * (1 - tt) + zenith[None, :] * tt
        if settings.lighting == "night":
            col = col * 0.05
        colour_out[sky_idx] = col

    rgb = np.clip(colour_out, 0.0, 1.0) * 255.0
    if settings.noise_std > 0:
        rgb = rgb + rng.normal(0.0, settings.noise_std, size=rgb.shape)
    rgb_u8 = np.clip(np.rint(rgb), 0, 255).astype(np.uint8).reshape(height, width, 3)

    depth_flat = np.where(np.isfinite(t_flat) & (t_flat <= settings.max_depth_m), t_flat, np.nan)
    depth = depth_flat.astype(np.float32).reshape(height, width)
    return RenderOutput(
        rgb=rgb_u8,
        depth=depth,
        semantic=semantic.reshape(height, width),
        instance=instance.reshape(height, width),
        part=part_out.reshape(height, width),
    )


# ---------------------------------------------------------------------------
# Scene construction
# ---------------------------------------------------------------------------


def _body_box_rel(clearance_m: float, sz: float):
    """Body centre and half size relative to the box centre, in UNSCALED template units.

    The body sill sits at ``clearance_m`` metres above the road AFTER the z scale ``sz`` (the box centre is at
    ``CAR_CENTRE_Z_M * sz``), so the unscaled sill is ``clearance_m / sz``. The body top stays at road z = 1.0 (the
    cabin floor). For the default clearance and ``sz = 1`` this is exactly ``(_BODY_C, _BODY_H)``.
    """
    bottom = (float(clearance_m) / sz) - CAR_CENTRE_Z_M
    c = (0.0, 0.0, (_BODY_TOP_REL + bottom) / 2.0)
    h = (2.3, 0.95, (_BODY_TOP_REL - bottom) / 2.0)
    return c, h


def _vehicle_template(scale: Tuple[float, float, float] = (1.0, 1.0, 1.0), clearance_m: float = BODY_CLEARANCE_M):
    """Boxes of one vehicle in the actor frame (origin = box centre), scaled per axis about that centre.

    Returns ``(centre, half, style, part)`` tuples: body (style 2), cabin (style 3) and four wheels
    (style 0, part ``"wheel"``). With ``scale = (1, 1, 1)`` and the default clearance the body/cabin are the
    module constants. The body sill is at ``clearance_m`` road height; the wheels are unchanged. Their top is
    ``2 * WHEEL_RADIUS_M * sz >= 0.528 m`` for every allowed scale (``sz >= 0.8``), which is above the largest
    allowed clearance (0.40 m), so the wheels overlap the sill and need no radius change.
    """
    sx, sy, sz = (float(v) for v in scale)
    body_c, body_h = _body_box_rel(clearance_m, sz)
    parts = [(body_c, body_h, 2, "body"), (_CABIN_C, _CABIN_H, 3, "cabin")]
    for x_axle in (+WHEELBASE_M / 2.0, -WHEELBASE_M / 2.0):
        for y_track in (+TRACK_M / 2.0, -TRACK_M / 2.0):
            parts.append(((x_axle, y_track, _WHEEL_C_Z), _WHEEL_H, 0, "wheel"))
    return [
        ((c[0] * sx, c[1] * sy, c[2] * sz), (h[0] * sx, h[1] * sy, h[2] * sz), style, part)
        for c, h, style, part in parts
    ]


def _scaled_extent(scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> Tuple[float, float, float]:
    """Full oracle box size of a vehicle with the given per-axis scale."""
    return tuple(float(e * s) for e, s in zip(VEHICLE_EXTENT_M, scale))


def _vehicle_items(
    T_box: np.ndarray,
    colour,
    actor_id: int,
    dynamic: bool,
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    clearance_m: float = BODY_CLEARANCE_M,
) -> List[dict]:
    """Body, cabin and four wheel boxes for a vehicle whose box-centre frame is ``T_box`` (world).

    Wheels carry the vehicle's semantic class and instance id (SEM_VEHICLE, ``actor_id``).
    """
    yaw = math.atan2(T_box[1, 0], T_box[0, 0])
    items = []
    for c_loc, h, style, part in _vehicle_template(scale, clearance_m):
        col = _TYRE if part == "wheel" else colour
        centre = (T_box @ np.array([c_loc[0], c_loc[1], c_loc[2], 1.0]))[:3]
        items.append(
            dict(
                centre=centre,
                yaw=yaw,
                half=h,
                colour=col,
                semantic=SEM_VEHICLE,
                instance=actor_id,
                style=style,
                dynamic=dynamic,
                part_code=PART_CODE_OF[part],
            )
        )
    return items


def _part_records(scale: Tuple[float, float, float] = (1.0, 1.0, 1.0), clearance_m: float = BODY_CLEARANCE_M) -> List[dict]:
    """Body, cabin and four wheel sub-boxes in the ACTOR frame (origin = whole-box centre), for ``actors.json``."""
    out = []
    for c_loc, h, _style, part in _vehicle_template(scale, clearance_m):
        out.append(
            dict(
                part=part,
                centre_actor_m=[float(c_loc[0]), float(c_loc[1]), float(c_loc[2])],
                extent_m=[float(2.0 * h[0]), float(2.0 * h[1]), float(2.0 * h[2])],
            )
        )
    return out


class SyntheticSimulator:
    """Deterministic procedural world plus renderer. Frame ``k`` depends only on ``(seed, k)``.

    ``render(frame_id)`` returns an ``(InferenceFrame, OracleTargets)`` pair. ``step()`` renders the
    next frame and advances the internal counter. The inference half never references the oracle.
    """

    def __init__(
        self,
        config: Optional[SyntheticConfig] = None,
        rig: Optional[RigParams] = None,
        bev: Optional[BevGridSpec] = None,
    ):
        self.cfg = config or SyntheticConfig()
        if rig is None:
            rig = make_rig(default_paths()["rig"])
        if bev is None:
            bev = BevGridSpec.from_yaml(default_paths()["bev"])
        # Rig perturbation (optional) happens BEFORE the calibration is serialised, so the stored
        # calibration is the rig that the images are rendered with.
        rig, self._rig_jitter = self._perturb_rig(rig)
        self.rig = rig
        self.bev = bev
        self.road = RoadGeometry(self.cfg.road_radius_m)
        self._rig_cal: RigCalibration = rig_calibration_from_params(rig)
        self._lighting = self._draw_lighting()
        self._settings = RenderSettings(
            lighting=self.cfg.lighting,
            weather=self.cfg.weather,
            noise_std=self.cfg.noise_std,
            max_depth_m=self.cfg.max_depth_m,
            sun_dir=self._lighting["sun_dir"],
            ambient_scale=self._lighting["ambient_scale"],
            diffuse_scale=self._lighting["diffuse_scale"],
        )
        self._ego = _EgoMotion(
            v0=self.cfg.ego_v0_mps,
            amp=self.cfg.ego_speed_amp_mps,
            period=self.cfg.ego_speed_period_s,
            lane_d=self.cfg.ego_lane_offset_m,
        )
        rng = np.random.default_rng([self.cfg.seed, 1])
        self._lattice = rng.uniform(0.9, 1.1, size=(_LATTICE_N, _LATTICE_N))
        self._vehicles = self._apply_vehicle_variation(self._build_vehicle_specs(rng))
        self._static_items, self._static_actors = self._build_static(rng)
        self._static_prims = PrimSet.from_items(self._static_items)
        self._next_frame = 0

    # -- variation (P26, all optional; defaults leave the scene unchanged) -------

    def _perturb_rig(self, rig: RigParams):
        """Per-camera mount jitter, applied to the rig before it is serialised (see SyntheticConfig).

        The rotation is composed on the camera BODY frame (the mount convention of cameras_6.yaml), i.e.
        ``T_ego_cam' = T_lin @ T_ego_cam @ inv(T_BODY_OPTICAL) @ Rpert @ T_BODY_OPTICAL``, and the
        translation is added in the ego frame. Returns ``(rig, record)``; ``record`` is empty when no jitter.
        """
        cfg = self.cfg
        if cfg.rig_rotation_jitter_deg == 0.0 and cfg.rig_translation_jitter_m == 0.0:
            return rig, {}
        rng = np.random.default_rng([cfg.seed, 4])
        cams = {}
        record: Dict[str, dict] = {}
        for name, cam in rig.cameras.items():
            ypr = rng.uniform(-cfg.rig_rotation_jitter_deg, cfg.rig_rotation_jitter_deg, size=3)
            xyz = rng.uniform(-cfg.rig_translation_jitter_m, cfg.rig_translation_jitter_m, size=3)
            R_pert = make_T(rotation_from_ypr(float(ypr[0]), float(ypr[1]), float(ypr[2]), degrees=True), [0.0, 0.0, 0.0])
            T_lin = make_T(np.eye(3), [float(xyz[0]), float(xyz[1]), float(xyz[2])])
            T_new = T_lin @ cam.T_ego_cam @ invert(T_BODY_OPTICAL) @ R_pert @ T_BODY_OPTICAL
            cams[name] = _dc_replace(cam, T_ego_cam=T_new)
            record[name] = {
                "ypr_deg": [float(v) for v in ypr],
                "xyz_m": [float(v) for v in xyz],
            }
        return _dc_replace(rig, cameras=cams), record

    def _draw_lighting(self) -> dict:
        """Per-scene sun azimuth and day ambient/diffuse scalars (own RNG stream [seed, 5])."""
        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, 5])
        az = float(rng.uniform(-cfg.sun_azimuth_jitter_deg, cfg.sun_azimuth_jitter_deg))
        amb = float(rng.uniform(cfg.ambient_scale_range[0], cfg.ambient_scale_range[1]))
        dif = float(rng.uniform(cfg.diffuse_scale_range[0], cfg.diffuse_scale_range[1]))
        sun = None
        if az != 0.0:
            sun = tuple(float(v) for v in (rot_z(math.radians(az)) @ _SUN))
        return dict(sun_azimuth_deg=az, sun_dir=sun, ambient_scale=amb, diffuse_scale=dif)

    def _apply_vehicle_variation(self, specs: List[_VehicleSpec]) -> List[_VehicleSpec]:
        """Per-vehicle scale (L, W, H), s0 jitter, lateral jitter (stream [seed, 3]) and body clearance (stream [seed, 6]).

        The clearance has its own stream, so the draws of the other vehicle values do not change with it.
        """
        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, 3])
        rng_clear = np.random.default_rng([cfg.seed, 6])
        c_lo, c_hi = cfg.vehicle_clearance_range_m
        out: List[_VehicleSpec] = []
        for sp in specs:
            scale = tuple(float(rng.uniform(cfg.vehicle_scale_range[0], cfg.vehicle_scale_range[1])) for _ in range(3))
            ds = float(rng.uniform(-cfg.vehicle_s_jitter_m, cfg.vehicle_s_jitter_m))
            slack = _LANE_SLACK_M if sp.dynamic else _PARKED_SLACK_M
            lim = min(cfg.vehicle_lateral_jitter_m, slack)
            dd = float(rng.uniform(-lim, lim))
            clearance = float(rng_clear.uniform(c_lo, c_hi))
            out.append(_dc_replace(sp, s0=sp.s0 + ds, d=sp.d + dd, scale=scale, clearance_m=clearance))
        return out

    def variation_record(self) -> dict:
        """Resolved per-scene variation values (JSON-serialisable). Empty groups mean 'unvaried'."""
        cfg = self.cfg
        return {
            "config": {
                "vehicle_scale_range": list(cfg.vehicle_scale_range),
                "vehicle_s_jitter_m": cfg.vehicle_s_jitter_m,
                "vehicle_lateral_jitter_m": cfg.vehicle_lateral_jitter_m,
                "sun_azimuth_jitter_deg": cfg.sun_azimuth_jitter_deg,
                "ambient_scale_range": list(cfg.ambient_scale_range),
                "diffuse_scale_range": list(cfg.diffuse_scale_range),
                "rig_rotation_jitter_deg": cfg.rig_rotation_jitter_deg,
                "rig_translation_jitter_m": cfg.rig_translation_jitter_m,
                "vehicle_clearance_range_m": list(cfg.vehicle_clearance_range_m),
            },
            "lighting": {
                "sun_azimuth_deg": self._lighting["sun_azimuth_deg"],
                "sun_dir": None if self._lighting["sun_dir"] is None else list(self._lighting["sun_dir"]),
                "ambient_scale": self._lighting["ambient_scale"],
                "diffuse_scale": self._lighting["diffuse_scale"],
            },
            "rig_jitter": self._rig_jitter,
            "vehicles": [
                {
                    "actor_id": sp.actor_id,
                    "name": sp.name,
                    "s0_m": sp.s0,
                    "d_m": sp.d,
                    "scale_lwh": list(sp.scale),
                    "clearance_m": sp.clearance_m,
                    "extent_m": list(_scaled_extent(sp.scale)),
                }
                for sp in self._vehicles
            ],
        }

    # -- scene -----------------------------------------------------------------

    def _build_vehicle_specs(self, rng: np.random.Generator) -> List[_VehicleSpec]:
        base = [
            ("mover_same_lane_slow", 30.0, LANE_CENTRES_M["right_1"], +1, 6.0),
            ("mover_same_lane2_fast", -15.0, LANE_CENTRES_M["right_2"], +1, 12.5),
            ("mover_oncoming_near", 80.0, LANE_CENTRES_M["left_1"], -1, 9.0),
            ("mover_oncoming_far", 140.0, LANE_CENTRES_M["left_2"], -1, 11.0),
            ("mover_same_lane2_mid", 70.0, LANE_CENTRES_M["right_2"], +1, 8.0),
        ]
        colour_order = rng.permutation(len(_PALETTE))
        specs: List[_VehicleSpec] = []
        for k, (name, s0, d, direction, speed) in enumerate(base):
            s0 = s0 + float(rng.uniform(-2.0, 2.0))
            speed = speed + float(rng.uniform(-0.5, 0.5))
            colour = tuple(float(c) for c in _PALETTE[colour_order[k % len(_PALETTE)]])
            specs.append(_VehicleSpec(2 + k, name, s0, d, speed, direction, colour))
        specs.append(
            _VehicleSpec(
                2 + len(base),
                "parked_shoulder",
                12.0,
                PARKED_D_M,
                0.0,
                0,
                tuple(float(c) for c in _PALETTE[colour_order[len(base) % len(_PALETTE)]]),
            )
        )
        return specs

    def _build_static(self, rng: np.random.Generator):
        """Buildings (both sides of the road) and poles. Fixed for the whole scene."""
        items: List[dict] = []
        actors: List[dict] = []
        k_b = 0
        for side in (-1.0, 1.0):
            s = -170.0
            while s < 170.0:
                L = float(rng.uniform(8.0, 18.0))
                D = float(rng.uniform(8.0, 12.0))
                H = float(rng.uniform(6.0, 24.0))
                d_c = side * (13.0 + D / 2.0)
                s_c = s + L / 2.0
                x, y = self.road.to_world(s_c, d_c)
                yaw = float(self.road.heading(s_c))
                colour = tuple(float(c) for c in rng.uniform(0.35, 0.75, size=3))
                aid = _BUILDING_ID_BASE + (100 if side > 0 else 0) + k_b
                items.append(
                    dict(
                        centre=[float(x), float(y), H / 2.0],
                        yaw=yaw,
                        half=(L / 2.0, D / 2.0, H / 2.0),
                        colour=colour,
                        semantic=SEM_BUILDING,
                        instance=aid,
                        style=1,
                        dynamic=False,
                    )
                )
                actors.append(
                    dict(
                        actor_id=aid,
                        class_name="building",
                        is_dynamic=False,
                        centre=[float(x), float(y), H / 2.0],
                        yaw=yaw,
                        extent=(L, D, H),
                    )
                )
                s += L + float(rng.uniform(2.0, 6.0))
                k_b += 1
        k_p = 0
        for s_p in np.arange(-165.0, 170.0, 30.0):
            for side in (-1.0, 1.0):
                x, y = self.road.to_world(float(s_p), side * 10.6)
                yaw = float(self.road.heading(float(s_p)))
                aid = _POLE_ID_BASE + k_p
                items.append(
                    dict(
                        centre=[float(x), float(y), 3.0],
                        yaw=yaw,
                        half=(0.15, 0.15, 3.0),
                        colour=(0.5, 0.5, 0.55),
                        semantic=SEM_POLE,
                        instance=aid,
                        style=0,
                        dynamic=False,
                    )
                )
                actors.append(
                    dict(
                        actor_id=aid,
                        class_name="pole",
                        is_dynamic=False,
                        centre=[float(x), float(y), 3.0],
                        yaw=yaw,
                        extent=(0.3, 0.3, 6.0),
                    )
                )
                k_p += 1
        return items, actors

    # -- per-frame state -------------------------------------------------------

    def _time_of(self, frame_id: int) -> float:
        return round(frame_id * self.cfg.dt_s, 6)

    def _frame_state(self, frame_id: int):
        t = self._time_of(frame_id)
        s_e = self._ego.s(t)
        v_e = self._ego.v(t)
        x_e, y_e = self.road.to_world(s_e, self._ego.lane_d)
        x_e, y_e = float(x_e), float(y_e)
        phi_e = float(self.road.heading(s_e))
        T_we = make_T(rot_z(phi_e), [x_e, y_e, 0.0])
        T_box_ego = T_we @ make_T(np.eye(3), list(EGO_BOX_IN_EGO))

        # Dynamic vehicles at time t.
        veh_items: List[dict] = []
        veh_actor_rows: List[dict] = []
        for spec in self._vehicles:
            s = spec.s(t)
            x, y = self.road.to_world(s, spec.d)
            heading = float(self.road.heading(s))
            if spec.direction < 0:
                heading += math.pi
            # Box centre at half the (scaled) height above the road: the oracle bbox bottom is z = 0.
            T_box = make_T(rot_z(heading), [float(x), float(y), CAR_CENTRE_Z_M * spec.scale[2]])
            veh_items += _vehicle_items(T_box, spec.colour, spec.actor_id, spec.dynamic, spec.scale, spec.clearance_m)
            veh_actor_rows.append(
                dict(
                    actor_id=spec.actor_id,
                    class_name="vehicle",
                    is_dynamic=spec.dynamic,
                    T=T_box,
                    extent=_scaled_extent(spec.scale),
                    clearance_m=spec.clearance_m,
                    scale=spec.scale,
                )
            )
        veh_prims = PrimSet.from_items(veh_items)
        base = PrimSet.concat([self._static_prims, veh_prims])
        ego_prims = PrimSet.from_items(_vehicle_items(T_box_ego, _EGO_COLOUR, EGO_ACTOR_ID, True))
        return dict(
            t=t,
            v_e=v_e,
            phi_e=phi_e,
            T_we=T_we,
            T_box_ego=T_box_ego,
            base=base,
            ego_prims=ego_prims,
            veh_actor_rows=veh_actor_rows,
        )

    def _teacher_poses(self, frame_id: int, T_we: np.ndarray) -> List[Tuple[str, np.ndarray, dict]]:
        rng = np.random.default_rng([self.cfg.seed, frame_id, 7])
        out = []
        for j in range(self.cfg.teacher_views):
            yaw0, pitch0, h0, f0 = TEACHER_TEMPLATES[j % len(TEACHER_TEMPLATES)]
            yaw = yaw0 + float(rng.uniform(-10.0, 10.0))
            pitch = float(np.clip(pitch0 + rng.uniform(-3.0, 3.0), *TEACHER_LIMITS["pitch_deg"]))
            height = float(np.clip(h0 + rng.uniform(-0.5, 0.5), *TEACHER_LIMITS["height_m"]))
            follow = float(np.clip(f0 + rng.uniform(-1.0, 1.0), *TEACHER_LIMITS["follow_m"]))
            T_wv = chase_camera_pose(T_we, yaw_deg=yaw, pitch_deg=pitch, height_m=height, follow_distance_m=follow)
            params = dict(yaw_deg=yaw, pitch_deg=pitch, height_m=height, follow_distance_m=follow)
            out.append((f"tv{j:02d}", T_wv, params))
        return out

    # -- public ----------------------------------------------------------------

    @property
    def n_frames(self) -> int:
        return self.cfg.n_frames

    @property
    def rig_calibration(self) -> RigCalibration:
        return self._rig_cal

    def reset(self) -> None:
        self._next_frame = 0

    def step(self) -> Tuple[InferenceFrame, OracleTargets]:
        """Render the next frame. Raises ``StopIteration`` after ``n_frames``."""
        if self._next_frame >= self.cfg.n_frames:
            raise StopIteration
        pair = self.render(self._next_frame)
        self._next_frame += 1
        return pair

    def __iter__(self):
        self.reset()
        while True:
            try:
                yield self.step()
            except StopIteration:
                return

    def scene_metadata(self, scene_id: str, split: str) -> SceneMetadata:
        return SceneMetadata(
            schema_version=SCHEMA_VERSION,
            dataset_version=SCHEMA_VERSION,
            scene_id=scene_id,
            split=split,
            weather=self.cfg.weather,
            town=self.cfg.town,
            seed=self.cfg.seed,
            generator=f"openrealityview.datasets.synthetic/{SCHEMA_VERSION} lighting={self.cfg.lighting}",
            is_synthetic_fixture=True,
        )

    def render(self, frame_id: int) -> Tuple[InferenceFrame, OracleTargets]:
        """Render one synchronized frame: six rig cameras plus teacher views plus oracle targets."""
        if frame_id < 0:
            raise ValueError("frame_id must be >= 0")
        cfg = self.cfg
        st = self._frame_state(frame_id)
        t, T_we = st["t"], st["T_we"]

        images: Dict[str, np.ndarray] = {}
        depth: Dict[str, np.ndarray] = {}
        semantic: Dict[str, np.ndarray] = {}
        instance: Dict[str, np.ndarray] = {}
        part: Dict[str, np.ndarray] = {}
        for k, cam in enumerate(self.rig):
            rng = np.random.default_rng([cfg.seed, frame_id, 100 + k])
            T_wc = T_we @ cam.T_ego_cam
            out = render_view(
                st["base"], self.road, self._lattice, T_wc, cam.K, cam.width, cam.height,
                self._settings, T_we, rng,
            )
            images[cam.name] = out.rgb
            depth[cam.name] = out.depth
            semantic[cam.name] = out.semantic
            instance[cam.name] = out.instance
            if cfg.export_part_geometry:
                part[cam.name] = out.part

        teacher_prims = PrimSet.concat([st["base"], st["ego_prims"]])
        vposes: List[VirtualCameraPose] = []
        vrgb: Dict[str, np.ndarray] = {}
        K_t = K_from_fov(cfg.teacher_width, cfg.teacher_height, cfg.teacher_fov_h_deg)
        for j, (pose_id, T_wv, p) in enumerate(self._teacher_poses(frame_id, T_we)):
            rng = np.random.default_rng([cfg.seed, frame_id, 200 + j])
            out = render_view(
                teacher_prims, self.road, self._lattice, T_wv, K_t, cfg.teacher_width, cfg.teacher_height,
                self._settings, T_we, rng,
            )
            vrgb[pose_id] = out.rgb
            vposes.append(
                VirtualCameraPose(
                    pose_id=pose_id,
                    yaw_deg=p["yaw_deg"],
                    pitch_deg=p["pitch_deg"],
                    height_m=p["height_m"],
                    follow_distance_m=p["follow_distance_m"],
                    fov_h_deg=cfg.teacher_fov_h_deg,
                    width=cfg.teacher_width,
                    height=cfg.teacher_height,
                    T_world_virtual=Pose.from_matrix(T_wv, name="T_world_virtual"),
                )
            )

        occupancy = self._occupancy(st["base"], T_we)
        actors = self._actor_records(st)

        ego_state = EgoState(
            T_world_ego=Pose.from_matrix(T_we, name="T_world_ego"),
            velocity_ego_mps=[float(st["v_e"]), 0.0, 0.0],
            yaw_rate_rps=float(st["v_e"] / self.road.radius) if self.road.radius else 0.0,
        )
        stamps = {cam.name: CameraStamp(frame_id=frame_id, capture_time_s=t) for cam in self.rig}
        ts = FrameTimestamp(frame_id=frame_id, sim_time_s=t, ego=ego_state, cameras=stamps)
        inference = InferenceFrame(frame_id=frame_id, timestamp=ts, rig=self._rig_cal, images=images)
        oracle = OracleTargets(
            frame_id=frame_id,
            actors=actors,
            virtual_poses=vposes,
            virtual_rgb=vrgb,
            depth=depth,
            semantic=semantic,
            instance=instance,
            occupancy=occupancy,
            mode=ViewMode.ORACLE_DEBUG,
            part=part,
        )
        return inference, oracle

    # -- oracle helpers ----------------------------------------------------------

    def _actor_records(self, st) -> List[ActorRecord]:
        recs: List[ActorRecord] = []
        T_box_ego = st["T_box_ego"]
        export = self.cfg.export_part_geometry
        recs.append(
            ActorRecord(
                actor_id=EGO_ACTOR_ID,
                class_name="ego_vehicle",
                is_dynamic=True,
                T_world_actor=Pose.from_matrix(T_box_ego, name="T_world_actor"),
                extent_m=list(VEHICLE_EXTENT_M),
                **(
                    dict(body_clearance_m=float(BODY_CLEARANCE_M), parts=_part_records((1.0, 1.0, 1.0), BODY_CLEARANCE_M))
                    if export
                    else {}
                ),
            )
        )
        for row in st["veh_actor_rows"]:
            recs.append(
                ActorRecord(
                    actor_id=row["actor_id"],
                    class_name=row["class_name"],
                    is_dynamic=row["is_dynamic"],
                    T_world_actor=Pose.from_matrix(row["T"], name="T_world_actor"),
                    extent_m=list(row["extent"]),
                    **(
                        dict(
                            body_clearance_m=float(row["clearance_m"]),
                            parts=_part_records(row["scale"], row["clearance_m"]),
                        )
                        if export
                        else {}
                    ),
                )
            )
        for row in self._static_actors:
            T = make_T(rot_z(row["yaw"]), row["centre"])
            recs.append(
                ActorRecord(
                    actor_id=row["actor_id"],
                    class_name=row["class_name"],
                    is_dynamic=row["is_dynamic"],
                    T_world_actor=Pose.from_matrix(T, name="T_world_actor"),
                    extent_m=list(row["extent"]),
                )
            )
        recs.sort(key=lambda r: r.actor_id)
        return recs

    def _occupancy(self, base: PrimSet, T_we: np.ndarray) -> np.ndarray:
        """(2, rows, cols) uint8 BEV grid in the ego frame.

        Channel 0: occupancy class (0 free, 1 static obstacle, 2 dynamic obstacle; footprint only).
        Channel 1: drivable road mask (1 inside the asphalt, |d| <= 9 m).
        """
        bev = self.bev
        cells = bev.centers()  # (rows, cols, 2) ego-frame cell centres
        ce = np.concatenate([cells, np.zeros(cells.shape[:2] + (1,)), np.ones(cells.shape[:2] + (1,))], axis=-1)
        cw = ce @ T_we.T
        _, d = self.road.to_road(cw[..., 0], cw[..., 1])
        drivable = (np.abs(d) <= ROAD_HALF_M).astype(np.uint8)
        occ = np.zeros(cells.shape[:2], dtype=np.uint8)
        T_ew = np.linalg.inv(T_we)
        ego_yaw = math.atan2(T_we[1, 0], T_we[0, 0])
        for i in range(len(base)):
            c = np.append(base.centres[i], 1.0) @ T_ew.T
            yaw_e = float(base.yaws[i]) - ego_yaw
            dx = cells[..., 0] - c[0]
            dy = cells[..., 1] - c[1]
            cs, sn = math.cos(yaw_e), math.sin(yaw_e)
            lx = cs * dx + sn * dy
            ly = -sn * dx + cs * dy
            hx, hy = float(base.halves[i][0]), float(base.halves[i][1])
            inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
            cls = 2 if bool(base.dynamic[i]) else 1
            occ = np.where(inside, np.maximum(occ, cls), occ).astype(np.uint8)
        return np.stack([occ, drivable], axis=0)
