"""Versioned Pydantic v2 schemas for the REST and WebSocket API.

Every JSON event and response carries ``api_version``. Binary responses carry the same
information in the ``X-ORV-Api-Version`` / ``X-ORV-Mode`` headers.

Mode rules (enforced in session / oracle_routes, documented here):
* ``CAMERA_GEOMETRY`` and ``NEURAL_UNTRAINED`` are the only modes served by the camera-only
  REST and WebSocket endpoints.
* ``ORACLE_DEBUG`` is served ONLY by ``/api/v1/oracle/...`` (REST). It is never sent over the
  WebSocket and is never accepted as a ``mode`` in ``view.jpg``.
"""

from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

__all__ = [
    "API_VERSION",
    "SERVER_VERSION",
    "CAMERA_MODES",
    "ViewParams",
    "PipelineStatus",
    "WsStats",
    "Measurements",
    "StatusResponse",
    "CameraCalibrationStatus",
    "SceneResponse",
    "CameraFrameInfo",
    "FrameEvent",
    "TrackOut",
    "CoverageOut",
    "GeometryResponse",
    "ActorOut",
    "OracleStatusResponse",
    "OraclePoseOut",
    "OracleTeacherListing",
    "OracleActorsResponse",
    "ErrorResponse",
    "ErrorEvent",
    "HelloEvent",
    "AckEvent",
    "ViewEvent",
    "StatsEvent",
    "ControlMessage",
    "CONTROL_ADAPTER",
    "BINARY_MAGIC",
    "BINARY_KIND_VIEW_JPEG",
    "BINARY_KIND_POINTS",
    "BINARY_HEADER_BYTES",
    "POINTS_MAGIC",
    "POINTS_HEADER_BYTES",
]

API_VERSION = "1.0"
SERVER_VERSION = "0.2.0"

CAMERA_MODES = ("CAMERA_GEOMETRY", "NEURAL_UNTRAINED")
CameraModeName = Literal["CAMERA_GEOMETRY", "NEURAL_UNTRAINED"]

# WebSocket binary framing: 16-byte header then payload.
#   bytes 0-3  magic b"ORVB"
#   byte  4    kind (1 = view JPEG, 2 = ORVP points blob)
#   byte  5    format version (1)
#   bytes 6-7  reserved (0)
#   bytes 8-11 uint32 little-endian seq (matches the JSON event seq)
#   bytes 12-15 uint32 little-endian frame index
BINARY_MAGIC = b"ORVB"
BINARY_HEADER_BYTES = 16
BINARY_KIND_VIEW_JPEG = 1
BINARY_KIND_POINTS = 2

# points.bin layout (little-endian), header 32 bytes:
#   0-3  magic b"ORVP"; 4-5 uint16 format version (1); 6-7 uint16 header bytes (32)
#   8-11 uint32 n (served points); 12-15 uint32 frame_id; 16-19 float32 sim_time_s
#   20-23 uint32 n_total (before subsampling); 24-27 uint32 max_points; 28-31 reserved
#   body: float32 xyz[n*3], uint8 rgb[n*3], uint8 kind[n]
POINTS_MAGIC = b"ORVP"
POINTS_HEADER_BYTES = 32


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")
    api_version: str = API_VERSION


class ErrorResponse(_Base):
    code: str
    message: str
    mode: Optional[str] = None


class ViewParams(BaseModel):
    """Virtual camera request. Limits match configs/demo.yaml ``virtual_camera.limits``."""

    model_config = ConfigDict(extra="forbid")

    yaw_deg: float = Field(0.0, ge=-180.0, le=180.0)
    pitch_deg: float = Field(35.0, ge=10.0, le=80.0)
    height_m: float = Field(7.0, ge=5.0, le=9.0)
    follow_distance_m: float = Field(12.0, ge=6.0, le=25.0)
    fov_h_deg: float = Field(70.0, ge=30.0, le=120.0)


class PipelineStatus(_Base):
    name: str
    state: Literal["LOADING", "READY", "UNAVAILABLE", "ERROR"]
    reason: Optional[str] = None
    contract_version: Optional[str] = None
    frames_processed: int = 0
    per_frame_ms_p50: Optional[float] = None
    per_frame_ms_p95: Optional[float] = None
    last_frame_timings_ms: Dict[str, float] = Field(default_factory=dict)


class WsStats(_Base):
    connections: int
    frame_events_delivered: int
    frame_events_dropped: int
    binary_delivered: int
    binary_dropped: int
    delivered_fps_last_5s: float


class Measurements(_Base):
    precompute_state: Literal["PENDING", "RUNNING", "DONE", "ERROR"]
    frames_ready: int
    view_renders: int
    view_render_ms_p50: Optional[float] = None
    view_render_ms_p95: Optional[float] = None
    view_render_ms_by_mode: Dict[str, Optional[float]] = Field(default_factory=dict)


class StatusResponse(_Base):
    server_version: str
    schema_version: str
    contract_version: str
    source: Literal["synthetic", "replay"]
    data: Optional[str] = None
    data_label: str
    is_synthetic_fixture: bool
    mode_labels: List[str]
    default_view_mode: CameraModeName
    default_view: ViewParams
    oracle_available: bool
    frame_count: int
    playback_fps_default: float
    pipeline: PipelineStatus
    renderer: Dict[str, Optional[str]] = Field(default_factory=dict)
    measurements: Measurements
    ws: WsStats


class CameraCalibrationStatus(_Base):
    name: str
    width: int
    height: int
    valid: bool
    # ok: intrinsics and mount match the rig used by the pipeline.
    # mismatch: scene calibration differs from the pipeline rig (geometry would be wrong).
    calibration_status: Literal["ok", "mismatch", "invalid"]
    fx: float
    fy: float
    cx: float
    cy: float


class SceneResponse(_Base):
    scene_id: str
    source: Literal["synthetic", "replay"]
    data_label: str
    is_synthetic_fixture: bool
    metadata: Dict[str, object]
    axis_convention: str
    camera_names: List[str]
    cameras: List[CameraCalibrationStatus]
    frame_count: int
    frame_ids: List[int]
    bev_spec: Dict[str, float]


class CameraFrameInfo(BaseModel):
    frame_id: int
    capture_time_s: float
    url: str


class FrameEvent(_Base):
    """Metadata-only frame event. Heavy data is referenced by URL or sent as binary."""

    type: Literal["frame"] = "frame"
    seq: int
    index: int
    frame_id: int
    frame_count: int
    sim_time_s: float
    source: Literal["synthetic", "replay"]
    mode: CameraModeName = "CAMERA_GEOMETRY"
    cameras: Dict[str, CameraFrameInfo]
    camera_frame_ids: Dict[str, int]
    all_cameras_same_frame_id: bool
    max_capture_skew_s: float
    output_state: Literal["READY", "UNAVAILABLE", "ERROR"]
    output_reason: Optional[str] = None
    urls: Dict[str, str]
    dropped_frame_events: int
    dropped_binary: int
    server_time_s: float
    timings_ms: Dict[str, float] = Field(default_factory=dict)


class TrackOut(BaseModel):
    track_id: int
    center_ego: List[float]
    velocity_ego: List[float]
    extent_m: List[float]
    yaw_ego: float
    confidence: float
    age_frames: int
    is_dynamic: bool
    source_cameras: List[str]


class CoverageOut(BaseModel):
    # P2 fields, unchanged. NOTE: observed_ratio = 1 - unknown_ratio, i.e. "ever observed or remembered"
    # (unknown = never observed as static evidence), NOT "observed in this frame". Use the P25-B fields below.
    observed_ratio: float
    unknown_ratio: float
    visible_ratio: float
    drivable_ratio: float
    # P25-B additions (optional; None when the output carries no masks). Mutually exclusive BEV fractions
    # (see perception.contracts.MASK_KEYS): observed = current-frame camera evidence; occluded = in frustum but hidden;
    # generated = remembered from an earlier frame (nothing is hole-filled); unknown = none of these.
    observed_now_ratio: Optional[float] = None
    occluded_ratio: Optional[float] = None
    generated_ratio: Optional[float] = None
    unknown_now_ratio: Optional[float] = None


class GeometryResponse(_Base):
    type: Literal["geometry"] = "geometry"
    mode: CameraModeName = "CAMERA_GEOMETRY"
    label: str
    frame_id: int
    index: int
    sim_time_s: float
    depth_source: str
    T_world_ego: List[List[float]]
    camera_names: List[str]
    tracks: List[TrackOut]
    points_total: int
    points_served_max: int
    timings_ms: Dict[str, float]
    notes: List[str]
    coverage: CoverageOut
    bev_spec: Dict[str, float]
    contract_version: str
    is_synthetic_fixture: bool


# --------------------------------------------------------------------------- oracle (REST only)


class ActorOut(BaseModel):
    actor_id: int
    class_name: str
    is_dynamic: bool
    center_world: List[float]
    yaw_world_rad: float
    extent_m: List[float]


class OraclePoseOut(BaseModel):
    pose_id: str
    yaw_deg: float
    pitch_deg: float
    height_m: float
    follow_distance_m: float
    fov_h_deg: float
    width: int
    height: int


class OracleStatusResponse(_Base):
    mode: Literal["ORACLE_DEBUG"] = "ORACLE_DEBUG"
    not_camera_only: Literal[True] = True
    label: str
    available: bool
    reason: Optional[str] = None
    source: Literal["synthetic", "replay"]
    frame_count: int


class OracleTeacherListing(_Base):
    mode: Literal["ORACLE_DEBUG"] = "ORACLE_DEBUG"
    not_camera_only: Literal[True] = True
    label: str
    frame_id: int
    index: int
    poses: List[OraclePoseOut]


class OracleActorsResponse(_Base):
    mode: Literal["ORACLE_DEBUG"] = "ORACLE_DEBUG"
    not_camera_only: Literal[True] = True
    label: str
    frame_id: int
    index: int
    actors: List[ActorOut]


# --------------------------------------------------------------------------- WebSocket messages


class HelloEvent(_Base):
    type: Literal["hello"] = "hello"
    server_version: str
    source: Literal["synthetic", "replay"]
    data_label: str
    mode_labels: List[str]
    frame_count: int
    camera_names: List[str]
    binary_header_bytes: int = BINARY_HEADER_BYTES
    binary_kinds: Dict[str, int] = Field(
        default_factory=lambda: {"view_jpeg": BINARY_KIND_VIEW_JPEG, "points_orvp": BINARY_KIND_POINTS}
    )


class AckEvent(_Base):
    type: Literal["ack"] = "ack"
    ref: Optional[str] = None
    state: Dict[str, object]


class ViewEvent(_Base):
    type: Literal["view"] = "view"
    seq: int
    index: int
    frame_id: int
    mode: CameraModeName
    label: str
    params: ViewParams
    bytes: int
    latency_ms: float
    output_shape: List[int]


class ErrorEvent(_Base):
    type: Literal["error"] = "error"
    code: str
    message: str


class StatsEvent(_Base):
    type: Literal["stats"] = "stats"
    ws: WsStats


# Client -> server control messages. Unknown fields are rejected.


class _Ctl(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: Optional[str] = None


class PlayMsg(_Ctl):
    type: Literal["play"]


class PauseMsg(_Ctl):
    type: Literal["pause"]


class SpeedMsg(_Ctl):
    type: Literal["speed"]
    value: float = Field(..., ge=0.25, le=4.0)


class SeekMsg(_Ctl):
    type: Literal["seek"]
    index: int = Field(..., ge=0)


class ViewMsg(_Ctl):
    type: Literal["view"]
    view: ViewParams
    mode: CameraModeName = "CAMERA_GEOMETRY"


class ModeMsg(_Ctl):
    type: Literal["mode"]
    mode: CameraModeName


class SubscribeMsg(_Ctl):
    type: Literal["subscribe"]
    binary: List[Literal["view", "points"]] = Field(default_factory=list)


class PingMsg(_Ctl):
    type: Literal["ping"]


ControlMessage = Annotated[
    Union[PlayMsg, PauseMsg, SpeedMsg, SeekMsg, ViewMsg, ModeMsg, SubscribeMsg, PingMsg],
    Field(discriminator="type"),
]
CONTROL_ADAPTER: TypeAdapter = TypeAdapter(ControlMessage)
