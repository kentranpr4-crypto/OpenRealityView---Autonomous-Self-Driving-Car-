"""Lead-owned interface contract between perception (P2) and server/rendering consumers.

OWNER: Lead. Perception and server Peers code against this file and must not edit it;
request changes from the Lead instead.

Data flow (CAMERA_GEOMETRY mode)::

    InferenceFrame (RGB + rig calibration + ego pose ONLY)
        -> CameraGeometryPipeline.process(frame)            # perception/pipeline.py
        -> PerceptionOutput                                 # this module
        -> rendering.geometry_view.render_geometry_view(...) # z-buffered virtual view
        -> server (REST / WebSocket) -> browser

Rules:
* Everything in PerceptionOutput is derived from InferenceFrame objects with
  frame_id <= the current frame (causal). No oracle/target data, ever.
* All BEV layers use geometry.warp.BevGridSpec (row 0 = +X front, col 0 = +Y left) in the
  CURRENT ego frame at ``T_world_ego``.
* Points are in the current ego frame (X fwd, Y left, Z up), meters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

CONTRACT_VERSION = "0.1.0"

#: Required BEV layer names and dtypes in PerceptionOutput.bev.
BEV_LAYERS: Dict[str, str] = {
    "drivable": "float32 [0,1] probability-like evidence of drivable ground (static layer)",
    "static_occupancy": "float32 [0,1] fused static obstacle evidence (static layer)",
    "dynamic_occupancy": "float32 [0,1] CURRENT-frame-only evidence of dynamic AND tentative (unconfirmed) obstacle blobs; never accumulated",
    "visibility": "bool, cell visible from >=1 camera in the CURRENT frame (flat-ground ray model)",
    "confidence": "float32 [0,1] fused confidence of the static estimate",
    "age_ms": "float32, ms since the cell was last observed; +inf if never observed",
    "source_cameras": "uint8 bitmask of camera indices (rig order) that observed the cell this frame",
    "unknown": "bool, never observed / no evidence (must be True where age_ms is inf)",
}


@dataclass
class Track:
    """A camera-derived dynamic object hypothesis (never from oracle actors)."""

    track_id: int
    center_ego: Tuple[float, float, float]      # meters, current ego frame
    velocity_ego: Tuple[float, float]           # m/s: the object's WORLD velocity expressed in current ego axes (stationary world object -> 0)
    extent_m: Tuple[float, float, float]        # length, width, height estimate
    yaw_ego: float                              # radians
    confidence: float                           # [0,1]
    age_frames: int
    is_dynamic: bool
    source_cameras: List[str] = field(default_factory=list)


@dataclass
class PointCloud:
    """Camera-derived colored 3D points (from predicted depth), current ego frame."""

    points_ego: np.ndarray        # (N,3) float32
    colors: np.ndarray            # (N,3) uint8 RGB
    camera_index: np.ndarray      # (N,) uint8, index into rig camera order
    confidence: np.ndarray        # (N,) float32 [0,1]
    kind: np.ndarray              # (N,) uint8: 0=ground, 1=obstacle, 2=other
    #: (N,) bool, optional (P25-B). True where the point's depth is a VERTICAL-SURFACE EXTENSION of the
    #: stixel contact (a pixel above the bottom contact of its column). Such a pixel is observed, but its
    #: depth is a model extension, not a per-pixel measurement. None = not provided (older producers).
    depth_inferred: Optional[np.ndarray] = None


#: Mask keys of ``PerceptionOutput.masks``. Mutually exclusive, and together they cover every cell / pixel.
#:   observed   : a CURRENT-frame camera pixel supports it (ground evidence or obstacle points) and it is visible.
#:   occluded   : inside >= 1 camera frustum (valid, in range) but hidden in the current frame by a detected obstacle.
#:   generated  : NOT observed now, but represented from temporal memory (a previous frame). No hole-filling is
#:                performed in P25-B; the key is reserved and is True only for remembered cells.
#:   unknown    : none of the above (never observed; or outside every camera frustum and never remembered).
MASK_KEYS: Tuple[str, ...] = ("observed", "occluded", "generated", "unknown")


@dataclass
class PerceptionOutput:
    contract_version: str
    mode: str                                   # "CAMERA_GEOMETRY"; "ORACLE_DEBUG" iff an oracle estimator was injected (ablation only)
    frame_id: int
    sim_time_s: float
    T_world_ego: np.ndarray                     # (4,4)
    camera_names: List[str]                     # rig order used by bitmasks / camera_index
    bev: Dict[str, np.ndarray]                  # keys == BEV_LAYERS
    tracks: List[Track]
    points: PointCloud
    depth: Dict[str, np.ndarray]                # camera -> (H,W) float32 PREDICTED z-depth, NaN = unknown
    depth_source: str                           # e.g. "ground_contact_estimator" or "ORACLE_DEPTH_ABLATION"
    timings_ms: Dict[str, float]                # per stage, measured
    notes: List[str] = field(default_factory=list)   # limitations, e.g. FLAT_ROAD_ASSUMPTION
    #: P25-B additions (optional, default empty so older consumers and producers keep working).
    #: masks: BEV (rows, cols) bool, keys MASK_KEYS, mutually exclusive and exhaustive (see MASK_KEYS).
    masks: Dict[str, np.ndarray] = field(default_factory=dict)
    #: depth_inferred: camera -> (H,W) bool, full resolution; True where the predicted depth is a vertical-surface
    #: extension (stixel) rather than a contact/ground measurement. Never True where depth is NaN.
    depth_inferred: Dict[str, np.ndarray] = field(default_factory=dict)
    #: bev_spec: the BevGridSpec the BEV arrays use (row/col convention of geometry.warp). None if not provided.
    bev_spec: Optional[object] = None


class DepthEstimator(Protocol):
    """Predicted-depth interface. Implementations may use only InferenceFrame content."""

    name: str

    def estimate(self, frame, history: Optional[list] = None) -> Dict[str, np.ndarray]:
        """Return camera -> (H,W) float32 z-depth (NaN = unknown).

        Implementations MAY accept an extra keyword ``labels`` (camera -> working-resolution
        label map from the pipeline's own camera-only segmenter); the pipeline passes it only
        when the signature accepts it.
        """
        ...
