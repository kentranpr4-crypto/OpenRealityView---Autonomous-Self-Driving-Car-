"""ORACLE / TEACHER / EVALUATION targets. Never read by the inference path.

Everything here comes from simulator ground truth (CARLA actors, semantic/instance/depth
buffers, teacher virtual viewpoints, occupancy). It may be used for:

* ``ORACLE_DEBUG`` visualization (must be labelled as such, never mixed into camera-only output),
* supervision targets during training (after an approved training run),
* offline evaluation.

It must not be used to produce a CAMERA_GEOMETRY or NEURAL_PREDICTED result. A leak test
checks that no ``InferenceFrame`` field or inference-loader path touches these tokens
(see ``schema.FORBIDDEN_INFERENCE_FIELDS`` and ``schema.FORBIDDEN_PATH_TOKENS``).

P3-G0 additions (optional, backward compatible; absent in every dataset written before P3-G0):

* ``ActorRecord.body_clearance_m``: sill height of the vehicle body above the road (m).
* ``ActorRecord.parts``: vehicle sub-boxes (``body``, ``cabin``, four ``wheel``) in the ACTOR frame.
  ``ActorRecord.extent_m`` stays the WHOLE-VEHICLE bounding box (road to roof, wheels included).
* ``OracleTargets.part``: camera -> (H, W) uint8 part code (``PART_*`` below), written only with
  ``SyntheticConfig.export_part_geometry=True`` as ``targets/part/<camera>.png``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import numpy as np
from pydantic import Field, field_validator

from .schema import Pose, StrictModel, VirtualCameraPose, ViewMode

__all__ = [
    "ActorPart",
    "ActorRecord",
    "OracleTargets",
    "PART_NONE",
    "PART_BODY",
    "PART_CABIN",
    "PART_WHEEL",
    "PART_NAMES",
    "PART_CODE_OF",
]

#: Part codes of ``OracleTargets.part`` (uint8). 0 = not a vehicle part (ground, sky, buildings, poles, ...).
PART_NONE = 0
PART_BODY = 1
PART_CABIN = 2
PART_WHEEL = 3
PART_NAMES = {PART_NONE: "none", PART_BODY: "body", PART_CABIN: "cabin", PART_WHEEL: "wheel"}
PART_CODE_OF = {"body": PART_BODY, "cabin": PART_CABIN, "wheel": PART_WHEEL}


class ActorPart(StrictModel):
    """One vehicle sub-box (oracle). Centre and size are in the ACTOR frame (origin = whole-box centre)."""

    part: Literal["body", "cabin", "wheel"]
    centre_actor_m: List[float] = Field(..., description="Part box centre (x, y, z) in the actor frame, metres.")
    extent_m: List[float] = Field(..., description="Part box full size along actor X, Y, Z (metres).")

    @field_validator("centre_actor_m", "extent_m")
    @classmethod
    def _vec3(cls, v: List[float]) -> List[float]:
        if len(v) != 3 or any(not np.isfinite(x) for x in v):
            raise ValueError("part vectors must have 3 finite values")
        return v

    @field_validator("extent_m")
    @classmethod
    def _extent_non_negative(cls, v: List[float]) -> List[float]:
        if any(x < 0 for x in v):
            raise ValueError("part extent_m must be non-negative")
        return v


class ActorRecord(StrictModel):
    """One ground-truth actor (oracle). Box in world coordinates."""

    actor_id: int
    class_name: str
    is_dynamic: bool
    T_world_actor: Pose
    extent_m: List[float] = Field(..., description="WHOLE-VEHICLE (or whole-object) box size along actor X, Y, Z (metres).")
    body_clearance_m: Optional[float] = Field(
        None, description="Vehicle body sill height above the road (m). Optional; vehicles only (P3-G0)."
    )
    parts: Optional[List[ActorPart]] = Field(
        None, description="Vehicle sub-boxes in the actor frame: body, cabin, four wheels (optional, P3-G0)."
    )

    @field_validator("extent_m")
    @classmethod
    def _extent3(cls, v: List[float]) -> List[float]:
        if len(v) != 3 or any(x < 0 for x in v):
            raise ValueError("extent_m must be 3 non-negative values")
        return v

    @field_validator("body_clearance_m")
    @classmethod
    def _clearance(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= float(v) <= 1.0):
            raise ValueError("body_clearance_m must be in [0, 1] m")
        return v


@dataclass
class OracleTargets:
    """Ground-truth and teacher data for one frame. ORACLE / TRAINING / EVAL ONLY.

    Attributes:
        frame_id: frame id this target belongs to (must match an InferenceFrame when used together).
        actors: ground-truth actors (oracle debug only).
        virtual_poses: the teacher virtual viewpoints available for this frame.
        virtual_rgb: pose_id -> (H, W, 3) uint8 teacher image at that viewpoint.
        depth: camera name -> (H, W) float32 z-depth in metres (supervised teacher).
        semantic: camera name -> (H, W) uint16/uint8 class ids (supervised teacher).
        instance: camera name -> (H, W) int32 instance ids (supervised teacher).
        occupancy: optional occupancy teacher, channel-first (C, rows, cols) on the BevGridSpec grid;
            the synthetic generator writes C=2: [occupancy class id, drivable mask].
        mode: always ``ViewMode.ORACLE_DEBUG``; any consumer must display it as oracle data.
        part: optional camera name -> (H, W) uint8 vehicle part code (``PART_*``). Empty unless the
            generator exported part geometry (P3-G0). Same shape as ``semantic[camera]``.
    """

    frame_id: int
    actors: List[ActorRecord] = field(default_factory=list)
    virtual_poses: List[VirtualCameraPose] = field(default_factory=list)
    virtual_rgb: Dict[str, np.ndarray] = field(default_factory=dict)
    depth: Dict[str, np.ndarray] = field(default_factory=dict)
    semantic: Dict[str, np.ndarray] = field(default_factory=dict)
    instance: Dict[str, np.ndarray] = field(default_factory=dict)
    occupancy: Optional[np.ndarray] = None
    mode: ViewMode = ViewMode.ORACLE_DEBUG
    part: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode is not ViewMode.ORACLE_DEBUG:
            raise ValueError("OracleTargets.mode must be ORACLE_DEBUG")
        pose_ids = {p.pose_id for p in self.virtual_poses}
        extra = set(self.virtual_rgb) - pose_ids
        if extra:
            raise ValueError(f"virtual_rgb keys without a matching virtual pose: {sorted(extra)}")
        for cam, arr in self.part.items():
            if cam not in self.semantic:
                raise ValueError(f"part map for camera {cam!r} without a semantic map")
            if np.asarray(arr).shape != np.asarray(self.semantic[cam]).shape:
                raise ValueError(f"part map shape for {cam!r} differs from its semantic map")
