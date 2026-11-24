"""ORACLE / TEACHER / EVALUATION targets. Never read by the inference path.

Everything here comes from simulator ground truth (CARLA actors, semantic/instance/depth
buffers, teacher virtual viewpoints, occupancy). It may be used for:

* ``ORACLE_DEBUG`` visualization (must be labelled as such, never mixed into camera-only output),
* supervision targets during training (after an approved training run),
* offline evaluation.

It must not be used to produce a CAMERA_GEOMETRY or NEURAL_PREDICTED result. A leak test
checks that no ``InferenceFrame`` field or inference-loader path touches these tokens
(see ``schema.FORBIDDEN_INFERENCE_FIELDS`` and ``schema.FORBIDDEN_PATH_TOKENS``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from pydantic import Field, field_validator

from .schema import Pose, StrictModel, VirtualCameraPose, ViewMode

__all__ = ["ActorRecord", "OracleTargets"]


class ActorRecord(StrictModel):
    """One ground-truth actor (oracle). Box in world coordinates."""

    actor_id: int
    class_name: str
    is_dynamic: bool
    T_world_actor: Pose
    extent_m: List[float] = Field(..., description="Full box size along actor X, Y, Z (metres).")

    @field_validator("extent_m")
    @classmethod
    def _extent3(cls, v: List[float]) -> List[float]:
        if len(v) != 3 or any(x < 0 for x in v):
            raise ValueError("extent_m must be 3 non-negative values")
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

    def __post_init__(self) -> None:
        if self.mode is not ViewMode.ORACLE_DEBUG:
            raise ValueError("OracleTargets.mode must be ORACLE_DEBUG")
        pose_ids = {p.pose_id for p in self.virtual_poses}
        extra = set(self.virtual_rgb) - pose_ids
        if extra:
            raise ValueError(f"virtual_rgb keys without a matching virtual pose: {sorted(extra)}")
