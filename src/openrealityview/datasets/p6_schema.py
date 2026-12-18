"""P6 (MetaDrive JEPA world-model slice) dataset schema additions. Pure numpy/pydantic.

This module is shared by the inference side (``p6_replay``) and the oracle side (``p6_oracle_loader``).
It defines only constants and models; it imports no simulator and no oracle module.

Frame families:

* INFERENCE: ``frames/<id>/timestamp.json`` (ORV ``FrameTimestamp``), ``frames/<id>/rgb/<cam>.jpg``,
  and ``frames/<id>/nav.json`` (:class:`P6NavRecord`, the GPS-like route vector).
* ORACLE: ``frames/<id>/targets/p6_step.json`` and ``frames/<id>/targets/occupancy.npz``; their models live
  in ``p6_oracle_loader`` (kept out of this shared module on purpose).

Nav vector layout (``NAV_DIM = 2 * NAV_K + 1 = 11``): ``[x1, y1, ..., x5, y5, v]`` where ``(x_k, y_k)`` is
the k-th route waypoint at ``k * NAV_SPACING_M`` metres of arc length along the route reference
line, in the EGO frame (X forward, Y left, metres) and ``v`` is the PLANAR ego speed (m/s): the norm of the
ego-frame ``(vx, vy)``. Dataset ``p6-0.1`` wrote the 3-D speed norm (about 0.2 m/s at rest from the chassis bounce);
``p6-0.2`` writes the planar speed. The layout (length, order) is the same in both versions.

Dataset versions: ``p6-0.2`` is the current writer output. ``p6-0.1`` (slice 1, llvmpipe data) stays readable by the
validator; the two must never be mixed inside one dataset directory.
"""

from __future__ import annotations

import math
from typing import Any, List, Mapping

import numpy as np
from pydantic import Field, field_validator, model_validator

from .schema import StrictModel

__all__ = [
    "P6_DATASET_VERSION",
    "P6_SCHEMA_VERSION",
    "P6_ACCEPTED_DATASET_VERSIONS",
    "NAV_K",
    "NAV_SPACING_M",
    "NAV_DIM",
    "NAV_LAYOUT",
    "ACTION_DIM",
    "ACTION_LAYOUT",
    "P6_SPLITS",
    "nav_vector",
    "nav_vector_layout",
    "P6NavRecord",
    "validate_action",
]

#: Dataset version written to ``metadata.json`` and ``manifest.json`` (p6-0.2: planar nav speed, episode_done.json).
P6_DATASET_VERSION = "p6-0.2"
#: Version of the P6 additions (nav.json / p6_step.json layouts).
P6_SCHEMA_VERSION = "p6-0.2"
#: Dataset versions the validator accepts. p6-0.1 is the legacy slice-1 layout (3-D nav speed, no episode_done.json).
P6_ACCEPTED_DATASET_VERSIONS = ("p6-0.1", "p6-0.2")

#: Number of route waypoints in the nav vector.
NAV_K = 5
#: Arc-length spacing between consecutive waypoints (metres).
NAV_SPACING_M = 5.0
#: Nav vector length: K waypoints (x, y) + ego speed.
NAV_DIM = 2 * NAV_K + 1
NAV_LAYOUT = (
    "[x1, y1, ..., x5, y5, speed]: route waypoints at 5 m arc-length steps along the reference line, "
    "EGO frame (x forward, y left, metres); speed = planar ego speed in m/s (norm of ego-frame vx, vy)"
)

ACTION_DIM = 2
ACTION_LAYOUT = "[steering, throttle_brake], each in [-1, 1]"

#: Allowed split names (ORV convention).
P6_SPLITS = ("train", "val", "test_heldout")


def nav_vector_layout() -> str:
    """Human-readable layout string (stored in ``nav.json``)."""
    return NAV_LAYOUT


def nav_vector(nav: Mapping[str, Any]) -> np.ndarray:
    """Build the ``(NAV_DIM,)`` float32 nav vector from a dict.

    ``nav`` must contain ``waypoints_ego_m``: array-like of shape ``(NAV_K, 2)`` (ego x, y in metres),
    and ``ego_speed_mps``: finite float >= 0 (the PLANAR ego speed, see the module docstring).
    Raises ``ValueError`` on any shape or value problem.
    """
    if "waypoints_ego_m" not in nav or "ego_speed_mps" not in nav:
        raise ValueError("nav must contain 'waypoints_ego_m' and 'ego_speed_mps'")
    wp = np.asarray(nav["waypoints_ego_m"], dtype=float)
    if wp.shape != (NAV_K, 2):
        raise ValueError(f"waypoints_ego_m must have shape {(NAV_K, 2)}, got {wp.shape}")
    speed = float(nav["ego_speed_mps"])
    if not np.all(np.isfinite(wp)) or not math.isfinite(speed):
        raise ValueError("nav values must be finite")
    if speed < 0.0:
        raise ValueError("ego_speed_mps must be >= 0")
    out = np.empty(NAV_DIM, dtype=np.float32)
    out[: 2 * NAV_K] = wp.reshape(-1).astype(np.float32)
    out[-1] = np.float32(speed)
    return out


def validate_action(action: Any) -> np.ndarray:
    """Return a finite float64 ``(2,)`` action inside ``[-1, 1]``; raise ``ValueError`` otherwise."""
    a = np.asarray(action, dtype=float)
    if a.shape != (ACTION_DIM,):
        raise ValueError(f"action must have shape ({ACTION_DIM},), got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("action must be finite")
    if np.any(a < -1.0 - 1e-9) or np.any(a > 1.0 + 1e-9):
        raise ValueError(f"action must lie in [-1, 1], got {a.tolist()}")
    return a


class P6NavRecord(StrictModel):
    """INFERENCE-SAFE ``frames/<id>/nav.json``. Holds the route vector and nothing oracle-like."""

    schema_version: str = P6_SCHEMA_VERSION
    frame_id: int = Field(..., ge=0)
    nav_dim: int
    nav_k: int
    spacing_m: float
    layout: str
    nav: List[float]

    @model_validator(mode="after")
    def _check(self) -> "P6NavRecord":
        if self.nav_dim != NAV_DIM or self.nav_k != NAV_K or self.spacing_m != NAV_SPACING_M:
            raise ValueError(f"nav layout must be nav_dim={NAV_DIM}, nav_k={NAV_K}, spacing_m={NAV_SPACING_M}")
        if len(self.nav) != NAV_DIM:
            raise ValueError(f"nav must have {NAV_DIM} entries, got {len(self.nav)}")
        if not all(math.isfinite(float(v)) for v in self.nav):
            raise ValueError("nav entries must be finite")
        return self

    @classmethod
    def from_vector(cls, frame_id: int, vec: np.ndarray) -> "P6NavRecord":
        v = np.asarray(vec, dtype=float).reshape(-1)
        return cls(frame_id=int(frame_id), nav_dim=NAV_DIM, nav_k=NAV_K, spacing_m=NAV_SPACING_M,
                   layout=NAV_LAYOUT, nav=[float(x) for x in v])


