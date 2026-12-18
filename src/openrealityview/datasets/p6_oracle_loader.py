"""ORACLE loader for P6 scenes: expert/executed actions, outcome flags and BEV occupancy.

Training and offline evaluation only. Never import this module from camera-only (inference) code;
``p6_replay`` and ``replay`` must not import it (``tests/test_p6_dataset_no_oracle_leak.py``).

Functions (all take a scene directory ``.../scenes/<scene_id>`` and a frame id):

* :func:`load_step_targets`   -> :class:`P6StepTargets` (validated)
* :func:`load_occupancy`      -> ``(grid uint8 (2, rows, cols), extent float64 (5,))``
* :func:`iter_step_targets`   -> yields ``(frame_id, P6StepTargets)`` in frame order
* :func:`frame_ids_with_targets` -> sorted frame ids that have a ``p6_step.json``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterator, List, Tuple, Union

import numpy as np
from pydantic import Field, field_validator

from .p6_schema import P6_SCHEMA_VERSION, validate_action
from .schema import StrictModel

__all__ = [
    "P6StepTargets",
    "P6_STEP_TARGETS_NAME",
    "P6_OCCUPANCY_NAME",
    "load_step_targets",
    "load_occupancy",
    "iter_step_targets",
    "frame_ids_with_targets",
]


class P6StepTargets(StrictModel):
    """ORACLE ``frames/<id>/targets/p6_step.json``. Training and evaluation only."""

    schema_version: str = P6_SCHEMA_VERSION
    frame_id: int = Field(..., ge=0)
    sim_time_s: float
    executed_action: List[float] = Field(..., min_length=2, max_length=2)
    expert_action: List[float] = Field(..., min_length=2, max_length=2)
    noise_sigma: float = 0.0
    noise_burst: bool = False
    crash_vehicle: bool
    crash_object: bool
    out_of_road: bool
    arrive_dest: bool
    route_completion: float
    progress_m: float

    @field_validator("executed_action", "expert_action")
    @classmethod
    def _action_ok(cls, v: List[float]) -> List[float]:
        validate_action(v)
        return v

    @field_validator("route_completion")
    @classmethod
    def _rc_ok(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0 + 1e-9) or not math.isfinite(v):
            raise ValueError("route_completion must be in [0, 1]")
        return v

    @field_validator("progress_m")
    @classmethod
    def _progress_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("progress_m must be finite")
        return v


#: Oracle file names inside ``frames/<id>/``. Kept as module constants for the validator.
P6_STEP_TARGETS_NAME = "p6_step.json"
P6_OCCUPANCY_NAME = "occupancy.npz"


def _frame_dir(scene_dir: Union[str, Path], frame_id: int) -> Path:
    return Path(scene_dir) / "frames" / f"{int(frame_id):06d}"


def load_step_targets(scene_dir: Union[str, Path], frame_id: int) -> P6StepTargets:
    """Read and validate the per-step oracle record of one frame."""
    path = _frame_dir(scene_dir, frame_id) / "targets" / P6_STEP_TARGETS_NAME
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    rec = P6StepTargets.model_validate(raw)
    if rec.frame_id != int(frame_id):
        raise ValueError(f"{path}: frame_id {rec.frame_id} != {frame_id}")
    return rec


def load_occupancy(scene_dir: Union[str, Path], frame_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """Read the BEV occupancy of one frame: ``grid`` uint8 ``(2, rows, cols)`` and ``extent`` float64 ``(5,)``."""
    path = _frame_dir(scene_dir, frame_id) / "targets" / P6_OCCUPANCY_NAME
    with np.load(path, allow_pickle=False) as z:
        grid = np.asarray(z["grid"], dtype=np.uint8)
        extent = np.asarray(z["extent"], dtype=np.float64)
    if grid.ndim != 3 or grid.shape[0] != 2:
        raise ValueError(f"{path}: grid must be (2, rows, cols), got {grid.shape}")
    if extent.shape != (5,):
        raise ValueError(f"{path}: extent must have 5 values, got {extent.shape}")
    return grid, extent


def frame_ids_with_targets(scene_dir: Union[str, Path]) -> List[int]:
    """Frame ids (sorted) whose directory contains a P6 step record. Lists names only; opens nothing."""
    fdir = Path(scene_dir) / "frames"
    if not fdir.is_dir():
        return []
    out = []
    for p in fdir.iterdir():
        if p.is_dir() and len(p.name) == 6 and p.name.isdigit() and (p / "targets" / P6_STEP_TARGETS_NAME).is_file():
            out.append(int(p.name))
    return sorted(out)


def iter_step_targets(scene_dir: Union[str, Path]) -> Iterator[Tuple[int, P6StepTargets]]:
    """Yield ``(frame_id, record)`` for every frame of the scene, in frame order."""
    for fid in frame_ids_with_targets(scene_dir):
        yield fid, load_step_targets(scene_dir, fid)
