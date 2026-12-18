"""INFERENCE loader for P6 scenes: camera images + ego state + route vector. Oracle-free by construction.

Reads only what a deployed camera-only policy may use:

* everything :class:`~openrealityview.datasets.replay.ReplayInferenceLoader` reads (metadata,
  calibration, per-frame timestamp, six JPEGs), and
* ``frames/<id>/nav.json`` (:class:`~openrealityview.datasets.p6_schema.P6NavRecord`).

Every file read goes through ``guarded_read_bytes``, so any oracle path is refused by the same rule as
the ORV inference loader. This module must not import oracle, synthetic or simulator code and must not
name the oracle directory; ``tests/test_p6_dataset_no_oracle_leak.py`` parses this file to enforce it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Union

import numpy as np

from .p6_schema import NAV_DIM, P6NavRecord
from .replay import ReplayInferenceLoader, guarded_read_bytes
from .schema import InferenceFrame

__all__ = ["P6ReplayFrame", "P6ReplayLoader"]


@dataclass
class P6ReplayFrame:
    """One accepted frame: the ORV inference frame plus the route vector. Nothing else."""

    inference: InferenceFrame
    nav: np.ndarray  # (NAV_DIM,) float32

    @property
    def frame_id(self) -> int:
        return self.inference.frame_id


class P6ReplayLoader:
    """Camera-only reader for one P6 scene directory (``.../scenes/<scene_id>``).

    Index semantics follow :class:`ReplayInferenceLoader`: ``len`` and ``loader[i]`` refer to accepted
    frames in ascending frame-id order. A frame is accepted only if its ORV inference files and its
    ``nav.json`` are present and valid.
    """

    def __init__(self, scene_dir: Union[str, Path], strict: bool = True):
        self.scene_dir = Path(scene_dir)
        self._base = ReplayInferenceLoader(self.scene_dir, strict=strict)
        self._nav: dict = {}
        self.rejected: dict = dict(self._base.rejected)
        for fid in list(self._base.frame_ids):
            try:
                self._nav[fid] = self._read_nav(fid)
            except (ValueError, OSError) as exc:
                if strict:
                    raise ValueError(f"frame {fid}: invalid nav.json: {exc}") from exc
                self.rejected[fid] = f"nav: {exc}"
        self._frame_ids: List[int] = [f for f in self._base.frame_ids if f in self._nav]

    # -- helpers ---------------------------------------------------------------------
    def _read_nav(self, fid: int) -> np.ndarray:
        rel = f"frames/{fid:06d}/nav.json"
        raw = json.loads(guarded_read_bytes(self.scene_dir, rel).decode("utf-8"))
        record = P6NavRecord.model_validate(raw)
        if record.frame_id != fid:
            raise ValueError(f"nav frame_id {record.frame_id} != directory {fid}")
        vec = np.asarray(record.nav, dtype=np.float32)
        if vec.shape != (NAV_DIM,):
            raise ValueError(f"nav has shape {vec.shape}, expected ({NAV_DIM},)")
        return vec

    # -- public API -----------------------------------------------------------------
    @property
    def metadata(self):
        return self._base.metadata

    @property
    def rig(self):
        return self._base.rig

    @property
    def frame_ids(self) -> List[int]:
        return list(self._frame_ids)

    @property
    def camera_names(self):
        return self._base.camera_names

    def __len__(self) -> int:
        return len(self._frame_ids)

    def __getitem__(self, index: int) -> P6ReplayFrame:
        if not isinstance(index, (int, np.integer)):
            raise TypeError("index must be an integer")
        n = len(self._frame_ids)
        i = int(index)
        if i < 0:
            i += n
        if not (0 <= i < n):
            raise IndexError(f"frame index {index} out of range for {n} frames")
        fid = self._frame_ids[i]
        return P6ReplayFrame(inference=self._base.frame_by_id(fid), nav=np.array(self._nav[fid], copy=True))

    def frames(self, start: int = 0, stop: Optional[int] = None) -> Iterator[P6ReplayFrame]:
        for i in range(start, len(self) if stop is None else min(stop, len(self))):
            yield self[i]
