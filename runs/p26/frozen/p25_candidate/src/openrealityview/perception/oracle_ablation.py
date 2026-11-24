"""ORACLE DEPTH ABLATION. NOT camera-only. Only for measuring the effect of perfect depth.

``OracleDepthEstimator`` returns simulator/teacher depth (the ``targets/depth`` files of a scene)
through the normal DepthEstimator interface, so the rest of the CAMERA_GEOMETRY pipeline can be
run with perfect depth. Its output is labelled ``ORACLE_DEBUG`` and its ``name`` is
``ORACLE_DEPTH_ABLATION``. Never report results from it as camera-only.

This is the ONLY perception module allowed to import dataset oracle code. The pipeline does not
import it. The estimator is injected from outside (evaluate.py or a debug route).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Union

import numpy as np

__all__ = ["OracleDepthEstimator", "ORACLE_DEPTH_NAME"]

ORACLE_DEPTH_NAME = "ORACLE_DEPTH_ABLATION"


class OracleDepthEstimator:
    """Injected oracle depth (ablation). Implements the DepthEstimator protocol."""

    name = ORACLE_DEPTH_NAME
    is_oracle = True
    output_mode = "ORACLE_DEBUG"

    def __init__(
        self,
        scene_dir: Optional[Union[str, Path]] = None,
        targets_source: Optional[Union[Mapping, Callable[[int], object]]] = None,
    ):
        """Provide either ``scene_dir`` (reads the scene's targets) or ``targets_source``.

        ``targets_source`` may be a mapping ``frame_id -> OracleTargets`` or a callable
        ``frame_id -> OracleTargets``. Both return objects with a ``depth`` dict.
        """
        if (scene_dir is None) == (targets_source is None):
            raise ValueError("give exactly one of scene_dir or targets_source")
        self._loader = None
        self._source = targets_source
        if scene_dir is not None:
            from ..datasets.oracle_loader import OracleTargetLoader  # oracle code, ablation only

            self._loader = OracleTargetLoader(scene_dir)
        self._cache: Dict[int, object] = {}

    def _targets(self, frame_id: int):
        if frame_id in self._cache:
            return self._cache[frame_id]
        if self._loader is not None:
            t = self._loader.load(frame_id)
        elif callable(self._source):
            t = self._source(frame_id)
        else:
            t = self._source[frame_id]
        self._cache = {frame_id: t}  # keep one frame; the pipeline is sequential
        return t

    def reset(self) -> None:
        self._cache = {}

    def estimate(self, frame, history: Optional[Sequence] = None, labels=None) -> Dict[str, np.ndarray]:
        """Return camera -> (H, W) float32 oracle z-depth (NaN = no valid surface). ``labels`` is ignored."""
        t = self._targets(int(frame.frame_id))
        out: Dict[str, np.ndarray] = {}
        for cam in frame.rig.cameras:
            if cam not in t.depth:
                raise KeyError(f"oracle depth missing for camera {cam!r} at frame {frame.frame_id}")
            out[cam] = np.asarray(t.depth[cam], dtype=np.float32)
        return out
