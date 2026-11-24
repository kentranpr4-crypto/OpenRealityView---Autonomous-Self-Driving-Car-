"""BEV grid helpers: per-camera cell-to-pixel maps and metric-to-cell indexing.

Every BEV layer uses ``geometry.warp.BevGridSpec`` (row 0 = front edge, col 0 = left edge,
ego frame). The cell maps are a function of the rig and the grid only, so they are computed
once per pipeline. For each camera and each BEV cell centre (x, y, 0) they store:

* ``pix``   flat index of the full-resolution pixel the cell centre projects to,
* ``valid`` cell is in front of the camera, inside the image, and within the range limit,
* ``z``     optical z-depth of the cell centre (what a depth map must show if the cell is
            the visible ground point of that pixel),
* ``tol``   depth tolerance equal to about one pixel of ground footprint at that range.

These are used by ``multiview.compute_bev_evidence`` for the occlusion-aware visibility test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..geometry.calibration import RigParams
from ..geometry.frames import invert, transform_points
from ..geometry.projection import project
from ..geometry.warp import BevGridSpec

__all__ = ["CellMap", "build_cell_maps", "points_to_cells"]


@dataclass(frozen=True)
class CellMap:
    name: str
    pix: np.ndarray      # (N,) int64 flat pixel index into an (H*W) full-resolution image
    valid: np.ndarray    # (N,) bool
    z: np.ndarray        # (N,) float32 optical z-depth of the cell centre
    tol: np.ndarray      # (N,) float32 depth tolerance (about one pixel footprint on the ground)


def build_cell_maps(rig: RigParams, spec: BevGridSpec, max_range_m: float = 50.0) -> Dict[str, CellMap]:
    """Cell-to-pixel maps for every camera of ``rig`` (full-resolution images)."""
    centers = spec.centers().reshape(-1, 2)
    pts = np.column_stack([centers, np.zeros(len(centers))])
    maps: Dict[str, CellMap] = {}
    for cam in rig:
        W, H = cam.width, cam.height
        pc = transform_points(invert(cam.T_ego_cam), pts)          # cell centres in optical frame
        proj = project(pc, cam.K, image_size=(W, H))
        rng = np.linalg.norm(pts - cam.position_ego[None, :], axis=1)
        valid = proj.valid & (rng <= max_range_m)
        u = np.clip(np.floor(np.where(valid, proj.uv[:, 0], 0.0) + 0.5).astype(np.int64), 0, W - 1)
        v = np.clip(np.floor(np.where(valid, proj.uv[:, 1], 0.0) + 0.5).astype(np.int64), 0, H - 1)
        z = pc[:, 2]
        h_cam = max(float(cam.height_m), 0.1)
        footprint = np.square(np.maximum(z, 0.0)) / (float(cam.K[1, 1]) * h_cam)
        tol = np.maximum(0.3, 1.0 * footprint + 0.2)
        maps[cam.name] = CellMap(
            name=cam.name,
            pix=(v * W + u).astype(np.int64),
            valid=valid,
            z=np.where(valid, z, 0.0).astype(np.float32),
            tol=tol.astype(np.float32),
        )
    return maps


def points_to_cells(spec: BevGridSpec, xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Metric (x, y) -> integer (row, col) and an ``inside`` mask."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return spec.metric_to_index(xy[:, 0], xy[:, 1])
