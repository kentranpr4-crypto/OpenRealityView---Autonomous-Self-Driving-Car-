"""Multi-view lifting of predicted depth into colored ego-frame points and BEV evidence.

Lifting
    ``q_c = depth * ray(u, v)`` (optical), ``q_e = R_ego_cam q_c + t_ego_cam`` (ego). Pixels are
    subsampled with a stride for speed; the stride is a pipeline config value.

BEV evidence (one frame, all cameras)
    * occupancy: obstacle points (z > ``obstacle_min_z_m``) counted per cell;
    * ground observation per camera: a cell is observed as ground by camera i if the cell is
      visible from camera i AND the pixel at the cell's projection is labelled ROAD or
      OTHER_GROUND AND the predicted depth at that pixel matches the cell's ground depth
      (within one pixel footprint);
    * visibility, occlusion-aware: the cell is hidden in camera i if the predicted obstacle
      depth at its pixel is closer than the cell by more than ``occlusion_margin_m``. Cells
      behind detected obstacles along a camera ray are NOT visible this frame;
    * camera masks: bitmask of the cameras that observed each cell this frame.

Nothing here reads anything but the pipeline's own per-frame arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..geometry.calibration import RigParams
from ..geometry.warp import BevGridSpec
from .bev_grid import CellMap
from .contracts import PointCloud
from .segmentation import LABEL_OBSTACLE, LABEL_OTHER_GROUND, LABEL_ROAD

__all__ = [
    "KIND_GROUND",
    "KIND_OBSTACLE",
    "KIND_OTHER",
    "PointRayCache",
    "lift_points",
    "assemble_point_cloud",
    "BevEvidence",
    "compute_bev_evidence",
]

KIND_GROUND = 0    # road-like ground / lane marking
KIND_OBSTACLE = 1  # above ground
KIND_OTHER = 2     # planar ground that is not road-like (sidewalk, grass)

_CONF = {LABEL_ROAD: 0.9, LABEL_OTHER_GROUND: 0.7, LABEL_OBSTACLE: 0.6}
_KIND = {LABEL_ROAD: KIND_GROUND, LABEL_OTHER_GROUND: KIND_OTHER, LABEL_OBSTACLE: KIND_OBSTACLE}


class PointRayCache:
    """Per-camera optical rays and extrinsics on the stride grid (static for a rig)."""

    def __init__(self, rig: RigParams, stride: int = 3):
        if stride < 1:
            raise ValueError("stride must be >= 1")
        self.stride = int(stride)
        self.names: List[str] = list(rig.names)
        self.cams: Dict[str, dict] = {}
        for cam in rig:
            W, H = cam.width, cam.height
            us = np.arange(0, W, self.stride)
            vs = np.arange(0, H, self.stride)
            uu, vv = np.meshgrid(us, vs)
            rays = np.stack([(uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy, np.ones(uu.shape)], axis=-1)
            self.cams[cam.name] = dict(
                rays=rays.reshape(-1, 3),
                shape=uu.shape,
                R=cam.T_ego_cam[:3, :3].copy(),
                t=cam.T_ego_cam[:3, 3].copy(),
                K=cam.K.copy(),
                W=W,
                H=H,
            )


@dataclass
class LiftedPoints:
    points_ego: np.ndarray   # (N, 3) float32
    colors: np.ndarray       # (N, 3) uint8
    camera_index: np.ndarray # (N,) uint8
    confidence: np.ndarray   # (N,) float32
    kind: np.ndarray         # (N,) uint8
    inferred: np.ndarray = None  # (N,) bool: depth is a vertical-surface extension (P25-B provenance)


def lift_points(
    cache: PointRayCache,
    cam_index: int,
    name: str,
    depth_full: np.ndarray,
    labels_full: np.ndarray,
    rgb_full: np.ndarray,
    inferred_full: Optional[np.ndarray] = None,
) -> LiftedPoints:
    """Lift one camera's valid (finite-depth, obstacle/ground-labelled) pixels to the ego frame.

    ``inferred_full`` (optional, full resolution bool) marks depth that is a vertical-surface extension.
    """
    c = cache.cams[name]
    s = cache.stride
    d = depth_full[::s, ::s]
    lab = labels_full[::s, ::s]
    rgb = rgb_full[::s, ::s]
    inf = np.zeros(d.shape, dtype=bool) if inferred_full is None else np.asarray(inferred_full, dtype=bool)[::s, ::s]
    d_flat = d.reshape(-1)
    lab_flat = lab.reshape(-1)
    valid = np.isfinite(d_flat) & ((lab_flat == LABEL_ROAD) | (lab_flat == LABEL_OTHER_GROUND) | (lab_flat == LABEL_OBSTACLE))
    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        return LiftedPoints(
            points_ego=np.zeros((0, 3), np.float32),
            colors=np.zeros((0, 3), np.uint8),
            camera_index=np.zeros((0,), np.uint8),
            confidence=np.zeros((0,), np.float32),
            kind=np.zeros((0,), np.uint8),
            inferred=np.zeros((0,), dtype=bool),
        )
    q_cam = c["rays"][idx] * d_flat[idx, None]
    p_ego = q_cam @ c["R"].T + c["t"]
    lab_sel = lab_flat[idx]
    conf = np.empty(idx.size, dtype=np.float32)
    kind = np.empty(idx.size, dtype=np.uint8)
    for code in (LABEL_ROAD, LABEL_OTHER_GROUND, LABEL_OBSTACLE):
        m = lab_sel == code
        conf[m] = _CONF[code]
        kind[m] = _KIND[code]
    colors = rgb.reshape(-1, 3)[idx].astype(np.uint8)
    return LiftedPoints(
        points_ego=p_ego.astype(np.float32),
        colors=colors,
        camera_index=np.full(idx.size, cam_index, dtype=np.uint8),
        confidence=conf,
        kind=kind,
        inferred=inf.reshape(-1)[idx].astype(bool),
    )


def assemble_point_cloud(parts: Sequence[LiftedPoints]) -> PointCloud:
    if not parts:
        return PointCloud(
            points_ego=np.zeros((0, 3), np.float32),
            colors=np.zeros((0, 3), np.uint8),
            camera_index=np.zeros((0,), np.uint8),
            confidence=np.zeros((0,), np.float32),
            kind=np.zeros((0,), np.uint8),
            depth_inferred=np.zeros((0,), dtype=bool),
        )
    return PointCloud(
        points_ego=np.concatenate([p.points_ego for p in parts], axis=0),
        colors=np.concatenate([p.colors for p in parts], axis=0),
        camera_index=np.concatenate([p.camera_index for p in parts], axis=0),
        confidence=np.concatenate([p.confidence for p in parts], axis=0),
        kind=np.concatenate([p.kind for p in parts], axis=0),
        depth_inferred=np.concatenate([
            p.inferred if p.inferred is not None else np.zeros(len(p.points_ego), dtype=bool) for p in parts
        ], axis=0),
    )


@dataclass
class BevEvidence:
    """Per-cell evidence of ONE frame (all arrays shaped like the BEV grid)."""

    occ_count: np.ndarray     # (H, W) int32, obstacle points per cell (z > min height)
    occ_zmax: np.ndarray      # (H, W) float32, max obstacle height per cell (0 if none)
    cam_occ: np.ndarray       # (H, W) uint8 bitmask of cameras with obstacle points in the cell
    road_votes: np.ndarray    # (H, W) int16, cameras observing the cell as road ground
    other_votes: np.ndarray   # (H, W) int16, cameras observing the cell as non-road ground
    ground_obs: np.ndarray    # (H, W) bool, any camera observed the cell as ground
    visible: np.ndarray       # (H, W) bool, visible from >= 1 camera (not occluded)
    observed: np.ndarray      # (H, W) bool, ground observed or obstacle points present
    cam_mask: np.ndarray      # (H, W) uint8 bitmask of cameras that observed the cell
    frustum: Optional[np.ndarray] = None  # (H, W) bool, inside >= 1 active camera frustum (valid, in range), ignoring occlusion


def compute_bev_evidence(
    spec: BevGridSpec,
    cell_maps: Dict[str, CellMap],
    cam_names: Sequence[str],
    active: Sequence[str],
    labels_full: Dict[str, np.ndarray],
    depth_full: Dict[str, np.ndarray],
    points: PointCloud,
    obstacle_min_z_m: float = 0.3,
    occupancy_min_points: int = 2,
    occlusion_margin_m: float = 0.5,
) -> BevEvidence:
    H, W_ = spec.shape
    n = H * W_
    cam_index = {name: i for i, name in enumerate(cam_names)}

    # --- occupancy from obstacle points -------------------------------------------------
    pts = points.points_ego
    sel = (points.kind == KIND_OBSTACLE) & (pts[:, 2] > obstacle_min_z_m)
    row, col, inside = spec.metric_to_index(pts[sel, 0], pts[sel, 1])
    ok = inside
    flat = (row[ok] * W_ + col[ok]).astype(np.int64)
    occ_count = np.bincount(flat, minlength=n).astype(np.int32)
    zmax = np.zeros(n, dtype=np.float32)
    np.maximum.at(zmax, flat, pts[sel][ok, 2].astype(np.float32))
    cam_occ = np.zeros(n, dtype=np.uint8)
    cam_sel = points.camera_index[sel][ok]
    for name in active:
        ci = cam_index[name]
        hit = np.bincount(flat[cam_sel == ci], minlength=n) > 0
        cam_occ |= (hit.astype(np.uint8) << np.uint8(ci))

    # --- per-camera visibility and ground observations ----------------------------------
    road_votes = np.zeros(n, dtype=np.int16)
    other_votes = np.zeros(n, dtype=np.int16)
    visible = np.zeros(n, dtype=bool)
    ground_any = np.zeros(n, dtype=bool)
    cam_mask = cam_occ.copy()
    frustum = np.zeros(n, dtype=bool)
    for name in active:
        cm = cell_maps[name]
        ci = cam_index[name]
        lab = labels_full[name].reshape(-1)
        dep = depth_full[name].reshape(-1)
        d_obs = np.where((lab == LABEL_OBSTACLE) & np.isfinite(dep), dep, np.inf)
        pix = cm.pix
        z = cm.z
        zobs = d_obs[pix]
        occluded = zobs < (z - occlusion_margin_m)
        frustum |= cm.valid
        vis = cm.valid & ~occluded
        visible |= vis
        lpix = lab[pix]
        dpix = dep[pix]
        g = vis & ((lpix == LABEL_ROAD) | (lpix == LABEL_OTHER_GROUND)) & np.isfinite(dpix) & (np.abs(dpix - z) <= cm.tol)
        road_votes += (g & (lpix == LABEL_ROAD)).astype(np.int16)
        other_votes += (g & (lpix == LABEL_OTHER_GROUND)).astype(np.int16)
        ground_any |= g
        cam_mask |= (g.astype(np.uint8) << np.uint8(ci))

    observed = ground_any | (occ_count > 0)
    shape = (H, W_)
    return BevEvidence(
        occ_count=occ_count.reshape(shape),
        occ_zmax=zmax.reshape(shape),
        cam_occ=cam_occ.reshape(shape),
        road_votes=road_votes.reshape(shape),
        other_votes=other_votes.reshape(shape),
        ground_obs=ground_any.reshape(shape),
        visible=visible.reshape(shape),
        observed=observed.reshape(shape),
        cam_mask=cam_mask.reshape(shape),
        frustum=frustum.reshape(shape),
    )
