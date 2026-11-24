"""CAMERA_GEOMETRY view: z-buffered splat of the camera-derived colored points into a virtual camera.

Input: a ``PerceptionOutput`` from the camera-only pipeline (points, ego pose). The output contains
only geometry the cameras actually observed. Points come from predicted depth of the six input
cameras, each carrying the RGB colour of its source pixel.

Rules
    * Each point is transformed ego -> virtual optical and splatted with a z-buffer
      (``geometry.zbuffer.splat_points``): the nearest point wins, so occlusion is respected.
    * Pixels with no point are HOLES: they are drawn in a neutral hatched dark colour, ``hit_mask`` is
      False and ``depth`` is NaN. A hole means "not observed", never "empty space".
    * The image changes with ``VirtualCameraParams``: nothing is pre-rendered or cached.
    * No oracle, target, actor or teacher data is read. The function takes a PerceptionOutput only.

``coverage_ratio`` is the fraction of image pixels that are hits (includes sky and out-of-scene pixels,
which are always holes). It is reported as-is, not as a quality score.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..geometry.frames import invert, transform_points
from ..geometry.zbuffer import splat_points
from .virtual_camera import VirtualCameraParams, virtual_camera_from_params

__all__ = ["GeometryViewResult", "render_geometry_view", "HOLE_COLOR_A", "HOLE_COLOR_B"]

HOLE_COLOR_A = np.array([22, 24, 30], dtype=np.uint8)
HOLE_COLOR_B = np.array([38, 41, 50], dtype=np.uint8)
LABEL = "CAMERA_GEOMETRY"


@dataclass
class GeometryViewResult:
    rgb: np.ndarray            # (H, W, 3) uint8; hatched neutral colour in holes
    hit_mask: np.ndarray       # (H, W) bool; True where a camera-derived point landed
    depth: np.ndarray          # (H, W) float32 virtual-camera z-depth of the winning point; NaN in holes
    coverage_ratio: float      # fraction of pixels that are hits
    latency_ms: float          # render time of this call
    label: str = LABEL
    #: P25-B masks (all (H, W) bool, mutually exclusive, exhaustive; None when the output has no masks).
    #: observed_mask  == hit_mask: a current-frame camera point landed on the pixel.
    #: occluded_mask  : hole whose ground-plane hit lies in a BEV cell that is occluded now.
    #: generated_mask : hole whose ground-plane hit lies in a BEV cell known only from temporal memory (not drawn).
    #: unknown_mask   : every other hole (sky / above the horizon, outside the BEV grid, observed-but-not-splatted,
    #:                  or no BEV evidence).
    observed_mask: Optional[np.ndarray] = None
    occluded_mask: Optional[np.ndarray] = None
    generated_mask: Optional[np.ndarray] = None
    unknown_mask: Optional[np.ndarray] = None
    #: hit pixels whose winning point's depth is a vertical-surface extension (a subset of observed_mask).
    depth_inferred_mask: Optional[np.ndarray] = None


def _hatch(width: int, height: int) -> np.ndarray:
    uu, vv = np.meshgrid(np.arange(width), np.arange(height))
    stripe = ((uu + vv) // 12) % 2 == 0
    out = np.where(stripe[..., None], HOLE_COLOR_A, HOLE_COLOR_B).astype(np.uint8)
    return out


def _hole_classes(output, T_ev: np.ndarray, K: np.ndarray, W: int, H: int, hit: np.ndarray):
    """Classify holes by the BEV mask of their ground-plane hit (ego z = 0, FLAT_ROAD_ASSUMPTION)."""
    masks = getattr(output, "masks", None) or {}
    spec = getattr(output, "bev_spec", None)
    occ_m = masks.get("occluded")
    gen_m = masks.get("generated")
    if spec is None or occ_m is None or gen_m is None:
        return np.zeros_like(hit), np.zeros_like(hit), ~hit
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    d_v = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1)
    d_e = d_v @ T_ev[:3, :3].T
    o = T_ev[:3, 3]
    dz = d_e[..., 2]
    ok = dz < -1e-9
    s = np.where(ok, -o[2] / np.where(ok, dz, -1.0), -1.0)
    ok &= s > 0
    gx = o[0] + s * d_e[..., 0]
    gy = o[1] + s * d_e[..., 1]
    r, c, inside = spec.metric_to_index(gx, gy)
    ok &= inside
    rr = np.clip(r, 0, spec.rows - 1)
    cc = np.clip(c, 0, spec.cols - 1)
    occ_hit = ok & np.asarray(occ_m, dtype=bool)[rr, cc] & ~hit
    gen_hit = ok & np.asarray(gen_m, dtype=bool)[rr, cc] & ~hit & ~occ_hit
    return occ_hit, gen_hit, ~hit & ~occ_hit & ~gen_hit


def render_geometry_view(output, params: VirtualCameraParams, radius: int = 1) -> GeometryViewResult:
    """Render the camera-derived geometry of ``output`` from the virtual camera ``params``.

    Args:
        output: ``perception.contracts.PerceptionOutput`` (mode CAMERA_GEOMETRY, or ORACLE_DEBUG only
            when it is explicitly labelled as such by the caller).
        params: virtual camera request.
        radius: splat radius in pixels (0 = single pixel; 1 closes most sampling gaps).
    """
    t0 = time.perf_counter()
    W, H = int(params.width), int(params.height)
    T_wv, K = virtual_camera_from_params(params, output.T_world_ego)
    T_we = np.asarray(output.T_world_ego, dtype=float)
    T_ev = invert(T_we) @ T_wv                       # virtual optical -> ego
    pts = np.asarray(output.points.points_ego, dtype=float).reshape(-1, 3)
    cols = np.asarray(output.points.colors).reshape(-1, 3)
    p_v = transform_points(invert(T_ev), pts) if pts.shape[0] else pts
    pts_inf = getattr(output.points, "depth_inferred", None)
    flags = None if pts_inf is None else np.asarray(pts_inf, dtype=np.uint8).reshape(-1)
    if flags is not None and flags.shape[0] != pts.shape[0]:
        flags = None
    zb = splat_points(p_v, cols, K, W, H, radius=int(radius), flags=flags)
    hit = zb.hit.copy()
    rgb = zb.rgb.copy()
    occ_hit, gen_hit, unk = _hole_classes(output, T_ev, K, W, H, hit)
    rgb[~hit] = _hatch(W, H)[~hit]
    depth = np.where(hit, zb.depth, np.nan).astype(np.float32)
    coverage = float(hit.mean()) if hit.size else 0.0
    inferred = (hit & (zb.flag == 1)) if zb.flag is not None else np.zeros_like(hit)
    return GeometryViewResult(
        rgb=rgb,
        hit_mask=hit,
        depth=depth,
        coverage_ratio=coverage,
        latency_ms=float((time.perf_counter() - t0) * 1000.0),
        label=LABEL,
        observed_mask=hit.copy(),
        occluded_mask=occ_hit,
        generated_mask=gen_hit,
        unknown_mask=unk,
        depth_inferred_mask=inferred,
    )
