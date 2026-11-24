"""Predicted per-pixel z-depth from camera pixels only (CAMERA_GEOMETRY).

``GroundContactDepthEstimator`` (name ``ground_contact_estimator``):

* ground pixels (ROAD / OTHER_GROUND): depth = ground-plane intersection of the pixel ray with
  z = 0 of the ego frame (flat-road assumption, ``FLAT_ROAD_ASSUMPTION``);
* obstacle pixels (stixel model): for every image column, the obstacle's bottom contact is the
  lowest OBSTACLE pixel of that column and its ground-plane depth is the contact depth. The run
  of OBSTACLE pixels above it is given that depth, i.e. the obstacle is assumed to be a vertical
  surface standing on the ground at that depth (vertical-surface assumption). Short non-obstacle
  gaps inside the run (dark windows, texture; at most ``max_gap_rows``) are bridged; the run stops
  at SKY or at a longer non-obstacle stretch;
* stixel refinement by ego-motion parallax (``parallax_refine``): the contact depth D' is only an
  upper bound for objects whose bottom edge floats above the plane (D = D' * (h - z_b) / h). Per
  column, the depth ratio s in [``parallax_ratio_min``, 1] is chosen by a photometric plane sweep
  between the current and previous frame (the warp is the same ego-motion map used for the
  segmentation consistency test). Only textured pixels count, and a refinement is applied only if
  it beats the plane contact (s = 1) by ``parallax_min_gain``;
* SKY and UNKNOWN pixels, obstacle runs without a valid contact, and depths beyond
  ``max_ground_range_m`` are NaN ("unknown").

Known failure modes: overhangs and floating objects (no ground contact), uniform-coloured objects
(no texture, so no parallax evidence: their depth stays at the contact estimate), slanted surfaces
(one depth per column), wrong segmentation (see segmentation.py), and non-flat ground. Depth is at
working resolution and is upsampled (nearest) to the full image size for the output. The estimator
is stateless apart from the optional internal segmenter; the previous frame is taken from ``history``.

``estimate(frame, history, labels=None)``: pass ``labels`` (working-resolution maps from
:class:`GroundSegmenter`) to share one segmentation with the pipeline. Without labels the
estimator runs its own stateful segmenter, so frames must then be fed in temporal order.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import cv2
import numpy as np

from ..geometry.calibration import RigParams
from ..geometry.frames import invert
from .segmentation import (
    LABEL_OBSTACLE,
    LABEL_OTHER_GROUND,
    LABEL_ROAD,
    LABEL_SKY,
    SEG_DEFAULTS,
    GroundGeometry,
    GroundSegmenter,
)

__all__ = ["GroundContactDepthEstimator", "stixel_depth", "stixel_inferred", "stixel_runs", "DEPTH_SOURCE_NAME"]

DEPTH_SOURCE_NAME = "ground_contact_estimator"


def stixel_runs(labels: np.ndarray, ground_depth: np.ndarray, max_gap_rows: int = 10) -> tuple:
    """Obstacle stixel per column: contact depth and the run of rows it covers.

    The contact is the bottom-most OBSTACLE pixel of a column (its ground-plane depth is the
    contact depth). The run extends upward from the contact. Short gaps of non-obstacle pixels
    (dark windows, texture, unknown speckle) of at most ``max_gap_rows`` are bridged, because they
    are part of the same vertical surface. The run stops at SKY or at a longer non-obstacle stretch
    (for example the road beyond the top of a vehicle).

    Returns ``(run, contact_cols)``: ``run`` (H, W) bool; ``contact_cols`` (W,) float32 ground-plane
    depth at the contact pixel (NaN if none).
    """
    H, W = labels.shape
    obs = labels == LABEL_OBSTACLE
    sky = labels == LABEL_SKY
    has = obs.any(axis=0)
    run = np.zeros((H, W), dtype=bool)
    if not has.any():
        return run, np.full(W, np.nan, dtype=np.float32)
    cols = np.arange(W)
    last = H - 1 - np.argmax(obs[::-1], axis=0)               # contact row per column
    contact = np.where(has, ground_depth[last, cols], np.nan).astype(np.float32)
    # Walk upward once. Per column keep only the topmost committed obstacle row (top) and the gap
    # length since the last obstacle pixel; the run is then the rows [top, contact] of that column.
    active = np.zeros(W, dtype=bool)
    top = last.copy()
    gap = np.zeros(W, dtype=np.int32)
    for r in range(H - 1, -1, -1):
        start = has & (last == r)
        active |= start
        is_obs = obs[r]
        commit = active & is_obs
        top = np.where(commit, r, top)
        gap = np.where(commit, 0, np.where(active, gap + 1, gap))
        active &= ~((gap > max_gap_rows) | (sky[r] & ~is_obs))
    rows = np.arange(H)[:, None]
    run = has[None, :] & (rows >= top[None, :]) & (rows <= last[None, :])
    depth_cols = np.where(np.isfinite(contact), contact, np.nan).astype(np.float32)
    return run, depth_cols


def stixel_inferred(labels: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Pixels whose depth is a VERTICAL-SURFACE EXTENSION (P25-B provenance mask), working resolution.

    A stixel run pixel is inferred when it lies strictly above its column's bottom contact row: its depth is
    copied from the contact by the vertical-surface assumption, not measured at that pixel. The contact pixel
    itself (the bottom-most OBSTACLE pixel of the column) is NOT inferred. Bridged gap pixels inside the run
    are inferred. Ground pixels outside every run are not inferred (flat-ground model).
    """
    H, W = labels.shape
    obs = labels == LABEL_OBSTACLE
    has = obs.any(axis=0)
    last = H - 1 - np.argmax(obs[::-1], axis=0)
    rows = np.arange(H)[:, None]
    above_contact = rows < last[None, :]
    return (np.asarray(run, dtype=bool) & has[None, :] & above_contact)


def stixel_depth(
    labels: np.ndarray,
    ground_depth: np.ndarray,
    max_range_m: float,
    run: Optional[np.ndarray] = None,
    contact_cols: Optional[np.ndarray] = None,
    column_ratio: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Depth map at working resolution from ground labels, obstacle stixels and the ground depth.

    ``column_ratio`` (optional, W,) rescales the contact depth per column (parallax refinement).
    Returns (H, W) float32 z-depth, NaN = unknown.
    """
    H, W = labels.shape
    depth = np.full((H, W), np.nan, dtype=np.float32)
    ground = (labels == LABEL_ROAD) | (labels == LABEL_OTHER_GROUND)
    depth[ground] = ground_depth[ground]
    if run is None or contact_cols is None:
        run, contact_cols = stixel_runs(labels, ground_depth)
    cdepth = contact_cols if column_ratio is None else contact_cols * column_ratio
    cdepth = np.where(np.isfinite(cdepth) & (cdepth <= max_range_m), cdepth, np.nan).astype(np.float32)
    depth[run] = np.broadcast_to(cdepth[None, :], (H, W))[run]
    depth[depth > max_range_m] = np.nan
    return depth


def _sample_points(img: np.ndarray, u: np.ndarray, v: np.ndarray, tile: int = 512) -> np.ndarray:
    """Bilinear samples of ``img`` at float pixel coordinates (u, v); -1 outside. Tiled for cv2 limits."""
    n = u.shape[0]
    rows = int(np.ceil(n / tile))
    pad = rows * tile - n
    mu = np.concatenate([u.astype(np.float32), np.full(pad, -10.0, np.float32)]).reshape(rows, tile)
    mv = np.concatenate([v.astype(np.float32), np.full(pad, -10.0, np.float32)]).reshape(rows, tile)
    out = cv2.remap(img, mu, mv, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
    return out.reshape(-1)[:n]


def refine_stixel_ratio(
    run: np.ndarray,
    contact_cols: np.ndarray,
    gray_cur: np.ndarray,
    gray_prev: np.ndarray,
    textured: np.ndarray,
    rays: np.ndarray,
    K: np.ndarray,
    M: np.ndarray,
    ratios: np.ndarray,
    min_gain: float = 0.7,
    min_pixels: int = 6,
    clip_err: float = 30.0,
) -> np.ndarray:
    """Per-column depth ratio chosen by ego-motion photometric plane-sweep over each stixel.

    For a stixel with contact depth D' (ground hypothesis) the true depth is D = s * D' for some
    s in ``ratios``. The camera moved by ``M`` (current -> previous camera). Each candidate s
    predicts where a pixel of the stixel was in the previous image; the candidate whose warped
    intensities best match the current image wins. Only textured pixels count (a flat surface
    matches every warp). A refinement is applied only if it beats the plane contact (ratio 1.0)
    by ``min_gain`` on that column. Returns (W,) float32 ratios, 1.0 where not refined
    (median-filtered over 5 columns).
    """
    H, W = run.shape
    out = np.ones(W, dtype=np.float32)
    usable = run & np.isfinite(contact_cols)[None, :] & textured
    rr, cc = np.nonzero(usable)
    if rr.size < min_pixels:
        return out
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    Dc = contact_cols[cc].astype(np.float64)
    Rr = rays[rr, cc].astype(np.float64) @ M[:3, :3].T
    t = M[:3, 3]
    cur = gray_cur[rr, cc].astype(np.float64)
    errs = np.empty((len(ratios), rr.size))
    for k, s in enumerate(ratios):
        q = Rr * (Dc * s)[:, None] + t
        z = q[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        u = fx * q[:, 0] / zs + cx
        v = fy * q[:, 1] / zs + cy
        samp = _sample_points(gray_prev, u, v).astype(np.float64)
        bad = ~ok | (samp < 0)
        e = np.abs(cur - samp)
        errs[k] = np.where(bad, clip_err, np.minimum(e, clip_err))
    cnt = np.bincount(cc, minlength=W).astype(np.float64)
    mean_err = np.stack([np.bincount(cc, weights=errs[k], minlength=W) for k in range(len(ratios))])
    mean_err = mean_err / np.maximum(cnt, 1.0)[None, :]
    base = int(np.argmin(np.abs(np.asarray(ratios) - 1.0)))
    best = np.argmin(mean_err, axis=0)
    cols = np.arange(W)
    improve = mean_err[best, cols] < min_gain * mean_err[base]
    ok_cols = (cnt >= min_pixels) & improve
    out[ok_cols] = np.asarray(ratios, dtype=np.float32)[best[ok_cols]]
    padded = np.pad(out, 2, mode="edge")
    stack = np.stack([padded[i:i + W] for i in range(5)], axis=0)
    return np.median(stack, axis=0).astype(np.float32)


class GroundContactDepthEstimator:
    """Camera-only depth estimator (see module docstring). Implements the DepthEstimator protocol."""

    name = DEPTH_SOURCE_NAME
    is_oracle = False
    output_mode = "CAMERA_GEOMETRY"

    def __init__(
        self,
        rig: RigParams,
        config: Optional[Dict] = None,
        geometry: Optional[GroundGeometry] = None,
    ):
        self.cfg = {**SEG_DEFAULTS, **(config or {})}
        self.rig = rig
        self.geom = geometry or GroundGeometry(rig, self.cfg)
        self._segmenter: Optional[GroundSegmenter] = None

    def reset(self) -> None:
        if self._segmenter is not None:
            self._segmenter.reset()

    def estimate(
        self,
        frame,
        history: Optional[Sequence] = None,
        labels: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, np.ndarray]:
        """Return camera -> (H, W) float32 full-resolution z-depth (NaN = unknown)."""
        if labels is None:
            if self._segmenter is None:
                self._segmenter = GroundSegmenter(self.rig, self.cfg, geometry=self.geom)
            labels = self._segmenter.segment(frame).labels
        prev = history[-1] if history else None
        refine = bool(self.cfg.get("parallax_refine", True)) and prev is not None
        T_we = np.asarray(frame.ego.T_world_ego.matrix(), dtype=float) if refine else None
        T_we_prev = np.asarray(prev.ego.T_world_ego.matrix(), dtype=float) if refine else None
        ratios = np.linspace(float(self.cfg["parallax_ratio_min"]), 1.0, int(self.cfg["parallax_ratio_steps"]))
        out: Dict[str, np.ndarray] = {}
        for name, cg in self.geom.cams.items():
            if name not in labels:
                raise KeyError(f"labels missing camera {name!r}")
            lab = np.asarray(labels[name])
            if lab.shape != (cg.height, cg.width):
                raise ValueError(
                    f"labels for {name!r} must be at working resolution {(cg.height, cg.width)}, got {lab.shape}"
                )
            run, contact = stixel_runs(lab, cg.depth)
            ratio = None
            if refine and np.isfinite(contact).any() and run.any():
                g_cur = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(np.asarray(frame.images[name]), (cg.width, cg.height),
                                                                interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), (3, 3), 0)
                g_prev = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(np.asarray(prev.images[name]), (cg.width, cg.height),
                                                                 interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), (3, 3), 0)
                mean_L = cv2.blur(g_cur, (5, 5))
                std_L = np.sqrt(np.maximum(cv2.blur(g_cur * g_cur, (5, 5)) - mean_L * mean_L, 0.0))
                textured = std_L > float(self.cfg["texture_min_std"])
                M = invert(cg.T_ego_cam) @ invert(T_we_prev) @ T_we @ cg.T_ego_cam
                ratio = refine_stixel_ratio(run, contact, g_cur, g_prev, textured, cg.rays, cg.K, M, ratios,
                                            min_gain=float(self.cfg["parallax_min_gain"]))
            half = stixel_depth(lab, cg.depth, float(self.cfg["max_ground_range_m"]),
                                run=run, contact_cols=contact, column_ratio=ratio)
            full_w, full_h = cg.width * self.geom.scale, cg.height * self.geom.scale
            out[name] = cv2.resize(half, (full_w, full_h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        return out
