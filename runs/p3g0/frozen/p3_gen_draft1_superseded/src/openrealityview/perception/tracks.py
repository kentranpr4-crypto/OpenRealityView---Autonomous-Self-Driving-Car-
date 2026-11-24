"""Obstacle blobs and camera-derived tracks: static vs dynamic decision (camera evidence only).

Per frame
    1. Obstacle cells (occupancy count >= 2) are closed morphologically and grouped into
       8-connected blobs (cv2). Closing joins the fragments of one vertical surface.
    2. Motion is measured at the CELL level, not from centroids. The previous frame's occupancy
       is warped into the current ego frame with the ego motion (``warp_bev``, world-static
       assumption). For each blob, its mask is cross-correlated with that warped map
       (``cv2.matchTemplate``). A static object peaks at zero shift; a moving object peaks at its
       displacement. The displacement D_world is the object's world motion over one frame, and
       ``velocity_ego = (R_ego_world) * D_world / dt`` is its world velocity in the current ego axes.
       A stationary world object has zero velocity even while the ego drives past it, and an object
       moving with the ego at the same speed is still dynamic.
    3. Blobs are associated across frames in WORLD coordinates (centroid, nearest neighbour inside a
       gate that grows with the predicted motion).
    4. Speed = norm of the component-wise MEDIAN measured velocity over the last ``vel_window`` valid
       measurements (median: robust to the one-cell depth jitter of far surfaces).
       Status (strictly causal, hysteresis):
         * ``tentative``  fewer than ``confirm_frames`` observations, or no motion history;
         * ``static``     >= ``confirm_frames`` observations and speed < ``static_speed_mps``;
         * ``dynamic``    speed >= ``dyn_speed_mps`` (released below ``static_speed_mps``).
    5. Static-layer gate: only cells of ``static`` blobs may write into the accumulated static
       occupancy. Cells of ``tentative`` and ``dynamic`` blobs go to the CURRENT-frame dynamic
       layer only, so a moving car does not leave a static trail.

Limits (honest): the displacement is quantised to one BEV cell per frame (0.25 m), so speeds
below about 1 m/s cannot be resolved from a single frame and are averaged over the window.
Blobs whose correlation with the previous frame is weak get no velocity measurement and stay
tentative. Newly visible objects therefore need ``confirm_frames`` frames before they count as
static.

Design note (ENGINEERING_DECISION): a blob is not written into the static map until it is
confirmed static. This costs a delay for parked objects, but it removes the ghost trail of a car
that moves from its first observed frame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..geometry.warp import BevGridSpec, relative_ego_transform, warp_bev
from .contracts import Track
from .multiview import BevEvidence

__all__ = ["TRACK_DEFAULTS", "TrackFrameResult", "BlobTracker"]

TRACK_DEFAULTS: Dict[str, object] = {
    "occupancy_min_points": 2,
    "min_blob_cells": 4,
    "blob_close_iter": 1,
    "dyn_speed_mps": 1.0,
    "static_speed_mps": 0.5,
    "confirm_frames": 3,
    "dyn_min_obs": 3,
    "assoc_gate_m": 2.5,
    "max_misses": 3,
    "hist_len": 10,
    "shift_search_cells": 12,
    "shift_min_score": 0.3,
    "shift_zero_tol": 0.15,
    "max_speed_mps": 30.0,
    "vel_max_range_m": 16.0,
    "dyn_min_length_m": 1.5,
    "dyn_min_cells": 10,
    "vel_consistency_mps": 2.0,
    "vel_window": 5,
    # P25-B flags. ALL DEFAULTS REPRODUCE THE FROZEN P2 BEHAVIOUR. Paired tune results for each flag are in
    # docs/logs/p25_b_harness_tune*.log: static_outside_vel_range improves static accuracy but worsens the temporal
    # static flip rate (trade-off, NOT adopted by default); see the P25-B report.
    "static_outside_vel_range": False,
    # static_outside_requires_consistent_velocity: out of range, static confirmation also needs a consistent velocity
    #   history (same test as dynamic). Candidate against the static-flicker regression (see P25-B report).
    "static_outside_requires_consistent_velocity": True,
    # dynamic_layer_confirmed_only: dynamic_occupancy holds only CONFIRMED dynamic blobs (tentative blobs
    #   are no longer labelled dynamic). Contract change; see contracts.BEV_LAYERS.
    "dynamic_layer_confirmed_only": False,
    # vel_source: "cell_shift" (P2: median of per-frame integer-cell shifts, quantised to 1 cell/frame = 2.5 m/s
    #   at 0.1 s) or "centroid_fit" (least-squares slope of the world-centroid history over vel_window frames:
    #   sub-cell; consistency = RMS residual of the fit). Both give world velocity expressed in ego axes.
    "vel_source": "cell_shift",
    "centroid_fit_min_obs": 3,
    "centroid_fit_min_span_s": 0.2,
    "centroid_fit_residual_m": 0.5,     # 2 BEV cells (0.25 m each): RMS residual of the centroid line fit
}


@dataclass
class TrackFrameResult:
    static_gate: np.ndarray     # (H, W) bool, cells of confirmed-static blobs
    dynamic_layer: np.ndarray   # (H, W) bool, cells of dynamic or tentative blobs (current frame)
    clear_mask: np.ndarray      # (H, W) bool, reserved (no clearing needed with gated accumulation)
    tracks: List[Track]         # tracks matched in this frame
    n_blobs: int = 0
    n_dynamic: int = 0
    n_static: int = 0
    n_tentative: int = 0


@dataclass
class _Track:
    track_id: int
    hist: Deque[Tuple[float, float, float]]          # (t, x_world, y_world)
    vel_hist: Deque[Tuple[float, float]]              # measured velocity_ego (current axes at time of measurement)
    status: str = "tentative"
    n_obs: int = 0
    misses: int = 0
    length: float = 0.0
    width: float = 0.0
    height: float = 0.0
    yaw_ego: float = 0.0
    cams: int = 0
    in_range: bool = True
    vehicle_scale: bool = False
    vel_consistent: bool = False            # last 3 velocity measurements agree around their median
    rel_speed: float = 0.0                 # |object world velocity - ego velocity| (both in ego axes)
    vel_ego: Tuple[float, float] = (0.0, 0.0)         # smoothed velocity_ego (world velocity in ego axes)
    speed: float = 0.0
    last_t: float = 0.0
    matched: bool = False
    vel_fit_valid: bool = False                # a centroid-fit velocity has been computed (vel_source=centroid_fit)


def _centroid_velocity(tr: "_Track", T_we: np.ndarray, cfg: dict):
    """Sub-cell world velocity of a track from its world-centroid history (least squares over vel_window).

    Returns ``(velocity_ego, consistent)`` or None. ``velocity_ego`` is the WORLD velocity expressed in the
    current ego axes (same contract as the cell-shift path). ``consistent`` is True when the RMS residual of the
    linear fit is within ``vel_consistency_mps``. A moving object's centroid is linear in time over the window;
    a static one has zero slope. Quantisation of the cell shift (one cell per frame) does not apply here.
    """
    n = min(len(tr.hist), int(cfg["vel_window"]) + 1)
    if n < int(cfg["centroid_fit_min_obs"]):
        return None
    H = list(tr.hist)[-n:]
    t = np.asarray([h[0] for h in H], dtype=float)
    if t[-1] - t[0] < float(cfg["centroid_fit_min_span_s"]):
        return None
    x = np.asarray([h[1] for h in H], dtype=float)
    y = np.asarray([h[2] for h in H], dtype=float)
    tc = t - t.mean()
    var = float(np.sum(tc * tc))
    if var <= 1e-12:
        return None
    vx = float(np.sum(tc * (x - x.mean())) / var)
    vy = float(np.sum(tc * (y - y.mean())) / var)
    ax = x.mean() - vx * t.mean()
    ay = y.mean() - vy * t.mean()
    rms = float(np.sqrt(np.mean((x - (ax + vx * t)) ** 2 + (y - (ay + vy * t)) ** 2) / 2.0))
    v_world = np.array([vx, vy])
    v_ego = T_we[:2, :2].T @ v_world              # world -> current ego axes (rotation only)
    # Consistent when the centroid track is explained by a line to within ``centroid_fit_residual_m``
    # (default 2 BEV cells: the blob centroid's own quantisation/noise scale).
    consistent = rms <= float(cfg["centroid_fit_residual_m"])
    return v_ego, bool(consistent)


class BlobTracker:
    """Stateful causal blob tracker. Call :meth:`update` once per frame, in order."""

    def __init__(self, spec: BevGridSpec, config: Optional[Dict] = None, cam_names: Sequence[str] = ()):
        self.spec = spec
        self.cfg = {**TRACK_DEFAULTS, **(config or {})}
        self.cam_names = list(cam_names)
        self.reset()

    def reset(self) -> None:
        self._tracks: List[_Track] = []
        self._next_id = 1
        self._prev_occ: Optional[np.ndarray] = None
        self._T_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    # -------------------------------------------------------------- blobs
    def _blobs(self, ev: BevEvidence, T_we: np.ndarray) -> List[dict]:
        mask = (ev.occ_count >= int(self.cfg["occupancy_min_points"])).astype(np.uint8)
        if int(self.cfg["blob_close_iter"]) > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
                                    iterations=int(self.cfg["blob_close_iter"]))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs: List[dict] = []
        for k in range(1, n):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < int(self.cfg["min_blob_cells"]):
                continue
            rr, cc = np.nonzero(lab == k)
            xs, ys = self.spec.cell_center(rr, cc)
            pts = np.column_stack([xs, ys]).astype(np.float32)
            cx, cy = float(xs.mean()), float(ys.mean())
            world = (T_we @ np.array([cx, cy, 0.0, 1.0]))[:2]
            rect = cv2.minAreaRect(pts)
            box = cv2.boxPoints(rect)
            e1, e2 = box[1] - box[0], box[2] - box[1]
            long_edge = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
            yaw = float(np.arctan2(long_edge[1], long_edge[0]))
            yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
            length, width = float(max(rect[1])), float(min(rect[1]))
            z = ev.occ_zmax[rr, cc]
            height = float(np.clip(np.percentile(z, 90), 0.3, 4.0)) if z.size else 0.5
            cams = int(np.bitwise_or.reduce(ev.cam_occ[rr, cc])) if rr.size else 0
            blobs.append(dict(rows=rr, cols=cc, cx=cx, cy=cy, world=world, length=length,
                              width=max(width, 0.2), height=height, yaw=yaw, cams=cams,
                              range=float(np.hypot(cx, cy)), cells=int(rr.size)))
        return blobs

    def _measure_shift(self, Ow: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> Optional[Tuple[int, int, float]]:
        """Best integer cell shift (dr, dc) of the blob relative to the warped previous occupancy.

        Maximises the local IoU between the blob and the warped previous occupancy over shifts. Zero
        shift wins near-ties (within ``shift_zero_tol``) to avoid aliasing on repetitive facades.
        Returns ``(dr, dc, score)`` or None when no shift reaches ``shift_min_score``.
        """
        H, W = Ow.shape
        S = int(self.cfg["shift_search_cells"])
        r0, r1 = int(rows.min()), int(rows.max()) + 1
        c0, c1 = int(cols.min()), int(cols.max()) + 1
        R0, R1 = max(r0 - S, 0), min(r1 + S, H)
        C0, C1 = max(c0 - S, 0), min(c1 + S, W)
        img = Ow[R0:R1, C0:C1].astype(np.float32)
        tmpl = np.zeros((r1 - r0, c1 - c0), dtype=np.float32)
        tmpl[rows - r0, cols - c0] = 1.0
        if tmpl.shape[0] > img.shape[0] or tmpl.shape[1] > img.shape[1] or img.max() <= 0:
            return None
        inter = cv2.matchTemplate(img, tmpl, cv2.TM_CCORR)                # |B ∩ O_shift|
        osum = cv2.matchTemplate(img, np.ones_like(tmpl), cv2.TM_CCORR)  # |O_shift| in the window
        iou = inter / (float(tmpl.sum()) + osum - inter + 1e-6)
        oy, ox = r0 - R0, c0 - C0
        if oy >= iou.shape[0] or ox >= iou.shape[1]:
            return None
        best = float(iou.max())
        if best < float(self.cfg["shift_min_score"]):
            return None
        zero = float(iou[oy, ox])
        if zero >= best - float(self.cfg["shift_zero_tol"]):
            return 0, 0, zero                     # static prior: ties go to zero shift
        py, px = np.unravel_index(int(np.argmax(iou)), iou.shape)
        return int(py - oy), int(px - ox), best

    # -------------------------------------------------------------- main update
    def update(self, ev: BevEvidence, T_we: np.ndarray, t_s: float) -> TrackFrameResult:
        cfg = self.cfg
        H, W = self.spec.shape
        T_we = np.asarray(T_we, dtype=float)
        dt = (t_s - self._t_prev) if self._t_prev is not None else 0.0

        # Previous occupancy transported into the current ego frame (world-static assumption).
        Ow = None
        ego_v = np.zeros(2)
        if self._prev_occ is not None and self._T_prev is not None and dt > 0:
            T_rel = relative_ego_transform(T_we, self._T_prev)
            ego_v = -T_rel[:2, 3] / dt          # ego velocity expressed in the current ego axes
            Ow, _ = warp_bev(self._prev_occ.astype(np.float32), self.spec, T_rel, valid=None,
                             mode="nearest", fill_value=0.0)
        blobs = self._blobs(ev, T_we)

        # Measure per-blob velocity_ego (world velocity expressed in the current ego axes).
        for b in blobs:
            b["meas"] = None
            if Ow is not None:
                sh = self._measure_shift(Ow, b["rows"], b["cols"])
                if sh is not None:
                    dr, dc, _ = sh
                    # The warped copy sits dr rows / dc cols away from the blob; row grows towards -X and
                    # col grows towards -Y, so the blob's displacement from the copy is +dr, +dc cells.
                    dx_m = dr * self.spec.resolution
                    dy_m = dc * self.spec.resolution
                    vmeas = (dx_m / dt, dy_m / dt)
                    if np.hypot(*vmeas) <= float(cfg["max_speed_mps"]):   # implausible jumps are merges, not motion
                        b["meas"] = vmeas

        # Associate with existing tracks (predicted world position from smoothed world velocity).
        pairs = []
        for ti, tr in enumerate(self._tracks):
            tr.matched = False
            if not tr.hist:
                continue
            _, lx, ly = tr.hist[-1]
            vw = R_we_prev_world(tr, T_we)
            ddt = max(0.0, t_s - tr.last_t)
            px, py = lx + vw[0] * ddt, ly + vw[1] * ddt
            for bi, b in enumerate(blobs):
                d = float(np.hypot(b["world"][0] - px, b["world"][1] - py))
                gate = float(cfg["assoc_gate_m"]) + 0.5 * float(np.hypot(*vw)) * ddt
                if d <= gate:
                    pairs.append((d, ti, bi))
        pairs.sort()
        used_t, used_b = set(), set()
        assigned: Dict[int, _Track] = {}
        for d, ti, bi in pairs:
            if ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            assigned[bi] = self._tracks[ti]
            self._tracks[ti].matched = True

        for bi, b in enumerate(blobs):
            if bi in assigned:
                tr = assigned[bi]
                tr.hist.append((t_s, float(b["world"][0]), float(b["world"][1])))
                tr.n_obs += 1
                tr.misses = 0
            else:
                tr = _Track(track_id=self._next_id,
                            hist=deque(maxlen=int(cfg["hist_len"])),
                            vel_hist=deque(maxlen=int(cfg["vel_window"])))
                self._next_id += 1
                tr.hist.append((t_s, float(b["world"][0]), float(b["world"][1])))
                tr.n_obs = 1
                tr.matched = True
                self._tracks.append(tr)
                assigned[bi] = tr
            tr.last_t = t_s
            tr.length, tr.width, tr.height = b["length"], b["width"], b["height"]
            tr.yaw_ego = b["yaw"]
            tr.cams = b["cams"]
            # Beyond vel_max_range_m one pixel of row motion per frame is smaller than the depth step,
            # so a blob's velocity is not observable from this camera-only depth: it stays tentative.
            tr.in_range = b["range"] <= float(cfg["vel_max_range_m"])
            # Dynamic needs a vehicle-scale support: fragments of facades give noisy shift matches.
            tr.vehicle_scale = (b["length"] >= float(cfg["dyn_min_length_m"])) and (b["cells"] >= int(cfg["dyn_min_cells"]))
            tr.rel_speed = float(np.hypot(*(np.asarray(tr.vel_ego) - ego_v)))
            if b["meas"] is not None:
                tr.vel_hist.append((float(b["meas"][0]), float(b["meas"][1])))
            fit = _centroid_velocity(tr, T_we, cfg) if cfg.get("vel_source", "cell_shift") == "centroid_fit" else None
            if fit is not None:
                # Sub-cell velocity from the world-centroid history (P25-B). Replaces the cell-shift median.
                v, tr.vel_consistent = fit
                tr.vel_fit_valid = True
            elif tr.vel_hist:
                hist_v = np.asarray(tr.vel_hist, dtype=float)
                v = np.median(hist_v, axis=0)
                last3 = hist_v[-3:]
                spread = float(np.max(np.linalg.norm(last3 - v, axis=1))) if len(last3) >= 3 else np.inf
                tr.vel_consistent = bool(spread <= float(cfg["vel_consistency_mps"]) + 0.3 * float(np.hypot(*v)))
            else:
                v = np.zeros(2)
            if tr.vel_hist or tr.vel_fit_valid:
                tr.vel_ego = (float(v[0]), float(v[1]))
                tr.speed = float(np.hypot(*v))
            prev_status = tr.status
            tr.status = self._decide(tr, prev_status)

        for tr in self._tracks:
            if not tr.matched:
                tr.misses += 1
        self._tracks = [tr for tr in self._tracks if tr.misses <= int(cfg["max_misses"])]

        # Masks for the temporal fuser.
        static_gate = np.zeros((H, W), dtype=bool)
        dynamic_layer = np.zeros((H, W), dtype=bool)
        out_tracks: List[Track] = []
        counts = {"dynamic": 0, "static": 0, "tentative": 0}
        for bi, b in enumerate(blobs):
            tr = assigned[bi]
            counts[tr.status] = counts.get(tr.status, 0) + 1
            if tr.status == "static":
                static_gate[b["rows"], b["cols"]] = True
            elif tr.status == "dynamic" or not bool(cfg.get("dynamic_layer_confirmed_only", False)):
                dynamic_layer[b["rows"], b["cols"]] = True
            if tr.n_obs >= 2 or tr.status != "tentative":
                out_tracks.append(self._to_track(tr, b, T_we))

        # Store the raw occupancy (unclosed) and pose for the next frame.
        self._prev_occ = (ev.occ_count >= int(cfg["occupancy_min_points"]))
        self._T_prev = T_we.copy()
        self._t_prev = float(t_s)
        return TrackFrameResult(
            static_gate=static_gate,
            dynamic_layer=dynamic_layer,
            clear_mask=np.zeros((H, W), dtype=bool),
            tracks=out_tracks,
            n_blobs=len(blobs),
            n_dynamic=counts.get("dynamic", 0),
            n_static=counts.get("static", 0),
            n_tentative=counts.get("tentative", 0),
        )

    def _decide(self, tr: _Track, prev_status: str) -> str:
        """Status from measured world speed AND ego-relative speed.

        A blob fixed in the ego frame (a depth-quantisation artefact at range, or any structure
        pinned to one image row) is measured at exactly the ego velocity. Its ego-relative speed is
        zero, so it is never dynamic and never static: it stays tentative and is not accumulated.
        A stationary world object has zero world speed, so it can be static.
        """
        confirm = int(self.cfg["confirm_frames"])
        allow_static_out = bool(self.cfg.get("static_outside_vel_range", False))
        if not tr.in_range and not allow_static_out:
            return "tentative"
        if tr.n_obs < int(self.cfg["dyn_min_obs"]) or (not tr.vel_hist and not tr.vel_fit_valid):
            return "tentative"
        if tr.in_range:
            # Dynamic claims need a validated velocity (in range only). Out of range only static is possible.
            moving = (tr.speed >= float(self.cfg["dyn_speed_mps"]) and tr.rel_speed >= float(self.cfg["dyn_speed_mps"])
                      and tr.vehicle_scale and tr.vel_consistent)
            if prev_status == "dynamic":
                keep = (tr.speed >= float(self.cfg["static_speed_mps"]) and tr.rel_speed >= float(self.cfg["static_speed_mps"])
                        and tr.vehicle_scale)
                if keep:
                    return "dynamic"
            elif moving:
                return "dynamic"
        if (not tr.in_range) and bool(self.cfg.get("static_outside_requires_consistent_velocity", False)) \
                and not tr.vel_consistent:
            return "tentative"
        if tr.speed < float(self.cfg["static_speed_mps"]) and tr.n_obs >= confirm:
            return "static"
        return "tentative"

    def _to_track(self, tr: _Track, b: dict, T_we: np.ndarray) -> Track:
        conf = float(min(1.0, tr.n_obs / 5.0))
        yaw = float(np.arctan2(tr.vel_ego[1], tr.vel_ego[0])) if (tr.status == "dynamic" and tr.speed > 0.5) else tr.yaw_ego
        return Track(
            track_id=tr.track_id,
            center_ego=(float(b["cx"]), float(b["cy"]), float(b["height"] / 2.0)),
            velocity_ego=(float(tr.vel_ego[0]), float(tr.vel_ego[1])),
            extent_m=(float(b["length"]), float(b["width"]), float(b["height"])),
            yaw_ego=yaw,
            confidence=conf,
            age_frames=int(tr.n_obs),
            is_dynamic=(tr.status == "dynamic"),
            source_cameras=[self.cam_names[i] for i in range(len(self.cam_names)) if (b["cams"] >> i) & 1],
        )


def R_we_prev_world(tr: _Track, T_we: np.ndarray) -> Tuple[float, float]:
    """World-frame velocity estimate of a track (ego-axes velocity rotated into world with the current pose)."""
    v = np.asarray(tr.vel_ego, dtype=float)
    vw = T_we[:2, :2] @ v
    return float(vw[0]), float(vw[1])
