"""Camera-only per-pixel ground / obstacle / sky segmentation (CPU, NumPy + OpenCV).

Inputs (per camera, per frame): RGB pixels, rig calibration, ego pose of this frame and of the
PREVIOUS frame that this segmenter processed. Nothing else is read.

Labels (uint8, working resolution = full resolution / ``work_scale``)::

    0 ROAD          ground, road-like appearance or lane-marking-like structure
    1 OTHER_GROUND  ground plane (planar-consistent) but not road-like appearance (sidewalk, grass)
    2 OBSTACLE      above the ground: vehicles, buildings, poles, anything not planar ground
    3 SKY           above the horizon, smooth and blue/bright
    4 UNKNOWN       no usable evidence (too near / too far on the ground plane, speckles)

Method
    1. Ground geometry: every pixel below the horizon is intersected with the flat plane z = 0
       of the ego frame (``ipm.ground_points_from_pixels``, FLAT_ROAD_ASSUMPTION). This gives
       a ground-hypothesis depth for each pixel.
    2. Road appearance: a Gaussian (mean + covariance) in CIE Lab, learned ONLINE from a seed
       region of ground pixels close to the ego vehicle (|x| in 4..14 m, |y| < 1.5 m, i.e. the
       ego's own lane). Robust (median/MAD) estimate, EMA over frames. Pixels inside the
       Mahalanobis gate are road-like.
    3. Planar photometric consistency (only when a previous frame exists): the previous
       image is warped into the current camera assuming every pixel lies on the ground plane,
       using the ego motion between the two frames. Pixels whose intensity agrees AND that are
       locally textured (5x5 std of L > ``texture_min_std``) are ground-consistent. A flat-coloured
       surface (car body, wall) matches any warp (aperture problem), so the texture gate is
       required. Pixels that disagree and are not road-like are obstacles (vertical structure
       moves relative to the plane, so the warp fails there).
    4. Lane markings: thin, elongated white/yellow structures on the ground are road surface.
    5. Sky: above the horizon, low gradient, and blue or very bright.

Limitations (honest)
    * Flat-road assumption: slopes, curbs and bridges violate the ground hypothesis. The fixture's
      vehicles float (no wheels), so their bottom is not on the plane.
    * Appearance and photometric cues are weak on low-texture objects with road-like colours
      (a dark car body close to asphalt colour can be classified as road).
    * On the very first frame there is no photometric check, so non-road ground (sidewalks)
      can be labelled obstacle until a second frame exists.
    * Night, rain and strong illumination changes break the appearance model.

The segmenter is STATEFUL (road model and previous image). Call :meth:`reset` between scenes
and feed frames in temporal order. Using only past frames keeps it causal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..geometry.calibration import CameraParams, RigParams
from ..geometry.frames import invert
from ..geometry.ipm import FLAT_ROAD_ASSUMPTION, ground_points_from_pixels
from ..geometry.projection import make_K, pixel_grid

__all__ = [
    "LABEL_ROAD",
    "LABEL_OTHER_GROUND",
    "LABEL_OBSTACLE",
    "LABEL_SKY",
    "LABEL_UNKNOWN",
    "LABEL_NAMES",
    "SEG_DEFAULTS",
    "CameraGround",
    "GroundGeometry",
    "GroundSegmenter",
    "SegmentationResult",
    "scaled_intrinsics",
]

LABEL_ROAD = 0
LABEL_OTHER_GROUND = 1
LABEL_OBSTACLE = 2
LABEL_SKY = 3
LABEL_UNKNOWN = 4
LABEL_NAMES = {
    LABEL_ROAD: "road",
    LABEL_OTHER_GROUND: "other_ground",
    LABEL_OBSTACLE: "obstacle",
    LABEL_SKY: "sky",
    LABEL_UNKNOWN: "unknown",
}

#: Flat config keys shared by the perception modules (pipeline merges all defaults).
SEG_DEFAULTS: Dict[str, object] = {
    "work_scale": 2,                 # segmentation runs at 1/work_scale resolution
    "max_ground_range_m": 50.0,      # ground hypotheses beyond this are UNKNOWN
    "min_ground_range_m": 1.0,       # ground hypotheses nearer than this are UNKNOWN
    "seed_x_range_m": (4.0, 14.0),   # ego-lane seed region, longitudinal |x|
    "seed_half_width_m": 1.5,        # ego-lane seed region, lateral |y|
    "road_chi2": 14.0,               # Mahalanobis^2 gate for road-like appearance (3 dof)
    "road_ema": 0.3,                 # EMA weight of the new seed statistics
    "photometric_tau": 24.0,         # |L| difference (0..255) above which a ground hypothesis fails
    "texture_min_std": 2.0,          # local std of L (0..255) needed for the photometric test to count
    "marking_sigma": 3.0,            # bright marking: L > mu_L + sigma * sd_L
    "marking_min_L": 150.0,
    "marking_elongation": 2.5,       # min(max(w,h)/min(w,h)) for a line-like component
    "marking_max_area_px": 900,
    "sky_grad_max": 20.0,            # Sobel magnitude (L channel) below which a region is smooth
    "sky_blue_margin": 12.0,         # B - R margin for blue sky
    "sky_bright_L": 235.0,
    "min_obstacle_px": 20,           # speckle removal for the obstacle mask (working pixels)
    # Depth refinement of obstacle stixels by ego-motion parallax (depth.py).
    "parallax_refine": True,
    "parallax_ratio_min": 0.5,       # searched depth ratio s in [min, 1.0] times the contact depth
    "parallax_ratio_steps": 11,
    "parallax_min_flow_px": 0.25,    # column motion below this carries no parallax information
    "parallax_min_gain": 0.7,        # refined ratio must reduce the flow error by this factor
}


def scaled_intrinsics(K: np.ndarray, scale: int) -> np.ndarray:
    """Intrinsics of an image downsampled by an integer factor (INTER_AREA, pixel-centre convention)."""
    s = float(scale)
    fx, fy = K[0, 0] / s, K[1, 1] / s
    cx = (K[0, 2] + 0.5) / s - 0.5
    cy = (K[1, 2] + 0.5) / s - 0.5
    return make_K(fx, fy, cx, cy)


@dataclass
class CameraGround:
    """Per-camera ground geometry at working resolution (static for a rig)."""

    name: str
    width: int                 # working width
    height: int                # working height
    K: np.ndarray              # working intrinsics
    T_ego_cam: np.ndarray
    rays: np.ndarray           # (H, W, 3) optical rays with z = 1
    downward: np.ndarray       # (H, W) bool: ray points below the horizon
    valid: np.ndarray          # (H, W) bool: ground hit within [min, max] range
    depth: np.ndarray          # (H, W) float32 ground z-depth, NaN where not valid
    ego_xy: np.ndarray         # (H, W, 2) float32 ground hit in ego x/y, NaN where not valid
    vidx: np.ndarray = None    # (N,) flat indices of valid ground pixels (static, precomputed)
    rays_v: np.ndarray = None  # (N, 3) rays of those pixels
    depth_v: np.ndarray = None # (N,) ground depths of those pixels


class GroundGeometry:
    """Ground-plane hypotheses for every camera of a rig (FLAT_ROAD_ASSUMPTION)."""

    def __init__(self, rig: RigParams, config: Optional[Dict] = None):
        cfg = {**SEG_DEFAULTS, **(config or {})}
        self.rig = rig
        self.scale = int(cfg["work_scale"])
        self.max_range = float(cfg["max_ground_range_m"])
        self.min_range = float(cfg["min_ground_range_m"])
        self.cams: Dict[str, CameraGround] = {}
        for cam in rig:
            self.cams[cam.name] = self._build_camera(cam)

    def _build_camera(self, cam: CameraParams) -> CameraGround:
        s = self.scale
        if cam.width % s or cam.height % s:
            # P25-B (B1): floor division would make the working grid smaller than width/s, so the working
            # intrinsics and the nearest upsampling of depth to full size would no longer match.
            raise ValueError(
                f"camera {cam.name!r}: image {cam.width}x{cam.height} is not divisible by work_scale={s}"
            )
        W, H = cam.width // s, cam.height // s
        K2 = scaled_intrinsics(cam.K, s)
        uv = pixel_grid(W, H)
        rays = np.stack(
            [(uv[..., 0] - K2[0, 2]) / K2[0, 0], (uv[..., 1] - K2[1, 2]) / K2[1, 1], np.ones((H, W))],
            axis=-1,
        )
        R = cam.T_ego_cam[:3, :3]
        t = cam.T_ego_cam[:3, 3]
        dz = rays.reshape(-1, 3) @ R[2, :]          # ego z-component of each optical ray
        downward = (dz < -1e-9).reshape(H, W)
        hits = ground_points_from_pixels(
            uv.reshape(-1, 2), K2, cam.T_ego_cam, ground_z=0.0,
            min_range_m=self.min_range, max_range_m=self.max_range,
        )
        depth = (hits.points - t) @ R[:, 2]          # optical z of the hit = ground z-depth
        depth = np.where(hits.valid, depth, np.nan).astype(np.float32).reshape(H, W)
        ego_xy = hits.points[:, :2].astype(np.float32).reshape(H, W, 2)
        vidx = np.nonzero(hits.valid)[0]
        return CameraGround(
            name=cam.name,
            width=W,
            height=H,
            K=K2,
            T_ego_cam=cam.T_ego_cam,
            rays=rays,
            downward=downward,
            valid=hits.valid.reshape(H, W),
            depth=depth,
            ego_xy=ego_xy,
            vidx=vidx,
            rays_v=rays.reshape(-1, 3)[vidx].copy(),
            depth_v=depth.reshape(-1)[vidx].copy(),
        )


@dataclass
class SegmentationResult:
    """Per-camera label maps at working resolution plus diagnostics."""

    labels: Dict[str, np.ndarray]
    photometric: Dict[str, bool]          # camera -> photometric check was available this frame
    road_model: Tuple[np.ndarray, np.ndarray]   # (mean Lab (3,), covariance (3,3))
    notes: list = field(default_factory=list)


def _robust_gaussian(samples: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Median/MAD inlier Gaussian in Lab. Returns (mean, covariance)."""
    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0) * 1.4826 + 1.0
    inl = np.all(np.abs(samples - med) <= 3.0 * mad, axis=1)
    x = samples[inl] if inl.sum() >= 30 else samples
    mu = x.mean(axis=0)
    cov = np.cov(x.T) + np.eye(3) * 4.0
    return mu, cov


class GroundSegmenter:
    """Stateful, causal per-camera ground / obstacle / sky segmenter."""

    def __init__(self, rig: RigParams, config: Optional[Dict] = None, geometry: Optional[GroundGeometry] = None):
        self.cfg = {**SEG_DEFAULTS, **(config or {})}
        self.geom = geometry or GroundGeometry(rig, self.cfg)
        self.reset()

    def reset(self) -> None:
        self.keep_debug = bool(getattr(self, "keep_debug", False))
        self.last_debug: Dict[str, dict] = {}
        self._mu: Optional[np.ndarray] = None
        self._cov: Optional[np.ndarray] = None
        self._prev_gray: Dict[str, np.ndarray] = {}
        self._prev_T: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ helpers
    def _seed_mask(self, cg: CameraGround) -> np.ndarray:
        """Ego-lane seed region in ground coordinates (both longitudinal directions)."""
        xr = self.cfg["seed_x_range_m"]
        hw = float(self.cfg["seed_half_width_m"])
        x = cg.ego_xy[..., 0]
        y = cg.ego_xy[..., 1]
        ax = np.abs(x)
        return cg.valid & (ax >= xr[0]) & (ax <= xr[1]) & (np.abs(y) <= hw)

    def _mahalanobis2(self, lab: np.ndarray, mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
        inv = np.linalg.inv(cov).astype(np.float32)
        diff = (lab - mu.astype(np.float32)).reshape(-1, 3)
        return np.sum((diff @ inv) * diff, axis=1).reshape(lab.shape[:2])

    def _photometric_residual(
        self, cg: CameraGround, gray_prev: np.ndarray, M: np.ndarray, ground_pix: np.ndarray, gray_cur: np.ndarray
    ) -> np.ndarray:
        """|I_t - I_{t-1}(warp)| assuming every ground pixel lies on the plane z = 0 (NaN elsewhere)."""
        H, W = cg.height, cg.width
        vidx = cg.vidx
        keep = ground_pix.reshape(-1)[vidx]
        sel = vidx[keep]
        q = cg.rays_v[keep] * cg.depth_v[keep][:, None]
        qp = q @ M[:3, :3].T + M[:3, 3]
        z = qp[:, 2]
        ok = z > 0.05
        zs = np.where(ok, z, 1.0)
        K = cg.K
        u = K[0, 0] * qp[:, 0] / zs + K[0, 2]
        v = K[1, 1] * qp[:, 1] / zs + K[1, 2]
        mapx = np.full(H * W, -10.0, dtype=np.float32)
        mapy = np.full(H * W, -10.0, dtype=np.float32)
        mapx[sel] = np.where(ok, u, -10.0)
        mapy[sel] = np.where(ok, v, -10.0)
        mapx = mapx.reshape(H, W)
        mapy = mapy.reshape(H, W)
        warped = cv2.remap(gray_prev, mapx, mapy, interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
        inb = np.zeros(H * W, dtype=bool)
        inb[sel] = ok & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        inb = inb.reshape(H, W)
        resid = np.full((H, W), np.nan, dtype=np.float32)
        resid[inb] = np.abs(gray_cur[inb] - warped[inb])
        return resid

    def _marking_mask(self, cand: np.ndarray) -> np.ndarray:
        """Keep only thin, elongated components (lane lines, not car bodies or walls).

        Elongation is the ratio of the principal-axis variances of each component (vectorised over
        components), so diagonal lines are kept (a bounding-box test would reject them).
        """
        if not cand.any():
            return cand
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
        if n <= 1:
            return np.zeros_like(cand)
        H, W = cand.shape
        yy, xx = np.nonzero(lab)
        k = lab[yy, xx]
        cnt = np.bincount(k, minlength=n).astype(np.float64)
        x = xx.astype(np.float64)
        y = yy.astype(np.float64)
        mx = np.bincount(k, weights=x, minlength=n) / np.maximum(cnt, 1)
        my = np.bincount(k, weights=y, minlength=n) / np.maximum(cnt, 1)
        cxx = np.bincount(k, weights=(x - mx[k]) ** 2, minlength=n) / np.maximum(cnt, 1) + 1e-3
        cyy = np.bincount(k, weights=(y - my[k]) ** 2, minlength=n) / np.maximum(cnt, 1) + 1e-3
        cxy = np.bincount(k, weights=(x - mx[k]) * (y - my[k]), minlength=n) / np.maximum(cnt, 1)
        tr = cxx + cyy
        det = cxx * cyy - cxy ** 2
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
        l1 = tr / 2 + disc
        l2 = np.maximum(tr / 2 - disc, 1e-6)
        el = float(self.cfg["marking_elongation"])
        max_area = int(self.cfg["marking_max_area_px"])
        area = stats[:, cv2.CC_STAT_AREA]
        ok = (area >= 4) & (area <= max_area) & (l1 / l2 >= el * el)
        ok[0] = False
        return ok[lab] & cand

    # ------------------------------------------------------------------ main entry
    def segment(self, frame) -> SegmentationResult:
        """Segment all cameras of ``frame`` (duck-typed: ``frame.images``, ``frame.ego``)."""
        cfg = self.cfg
        T_we = np.asarray(frame.ego.T_world_ego.matrix(), dtype=float)
        notes: list = []
        pre: Dict[str, dict] = {}
        for name, cg in self.geom.cams.items():
            rgb = np.asarray(frame.images[name])
            rgb2 = cv2.resize(rgb, (cg.width, cg.height), interpolation=cv2.INTER_AREA)
            lab = cv2.cvtColor(rgb2, cv2.COLOR_RGB2LAB).astype(np.float32)
            hsv = cv2.cvtColor(rgb2, cv2.COLOR_RGB2HSV)
            L = lab[..., 0]
            gray_blur = cv2.GaussianBlur(L, (3, 3), 0)
            pre[name] = dict(rgb=rgb2, lab=lab, hsv=hsv, L=L, gray_blur=gray_blur)

        # Road appearance model: initialise from the current frame's ego-lane seeds if needed.
        if self._mu is None:
            samples = []
            for name, cg in self.geom.cams.items():
                m = self._seed_mask(cg)
                samples.append(pre[name]["lab"][m])
            samples = np.concatenate(samples, axis=0) if samples else np.zeros((0, 3), np.float32)
            if samples.shape[0] < 30:
                raise RuntimeError("road seed region has too few ground pixels; check calibration")
            self._mu, self._cov = _robust_gaussian(samples.astype(np.float64))

        labels: Dict[str, np.ndarray] = {}
        photometric: Dict[str, bool] = {}
        seeds_lab = []
        for name, cg in self.geom.cams.items():
            p = pre[name]
            H, W = cg.height, cg.width
            d2 = self._mahalanobis2(p["lab"], self._mu, self._cov)
            road_like = d2 < float(cfg["road_chi2"])

            # Lane markings: bright (white) or yellow, thin and elongated, on the ground.
            L = p["L"]
            sd_L = float(np.sqrt(max(self._cov[0, 0], 1e-6)))
            mu_L = float(self._mu[0])
            hsv = p["hsv"]
            white = (L > max(float(cfg["marking_min_L"]), mu_L + float(cfg["marking_sigma"]) * sd_L)) & (hsv[..., 1] < 60)
            yellow = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 35) & (hsv[..., 1] > 100) & (hsv[..., 2] > 120)
            ground_pix = cg.valid
            marking = self._marking_mask((white | yellow) & ground_pix)

            # Local texture (std of L over 5x5) gates the photometric test.
            mean_L = cv2.blur(L, (5, 5))
            var_L = cv2.blur(L * L, (5, 5)) - mean_L * mean_L
            textured = np.sqrt(np.maximum(var_L, 0.0)) > float(cfg["texture_min_std"])

            # Planar photometric consistency with the previous frame of this camera.
            resid = None
            if name in self._prev_gray and self._prev_T is not None:
                M = invert(cg.T_ego_cam) @ invert(self._prev_T) @ T_we @ cg.T_ego_cam
                resid = self._photometric_residual(cg, self._prev_gray[name], M, ground_pix, p["gray_blur"])
                photometric[name] = True
            else:
                photometric[name] = False

            # A photometric match only means something where the image is textured: a flat-coloured
            # car body or wall matches almost any warp (aperture problem), so it must not count.
            if resid is not None:
                consistent = np.isfinite(resid) & (resid < float(cfg["photometric_tau"])) & textured
                ground = ground_pix & (consistent | road_like | marking)
            else:
                ground = ground_pix & (road_like | marking)
            roadlab = road_like | marking
            obs_below = cg.downward & ground_pix & ~ground

            # Sky: above the horizon, smooth and blue or bright.
            gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
            smooth = cv2.magnitude(gx, gy) < float(cfg["sky_grad_max"])
            rgb2 = p["rgb"].astype(np.float32)
            blue = (rgb2[..., 2] - rgb2[..., 0]) > float(cfg["sky_blue_margin"])
            bright = L > float(cfg["sky_bright_L"])
            sky_cand = ((~cg.downward) & smooth & (blue | bright)).astype(np.uint8)
            # Sky is one region connected to the top image border (rejects smooth wall patches).
            n_s, lab_s = cv2.connectedComponents(sky_cand, connectivity=8)
            top_ids = np.unique(lab_s[0, :])
            top_ids = top_ids[top_ids > 0]
            sky = (np.isin(lab_s, top_ids) & (sky_cand > 0)) if top_ids.size else np.zeros((H, W), dtype=bool)
            obs_above = (~cg.downward) & ~sky

            obs = (obs_below | obs_above).astype(np.uint8)
            obs = cv2.morphologyEx(obs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            if obs.any():
                n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(obs, connectivity=8)
                small = stats[:, cv2.CC_STAT_AREA] < int(cfg["min_obstacle_px"])
                small[0] = False
                obs = (~small[lab_cc]) & (obs > 0)
            else:
                obs = obs.astype(bool)

            if self.keep_debug:
                self.last_debug[name] = dict(
                    road_like=road_like, marking=marking, textured=textured,
                    resid=resid, ground_pix=ground_pix, ground=ground, sky=sky,
                    obs_below=obs_below, obs_above=obs_above, obs_clean=obs.copy(),
                )
            out = np.full((H, W), LABEL_UNKNOWN, dtype=np.uint8)
            g_clean = ground & ~obs
            out[g_clean & roadlab] = LABEL_ROAD
            out[g_clean & ~roadlab] = LABEL_OTHER_GROUND
            out[obs] = LABEL_OBSTACLE
            out[sky & ~obs] = LABEL_SKY
            labels[name] = out

            # Seeds for the road model: ego-lane ground pixels labelled road-like.
            seed = self._seed_mask(cg) & (out == LABEL_ROAD)
            if seed.any():
                seeds_lab.append(p["lab"][seed])

        # Online road model update (EMA). Uses only the current frame's ego-lane ground pixels.
        if seeds_lab:
            x = np.concatenate(seeds_lab, axis=0).astype(np.float64)
            if x.shape[0] >= 60:
                mu_new, cov_new = _robust_gaussian(x)
                a = float(cfg["road_ema"])
                self._mu = (1 - a) * self._mu + a * mu_new
                self._cov = (1 - a) * self._cov + a * cov_new

        # Store state for the next frame.
        self._prev_gray = {n: pre[n]["gray_blur"] for n in self.geom.cams}
        self._prev_T = T_we.copy()
        if not all(photometric.values()):
            notes.append("first frame: photometric consistency unavailable; ground from appearance only")
        return SegmentationResult(
            labels=labels,
            photometric=photometric,
            road_model=(self._mu.copy(), self._cov.copy()),
            notes=notes,
        )


# Re-export the assumption string so callers can label outputs consistently.
SEGMENTATION_ASSUMPTION = FLAT_ROAD_ASSUMPTION
