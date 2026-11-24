"""NumPy metrics usable on CPU today: image quality, BEV overlap, coverage, temporal flicker, latency.

No torch import. Every function is pure and has known-value tests in tests/test_metrics.py.

Conventions
    * Images: arrays (H, W) or (H, W, C); uint8 or float. ``data_range`` is the max value (255 for uint8).
    * Masks: bool arrays of the image/grid shape. Metrics average over masked pixels only.
    * Empty denominators return ``nan`` (never a fake 0 or 1); aggregate helpers use ``nanmean``.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np

__all__ = [
    "psnr",
    "ssim",
    "bev_iou",
    "bev_miou",
    "coverage_ratio",
    "unknown_ratio",
    "temporal_flicker",
    "latency_summary",
]


def _as_float(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def psnr(pred: np.ndarray, ref: np.ndarray, data_range: float = 255.0,
         mask: Optional[np.ndarray] = None) -> float:
    """Peak signal-to-noise ratio in dB: ``10 log10(data_range^2 / MSE)``. Identical inputs -> inf."""
    p, r = _as_float(pred), _as_float(ref)
    if p.shape != r.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {r.shape}")
    d = (p - r) ** 2
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.ndim < d.ndim:
            m = m.reshape(m.shape + (1,) * (d.ndim - m.ndim))
        m = np.broadcast_to(m, d.shape)
        if not m.any():
            return float("nan")
        mse = float(d[m].mean())
    else:
        mse = float(d.mean())
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((data_range ** 2) / mse)


def _gaussian_window(win_size: int, sigma: float) -> np.ndarray:
    k = cv2.getGaussianKernel(win_size, sigma)
    return k @ k.T


def _ssim_2d(x: np.ndarray, y: np.ndarray, data_range: float, win_size: int, sigma: float) -> np.ndarray:
    """Per-pixel SSIM map for one 2-D channel (Wang et al. 2004; Gaussian window, reflect borders)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    blur = lambda a: cv2.GaussianBlur(a, (win_size, win_size), sigma, borderType=cv2.BORDER_REFLECT)
    mu_x = blur(x)
    mu_y = blur(y)
    mu_xx = blur(x * x) - mu_x * mu_x
    mu_yy = blur(y * y) - mu_y * mu_y
    mu_xy = blur(x * y) - mu_x * mu_y
    num = (2 * mu_x * mu_y + C1) * (2 * mu_xy + C2)
    den = (mu_x ** 2 + mu_y ** 2 + C1) * (mu_xx + mu_yy + C2)
    return num / den


def ssim(pred: np.ndarray, ref: np.ndarray, data_range: float = 255.0, win_size: int = 11,
         sigma: float = 1.5, mask: Optional[np.ndarray] = None) -> float:
    """Mean SSIM over the image (channels averaged). Gaussian window ``win_size`` x ``win_size``.

    ``mask`` (H, W) restricts the average to the masked pixels (SSIM map is still computed on the
    full image so the window statistics stay unbiased). Identical inputs -> 1.0.
    """
    p, r = _as_float(pred), _as_float(ref)
    if p.shape != r.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {r.shape}")
    if p.ndim == 2:
        p, r = p[..., None], r[..., None]
    if p.shape[0] < win_size or p.shape[1] < win_size:
        raise ValueError("image smaller than the SSIM window")
    maps = [_ssim_2d(p[..., c], r[..., c], data_range, win_size, sigma) for c in range(p.shape[2])]
    smap = np.mean(np.stack(maps, axis=-1), axis=-1)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return float("nan")
        return float(smap[m].mean())
    return float(smap.mean())


def bev_iou(pred: np.ndarray, gt: np.ndarray, valid: Optional[np.ndarray] = None) -> float:
    """Binary IoU over (optionally) valid cells. Empty union -> nan (not counted in means)."""
    p = np.asarray(pred, dtype=bool)
    g = np.asarray(gt, dtype=bool)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        p, g = p & v, g & v
    union = np.logical_or(p, g).sum()
    if union == 0:
        return float("nan")
    return float(np.logical_and(p, g).sum() / union)


def bev_miou(pred_labels: np.ndarray, gt_labels: np.ndarray, num_classes: int,
             ignore_label: int = 255, valid: Optional[np.ndarray] = None) -> Dict[str, object]:
    """Per-class IoU for integer label grids and their mean over classes present in pred or gt.

    Returns ``{"per_class": [..nan for absent..], "miou": float (nanmean), "classes_used": int}``.
    Cells equal to ``ignore_label`` in gt, or outside ``valid``, are excluded.
    """
    p = np.asarray(pred_labels)
    g = np.asarray(gt_labels)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch {p.shape} vs {g.shape}")
    keep = g != ignore_label
    if valid is not None:
        keep &= np.asarray(valid, dtype=bool)
    per: List[float] = []
    for c in range(num_classes):
        pc = (p == c) & keep
        gc = (g == c) & keep
        union = np.logical_or(pc, gc).sum()
        per.append(float("nan") if union == 0 else float(np.logical_and(pc, gc).sum() / union))
    arr = np.asarray(per, dtype=float)
    used = int(np.sum(~np.isnan(arr)))
    miou = float(np.nanmean(arr)) if used else float("nan")
    return {"per_class": per, "miou": miou, "classes_used": used}


def coverage_ratio(observed: np.ndarray) -> float:
    """Fraction of grid cells / pixels with evidence (True). Empty -> nan."""
    o = np.asarray(observed, dtype=bool)
    if o.size == 0:
        return float("nan")
    return float(o.mean())


def unknown_ratio(observed: np.ndarray) -> float:
    """1 - coverage: the fraction explicitly UNKNOWN (never shown as observed)."""
    c = coverage_ratio(observed)
    return float("nan") if math.isnan(c) else 1.0 - c


def temporal_flicker(frames: Sequence[np.ndarray], maps: Optional[Sequence[np.ndarray]] = None,
                     valid: Optional[Sequence[np.ndarray]] = None) -> float:
    """Mean absolute change between frame t and frame t-1 warped into t, in intensity units.

    ``maps[k]`` (k = 0..len(frames)-2): float32 (H, W, 2) cv2.remap-style map from pixel coordinates of
    frame k+1 to pixel coordinates of frame k (the ego-motion warp of a rendered image). Both ``maps`` and
    ``valid`` have ONE entry per transition. ``maps=None`` means identity, which is only meaningful for a
    STATIC camera and scene. ``valid[k]`` masks pixels observed in both frames. Returns nan if no pixel is
    comparable.
    """
    if len(frames) < 2:
        return float("nan")
    diffs: List[float] = []
    for t in range(1, len(frames)):
        cur = np.asarray(frames[t], dtype=np.float32)
        prev = np.asarray(frames[t - 1], dtype=np.float32)
        if cur.shape != prev.shape:
            raise ValueError("frames must share a shape")
        H, W = cur.shape[:2]
        if maps is None:
            warped = prev
            inb = np.ones((H, W), dtype=bool)
        else:
            m = np.asarray(maps[t - 1], dtype=np.float32)
            warped = cv2.remap(prev, m[..., 0], m[..., 1], interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            inb = (m[..., 0] >= 0) & (m[..., 0] <= W - 1) & (m[..., 1] >= 0) & (m[..., 1] <= H - 1)
        ok = inb
        if valid is not None:
            ok = ok & np.asarray(valid[t - 1], dtype=bool)
        if not ok.any():
            continue
        d = np.abs(cur - warped)
        if d.ndim == 3:
            d = d.mean(axis=-1)
        diffs.append(float(d[ok].mean()))
    return float(np.mean(diffs)) if diffs else float("nan")


def latency_summary(samples_ms: Iterable[float]) -> Dict[str, float]:
    """p50 / p95 / mean / min / max of latency samples in milliseconds (linear percentile)."""
    a = np.asarray(list(samples_ms), dtype=float)
    if a.size == 0:
        return {"n": 0, "mean_ms": float("nan"), "p50_ms": float("nan"), "p95_ms": float("nan"),
                "min_ms": float("nan"), "max_ms": float("nan")}
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
    }
