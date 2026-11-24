"""Losses. NumPy reference (usable now) and torch implementations (GUARDED: torch imported lazily).

NumPy
    ``masked_l1`` is the reference used by tests and by metric sanity checks.

Torch (CPU, torch 2.14.1+cpu, P25-E): ``l1_loss``, ``ssim_loss``, ``temporal_consistency_loss``,
    ``visibility_masked_l1``, ``bce_with_logits``, ``focal_occupancy_loss`` are covered by known-value tests in
    tests/test_torch_models.py and tests/test_metrics.py. Each raises ImportError with an explanation if torch is missing.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

__all__ = [
    "masked_l1",
    "torch_available",
    "l1_loss",
    "visibility_masked_l1",
    "ssim_loss",
    "temporal_consistency_loss",
    "bce_with_logits",
    "focal_occupancy_loss",
]


def masked_l1(pred: np.ndarray, ref: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean absolute error over masked entries (NumPy reference)."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    d = np.abs(p - r)
    if mask is None:
        return float(d.mean())
    m = np.asarray(mask, dtype=bool)
    if m.ndim < d.ndim:
        m = m.reshape(m.shape + (1,) * (d.ndim - m.ndim))
    m = np.broadcast_to(m, d.shape)
    if not m.any():
        return float("nan")
    return float(d[m].mean())


def torch_available() -> bool:
    """True only if torch can be imported. Does not raise; the import is attempted lazily."""
    try:
        import torch  # noqa: F401
    except Exception:  # pragma: no cover - depends on environment
        return False
    return True


def _torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "torch is required for this loss. It is NOT installed in this environment; installing it is an "
            "approval item (docs/RUN_APPROVAL.md)."
        ) from exc
    return torch


def l1_loss(pred: Any, target: Any) -> Any:
    torch = _torch()
    return torch.nn.functional.l1_loss(pred, target)


def visibility_masked_l1(pred: Any, target: Any, visibility: Any, eps: float = 1e-6) -> Any:
    """L1 averaged only over visible pixels. ``visibility`` broadcasts to pred (B,1,H,W) or (B,C,H,W)."""
    torch = _torch()
    m = visibility.to(pred.dtype)
    return (torch.abs(pred - target) * m).sum() / (m.sum() * pred.shape[1] + eps)


def _gaussian_kernel_t(win: int, sigma: float, channels: int, device: Any, dtype: Any) -> Any:
    torch = _torch()
    ax = torch.arange(win, device=device, dtype=dtype) - (win - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k2 = (g[:, None] * g[None, :])[None, None]
    return k2.repeat(channels, 1, 1, 1)


def ssim_loss(pred: Any, target: Any, data_range: float = 1.0, win: int = 11, sigma: float = 1.5) -> Any:
    """1 - SSIM for (B, C, H, W) tensors with values in [0, data_range]. Depthwise Gaussian window."""
    torch = _torch()
    F = torch.nn.functional
    C = pred.shape[1]
    k = _gaussian_kernel_t(win, sigma, C, pred.device, pred.dtype)
    pad = win // 2
    conv = lambda x: F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, groups=C)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu_x, mu_y = conv(pred), conv(target)
    sxx = conv(pred * pred) - mu_x ** 2
    syy = conv(target * target) - mu_y ** 2
    sxy = conv(pred * target) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return 1.0 - s.mean()


def temporal_consistency_loss(curr: Any, prev_warped: Any, valid: Any) -> Any:
    """Visibility-masked L1 between the current render and the previous render warped into it.

    ``prev_warped`` must already be resampled with the ego-motion + view warp (grid_sample).
    ``valid`` (B,1,H,W) is 1 where both frames observe the same surface.
    """
    return visibility_masked_l1(curr, prev_warped, valid)


def bce_with_logits(logits: Any, target: Any, pos_weight: Any = None, mask: Any = None) -> Any:
    torch = _torch()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight,
                                                                reduction="none")
    if mask is None:
        return loss.mean()
    m = mask.to(loss.dtype)
    return (loss * m).sum() / (m.sum() + 1e-6)


def focal_occupancy_loss(logits: Any, target: Any, gamma: float = 2.0, mask: Any = None) -> Any:
    """Binary focal loss for sparse occupancy targets (optional alternative to bce_with_logits)."""
    torch = _torch()
    p = torch.sigmoid(logits)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    loss = ((1 - pt) ** gamma) * bce
    if mask is None:
        return loss.mean()
    m = mask.to(loss.dtype)
    return (loss * m).sum() / (m.sum() + 1e-6)
