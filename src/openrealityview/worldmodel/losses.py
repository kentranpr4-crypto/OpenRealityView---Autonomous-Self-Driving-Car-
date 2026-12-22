"""Losses for the world model, cost heads, occupancy probe and BC baseline (training side).

SIGReg follows LeJEPA (Balestriero & LeCun 2025, arXiv:2511.08544) as implemented in the authors' reference code,
except for the sample-count factor (see ``SIGReg``: a random subsample of at most ``max_samples`` rows, and the factor
is the number of rows used, so the statistic does not scale with the batch size):
    EP(x)  = m * sum_k w_k |phi_hat_x(t_k) - exp(-t_k^2/2)|^2 * dt_k        over t in [-5, 5], 17 knots, trapezoid
    SIGReg = mean over M random unit directions of EP(x @ u),   m = min(N, max_samples)
with the weight w(t) = exp(-t^2/2). The paper text writes w(t) = exp(-t^2/sigma^2) with sigma = 1 (i.e. exp(-t^2));
the reference code uses exp(-t^2/2) (it multiplies |.|^2 by the target's exp(-t^2/2)). This module follows the code.
The integrand is even in t, so the integral over [-5, 5] is computed as twice the integral over [0, 5].
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "SIGReg",
    "prediction_loss",
    "downsample_bev_targets",
    "probe_loss",
    "cost_losses",
    "bc_loss",
]


class SIGReg(nn.Module):
    """Sketched isotropic-Gaussian regulariser (Epps-Pulley test on random 1-D projections).

    Input: ``(..., d)`` latents; all leading dims are flattened into N samples. Output: scalar (>= 0).
    Directions are re-sampled on every call (from ``generator`` if given, else the global RNG).

    Batch-size invariance (ENGINEERING_DECISION a1, P6-B2): the reference statistic multiplies the empirical
    characteristic-function error by N, so its gradient on shared parameters grows linearly with the number of latent
    rows (B*T*S) and the fixed ``lambda`` silently changes meaning with the batch size. Here the rows are first reduced
    to a random subsample of at most ``max_samples`` rows (drawn without replacement, from ``generator`` if given) and
    the statistic is multiplied by the number of rows actually used, m = min(N, max_samples). For N >= max_samples
    (always the case in training) both the value and the gradient magnitude are independent of N. ``max_samples=None``
    disables the subsample (all N rows, then the value scales with N as in the reference code).
    """

    def __init__(self, num_slices: int = 256, t_max: float = 5.0, num_knots: int = 17,
                 max_samples: Optional[int] = 512) -> None:
        super().__init__()
        if num_knots < 2:
            raise ValueError("num_knots must be >= 2")
        if max_samples is not None and int(max_samples) < 2:
            raise ValueError("max_samples must be >= 2 (or None)")
        self.max_samples = None if max_samples is None else int(max_samples)
        self.num_slices = int(num_slices)
        t = torch.linspace(0.0, float(t_max), int(num_knots))  # [0, t_max]; the even integrand is folded
        dt = float(t_max) / (num_knots - 1)
        trap = torch.full((num_knots,), dt)
        trap[0] = trap[-1] = dt / 2.0
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        # 2 * trapezoid (symmetry over [-t_max, t_max]) * w(t) with w(t) = exp(-t^2/2)
        self.register_buffer("weights", 2.0 * trap * phi, persistent=False)

    def forward(self, z: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        z = z.reshape(-1, z.shape[-1]).float()
        n, d = z.shape
        if n < 2:
            raise ValueError("SIGReg needs at least 2 samples")
        if self.max_samples is not None and n > self.max_samples:
            idx = torch.randperm(n, generator=generator)[: self.max_samples]  # CPU generator, then move
            z = z[idx.to(z.device)]
            n = z.shape[0]
        a = torch.randn(d, self.num_slices, generator=generator, device=z.device, dtype=z.dtype)
        a = a / a.norm(dim=0, keepdim=True).clamp_min(1e-12)
        proj = z @ a  # (m, M)
        x_t = proj.unsqueeze(-1) * self.t  # (m, M, K)
        ecf_re = torch.cos(x_t).mean(dim=0)  # (M, K) empirical characteristic function
        ecf_im = torch.sin(x_t).mean(dim=0)
        err = (ecf_re - self.phi).square() + ecf_im.square()  # |phi_hat - phi|^2
        stat = (err * self.weights).sum(dim=-1) * n  # Epps-Pulley per direction, (M,); n = rows used (m)
        return stat.mean()


def prediction_loss(pred: torch.Tensor, target: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean squared error between predicted and target latents (shapes must match). ``valid``: bool mask over the leading
    dims; only those entries count (0 if none does)."""
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)}")
    if valid is not None:
        if not bool(valid.any()):
            return pred.sum() * 0.0
        pred, target = pred[valid], target[valid]
    return F.mse_loss(pred, target)


def downsample_bev_targets(occupancy: torch.Tensor, factor: int = 4, check: bool = True):
    """Coarsen a fine BEV target to the probe grid.

    ``occupancy``: (..., 2, H, W) with ch0 in {0 free, 1 static, 2 dynamic}, ch1 drivable in {0, 1}; H, W divisible
    by ``factor`` (240x160 -> 60x40 at factor 4).
    Returns ``(cls, drivable)``: cls (..., H/f, W/f) long = max over each block (dynamic > static > free because the
    labels are ordered); drivable (..., H/f, W/f) float = 1 if the block's mean drivable value > 0.5.
    """
    if occupancy.ndim < 3 or occupancy.shape[-3] != 2:
        raise ValueError(f"expected (..., 2, H, W), got {tuple(occupancy.shape)}")
    h, w = occupancy.shape[-2], occupancy.shape[-1]
    if h % factor or w % factor:
        raise ValueError(f"H={h}, W={w} must be divisible by factor {factor}")
    occ = occupancy.long()
    if check:
        if int(occ[..., 0, :, :].max()) > 2 or int(occ[..., 1, :, :].max()) > 1 or int(occ.min()) < 0:
            raise ValueError("occupancy values out of range (ch0 in 0..2, ch1 in 0..1)")
    lead = occ.shape[:-3]
    cls_blocks = occ[..., 0, :, :].reshape(*lead, h // factor, factor, w // factor, factor)
    drv_blocks = occ[..., 1, :, :].float().reshape(*lead, h // factor, factor, w // factor, factor)
    cls = cls_blocks.amax(dim=(-3, -1))
    drv = (drv_blocks.mean(dim=(-3, -1)) > 0.5).float()
    return cls, drv


def probe_loss(occ_logits: torch.Tensor, drv_logit: torch.Tensor, occ_cls: torch.Tensor, drv_target: torch.Tensor,
               class_weight: Optional[torch.Tensor] = None, drv_pos_weight: float = 1.0) -> dict:
    """Occupancy-probe loss: 3-class cross-entropy + drivable BCE.

    occ_logits (N, 3, gh, gw); drv_logit (N, 1, gh, gw); occ_cls (N, gh, gw) long; drv_target (N, gh, gw) float.
    """
    ce = F.cross_entropy(occ_logits, occ_cls, weight=class_weight)
    pw = torch.tensor([float(drv_pos_weight)], device=drv_logit.device, dtype=drv_logit.dtype)
    bce = F.binary_cross_entropy_with_logits(drv_logit.squeeze(1), drv_target.to(drv_logit.dtype), pos_weight=pw)
    return {"occ_ce": ce, "drv_bce": bce, "total": ce + bce}


def cost_losses(logits: dict, collision: torch.Tensor, offroad: torch.Tensor, progress: torch.Tensor,
                pos_weight_collision: float = 1.0, pos_weight_offroad: float = 1.0,
                progress_huber_delta: float = 1.0) -> dict:
    """Safety cost losses. ``logits`` is the CostHeads output; targets are float tensors shaped like its outputs.
    An empty batch gives zero losses (an ensemble member may skip every scene of a small batch)."""
    if collision.numel() == 0:
        zero = logits["progress"].sum() * 0.0
        return {"collision": zero, "offroad": zero, "progress": zero, "total": zero}
    pw_c = torch.tensor([float(pos_weight_collision)], device=collision.device)
    pw_o = torch.tensor([float(pos_weight_offroad)], device=offroad.device)
    l_col = F.binary_cross_entropy_with_logits(logits["collision_logit"], collision.float(), pos_weight=pw_c)
    l_off = F.binary_cross_entropy_with_logits(logits["offroad_logit"], offroad.float(), pos_weight=pw_o)
    l_prog = F.huber_loss(logits["progress"], progress.float(), delta=float(progress_huber_delta))
    return {"collision": l_col, "offroad": l_off, "progress": l_prog, "total": l_col + l_off + l_prog}


def bc_loss(pred: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
    """Behaviour-cloning MSE against expert actions (same shape)."""
    if pred.shape != expert.shape:
        raise ValueError(f"shape mismatch: {tuple(pred.shape)} vs {tuple(expert.shape)}")
    return F.mse_loss(pred, expert)

