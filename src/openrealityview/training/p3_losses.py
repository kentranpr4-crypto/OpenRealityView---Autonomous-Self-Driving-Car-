"""P3 training losses with valid-cell masks. Torch is imported lazily (this module imports without torch).

Terms (each logged separately; ``total`` is the weighted sum):

* ``drivable_bce`` and ``dynamic_bce``: BCE on the BEV logits, averaged over the loss-mask cells with the same
  normalisation as ``training.baseline.bev_loss`` (sum(m * l) / (sum(m) + 1e-6)). The dynamic term uses ``pos_weight``.
  The loss mask is the ground-FOV ``observable`` mask (calibration only), optionally ANDed with the warp mask below.
* ``depth_ce``: cross-entropy over depth bins on VALID feature cells only (``depth_targets_to_bins`` marks NaN, inf and
  out-of-range depth as DEPTH_IGNORE_INDEX). Off unless its weight is > 0; then all T history frames are supervised.
* ``uncertainty_bce``: error-prediction BCE (models.p3_heads.error_prediction_bce) on the observable cells. Off unless
  its weight is > 0.
* semantic head: no teacher. Its rows get no gradient (documented as EXPECTED in the gradient report).

Warp mask (optional, ``use_warp_mask``, default False): ``warp_valid`` from ``forward_with_aux`` is (B, T-1, 1, Rs, Cs).
A BEV cell is kept only if EVERY ego warp of the recurrence used in-grid source cells there (the all-steps AND,
upsampled x2 to the 0.25 m grid). This is a conservative rule: it is not the exact composed validity of the chain.

An all-invalid mask (no observable cell) gives finite zero losses with zero gradients, not NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

import numpy as np

__all__ = ["LossWeights", "LossOutput", "warp_mask", "compute_losses", "TERM_NAMES"]

#: Names of the logged terms, in the order they are checked for non-finite values.
TERM_NAMES = ("drivable_bce", "dynamic_bce", "depth_ce", "uncertainty_bce")


@dataclass(frozen=True)
class LossWeights:
    drivable: float = 1.0
    dynamic: float = 1.0
    dynamic_pos_weight: float = 4.0
    depth: float = 0.0
    uncertainty: float = 0.0
    use_warp_mask: bool = False

    def __post_init__(self) -> None:
        for name in ("drivable", "dynamic", "depth", "uncertainty"):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"loss weight {name} must be >= 0")
        if not float(self.dynamic_pos_weight) > 0:
            raise ValueError("dynamic_pos_weight must be > 0")


@dataclass
class LossOutput:
    total: Any                                   # torch scalar with graph
    terms: Dict[str, Any] = field(default_factory=dict)   # torch scalars (detached), one per TERM_NAMES entry
    mask_fraction: float = float("nan")          # fraction of BEV cells used by the loss (after warp mask)
    observable_fraction: float = float("nan")    # fraction of BEV cells observable before the warp mask
    enabled: Dict[str, bool] = field(default_factory=dict)


def warp_mask(warp_valid: Any, rows: int, cols: int) -> Any:
    """(B, R, C) bool: True where every warp of the recurrence used in-grid cells (see module docstring)."""
    torch = _torch()
    B, steps = warp_valid.shape[0], warp_valid.shape[1]
    if steps == 0:
        return torch.ones((B, rows, cols), dtype=torch.bool, device=warp_valid.device)
    v = warp_valid.all(dim=1)                                  # (B, 1, Rs, Cs)
    rs, cs = v.shape[-2], v.shape[-1]
    if rows % rs or cols % cs:
        raise ValueError(f"state grid {rs}x{cs} does not divide the BEV grid {rows}x{cols}")
    v = v.repeat_interleave(rows // rs, dim=2).repeat_interleave(cols // cs, dim=3)
    return v[:, 0]


def _torch() -> Any:
    import torch

    return torch


def _as_tensor(x: Any, dtype: Any, device: Any) -> Any:
    torch = _torch()
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def compute_losses(outputs: Mapping[str, Any], targets: Mapping[str, Any], masks: Mapping[str, Any],
                   aux: Optional[Mapping[str, Any]], weights: LossWeights, *, device: Any = "cpu") -> LossOutput:
    """Masked P3 loss. ``outputs`` are model logits (B, 1|K, R, C) plus optional ``depth_logits``, ``warp_valid``.

    ``targets`` (numpy or torch): ``drivable``, ``dynamic`` (B, R, C). ``masks``: ``observable`` (B, R, C) bool.
    ``aux`` (optional): ``depth_bin`` (B, T, N, Hf, Wf) int64, needed only when ``weights.depth > 0``.
    Only this function (and its callers in p3_trainer) reads targets; the model never receives them.
    """
    torch = _torch()
    from ..models.p3_heads import depth_ce_loss, error_prediction_bce

    F = torch.nn.functional
    drv = outputs["drivable"]
    dyn = outputs["dynamic"]
    B, _, R, C = drv.shape
    t_drv = _as_tensor(targets["drivable"], drv.dtype, device).reshape(B, 1, R, C)
    t_dyn = _as_tensor(targets["dynamic"], drv.dtype, device).reshape(B, 1, R, C)
    obs = _as_tensor(masks["observable"], torch.bool, device).reshape(B, R, C)
    mask = obs
    if weights.use_warp_mask:
        if "warp_valid" not in outputs:
            raise KeyError("use_warp_mask needs forward_with_aux outputs (warp_valid)")
        mask = mask & warp_mask(outputs["warp_valid"], R, C).to(device)
    m_b = mask.unsqueeze(1)                                   # (B, 1, R, C) bool
    m = m_b.to(drv.dtype)
    denom = m.sum() + 1e-6
    zero = torch.zeros((), dtype=drv.dtype, device=device)
    if bool(torch.isnan(t_drv[m_b]).any()) or bool(torch.isnan(t_dyn[m_b]).any()):
        raise ValueError("NaN target inside the loss mask: a data fault (masked-out cells are allowed to be NaN)")
    # torch.where, not multiplication: a NaN in a masked-out target cell must not reach the loss (0 * NaN = NaN).
    t_drv = torch.where(m_b, t_drv, zero)
    t_dyn = torch.where(m_b, t_dyn, zero)

    bce_drv = F.binary_cross_entropy_with_logits(drv, t_drv, reduction="none")
    l_drv = torch.where(m_b, bce_drv, zero).sum() / denom
    pw = torch.tensor(float(weights.dynamic_pos_weight), dtype=drv.dtype, device=device)
    bce_dyn = F.binary_cross_entropy_with_logits(dyn, t_dyn, pos_weight=pw, reduction="none")
    l_dyn = torch.where(m_b, bce_dyn, zero).sum() / denom

    enabled = {"depth_ce": weights.depth > 0, "uncertainty_bce": weights.uncertainty > 0}
    if enabled["depth_ce"]:
        if aux is None or "depth_bin" not in aux:
            raise KeyError("depth weight > 0 needs aux['depth_bin'] (targets from p3_targets(depth=True))")
        bins = _as_tensor(aux["depth_bin"], torch.long, device)
        if "depth_logits" not in outputs:
            raise KeyError("depth weight > 0 needs forward_with_aux outputs (depth_logits)")
        l_depth = depth_ce_loss(outputs["depth_logits"], bins)
    else:
        l_depth = drv.sum() * 0.0
    if enabled["uncertainty_bce"]:
        l_unc = error_prediction_bce(outputs["uncertainty"], drv, t_drv, m_b)
    else:
        l_unc = drv.sum() * 0.0

    total = (weights.drivable * l_drv + weights.dynamic * l_dyn
             + weights.depth * l_depth + weights.uncertainty * l_unc)
    terms = {"drivable_bce": l_drv.detach(), "dynamic_bce": l_dyn.detach(),
             "depth_ce": l_depth.detach(), "uncertainty_bce": l_unc.detach()}
    return LossOutput(
        total=total,
        terms=terms,
        mask_fraction=float(mask.float().mean().item()),
        observable_fraction=float(obs.float().mean().item()),
        enabled=enabled,
    )
