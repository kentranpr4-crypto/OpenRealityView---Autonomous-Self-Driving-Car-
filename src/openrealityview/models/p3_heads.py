"""P3 optional heads and losses: uncertainty losses, depth-bin targets, depth cross-entropy.

Everything here is OFF by default. The baseline loss (training/baseline.py::bev_loss) does not use it. The trainer opts
in with explicit weights. Labels: DESIGN_ASSUMPTION unless stated; no trained model exists (NEURAL_UNTRAINED).

Two parts
    NumPy  ``depth_targets_to_bins``: converts a GT depth map to the depth-bin index of each feature cell. Needs no torch.
    Torch  ``bounded_log_variance``, ``attenuated_bce_with_logits``, ``error_prediction_bce``, ``depth_ce_loss``.
           Torch is imported lazily, so this module imports without torch.

Uncertainty head semantics (the ``uncertainty`` logit of LSSBEV, shape (B, 1, R, C)). Two options are implemented:

  A. ERROR PREDICTION (recommended; matches the declared semantics in configs/train_bev.yaml
     ``losses.uncertainty_bce``: "BCE on drivable prediction error"). Target e = 1[drivable prediction disagrees with
     the teacher label] at each cell, detached. Plain BCE, well posed, no sign/scale degeneracy. Its calibration is only
     meaningful on HELD-OUT scenes (on the training set the drivable head has fitted the labels, so e is rare).

  B. ALEATORIC LOG-VARIANCE (loss attenuation, Kendall & Gal 2017 style, per cell):
         s = s_max * tanh(raw / s_max)                 (bounded log-variance, |s| <= s_max)
         L_cell = exp(-s) * BCE_cell + s                (reduces to BCE_cell exactly at s = 0)
     The unbounded form (s free) is NOT usable: BCE_cell -> 0 makes L_cell -> -inf as s -> -inf (measured in
     tests/test_p3_model.py). The tanh bound gives L_cell >= -s_max, so the minimum is finite.

Default: ``DEFAULT_UNCERTAINTY_WEIGHT = 0.0`` (no uncertainty term in any loss unless the trainer sets a weight).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np

__all__ = [
    "DEFAULT_UNCERTAINTY_WEIGHT",
    "DEPTH_IGNORE_INDEX",
    "depth_targets_to_bins",
    "bounded_log_variance",
    "attenuated_bce_with_logits",
    "error_prediction_bce",
    "depth_ce_loss",
]

#: Optional uncertainty term: off unless a trainer sets a positive weight.
DEFAULT_UNCERTAINTY_WEIGHT = 0.0
#: Value written into ``bin_index`` for invalid depth cells (use as ``ignore_index`` in cross-entropy).
DEPTH_IGNORE_INDEX = -1


# ---------------------------------------------------------------------------------------------------------------------
# NumPy: depth targets
# ---------------------------------------------------------------------------------------------------------------------

def depth_targets_to_bins(depth_m: Any, depth_values: Any, feat_hw: Tuple[int, int],
                          valid_mask: Optional[Any] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Depth-bin index of every feature cell, from a full-resolution GT z-depth map.

    Args:
        depth_m: (..., H, W) z-depth in metres along the optical axis (NaN/inf = no measurement). Leading dims
            (e.g. B, T, N) are kept. The pixel grid is the SAME image grid the lift uses (pixel centres at integers).
        depth_values: (D,) strictly increasing bin centres, e.g. ``lift.depth_bin_values(min, max, D)``.
        feat_hw: (Hf, Wf) feature-map size of the model (18, 32 for a 144x256 input).
        valid_mask: optional bool (..., H, W); False = not usable (e.g. sky, outside the observable set).

    Returns:
        ``bin_index`` (..., Hf, Wf) int64: index of the NEAREST bin centre (ties at a midpoint go to the lower bin);
            ``DEPTH_IGNORE_INDEX`` (-1) where invalid.
        ``valid`` (..., Hf, Wf) bool: finite AND min <= d <= max AND valid_mask.

    Sampling convention (EXACT, consistent with geometry used by the lift): feature cell (r, c) is sampled at pixel
    ``round(r * H / Hf)``, ``round(c * W / Wf)``. For 144 x 256 -> 18 x 32 this is pixel (8r, 8c), the receptive-field
    centre measured in tests/test_torch_models.py. Nearest sampling is used instead of a min/median over the stride-8
    block because (i) the lift places each cell at that single ray, so the supervised depth must be the depth of that
    ray; (ii) a window statistic would mix depths of different objects at object boundaries. A min/median window is an
    alternative if the GT is sparse (not the case for the rendered teacher depth); it is not implemented here.
    """
    d = np.asarray(depth_m, dtype=np.float64)
    if d.ndim < 2:
        raise ValueError("depth_m must have shape (..., H, W)")
    H, W = d.shape[-2:]
    Hf, Wf = (int(feat_hw[0]), int(feat_hw[1]))
    v = np.asarray(depth_values, dtype=np.float64).reshape(-1)
    if v.size < 2 or np.any(np.diff(v) <= 0):
        raise ValueError("depth_values must be strictly increasing with at least 2 entries")
    rows = np.clip(np.floor(np.arange(Hf) * (H / Hf) + 0.5).astype(np.int64), 0, H - 1)
    cols = np.clip(np.floor(np.arange(Wf) * (W / Wf) + 0.5).astype(np.int64), 0, W - 1)
    ds = d[..., rows[:, None], cols[None, :]]                    # (..., Hf, Wf)
    valid = np.isfinite(ds) & (ds >= v[0]) & (ds <= v[-1])
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != d.shape:
            raise ValueError(f"valid_mask shape {vm.shape} must equal depth_m shape {d.shape}")
        valid &= vm[..., rows[:, None], cols[None, :]]
    edges = 0.5 * (v[1:] + v[:-1])                               # midpoints between neighbouring bin centres
    nearest = np.searchsorted(edges, np.where(valid, ds, v[0]), side="left").astype(np.int64)
    bin_index = np.where(valid, nearest, DEPTH_IGNORE_INDEX).astype(np.int64)
    return bin_index, valid


# ---------------------------------------------------------------------------------------------------------------------
# torch losses (lazy import)
# ---------------------------------------------------------------------------------------------------------------------

def _torch() -> Any:
    import torch

    return torch


def bounded_log_variance(raw: Any, s_max: float = 4.0) -> Any:
    """``s = s_max * tanh(raw / s_max)``: a log-variance bounded to (-s_max, s_max). Zero at raw = 0."""
    if not s_max > 0:
        raise ValueError("s_max must be positive")
    torch = _torch()
    return s_max * torch.tanh(raw / s_max)


def _masked_mean(per_cell: Any, mask: Optional[Any]) -> Any:
    """Same normalisation as training/baseline.py::bev_loss: sum(m * x) / (sum(m) + 1e-6)."""
    if mask is None:
        return per_cell.mean()
    m = mask.to(per_cell.dtype)
    return (per_cell * m).sum() / (m.sum() + 1e-6)


def attenuated_bce_with_logits(logits: Any, raw_log_var: Any, target: Any, mask: Optional[Any] = None,
                               pos_weight: Optional[Union[float, Any]] = None, s_max: float = 4.0) -> Any:
    """Option B: per-cell loss attenuation for a BCE head. All tensors share one shape, e.g. (B, 1, R, C).

    ``L = mean_masked( exp(-s) * BCE(logits, target) + s )`` with ``s = bounded_log_variance(raw_log_var, s_max)``.
    With ``raw_log_var == 0`` this equals the masked BCE exactly (same normalisation as bev_loss).
    Gradients: finite for finite inputs (tanh bounds s; exp(-s) <= exp(s_max)).
    """
    torch = _torch()
    F = torch.nn.functional
    s = bounded_log_variance(raw_log_var, s_max)
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    per_cell = torch.exp(-s) * bce + s
    return _masked_mean(per_cell, mask)


def error_prediction_bce(uncertainty_logit: Any, drivable_logit: Any, drivable_target: Any,
                         mask: Optional[Any] = None) -> Any:
    """Option A: BCE of the uncertainty logit against the detached drivable error indicator.

    ``e = 1[(sigmoid(drivable_logit) > 0.5) != (drivable_target > 0.5)]``, computed with no gradient.
    Returns the masked mean of ``BCE(uncertainty_logit, e)``. Only the uncertainty head receives gradient.
    ``drivable_target`` is a teacher label: this function is a LOSS and must only be called from the loss path.
    """
    torch = _torch()
    F = torch.nn.functional
    with torch.no_grad():
        err = ((drivable_logit > 0).to(drivable_logit.dtype) != (drivable_target > 0.5).to(drivable_logit.dtype))
        err = err.to(uncertainty_logit.dtype)
    bce = F.binary_cross_entropy_with_logits(uncertainty_logit, err, reduction="none")
    return _masked_mean(bce, mask)


def depth_ce_loss(depth_logits: Any, bin_index: Any) -> Any:
    """Cross-entropy over depth bins for one batch of feature cells.

    Args:
        depth_logits: (..., D, Hf, Wf) raw logits; the bin axis is dim -3 (LSSBEV.forward_with_aux layout, use
            (B, T, N, D, Hf, Wf) directly).
        bin_index: (..., Hf, Wf) int64 from :func:`depth_targets_to_bins`; ``DEPTH_IGNORE_INDEX`` cells are skipped.
    Returns the mean CE over valid cells. With no valid cell it returns a zero that keeps the graph (no NaN).
    """
    torch = _torch()
    D = depth_logits.shape[-3]
    logits = depth_logits.movedim(-3, -1).reshape(-1, D)
    target = bin_index.reshape(-1).to(torch.long)
    valid = target != DEPTH_IGNORE_INDEX
    if not bool(valid.any()):
        return depth_logits.sum() * 0.0
    # log_softmax + gather instead of F.cross_entropy: torch 2.14 lists NLLLoss on CUDA as an op that RAISES under
    # torch.use_deterministic_algorithms(True), while gather/log_softmax are not on that list. Same value (tested).
    logp = torch.log_softmax(logits[valid], dim=1)
    picked = logp.gather(1, target[valid].unsqueeze(1)).squeeze(1)
    return -picked.mean()
