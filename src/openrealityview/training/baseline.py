"""P26 learning baseline: the ONLY model call site, the BEV loss, observed-cell metrics, and the paired bootstrap.

Data flow (enforced by tests/test_p26_ml_leak.py):

    inputs  --> model_forward(model, inputs) --> outputs --+
    targets ------------------------------------------------+--> bev_loss(outputs, targets, masks) --> scalar
    masks   ------------------------------------------------+

``model_forward`` accepts ``inputs`` and nothing else. ``bev_loss`` is the only function that reads ``targets``.
The baseline loss is drivable BCE + dynamic-occupancy BCE (pos_weight from configs/train_bev.yaml), averaged over
cells that the calibration mask marks observable. Semantic (8 classes) and uncertainty heads are NOT supervised:
the teacher provides a 3-class occupancy and no uncertainty target (see docs/P26_DATA_AUDIT.md).

Torch is imported lazily inside the functions that need it, so the module imports without torch.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import numpy as np

from .metrics import bev_iou

__all__ = [
    "MODEL_INPUT_KEYS",
    "model_forward",
    "bev_loss",
    "prior_reference_loss",
    "observed_drivable_iou",
    "paired_cluster_bootstrap",
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
]

#: Must equal ``LSSBEV.forward`` parameters and ``data.INPUT_KEYS`` (both checked by tests).
MODEL_INPUT_KEYS = ("images", "scatter_index", "warp_grids")

#: Same protocol constants as scripts/benchmark_p25.py (2000 resamples, seed 2026, 95 % percentile CI).
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 2026


def model_forward(model: Any, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """Run the model on INPUTS ONLY. Raises if any other key is present or one is missing."""
    if set(inputs) != set(MODEL_INPUT_KEYS):
        raise KeyError(f"model_forward accepts exactly {sorted(MODEL_INPUT_KEYS)}, got {sorted(inputs)}")
    return model(images=inputs["images"], scatter_index=inputs["scatter_index"], warp_grids=inputs["warp_grids"])


def _tensor(x: Any, dtype: Any, device: Any = None) -> Any:
    import torch

    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def bev_loss(outputs: Mapping[str, Any], targets: Mapping[str, Any], masks: Mapping[str, Any], *,
             dynamic_pos_weight: float = 4.0, use_observable_mask: bool = True) -> Dict[str, Any]:
    """Baseline BEV loss. The ONLY consumer of ``targets``. Inputs are torch tensors (B, 1, R, C) logits.

    targets: ``drivable`` (B, R, C) float, ``dynamic`` (B, R, C) float (0/1).
    masks:   ``observable`` (B, R, C) bool; cells outside it are excluded when ``use_observable_mask``.
    Returns dict with ``total``, ``drivable_bce``, ``dynamic_bce`` (torch scalars).
    """
    import torch

    F = torch.nn.functional
    drv_logit = outputs["drivable"]
    dyn_logit = outputs["dynamic"]
    dev = drv_logit.device
    t_drv = _tensor(targets["drivable"], torch.float32, dev).unsqueeze(1)
    t_dyn = _tensor(targets["dynamic"], torch.float32, dev).unsqueeze(1)
    if use_observable_mask:
        m = _tensor(masks["observable"], torch.float32, dev).unsqueeze(1)
    else:
        m = torch.ones_like(t_drv)
    denom = m.sum() + 1e-6
    bce_drv = F.binary_cross_entropy_with_logits(drv_logit, t_drv, reduction="none")
    bce_dyn = F.binary_cross_entropy_with_logits(
        dyn_logit, t_dyn, pos_weight=torch.tensor(float(dynamic_pos_weight), device=dev), reduction="none")
    l_drv = (bce_drv * m).sum() / denom
    l_dyn = (bce_dyn * m).sum() / denom
    return {"total": l_drv + l_dyn, "drivable_bce": l_drv, "dynamic_bce": l_dyn}


def prior_reference_loss(targets: Mapping[str, Any], masks: Mapping[str, Any], *,
                         dynamic_pos_weight: float = 4.0) -> Dict[str, float]:
    """Loss of a constant-prior predictor (one probability per head, fitted on the same batch). Reference only.

    A model that does not beat this on the training batch has learned nothing beyond class frequency.
    Note: the weighted dynamic term is compared with the same pos_weight as :func:`bev_loss`.
    """
    m = np.asarray(masks["observable"], dtype=bool)
    out: Dict[str, float] = {}
    for key, w in (("drivable", 1.0), ("dynamic", float(dynamic_pos_weight))):
        y = np.asarray(targets[key], dtype=np.float64)[m]
        ybar = float(y.mean()) if y.size else 0.5
        # optimal constant for the weighted BCE: d/dp[-(w*ybar*log p + (1-ybar)*log(1-p))] = 0
        p = np.clip(w * ybar / (w * ybar + 1.0 - ybar), 1e-6, 1 - 1e-6)
        # weighted BCE with a constant probability p: -(w*y*log p + (1-y)*log(1-p)) averaged over cells
        bce = -(w * y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
        out[f"{key}_bce"] = float(bce.mean()) if bce.size else float("nan")
    out["total"] = out["drivable_bce"] + out["dynamic_bce"]
    return out


def observed_drivable_iou(drivable_logit: np.ndarray, drivable_target: np.ndarray, observable: np.ndarray) -> float:
    """IoU of ``sigmoid(logit) > 0.5`` against the drivable teacher, on observable cells (P25 convention)."""
    prob = 1.0 / (1.0 + np.exp(-np.asarray(drivable_logit, dtype=np.float64)))
    return bev_iou(prob > 0.5, np.asarray(drivable_target) > 0.5, valid=np.asarray(observable, dtype=bool))


def paired_cluster_bootstrap(learned_by_scene: Sequence[np.ndarray], reference_by_scene: Sequence[np.ndarray], *,
                             n_resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                             level: float = 0.95) -> Dict[str, Any]:
    """Paired two-stage cluster bootstrap of (learned - reference), higher-is-better metric.

    ``learned_by_scene[s]`` and ``reference_by_scene[s]`` are per-frame metric values of the two variants on the
    SAME frames of held-out scene s (equal lengths, aligned). Each resample draws scenes with replacement, then
    frames within each drawn scene with replacement; the SAME indices are applied to both variants. The statistic is
    the nan-pooled mean over the drawn frames. Verdict: ``BEATS_BASELINE`` iff the CI lower bound > 0,
    ``WORSE_THAN_BASELINE`` iff the upper bound < 0, else ``NO_SIGNIFICANT_DIFFERENCE``.
    """
    if len(learned_by_scene) != len(reference_by_scene) or not learned_by_scene:
        raise ValueError("need the same non-zero number of scenes for both variants")
    A = [np.asarray(a, dtype=float) for a in learned_by_scene]
    B = [np.asarray(b, dtype=float) for b in reference_by_scene]
    for a, b in zip(A, B):
        if a.shape != b.shape:
            raise ValueError("per-scene arrays must be frame-aligned (same shape)")
    S = len(A)
    rng = np.random.default_rng(seed)
    point = float(np.nanmean(np.concatenate(A)) - np.nanmean(np.concatenate(B)))
    diffs = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        picks = rng.integers(0, S, S)
        va, vb = [], []
        for s in picks:
            n = len(A[int(s)])
            idx = rng.integers(0, n, n)
            va.append(A[int(s)][idx])
            vb.append(B[int(s)][idx])
        with np.errstate(all="ignore"):
            diffs[r] = np.nanmean(np.concatenate(va)) - np.nanmean(np.concatenate(vb))
    finite = diffs[np.isfinite(diffs)]
    alpha = (1.0 - level) / 2.0 * 100.0
    lo, hi = (float(np.percentile(finite, alpha)), float(np.percentile(finite, 100.0 - alpha))) if finite.size else (
        float("nan"), float("nan"))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        verdict = "NOT_COMPUTABLE"
    elif lo > 0:
        verdict = "BEATS_BASELINE"
    elif hi < 0:
        verdict = "WORSE_THAN_BASELINE"
    else:
        verdict = "NO_SIGNIFICANT_DIFFERENCE"
    return {"point_diff": point, "ci_low": lo, "ci_high": hi, "level": level, "n_resamples": n_resamples,
            "seed": seed, "n_scenes": S, "n_failed_resamples": int(diffs.size - finite.size), "verdict": verdict}
