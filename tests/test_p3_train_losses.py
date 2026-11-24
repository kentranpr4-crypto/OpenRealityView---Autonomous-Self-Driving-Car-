"""P3 training losses (C3): masks, separate terms, depth CE on valid cells only, all-invalid batches, and agreement with
the P26 baseline loss when the optional terms are off. CPU only.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from openrealityview.models.p3_heads import DEPTH_IGNORE_INDEX  # noqa: E402
from openrealityview.training import baseline as BL  # noqa: E402
from openrealityview.training.p3_losses import LossWeights, compute_losses, warp_mask  # noqa: E402

R, C = 8, 6


def _outputs(seed=0, B=2, T=2, N=3, D=4, Hf=2, Wf=3, K=8, Rs=4, Cs=3):
    g = torch.Generator().manual_seed(seed)
    out = {
        "drivable": torch.randn(B, 1, R, C, generator=g, requires_grad=True),
        "dynamic": torch.randn(B, 1, R, C, generator=g, requires_grad=True),
        "semantic": torch.randn(B, K, R, C, generator=g),
        "uncertainty": torch.randn(B, 1, R, C, generator=g, requires_grad=True),
        "depth_logits": torch.randn(B, T, N, D, Hf, Wf, generator=g, requires_grad=True),
        "warp_valid": torch.ones(B, T - 1, 1, Rs, Cs, dtype=torch.bool),
    }
    return out


def _targets(seed=1, B=2):
    rng = np.random.default_rng(seed)
    drv = (rng.random((B, R, C)) > 0.5).astype(np.float32)
    dyn = (rng.random((B, R, C)) > 0.8).astype(np.float32)
    obs = rng.random((B, R, C)) > 0.2
    return {"drivable": drv, "dynamic": dyn}, {"observable": obs}


def test_matches_p26_baseline_loss_when_optional_terms_are_off():
    out = _outputs()
    targets, masks = _targets()
    ours = compute_losses(out, targets, masks, None, LossWeights(dynamic_pos_weight=4.0))
    base = BL.bev_loss({"drivable": out["drivable"], "dynamic": out["dynamic"]}, targets, masks,
                       dynamic_pos_weight=4.0)
    assert float(ours.terms["drivable_bce"]) == pytest.approx(float(base["drivable_bce"].detach()), rel=1e-6, abs=1e-7)
    assert float(ours.terms["dynamic_bce"]) == pytest.approx(float(base["dynamic_bce"].detach()), rel=1e-6, abs=1e-7)
    assert float(ours.total.detach()) == pytest.approx(float(base["total"].detach()), rel=1e-6, abs=1e-7)


def test_terms_are_logged_separately_and_optional_terms_are_zero_and_disabled_by_default():
    out = _outputs()
    targets, masks = _targets()
    lo = compute_losses(out, targets, masks, None, LossWeights())
    assert set(lo.terms) == {"drivable_bce", "dynamic_bce", "depth_ce", "uncertainty_bce"}
    assert lo.enabled == {"depth_ce": False, "uncertainty_bce": False}
    assert float(lo.terms["depth_ce"]) == 0.0 and float(lo.terms["uncertainty_bce"]) == 0.0


def test_mask_fraction_is_logged_and_counts_observable_cells():
    out = _outputs()
    targets, masks = _targets()
    lo = compute_losses(out, targets, masks, None, LossWeights())
    assert lo.observable_fraction == pytest.approx(float(masks["observable"].mean()))
    assert lo.mask_fraction == pytest.approx(lo.observable_fraction)


def test_all_invalid_batch_is_finite_with_zero_gradient():
    out = _outputs()
    targets, _ = _targets()
    masks = {"observable": np.zeros((2, R, C), dtype=bool)}
    lo = compute_losses(out, targets, masks, None, LossWeights())
    assert math.isfinite(float(lo.total.detach()))
    assert float(lo.total.detach()) == 0.0
    lo.total.backward()
    assert float(out["drivable"].grad.abs().sum()) == 0.0


def test_depth_ce_uses_valid_cells_only():
    out = _outputs()
    targets, masks = _targets()
    bins = torch.randint(0, 4, (2, 2, 3, 2, 3))
    bins[0, 0] = DEPTH_IGNORE_INDEX
    bins[1, 1, 2] = DEPTH_IGNORE_INDEX
    aux = {"depth_bin": bins.numpy()}
    lo = compute_losses(out, targets, masks, aux, LossWeights(depth=1.0))
    # manual CE over valid cells only
    lg = out["depth_logits"].movedim(-3, -1).reshape(-1, 4)
    tg = bins.reshape(-1)
    valid = tg != DEPTH_IGNORE_INDEX
    manual = -torch.log_softmax(lg[valid], dim=1).gather(1, tg[valid].unsqueeze(1)).mean()
    assert float(lo.terms["depth_ce"]) == pytest.approx(float(manual.detach()), rel=1e-6)
    assert lo.enabled["depth_ce"] is True


def test_depth_weight_without_depth_targets_is_an_error():
    out = _outputs()
    targets, masks = _targets()
    with pytest.raises(KeyError):
        compute_losses(out, targets, masks, None, LossWeights(depth=0.5))


def test_uncertainty_term_is_finite_and_masked():
    out = _outputs()
    targets, masks = _targets()
    lo = compute_losses(out, targets, masks, None, LossWeights(uncertainty=0.1))
    assert lo.enabled["uncertainty_bce"] is True
    assert math.isfinite(float(lo.terms["uncertainty_bce"])) and float(lo.terms["uncertainty_bce"]) > 0
    lo.total.backward()
    assert float(out["uncertainty"].grad.abs().sum()) > 0


def test_warp_mask_is_all_steps_and_upsampled_and_empty_steps_keep_everything():
    wv = torch.ones(1, 2, 1, 4, 3, dtype=torch.bool)
    wv[0, 1, 0, 0, 0] = False                       # one invalid source cell in the second warp
    m = warp_mask(wv, 8, 6)
    assert m.shape == (1, 8, 6)
    assert not bool(m[0, 0:2, 0:2].any())           # the 2x2 BEV block of the invalid state cell is excluded
    assert bool(m[0, 2:, :].all()) and bool(m[0, :, 2:].all())
    empty = torch.ones(1, 0, 1, 4, 3, dtype=torch.bool)
    assert bool(warp_mask(empty, 8, 6).all())


def test_warp_mask_option_removes_cells_from_the_loss():
    out = _outputs()
    out["warp_valid"][:, 0, 0, 0, 0] = False
    targets, masks = _targets()
    full = compute_losses(out, targets, masks, None, LossWeights(use_warp_mask=False))
    masked = compute_losses(out, targets, masks, None, LossWeights(use_warp_mask=True))
    assert masked.mask_fraction < full.mask_fraction
    assert math.isfinite(float(masked.total.detach()))


def test_weight_validation_rejects_negative_or_nonpositive_values():
    with pytest.raises(ValueError):
        LossWeights(depth=-1.0)
    with pytest.raises(ValueError):
        LossWeights(dynamic_pos_weight=0.0)


def test_F11_nan_in_a_masked_out_target_cell_cannot_poison_the_loss():
    """torch.where, not multiplication: 0 * NaN would be NaN. Masked-out target cells may hold NaN."""
    out = _outputs()
    targets, masks = _targets()
    mask = masks["observable"].copy()
    mask[0, 0, 0] = False
    poisoned = {k: v.copy() for k, v in targets.items()}
    poisoned["drivable"][0, 0, 0] = np.nan
    poisoned["dynamic"][0, 0, 0] = np.nan
    clean = {k: v.copy() for k, v in targets.items()}
    clean["drivable"][0, 0, 0] = 0.0
    clean["dynamic"][0, 0, 0] = 0.0
    w = LossWeights(uncertainty=0.1)
    a = compute_losses(out, poisoned, {"observable": mask}, None, w)
    b = compute_losses(out, clean, {"observable": mask}, None, w)
    assert math.isfinite(float(a.total.detach()))
    assert float(a.total.detach()) == pytest.approx(float(b.total.detach()), rel=1e-6)
    a.total.backward()
    assert torch.isfinite(out["drivable"].grad).all() and torch.isfinite(out["uncertainty"].grad).all()


def test_F11_nan_inside_the_observable_mask_is_a_data_fault():
    out = _outputs()
    targets, masks = _targets()
    targets["drivable"][0, 0, 0] = np.nan
    masks = {"observable": np.ones_like(masks["observable"])}
    with pytest.raises(ValueError, match="NaN target inside the loss mask"):
        compute_losses(out, targets, masks, None, LossWeights())
