"""Known-value checks for the NumPy metrics and masked L1 reference. Expected values are hand-derived."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openrealityview.training import metrics as M
from openrealityview.training.losses import masked_l1


# ----------------------------------------------------------------------------- PSNR

def test_psnr_known_value_for_unit_mse_uint8():
    ref = np.full((4, 4, 3), 100, dtype=np.uint8)
    pred = np.full((4, 4, 3), 101, dtype=np.uint8)  # MSE = 1
    assert M.psnr(pred, ref) == pytest.approx(10 * math.log10(255.0 ** 2), abs=1e-9)  # 48.1308 dB


def test_psnr_identical_is_inf_and_mask_limits_region():
    a = np.arange(16, dtype=np.uint8).reshape(4, 4)
    assert M.psnr(a, a) == float("inf")
    b = a.copy()
    b[0, 0] = 255  # only one wrong pixel
    mask = np.ones((4, 4), dtype=bool)
    mask[0, 0] = False
    assert M.psnr(b, a, mask=mask) == float("inf")
    assert math.isfinite(M.psnr(b, a))


def test_psnr_shape_mismatch_raises():
    with pytest.raises(ValueError):
        M.psnr(np.zeros((2, 2)), np.zeros((2, 3)))


# ----------------------------------------------------------------------------- SSIM

def test_ssim_identical_is_one():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(32, 32, 3)).astype(np.uint8)
    assert M.ssim(x, x) == pytest.approx(1.0, abs=1e-12)


def test_ssim_constant_images_reduce_to_luminance_term():
    """For constant images sigma_x = sigma_y = sigma_xy = 0, so SSIM = (2 mx my + C1) / (mx^2 + my^2 + C1)."""
    L = 255.0
    C1 = (0.01 * L) ** 2
    a = np.full((32, 32), 100.0)
    b = np.full((32, 32), 150.0)
    expected = (2 * 100 * 150 + C1) / (100 ** 2 + 150 ** 2 + C1)  # = 0.92300...
    assert M.ssim(a, b) == pytest.approx(expected, rel=1e-9)
    assert expected == pytest.approx(0.9230, abs=1e-4)


def test_ssim_degrades_with_noise_and_is_symmetric():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, size=(48, 48)).astype(np.float64)
    noisy = np.clip(x + rng.normal(0, 25, size=x.shape), 0, 255)
    s1 = M.ssim(x, noisy)
    s2 = M.ssim(noisy, x)
    assert 0.0 < s1 < 1.0
    assert s1 == pytest.approx(s2, abs=1e-12)
    milder = np.clip(x + rng.normal(0, 5, size=x.shape), 0, 255)
    assert M.ssim(x, milder) > s1


def test_ssim_rejects_small_images_and_shape_mismatch():
    with pytest.raises(ValueError):
        M.ssim(np.zeros((8, 8)), np.zeros((8, 8)))
    with pytest.raises(ValueError):
        M.ssim(np.zeros((32, 32)), np.zeros((32, 31)))


# ----------------------------------------------------------------------------- BEV IoU / mIoU

def test_bev_iou_known_value():
    pred = np.array([[1, 1], [0, 0]], dtype=bool)
    gt = np.array([[1, 0], [0, 0]], dtype=bool)
    assert M.bev_iou(pred, gt) == pytest.approx(0.5)  # inter 1 / union 2


def test_bev_iou_empty_union_is_nan_and_valid_mask_excludes_cells():
    z = np.zeros((3, 3), dtype=bool)
    assert math.isnan(M.bev_iou(z, z))
    pred = np.array([[True, True]])
    gt = np.array([[True, False]])
    valid = np.array([[True, False]])
    assert M.bev_iou(pred, gt, valid=valid) == pytest.approx(1.0)


def test_bev_miou_known_value_and_ignore_label():
    pred = np.array([0, 1, 1, 2])
    gt = np.array([0, 1, 2, 2])
    out = M.bev_miou(pred, gt, num_classes=3)
    assert out["per_class"] == pytest.approx([1.0, 0.5, 0.5])
    assert out["miou"] == pytest.approx(2.0 / 3.0)
    assert out["classes_used"] == 3
    gt_ign = np.array([0, 1, 255, 255])
    out2 = M.bev_miou(np.array([0, 1, 2, 2]), gt_ign, num_classes=3, ignore_label=255)
    assert out2["per_class"][0] == pytest.approx(1.0) and out2["per_class"][1] == pytest.approx(1.0)
    # ignored gt cells are excluded, so class 2 has no kept cells in either map -> nan (not counted)
    assert math.isnan(out2["per_class"][2])


# ----------------------------------------------------------------------------- coverage / unknown

def test_coverage_and_unknown_ratio_known_values():
    obs = np.array([[1, 1, 0, 0]], dtype=bool)
    assert M.coverage_ratio(obs) == pytest.approx(0.5)
    assert M.unknown_ratio(obs) == pytest.approx(0.5)
    assert math.isnan(M.coverage_ratio(np.zeros((0,), dtype=bool)))


# ----------------------------------------------------------------------------- temporal flicker

def test_flicker_zero_for_static_sequence():
    f = np.full((16, 16, 3), 42, dtype=np.uint8)
    assert M.temporal_flicker([f, f, f]) == pytest.approx(0.0)


def test_flicker_known_value_for_alternating_frames_without_warp():
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    b = np.full((8, 8, 3), 10, dtype=np.uint8)
    assert M.temporal_flicker([a, b, a, b]) == pytest.approx(10.0)


def test_flicker_is_zero_after_correct_warp_and_nonzero_without():
    rng = np.random.default_rng(3)
    prev = rng.integers(0, 256, size=(24, 40)).astype(np.uint8)
    shift = 2
    cur = np.roll(prev, shift, axis=1)  # content moved +2 px in x between frames
    H, W = prev.shape
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_x = xs - shift  # current pixel -> previous pixel
    map_y = ys
    m = np.stack([map_x, map_y], axis=-1).astype(np.float32)
    valid = np.broadcast_to(xs >= shift, (H, W))
    warped = M.temporal_flicker([prev, cur], maps=[m], valid=[valid])
    unwarped = M.temporal_flicker([prev, cur])
    assert warped == pytest.approx(0.0, abs=1e-9)
    assert unwarped > 1.0


def test_flicker_needs_two_frames():
    assert math.isnan(M.temporal_flicker([np.zeros((4, 4), np.uint8)]))


# ----------------------------------------------------------------------------- latency

def test_latency_percentiles_known_values():
    s = M.latency_summary(range(1, 101))
    assert s["n"] == 100
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["min_ms"] == 1 and s["max_ms"] == 100
    assert s["mean_ms"] == pytest.approx(50.5)


def test_latency_empty_is_nan():
    s = M.latency_summary([])
    assert s["n"] == 0 and math.isnan(s["p50_ms"])


# ----------------------------------------------------------------------------- masked L1 (numpy reference)

def test_masked_l1_known_value():
    pred = np.array([0.0, 2.0])
    ref = np.array([0.0, 0.0])
    assert masked_l1(pred, ref) == pytest.approx(1.0)
    assert masked_l1(pred, ref, mask=np.array([True, False])) == pytest.approx(0.0)
    assert math.isnan(masked_l1(pred, ref, mask=np.array([False, False])))


# ----------------------------------------------------------------------------- torch losses (SKIP here)

def test_torch_ssim_loss_zero_for_identical_inputs():
    torch = pytest.importorskip("torch")
    from openrealityview.training.losses import ssim_loss

    x = torch.rand(1, 3, 32, 32)
    assert float(ssim_loss(x, x)) == pytest.approx(0.0, abs=1e-5)


def test_torch_visibility_masked_l1_ignores_hidden_pixels():
    torch = pytest.importorskip("torch")
    from openrealityview.training.losses import visibility_masked_l1

    pred = torch.zeros(1, 3, 4, 4)
    target = torch.ones(1, 3, 4, 4)
    vis = torch.zeros(1, 1, 4, 4)
    vis[..., :2, :] = 1.0
    assert float(visibility_masked_l1(pred, target, vis)) == pytest.approx(1.0, abs=1e-4)
