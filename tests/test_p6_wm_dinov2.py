"""P6 world model: DINOv2-small wiring (slice 2). Fast checks need no weights. The ``slow`` checks run the REAL pinned
facebook/dinov2-small only when its weights are in the local HF cache; otherwise they skip (never download)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from openrealityview.worldmodel.encoders import (  # noqa: E402
    DINOV2_SMALL_REPO,
    DINOV2_SMALL_REVISION,
    DINOV2_SMALL_SAFETENSORS_SHA256,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DinoV2Encoder,
    EncoderUnavailableError,
    _resize_normalize,
)

REPO = Path(__file__).resolve().parents[1]
TINY_SCENES = REPO / "runs" / "p6" / "data" / "tiny" / "scenes"


def _blocky(b: int, seed: int = 0, hw=(144, 256)) -> torch.Tensor:
    """uint8 (b, 6, 3, H, W) with per-image block structure (i.i.d. noise would be an unrealistic input)."""
    g = torch.Generator().manual_seed(seed)
    small = torch.rand((b * 6 * 3, 1, 6, 8), generator=g)
    up = F.interpolate(small, size=hw, mode="nearest").reshape(b, 6, 3, *hw)
    return (up * 255).to(torch.uint8)


def test_pinned_revision_and_weight_sha_are_well_formed():
    assert len(DINOV2_SMALL_REVISION) == 40 and set(DINOV2_SMALL_REVISION) <= set("0123456789abcdef")
    assert len(DINOV2_SMALL_SAFETENSORS_SHA256) == 64
    assert DINOV2_SMALL_REPO == "facebook/dinov2-small"
    sig = inspect.signature(DinoV2Encoder.__init__)
    assert sig.parameters["revision"].default == DINOV2_SMALL_REVISION  # no unpinned default
    assert sig.parameters["local_files_only"].default is True


def test_imagenet_normalisation_maps_the_mean_to_zero_and_one_std_to_one():
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).expand(1, 3, 4, 4)
    std1 = (mean + torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)).expand(1, 3, 4, 4)
    assert float(_resize_normalize(mean, (8, 8)).abs().max()) < 1e-5
    np.testing.assert_allclose(_resize_normalize(std1, (8, 8)).numpy(), 1.0, atol=1e-5)


def test_unpinned_or_missing_weights_fail_cleanly_without_download():
    with pytest.raises(EncoderUnavailableError):
        DinoV2Encoder(model_name="orv-nonexistent/no-such-model-p6", revision=None, local_files_only=True)


@pytest.fixture(scope="module")
def dino():
    pytest.importorskip("transformers")
    try:
        return DinoV2Encoder()
    except EncoderUnavailableError as exc:
        pytest.skip(f"DINOv2-small not in the local HF cache (no download attempted): {str(exc)[:160]}")


@pytest.mark.slow
def test_real_dinov2_provenance_and_frozen_contract(dino):
    assert dino.weights_revision == DINOV2_SMALL_REVISION
    assert dino.weights_file_sha256 == DINOV2_SMALL_SAFETENSORS_SHA256
    assert dino.enc_dim == 384 and dino.patch_grid == (16, 28) and dino.input_hw == (224, 392)
    assert dino.n_registers == 0
    assert not any(p.requires_grad for p in dino.parameters())
    dino.train(True)
    assert dino.training is False
    tok = dino.encode(_blocky(1))
    assert tok.requires_grad is False and tok.shape == (1, 6, 8, 384)


@pytest.mark.slow
def test_real_dinov2_token_grid_matches_an_independent_pipeline(dino):
    """encode() = resize -> ImageNet normalise -> last_hidden_state -> drop CLS -> 16x28 grid -> adaptive pool 2x4."""
    x = _blocky(2, seed=3)
    tok = dino.encode(x)
    assert tok.shape == (2, 6, 8, 384)
    flat = x.reshape(12, 3, 144, 256).float().div(255.0)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        xn = (F.interpolate(flat, size=(224, 392), mode="bilinear", align_corners=False) - mean) / std
        lhs = dino.model(pixel_values=xn).last_hidden_state
        assert lhs.shape == (12, 1 + 16 * 28, 384)  # CLS + 448 patches, no registers
        grid = lhs[:, 1:].reshape(12, 16, 28, 384).permute(0, 3, 1, 2)
        manual = F.adaptive_avg_pool2d(grid, (2, 4)).flatten(2).transpose(1, 2).reshape(2, 6, 8, 384)
    assert torch.allclose(tok, manual, atol=1e-6)


@pytest.mark.slow
def test_real_dinov2_is_deterministic_batch_invariant_and_image_dependent(dino):
    x = _blocky(3, seed=5)
    with torch.no_grad():
        a, b = dino.encode(x), dino.encode(x)
        one = dino.encode(x[:1])
    assert torch.equal(a, b)
    assert float((one[0] - a[0]).abs().max()) < 1e-5
    # different images give different features (no constant output)
    assert float((a[0] - a[1]).abs().mean()) > 1e-3


@pytest.mark.slow
@pytest.mark.skipif(not (TINY_SCENES / "p6_val_01000").is_dir(), reason="runs/p6/data/tiny not present")
def test_real_dinov2_on_real_tiny_frames_has_cross_sample_variance(dino):
    from openrealityview.datasets.p6_replay import P6ReplayLoader
    from openrealityview.geometry.calibration import REQUIRED_CAMERA_NAMES

    loader = P6ReplayLoader(TINY_SCENES / "p6_val_01000")
    frames = [loader[i] for i in range(min(4, len(loader)))]
    x = torch.from_numpy(np.stack([
        np.stack([np.asarray(f.inference.images[c], dtype=np.uint8) for c in REQUIRED_CAMERA_NAMES]).transpose(0, 3, 1, 2)
        for f in frames]).copy())
    tok = dino.encode(x)
    assert torch.isfinite(tok).all()
    across = tok.std(dim=0)
    assert float(across.mean()) > 1e-3  # features move with the scene, not a constant
