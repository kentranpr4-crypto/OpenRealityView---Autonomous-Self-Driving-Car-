"""P6 world model: encoders, frozen-encoder contract, and the failure mode of pretrained encoders (CPU only, no downloads)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from openrealityview.worldmodel.encoders import (  # noqa: E402
    DinoV2Encoder,
    EncoderUnavailableError,
    ScratchCNNEncoder,
    StubEncoder,
    VJepa2Encoder,
    build_encoder,
)


def _blocky_images(b: int = 2, t: int = 1, hw=(72, 128), seed: int = 0) -> torch.Tensor:
    """uint8 images with per-image structure (random 6x8 blocks upsampled); i.i.d. noise would give no signal."""
    g = torch.Generator().manual_seed(seed)
    small = torch.rand((b * t * 6 * 3, 1, 6, 8), generator=g)
    up = F.interpolate(small, size=hw, mode="nearest").reshape(b, t, 6, 3, *hw)
    return (up * 255).to(torch.uint8)[:, 0]


def test_stub_shapes_and_seeded_determinism():
    enc = StubEncoder(out_dim=32, seed=0)
    x = _blocky_images(b=2)
    out = enc.encode(x)
    assert out.shape == (2, 6, 8, 32)
    assert out.dtype == torch.float32
    assert torch.equal(out, StubEncoder(out_dim=32, seed=0).encode(x))
    assert not torch.equal(out, StubEncoder(out_dim=32, seed=1).encode(x))


def test_stub_grid_and_resolution_independence():
    enc = StubEncoder(out_dim=16, grid=(2, 4))
    assert enc.n_tokens == 8
    for hw in ((72, 128), (144, 256)):
        assert enc.encode(_blocky_images(b=1, hw=hw)).shape == (1, 6, 8, 16)


def test_stub_keeps_image_dependent_signal():
    """Regression guard: with PyTorch's default init the features of different images were ~1% of the total variance.
    With Kaiming init the across-sample share is well above that."""
    enc = StubEncoder(out_dim=32, seed=0)
    tok = enc.encode(_blocky_images(b=8))
    across = float(tok.std(dim=0).mean())
    total = float(tok.std())
    assert across / total > 0.2


def test_frozen_encoder_contract():
    enc = StubEncoder(out_dim=32, seed=0)
    assert enc.frozen
    assert all(not p.requires_grad for p in enc.parameters())
    assert enc.training is False
    enc.train(True)  # must be ignored for a frozen encoder
    assert enc.training is False
    out = enc.encode(_blocky_images(b=1))
    assert out.requires_grad is False
    assert all(p.grad is None for p in enc.parameters())


def test_frozen_encoder_stays_eval_inside_a_parent_module():
    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = StubEncoder(out_dim=8, seed=0)
            self.head = nn.Linear(8, 1)

    parent = Parent()
    parent.train()
    assert parent.head.training is True
    assert parent.enc.training is False
    parent.eval()
    assert parent.enc.training is False


def test_scratch_encoder_is_trainable_and_receives_gradients():
    enc = ScratchCNNEncoder(out_dim=16, seed=0)
    assert not enc.frozen
    assert all(p.requires_grad for p in enc.parameters())
    enc.train()
    assert enc.training is True
    tok = enc.encode(_blocky_images(b=1))
    tok.square().mean().backward()
    grads = [p.grad for p in enc.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_encode_rejects_bad_inputs():
    enc = StubEncoder(out_dim=8)
    x = _blocky_images(b=1)
    with pytest.raises(TypeError):
        enc.encode(x.float() / 255.0)
    with pytest.raises(ValueError):
        enc.encode(x[:, :5])  # 5 cameras
    with pytest.raises(ValueError):
        enc.encode(x[:, :, 0])  # missing the channel axis


def test_pretrained_encoders_fail_cleanly_without_weights():
    """No download is attempted (local_files_only=True and a bogus model id). Whether or not transformers is installed,
    construction must raise EncoderUnavailableError with a reason, never a bare ImportError or a network call."""
    with pytest.raises(EncoderUnavailableError):
        DinoV2Encoder(model_name="orv-nonexistent/no-such-model-p6", local_files_only=True)
    with pytest.raises(EncoderUnavailableError):
        VJepa2Encoder(model_name="orv-nonexistent/no-such-model-p6", local_files_only=True)


def test_build_encoder_factory():
    assert isinstance(build_encoder("stub", out_dim=8), StubEncoder)
    assert isinstance(build_encoder("scratch_cnn", out_dim=8), ScratchCNNEncoder)
    with pytest.raises(ValueError):
        build_encoder("resnet50")
