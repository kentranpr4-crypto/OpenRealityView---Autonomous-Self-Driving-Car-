"""Image encoders that turn a 6-camera surround rig into per-camera token grids.

Interface (all encoders)::

    encode(images: uint8 (B, 6, 3, H, W)) -> float32 (B, 6, K, D_enc)     K = grid[0] * grid[1]

Each camera's patch/feature map is adaptive-average-pooled to ``grid`` (default (2, 4), so K = 8). Camera order is
``REQUIRED_CAMERA_NAMES`` = (front, front_left, front_right, rear, rear_left, rear_right).

Frozen contract (``frozen=True``): parameters have ``requires_grad=False``, forward runs under ``torch.no_grad()``,
and ``train()`` cannot switch the module out of eval mode. A world-model step can therefore never update it.

Implementations:
  * ``StubEncoder``        tiny seeded conv net, frozen. Tests and CPU smokes only (NOT a representation).
  * ``ScratchCNNEncoder``  the same conv trunk, trainable (ablation "scratch").
  * ``DinoV2Encoder``      HF ``facebook/dinov2-small`` (lazy import, local_files_only=True by default). Not run here.
  * ``VJepa2Encoder``      HF ``facebook/vjepa2-vitl-fpc64-256`` on a single frame repeated to the tubelet length.
                           Not run here.
No network access happens at import time. Weights are only read from the local HF cache.
"""

from __future__ import annotations

import importlib.util
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry.calibration import REQUIRED_CAMERA_NAMES
from .cache_format import sha256_file

__all__ = [
    "EncoderUnavailableError",
    "TokenEncoder",
    "StubEncoder",
    "ScratchCNNEncoder",
    "DinoV2Encoder",
    "VJepa2Encoder",
    "build_encoder",
    "ENCODER_NAMES",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ENCODER_NAMES = ("stub", "scratch_cnn", "dinov2", "vjepa2")

#: facebook/dinov2-small, pinned by commit (the HF "main" ref is NOT used: an unpinned name can move). Verified in
#: slice 2 by a sha256 of the resolved ``model.safetensors`` (== the LFS sha256 published by the HF Hub).
DINOV2_SMALL_REPO = "facebook/dinov2-small"
DINOV2_SMALL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DINOV2_SMALL_SAFETENSORS_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"


class EncoderUnavailableError(RuntimeError):
    """Raised when a pretrained encoder cannot be constructed (missing library or weights not in the local cache)."""


def _check_images(images: torch.Tensor, n_cams: int) -> None:
    if images.dtype != torch.uint8:
        raise TypeError(f"images must be uint8, got {images.dtype}")
    if images.ndim != 5 or images.shape[1] != n_cams or images.shape[2] != 3:
        raise ValueError(f"images must have shape (B, {n_cams}, 3, H, W), got {tuple(images.shape)}")


class TokenEncoder(nn.Module):
    """Base class: subclasses implement ``_features(x)`` mapping (N, 3, H, W) in [0, 1] to a map (N, D, gh, gw)."""

    enc_dim: int

    def __init__(self, *, n_cams: int = len(REQUIRED_CAMERA_NAMES), grid: Tuple[int, int] = (2, 4),
                 frozen: bool = True) -> None:
        super().__init__()
        self.n_cams = int(n_cams)
        self.grid = (int(grid[0]), int(grid[1]))
        self.frozen = bool(frozen)

    @property
    def n_tokens(self) -> int:
        return self.grid[0] * self.grid[1]

    def train(self, mode: bool = True):  # frozen encoders are always in eval mode
        return super().train(False if self.frozen else mode)

    def _features(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        _check_images(images, self.n_cams)
        b, c, _, h, w = images.shape
        x = images.reshape(b * c, 3, h, w).float().div_(255.0)
        if self.frozen:
            with torch.no_grad():
                fmap = self._features(x)
        else:
            fmap = self._features(x)
        pooled = F.adaptive_avg_pool2d(fmap, self.grid)  # (B*C, D, kh, kw)
        tokens = pooled.flatten(2).transpose(1, 2)  # (B*C, K, D)
        return tokens.reshape(b, c, tokens.shape[1], tokens.shape[2]).float()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode(images)


class _ConvTrunk(nn.Module):
    """Small strided CNN: 4 stride-2 convs (total stride 16), a 1x1 conv to ``out_dim``, then a parameter-free LayerNorm."""

    def __init__(self, out_dim: int, widths: Tuple[int, ...]) -> None:
        super().__init__()
        layers = []
        c = 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, stride=2, padding=1), nn.GELU()]
            c = w
        layers.append(nn.Conv2d(c, out_dim, 1))
        self.net = nn.Sequential(*layers)
        # Kaiming init keeps the image-dependent signal well above the static (padding/bias) pattern; with PyTorch's
        # default init the features of different images were ~1% of the total variance (checked, see report).
        for m in self.net:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x * 2.0 - 1.0)  # [0,1] -> [-1,1]
        # parameter-free per-location channel LayerNorm: keeps feature scale ~1 for any seed (no learned affine)
        return F.layer_norm(y.permute(0, 2, 3, 1), (y.shape[1],)).permute(0, 3, 1, 2)


class StubEncoder(TokenEncoder):
    """Deterministic (seeded), frozen conv encoder. For tests and CPU smokes only; carries no pretrained knowledge."""

    def __init__(self, *, out_dim: int = 32, widths: Tuple[int, ...] = (8, 16, 32, 32), seed: int = 0,
                 n_cams: int = len(REQUIRED_CAMERA_NAMES), grid: Tuple[int, int] = (2, 4), frozen: bool = True) -> None:
        super().__init__(n_cams=n_cams, grid=grid, frozen=frozen)
        self.enc_dim = int(out_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.trunk = _ConvTrunk(self.enc_dim, tuple(widths))
        if self.frozen:
            self.requires_grad_(False)
            self.eval()

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        return self.trunk(x)


class ScratchCNNEncoder(StubEncoder):
    """Same conv trunk, trainable (the "scratch" ablation). Its online path receives gradients."""

    def __init__(self, *, out_dim: int = 32, widths: Tuple[int, ...] = (8, 16, 32, 32), seed: int = 0,
                 n_cams: int = len(REQUIRED_CAMERA_NAMES), grid: Tuple[int, int] = (2, 4)) -> None:
        super().__init__(out_dim=out_dim, widths=widths, seed=seed, n_cams=n_cams, grid=grid, frozen=False)


def _resize_normalize(x: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    if tuple(x.shape[-2:]) != tuple(hw):
        x = F.interpolate(x, size=tuple(hw), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def _resolved_weights_sha256(model_name: str, revision: Optional[str], local_files_only: bool) -> Optional[str]:
    """sha256 of the resolved ``model.safetensors`` in the local HF cache, or None when it cannot be located."""
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(model_name, "model.safetensors", revision=revision, local_files_only=local_files_only)
    except Exception:  # no safetensors file in the cache: the caller decides (pinned repos are refused)
        return None
    return sha256_file(path)


class DinoV2Encoder(TokenEncoder):
    """HF DINOv2 (default ``facebook/dinov2-small`` at ``DINOV2_SMALL_REVISION``, D=384).

    Input: uint8 (N, 3, H, W) RGB camera images (any size; bilinearly resized to ``input_hw``, multiples of the patch
    size 14, default 224x392 = 16x28 patches, aspect ~1.75 vs the 256x144 rig images ~1.78). Normalised with ImageNet
    mean/std (the DINOv2 preprocessing statistics). The model runs frozen, eval, under no_grad.
    Output: the last_hidden_state (N, 1 + gh*gw, 384) with the CLS token (and any register tokens) removed, reshaped to
    the patch grid (row-major) and adaptively average-pooled to ``grid`` (default 2x4 -> K = 8 tokens per camera).

    Construction loads weights from the local HF cache only (``local_files_only=True``) at the pinned ``revision``. A
    missing library, a missing cache entry, or a weights file whose sha256 differs from the pinned value raises
    ``EncoderUnavailableError`` with the reason. ``weights_revision`` and ``weights_file_sha256`` record provenance.
    """

    def __init__(self, *, model_name: str = DINOV2_SMALL_REPO, revision: Optional[str] = DINOV2_SMALL_REVISION,
                 local_files_only: bool = True, input_hw: Tuple[int, int] = (224, 392),
                 n_cams: int = len(REQUIRED_CAMERA_NAMES), grid: Tuple[int, int] = (2, 4)) -> None:
        super().__init__(n_cams=n_cams, grid=grid, frozen=True)
        if importlib.util.find_spec("transformers") is None:  # lazy: package stays importable without transformers
            raise EncoderUnavailableError(
                "DinoV2Encoder needs the 'transformers' package, which is not installed in this environment")
        from transformers import AutoModel
        try:
            model = AutoModel.from_pretrained(model_name, revision=revision, local_files_only=bool(local_files_only))
        except Exception as exc:  # OSError when not cached; surface the reason, never download silently
            raise EncoderUnavailableError(
                f"could not load '{model_name}' (revision {revision}) with local_files_only={local_files_only}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()
        self.model_name = str(model_name)
        self.weights_revision = None if revision is None else str(revision)
        self.weights_file_sha256 = _resolved_weights_sha256(self.model_name, revision, bool(local_files_only))
        if (self.model_name == DINOV2_SMALL_REPO and self.weights_revision == DINOV2_SMALL_REVISION
                and self.weights_file_sha256 != DINOV2_SMALL_SAFETENSORS_SHA256):
            raise EncoderUnavailableError(
                f"DINOv2-small weights file sha256 {self.weights_file_sha256} != pinned "
                f"{DINOV2_SMALL_SAFETENSORS_SHA256}: refusing to use an unverified checkpoint")
        self.enc_dim = int(model.config.hidden_size)
        self.patch = int(getattr(model.config, "patch_size", 14))
        self.n_registers = int(getattr(model.config, "num_register_tokens", 0) or 0)
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        if self.input_hw[0] % self.patch or self.input_hw[1] % self.patch:
            raise ValueError(f"input_hw {self.input_hw} must be multiples of patch size {self.patch}")

    @property
    def patch_grid(self) -> Tuple[int, int]:
        return self.input_hw[0] // self.patch, self.input_hw[1] // self.patch

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        gh, gw = self.patch_grid
        x = _resize_normalize(x, self.input_hw)
        out = self.model(pixel_values=x).last_hidden_state  # (N, 1 + n_registers + gh*gw, D)
        if out.shape[1] != 1 + self.n_registers + gh * gw:
            raise RuntimeError(f"DINOv2 returned {out.shape[1]} tokens; expected 1 + {self.n_registers} + {gh * gw}")
        patches = out[:, -gh * gw:]  # drop CLS (first token) and registers (between CLS and patches)
        return patches.reshape(x.shape[0], gh, gw, -1).permute(0, 3, 1, 2)


class VJepa2Encoder(TokenEncoder):
    """HF V-JEPA 2 (default ``facebook/vjepa2-vitl-fpc64-256``). Single frame repeated to the tubelet length.

    The 64-frame clip model is used with a 2-frame clip (one tubelet): the frame is repeated ``n_frames`` times and the
    tubelet-time axis is averaged. Input is resized to ``input_hw`` (default 256x256; aspect is not preserved).
    Not executed in this slice.
    """

    def __init__(self, *, model_name: str = "facebook/vjepa2-vitl-fpc64-256", local_files_only: bool = True,
                 input_hw: Tuple[int, int] = (256, 256), n_frames: int = 2, n_cams: int = len(REQUIRED_CAMERA_NAMES),
                 grid: Tuple[int, int] = (2, 4)) -> None:
        super().__init__(n_cams=n_cams, grid=grid, frozen=True)
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise EncoderUnavailableError(
                "VJepa2Encoder needs the 'transformers' package, which is not installed in this environment"
            ) from exc
        try:
            model = AutoModel.from_pretrained(model_name, local_files_only=bool(local_files_only))
        except Exception as exc:
            raise EncoderUnavailableError(
                f"could not load '{model_name}' with local_files_only={local_files_only}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()
        self.enc_dim = int(model.config.hidden_size)
        self.patch = int(getattr(model.config, "patch_size", 16))
        self.tubelet = int(getattr(model.config, "tubelet_size", 2))
        self.input_hw = (int(input_hw[0]), int(input_hw[1]))
        self.n_frames = int(n_frames)
        if self.n_frames % self.tubelet:
            raise ValueError(f"n_frames={n_frames} must be a multiple of tubelet_size={self.tubelet}")

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        gh, gw = self.input_hw[0] // self.patch, self.input_hw[1] // self.patch
        x = _resize_normalize(x, self.input_hw)
        video = x.unsqueeze(1).repeat(1, self.n_frames, 1, 1, 1)  # (N, T, 3, H, W)
        out = self.model(pixel_values_videos=video).last_hidden_state  # (N, (T/tub)*gh*gw, D)
        n_t = self.n_frames // self.tubelet
        out = out[:, -n_t * gh * gw:].reshape(x.shape[0], n_t, gh, gw, -1)
        return out.mean(1).permute(0, 3, 1, 2)


def build_encoder(name: str, **kwargs) -> TokenEncoder:
    """Factory: ``stub`` | ``scratch_cnn`` | ``dinov2`` | ``vjepa2``."""
    key = str(name).lower()
    if key == "stub":
        return StubEncoder(**kwargs)
    if key in ("scratch_cnn", "scratch"):
        return ScratchCNNEncoder(**kwargs)
    if key == "dinov2":
        return DinoV2Encoder(**kwargs)
    if key == "vjepa2":
        return VJepa2Encoder(**kwargs)
    raise ValueError(f"unknown encoder {name!r}; expected one of {ENCODER_NAMES}")
