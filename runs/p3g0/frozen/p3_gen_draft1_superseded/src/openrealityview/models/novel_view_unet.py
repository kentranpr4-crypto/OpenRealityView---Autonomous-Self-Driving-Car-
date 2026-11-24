"""Conditional recurrent novel-view U-Net (P4 first stage). Status: DESIGN + CODE, UNTRAINED. Executed on CPU with torch 2.14.1+cpu (P25-E): tests/test_torch_models.py.

Purpose
    Predict the current virtual-camera RGB (288 x 512) from
      * bev_virtual   : BEV features resampled onto the virtual image plane (ground-plane ray sampling,
                        done by rendering/neural_renderer.py with numpy; no oracle),
      * prev_image    : previously rendered view (zeros when absent), a recurrent input,
      * visibility    : BEV visibility resampled to the virtual view (1 = observed evidence),
      * pose_code     : virtual camera pose encoding (``pose_encoding``),
      * six_view      : per-camera pooled backbone features of the six input cameras,
      * state         : bottleneck ConvGRU hidden state carried across steps (recurrent).
    No teacher or target image is an input. Teacher images are used only as supervision in training.

Torch is imported GUARDED. Parameter counts are mirrored analytically in training/budget.py
(novel_view_unet_budget); a torch-gated test cross-checks them when torch is installed.

NOT IMPLEMENTED: latent conditional flow matching / mean-flow generator (``LatentFlowMatchingRenderer``
is a stub that raises). It is a documented design only; see docs/RESEARCH.md section 5.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import numpy as np

from .lss_bev import TORCH_AVAILABLE, ConvGRUCell, _Base, _require_torch

__all__ = ["pose_encoding", "NovelViewUNet", "LatentFlowMatchingRenderer", "POSE_DIM"]

if TORCH_AVAILABLE:  # pragma: no branch
    import torch
    import torch.nn.functional as F
    from torch import nn

POSE_DIM = 16


def pose_encoding(T_ego_virtual: np.ndarray, K: np.ndarray, width: int, height: int) -> np.ndarray:
    """16-d pose code: rotation (9, row-major) + translation (3, metres) + normalised intrinsics (4).

    Intrinsics are normalised as ``fx/W, fy/H, cx/W, cy/H`` so the code is resolution-independent.
    Translation is kept in metres (no scaling) so the caller must use consistent frames.
    """
    T = np.asarray(T_ego_virtual, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    code = np.concatenate([
        T[:3, :3].reshape(-1),
        T[:3, 3],
        np.array([K[0, 0] / width, K[1, 1] / height, K[0, 2] / width, K[1, 2] / height]),
    ])
    assert code.shape == (POSE_DIM,)
    return code.astype(np.float32)


class _DoubleConv(_Base):
    def __init__(self, cin: int, cout: int):
        _require_torch()
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x: Any) -> Any:
        x = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(x)))


class NovelViewUNet(_Base):
    """Conditional recurrent U-Net. Output RGB in [0, 1] (sigmoid), shape (B, 3, H, W).

    ``init``: ``"he_normal"`` (default, as declared by configs/renderer.yaml ``novel_view_unet.init``) or
    ``"default"`` (PyTorch's own init). With PyTorch's default init the untrained eval-mode output collapses to
    an almost constant image (measured: mean abs change 0.001 intensity levels across different inputs, vs
    about 16 with He init), so the default here is He. Input must have H and W divisible by 8.
    """

    def __init__(self, in_bev_channels: int = 32, in_prev_image_channels: int = 3,
                 in_visibility_channels: int = 1, pose_dim: int = POSE_DIM, six_view_dim: int = 64,
                 view_code_dim: int = 64, base_width: int = 16, gru_hidden: int = 64,
                 out_channels: int = 3, num_cams: int = 6, init: str = "he_normal"):
        _require_torch()
        super().__init__()
        if init not in ("he_normal", "default"):
            raise ValueError("init must be 'he_normal' or 'default'")
        w = base_width
        self.num_cams = num_cams
        self.six_view_dim = six_view_dim
        self.gru_hidden = gru_hidden
        in_c = in_bev_channels + in_prev_image_channels + in_visibility_channels
        c0, c1, c2, c3 = w, 2 * w, 4 * w, 8 * w
        self.pose_mlp1 = nn.Linear(pose_dim, view_code_dim)
        self.pose_mlp2 = nn.Linear(view_code_dim, view_code_dim)
        self.six_view_proj = nn.Linear(num_cams * six_view_dim, view_code_dim)
        self.bottleneck_inject = nn.Linear(view_code_dim, c3)
        self.enc0 = _DoubleConv(in_c, c0)
        self.enc1 = _DoubleConv(c0, c1)
        self.enc2 = _DoubleConv(c1, c2)
        self.enc3 = _DoubleConv(c2, c3)
        self.recurrent = ConvGRUCell(c3, gru_hidden)
        self.recurrent_fuse = nn.Conv2d(gru_hidden, c3, 1)
        self.dec2 = _DoubleConv(c3 + c2, c2)
        self.dec1 = _DoubleConv(c2 + c1, c1)
        self.dec0 = _DoubleConv(c1 + c0, c0)
        self.out = nn.Conv2d(c0, out_channels, 1)
        if init == "he_normal":
            self._he_init()

    def _he_init(self) -> None:
        """He-normal (fan_in, ReLU gain) for conv and linear weights, zero biases. BatchNorm is left at its
        default (weight 1, bias 0, running stats 0/1). Uses the global torch RNG: callers seed it."""
        for mod in self.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, bev_virtual: Any, prev_image: Any, visibility: Any, pose_code: Any,
                six_view: Any, state: Optional[Any] = None) -> Tuple[Any, Any]:
        """
        Args:
            bev_virtual: (B, in_bev, H, W); prev_image: (B, 3, H, W); visibility: (B, 1, H, W)
            pose_code: (B, POSE_DIM); six_view: (B, num_cams, six_view_dim) pooled per camera
            state: optional (B, gru_hidden, H/8, W/8) recurrent state from the previous step
        Returns:
            (rgb (B, 3, H, W) in [0, 1], new_state (B, gru_hidden, H/8, W/8))
        """
        B = bev_virtual.shape[0]
        x = torch.cat([bev_virtual, prev_image, visibility], dim=1)
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        code = F.relu(self.pose_mlp1(pose_code))
        code = self.pose_mlp2(code) + self.six_view_proj(six_view.reshape(B, -1))
        e3 = e3 + self.bottleneck_inject(F.relu(code))[:, :, None, None]
        if state is None:
            state = e3.new_zeros(B, self.gru_hidden, e3.shape[2], e3.shape[3])
        state = self.recurrent(e3, state)
        e3 = e3 + self.recurrent_fuse(state)
        d = self.dec2(torch.cat([F.interpolate(e3, scale_factor=2, mode="bilinear", align_corners=False), e2], 1))
        d = self.dec1(torch.cat([F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False), e1], 1))
        d = self.dec0(torch.cat([F.interpolate(d, scale_factor=2, mode="bilinear", align_corners=False), e0], 1))
        return torch.sigmoid(self.out(d)), state


class LatentFlowMatchingRenderer:
    """NOT IMPLEMENTED. Design placeholder for a latent conditional flow-matching / mean-flow renderer.

    Intended design (documented only, see docs/RESEARCH.md section 5): image VAE encoder/decoder, small
    temporal transformer conditioned on the same BEV/six-view features and on the previous generated
    latent after noising, optional classifier-free guidance. Not justified until the U-Net baseline has
    held-out evaluation. Constructing this class always raises.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        raise NotImplementedError(
            "NOT IMPLEMENTED: latent flow matching / mean-flow renderer is a design-only placeholder "
            "(docs/RESEARCH.md section 5). Use NovelViewUNet (P4 first stage)."
        )
