"""Token-grid pooling: the feature cache stores the 2x4 token grid; a profile may use a coarser grid (e.g. 2x2).

Pooling is adaptive average pooling of the per-camera token grid (row-major (gh, gw) flattening, the same order that
``TokenEncoder.encode`` produces). It happens at LOAD time: in the window dataset (cached feats -> model grid) and in
``PooledEncoder`` (image -> encoder grid -> model grid). The cache format itself is never changed.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["pool_tokens", "PooledEncoder", "grid_tuple"]


def grid_tuple(grid: Sequence[int]) -> Tuple[int, int]:
    if len(grid) != 2:
        raise ValueError(f"grid must have two entries, got {grid!r}")
    g = (int(grid[0]), int(grid[1]))
    if g[0] < 1 or g[1] < 1:
        raise ValueError(f"grid entries must be >= 1, got {g}")
    return g


def pool_tokens(tokens: torch.Tensor, src_grid: Sequence[int], dst_grid: Sequence[int]) -> torch.Tensor:
    """(..., K_src, D) -> (..., K_dst, D) by adaptive average pooling over the (gh, gw) token grid.

    ``K_src = src_grid[0] * src_grid[1]`` tokens in row-major order. ``dst_grid == src_grid`` returns ``tokens``
    unchanged. For 2x4 -> 2x2 this is the mean of adjacent column pairs (bins [0,2), [2,4)).
    """
    src = grid_tuple(src_grid)
    dst = grid_tuple(dst_grid)
    if tokens.shape[-2] != src[0] * src[1]:
        raise ValueError(f"tokens have K={tokens.shape[-2]}, src_grid {src} needs {src[0] * src[1]}")
    if src == dst:
        return tokens
    lead = tokens.shape[:-2]
    d = tokens.shape[-1]
    x = tokens.reshape(-1, src[0], src[1], d).permute(0, 3, 1, 2)  # (N, D, gh, gw)
    y = F.adaptive_avg_pool2d(x, dst)  # (N, D, dh, dw)
    return y.permute(0, 2, 3, 1).reshape(*lead, dst[0] * dst[1], d)


class PooledEncoder(nn.Module):
    """Wraps a token encoder whose grid is finer than the model grid. ``encode`` = pool(inner.encode(images))."""

    def __init__(self, encoder: nn.Module, grid: Sequence[int]) -> None:
        super().__init__()
        self.inner = encoder
        self.src_grid = grid_tuple(encoder.grid)
        self.grid = grid_tuple(grid)
        self.enc_dim = int(encoder.enc_dim)
        self.n_cams = int(encoder.n_cams)
        self.frozen = bool(encoder.frozen)

    @property
    def n_tokens(self) -> int:
        return self.grid[0] * self.grid[1]

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return pool_tokens(self.inner.encode(images), self.src_grid, self.grid)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.encode(images)
