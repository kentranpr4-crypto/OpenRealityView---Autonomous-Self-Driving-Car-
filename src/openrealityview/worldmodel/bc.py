"""Behaviour-cloning baseline on the same frozen token features.

    tokens (B, 6, K, D_enc) -> own trainable projector -> attention pooling -> concat(nav embedding) -> MLP -> tanh
    output (B, chunk, 2) in [-1, 1]; chunk = 1 gives a single action per call.

Memoryless: it sees only the current frame (no history), which is the standard BC comparison for the JEPA planner.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .model import AttentionPool

__all__ = ["BCPolicy"]


class BCPolicy(nn.Module):
    def __init__(self, *, enc_dim: int, n_cams: int = 6, n_tokens: int = 8, d: int = 128, n_queries: int = 4,
                 nav_dim: int = 11, nav_hidden: int = 32, hidden: int = 256, chunk: int = 1, action_dim: int = 2,
                 encoder: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.n_cams = int(n_cams)
        self.S = self.n_cams * int(n_tokens)
        self.d = int(d)
        self.chunk = int(chunk)
        self.action_dim = int(action_dim)
        self.nav_dim = int(nav_dim)
        self.projector = nn.Linear(enc_dim, d)
        self.pool = AttentionPool(self.S, d, n_queries)
        self.nav = nn.Sequential(nn.Linear(nav_dim, nav_hidden), nn.GELU())
        in_dim = (n_queries + 1) * d + nav_hidden
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, self.chunk * self.action_dim))
        # optional frozen (or trainable, for the scratch ablation) encoder used only by act() / trainer image batches
        self.encoder = encoder

    def forward(self, tokens: torch.Tensor, nav: torch.Tensor) -> torch.Tensor:
        """tokens (B, 6, K, D_enc), nav (B, nav_dim) -> actions (B, chunk, action_dim) in [-1, 1]."""
        b = tokens.shape[0]
        z = self.projector(tokens).reshape(b, self.S, self.d)
        h = torch.cat([self.pool(z), self.nav(nav)], dim=-1)
        return torch.tanh(self.mlp(h)).reshape(b, self.chunk, self.action_dim)

    @torch.no_grad()
    def act(self, obs, nav) -> tuple:
        """obs: uint8 (6, 3, H, W) images (needs ``encoder``) or float (6, K, D_enc) tokens. nav: (nav_dim,).
        Returns (action (2,) float32, info dict)."""
        device = next(self.parameters()).device
        if not torch.is_tensor(obs):
            obs = torch.as_tensor(np.asarray(obs))
        obs = obs.to(device)
        if obs.dtype == torch.uint8:
            if self.encoder is None:
                raise ValueError("uint8 images need an encoder; pass cached float tokens instead")
            tokens = self.encoder.encode(obs.unsqueeze(0))
        else:
            tokens = obs.float().unsqueeze(0)
        nav_t = torch.as_tensor(np.asarray(nav), dtype=torch.float32).reshape(1, self.nav_dim).to(device)
        out = self.forward(tokens.to(device), nav_t)[0]  # (chunk, 2)
        info = {"chunk": out.detach().clone()}
        return out[0].cpu().numpy().astype(np.float32), info
