"""Heads on the world-model latent: safety/progress cost heads and the BEV occupancy probe.

CostHeads(z (N, S, d), nav (N, nav_dim)) -> dict:
    collision_logit (N,), offroad_logit (N,), progress (N,)   progress in metres per control step.
EnsembleCostHeads: M CostHeads with separate weights. forward returns the committee mean under the same three keys
    (probabilities are averaged, then turned back into logits) plus ``members``: the same keys with shape (M, N).
    Member m is trained without the scenes with scene_index % M == m (WorldModelSystem.compute), a K-fold committee.
PolicyHead(z (N, S, d), nav (N, nav_dim)) -> (N, 2) in [-1, 1]: behaviour prior in latent space. It reads z.detach(), so
    it never shapes the latent; unlike the BC baseline it can be evaluated on imagined states.
OccupancyProbe(z (N, S, d)) -> (occ_logits (N, 3, gh, gw), drivable_logit (N, 1, gh, gw)), gh x gw = 60 x 40 at 1 m.
    Probe ``detach_input=True`` (default): it reads z.detach(), so the probe loss never shapes the latent.
    ``upsample(logits, factor=4)`` gives the 240 x 160 visualisation grid (nearest).

The probe is a learned-query cross-attention decoder: one learned query per BEV cell attends over the S tokens. It has
no camera-geometry prior, so it can only learn what the 2x4 pooled tokens encode (see report).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import AttentionPool

__all__ = ["CostHeads", "EnsembleCostHeads", "PolicyHead", "OccupancyProbe"]


class CostHeads(nn.Module):
    def __init__(self, *, n_tokens: int, d: int, nav_dim: int = 11, n_queries: int = 4, hidden: int = 128,
                 nav_hidden: int = 32) -> None:
        super().__init__()
        self.pool = AttentionPool(n_tokens, d, n_queries)
        self.nav = nn.Sequential(nn.Linear(nav_dim, nav_hidden), nn.GELU())
        in_dim = (n_queries + 1) * d + nav_hidden
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 3)

    def forward(self, z: torch.Tensor, nav: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = torch.cat([self.pool(z), self.nav(nav)], dim=-1)
        o = self.out(self.mlp(h))
        return {"collision_logit": o[..., 0], "offroad_logit": o[..., 1], "progress": o[..., 2]}


class EnsembleCostHeads(nn.Module):
    def __init__(self, n_members: int, **kw) -> None:
        super().__init__()
        if int(n_members) < 2:
            raise ValueError("an ensemble needs at least 2 members (use CostHeads)")
        self.members = nn.ModuleList([CostHeads(**kw) for _ in range(int(n_members))])

    def forward(self, z: torch.Tensor, nav: torch.Tensor) -> Dict[str, torch.Tensor]:
        outs = [m(z, nav) for m in self.members]
        stack = {k: torch.stack([o[k] for o in outs]) for k in ("collision_logit", "offroad_logit", "progress")}
        out = {k: torch.logit(torch.sigmoid(stack[k]).mean(dim=0), eps=1e-6) for k in ("collision_logit", "offroad_logit")}
        out["progress"] = stack["progress"].mean(dim=0)
        out["members"] = stack
        return out


class PolicyHead(nn.Module):
    def __init__(self, *, n_tokens: int, d: int, nav_dim: int = 11, n_queries: int = 4, hidden: int = 256,
                 nav_hidden: int = 32, action_dim: int = 2) -> None:
        super().__init__()
        self.pool = AttentionPool(n_tokens, d, n_queries)
        self.nav = nn.Sequential(nn.Linear(nav_dim, nav_hidden), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear((n_queries + 1) * d + nav_hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, action_dim))

    def forward(self, z: torch.Tensor, nav: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(torch.cat([self.pool(z.detach()), self.nav(nav)], dim=-1)))


class OccupancyProbe(nn.Module):
    def __init__(self, *, n_tokens: int, d: int, grid_hw: Tuple[int, int] = (60, 40), dq: int = 32,
                 detach_input: bool = True, n_classes: int = 3) -> None:
        super().__init__()
        self.grid_hw = (int(grid_hw[0]), int(grid_hw[1]))
        self.dq = int(dq)
        self.detach_input = bool(detach_input)
        self.n_classes = int(n_classes)
        n_cells = self.grid_hw[0] * self.grid_hw[1]
        self.kv = nn.Linear(d, 2 * self.dq)
        self.key_pos = nn.Parameter(torch.randn(n_tokens, self.dq) * 0.02)
        self.queries = nn.Parameter(torch.randn(n_cells, self.dq) * 0.1)
        self.readout = nn.Sequential(nn.LayerNorm(self.dq), nn.Linear(self.dq, self.dq), nn.GELU(),
                                     nn.Linear(self.dq, self.n_classes + 1))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.detach_input:
            z = z.detach()
        k, v = self.kv(z).chunk(2, dim=-1)  # (N, S, dq)
        k = k + self.key_pos
        scores = torch.einsum("pd,nsd->nps", self.queries, k) / (self.dq ** 0.5)
        attn = scores.softmax(dim=-1)
        read = torch.einsum("nps,nsd->npd", attn, v)  # (N, P, dq)
        out = self.readout(read)  # (N, P, 1 + 3)
        gh, gw = self.grid_hw
        grid = out.reshape(out.shape[0], gh, gw, out.shape[-1]).permute(0, 3, 1, 2)
        return grid[:, : self.n_classes], grid[:, self.n_classes:]

    @staticmethod
    def upsample(logits: torch.Tensor, factor: int = 4) -> torch.Tensor:
        """Nearest-neighbour upsampling for display: (B, C, gh, gw) -> (B, C, gh*f, gw*f)."""
        return F.interpolate(logits, scale_factor=factor, mode="nearest")
