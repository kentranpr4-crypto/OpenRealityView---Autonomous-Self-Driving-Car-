"""TD-MPC2-style pieces: a cost-to-go value head and its TD(0) loss on logged windows.

Used by the shared WorldModelSystem (worldmodel/trainer.py) only when the config's ``value.enabled`` is true (profile
``abl_tdmpc`` in configs/p6_worldmodel.yaml), and by the shared planner as the terminal term gamma^H * V(z_H)
(worldmodel/planner.py, ``WorldModelCost(value_head=...)``). The other TD-MPC2 ingredient, latent consistency against a
stop-grad target, is a config switch of the shared WorldModel (``stopgrad_target: true``, ``lambda_sigreg: 0``).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from openrealityview.worldmodel.model import AttentionPool

__all__ = ["ValueHead", "value_td_loss"]


class ValueHead(nn.Module):
    """TD-MPC2-style cost-to-go V(z, nav) -> (N,): the discounted planner cost of the states AFTER this one.

    Trained by TD on logged windows (WorldModelSystem.compute); used by the planner as the terminal term
    gamma^H * V(z_H-1) (worldmodel/planner.py). Off unless the config's ``value.enabled`` is true.
    """

    def __init__(self, *, n_tokens: int, d: int, nav_dim: int = 11, n_queries: int = 4, hidden: int = 128,
                 nav_hidden: int = 32) -> None:
        super().__init__()
        self.pool = AttentionPool(n_tokens, d, n_queries)
        self.nav = nn.Sequential(nn.Linear(nav_dim, nav_hidden), nn.GELU())
        in_dim = (n_queries + 1) * d + nav_hidden
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor, nav: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([self.pool(z), self.nav(nav)], dim=-1))[..., 0]


def value_td_loss(value: nn.Module, cfg: dict, z: torch.Tensor, batch: dict, h: int, t: int) -> torch.Tensor:
    """TD(0) on the logged window: V(z_r) ~ c_{r+1} + gamma * V(z_{r+1}) for rows r = h .. t-2, where c is the
    planner's per-state cost from the labels (w_col * collision + w_off * offroad - w_prog * progress) and the
    bootstrap V(z_{r+1}) is detached. The value is that of the logged (noisy-expert) behaviour, not of the planner:
    an offline approximation of TD-MPC2's value learning."""
    pc = cfg["planner"]
    gamma = float((cfg.get("value") or {}).get("gamma") or pc["gamma"])
    b, s, d = z.shape[0], z.shape[-2], z.shape[-1]
    n = t - 1 - h
    cost = (float(pc["w_collision"]) * batch["collision"][:, h + 1:t] + float(pc["w_offroad"]) * batch["offroad"][:, h + 1:t]
            - float(pc["w_progress"]) * batch["progress"][:, h + 1:t])  # (B, n)
    nav = batch["nav"]
    if (cfg.get("train") or {}).get("nav_mode", "future") == "current":  # nav of frame h-1 held, as in the planner
        nav = nav[:, h - 1:h].expand(b, t, -1)
    v = value(z[:, h:t - 1].reshape(b * n, s, d), nav[:, h:t - 1].reshape(b * n, -1)).reshape(b, n)
    with torch.no_grad():
        v_next = value(z[:, h + 1:t].reshape(b * n, s, d), nav[:, h + 1:t].reshape(b * n, -1)).reshape(b, n)
    target = cost + gamma * v_next
    return torch.nn.functional.mse_loss(v, target)
