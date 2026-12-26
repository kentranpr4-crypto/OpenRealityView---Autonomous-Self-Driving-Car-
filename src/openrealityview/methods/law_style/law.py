"""LAW-style baseline: behaviour cloning with an auxiliary latent world-model loss (training only).

The BC policy (openrealityview/worldmodel/bc.py) is unchanged and is the only thing saved and evaluated. During training a small
predictor reads BC's own projected tokens of the current frame plus the executed action and predicts the projected
tokens of the next frame (target detached, as in LAW's latent prediction). The gradient of that prediction loss shapes
BC's projector, so the policy's representation is trained to be predictive of the next frame. This is the "world model
as an auxiliary loss for an end-to-end policy" use, against the main project's "world model for planning" use.

    LawAux(z (B, S, d), action (B, 2)) -> z_next_pred (B, S, d)
    law_train_step(policy, aux, optimizer, batch, n_hist, chunk, w_aux, grad_clip) -> {"bc", "law_aux", "law_total"}

An approximation of LAW (single-step latent prediction on cached frozen features, no view-latent decoder).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from openrealityview.worldmodel.bc import BCPolicy
from openrealityview.worldmodel.losses import bc_loss, prediction_loss

__all__ = ["LawAux", "law_train_step", "build_law_aux"]


class LawAux(nn.Module):
    def __init__(self, *, d: int, n_tokens: int, action_dim: int = 2, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.action = nn.Linear(action_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d))
        layer = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=4 * d, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, d)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = z + self.pos + self.action(action).unsqueeze(1)
        return z + self.out(self.blocks(x))  # residual: predict the change from the current frame


def build_law_aux(cfg: dict, policy: BCPolicy) -> LawAux:
    lc = cfg.get("law") or {}
    return LawAux(d=policy.d, n_tokens=policy.S, action_dim=policy.action_dim, n_layers=int(lc.get("n_layers", 2)),
                  n_heads=int(lc.get("n_heads", 4)))


def law_train_step(policy: BCPolicy, aux: LawAux, optimizer: torch.optim.Optimizer, batch: dict, n_hist: int,
                   chunk: int = 1, w_aux: float = 1.0, grad_clip: Optional[float] = None) -> dict:
    """BC on the current frame c = n_hist-1 (target: expert actions) + w_aux * next-latent prediction from frame c to
    c+1 under the EXECUTED action a_c (the transition that actually happened)."""
    policy.train()
    aux.train()
    c = int(n_hist) - 1
    feats = batch["feats"]
    if c + 1 >= feats.shape[1] or c + chunk > batch["expert_actions"].shape[1]:
        raise ValueError("window too short for LAW (needs frame c+1 and the action chunk)")
    b = feats.shape[0]
    optimizer.zero_grad(set_to_none=True)
    pred_a = policy(feats[:, c], batch["nav"][:, c])
    loss_bc = bc_loss(pred_a, batch["expert_actions"][:, c:c + chunk])
    z_c = policy.projector(feats[:, c]).reshape(b, policy.S, policy.d)
    with torch.no_grad():
        z_next = policy.projector(feats[:, c + 1]).reshape(b, policy.S, policy.d)
    loss_aux = prediction_loss(aux(z_c, batch["actions"][:, c]), z_next)
    total = loss_bc + float(w_aux) * loss_aux
    total.backward()
    if grad_clip:
        params = [p for g in optimizer.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
    optimizer.step()
    return {"bc": float(loss_bc.detach()), "law_aux": float(loss_aux.detach()), "law_total": float(total.detach())}
