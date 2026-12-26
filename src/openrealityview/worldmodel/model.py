"""Action-conditioned latent world model over a 6-camera token grid (JEPA-style).

Shapes (B = batch, T = history + horizon frames, 6 = cameras, K = tokens per camera, S = 6K, d = latent dim)::

    tokens        (B, T, 6, K, D_enc)   frozen-encoder features (or from a trainable encoder)
    z = latent()  (B, T, S, d)          per-token projector output (no positional/camera embedding inside the latent)
    actions       (B, T-1, 2)           action a_t = [steering, throttle_brake] applied between frames t and t+1
    nav           (B, T, nav_dim)       navigation vector per frame (nav_dim is a parameter; default 11)
    predict_next  (B, h, S, d), (B, 2), (B, nav) -> (B, S, d)     residual one-step predictor, h == history
    rollout       (B, h, S, d), (B, H, 2), (B, H, nav) | (B, nav) -> (B, H, S, d)   autoregressive

Learned camera/token positions and the action/nav tokens live in the predictor input sequence only. They are NOT added
to the latent, so the frozen-target mode has a truly fixed target (see ENGINEERING note in the package README).

Target modes (``target_mode``):
  frozen  fixed (non-trainable) projection of the frozen features; target = same projection. No anti-collapse needed.
  sigreg  trainable projector; target = projector(features_{t+1}) with gradients (or stop-grad if stopgrad_target);
          loss += lambda * SIGReg(z).
  ema     trainable online projector; target = EMA copy of the projector (momentum m), no gradient.
  none    trainable projector, no anti-collapse term. Negative control, expected to collapse.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn

from .losses import SIGReg, prediction_loss

__all__ = ["TARGET_MODES", "TokenProjector", "WorldModel", "AttentionPool", "ema_update", "fixed_projection"]

TARGET_MODES = ("frozen", "sigreg", "ema", "none")


def fixed_projection(enc_dim: int, d: int, seed: int = 0) -> torch.Tensor:
    """(d, enc_dim) fixed matrix: identity when enc_dim == d, else a seeded semi-orthogonal random matrix."""
    if enc_dim == d:
        return torch.eye(d)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        w = torch.empty(d, enc_dim)
        nn.init.orthogonal_(w)  # orthonormal rows when d < enc_dim (a projection); columns when d > enc_dim
    return w


class TokenProjector(nn.Module):
    """Per-token linear projection D_enc -> d. ``fixed=True`` freezes it to ``fixed_projection`` (no bias)."""

    def __init__(self, enc_dim: int, d: int, fixed: bool = False, seed: int = 0) -> None:
        super().__init__()
        self.fixed = bool(fixed)
        self.linear = nn.Linear(enc_dim, d, bias=not self.fixed)
        if self.fixed:
            with torch.no_grad():
                self.linear.weight.copy_(fixed_projection(enc_dim, d, seed))
            self.linear.requires_grad_(False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.linear(tokens)


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, momentum: float) -> None:
    """target <- momentum * target + (1 - momentum) * online, parameter-wise."""
    if not 0.0 <= momentum <= 1.0:
        raise ValueError("momentum must be in [0, 1]")
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(momentum).add_(po.detach(), alpha=1.0 - momentum)


class AttentionPool(nn.Module):
    """Learned-query attention pooling over S tokens with learned token positions. Output (N, (Q+1)*d): Q pooled
    vectors and the mean token."""

    def __init__(self, n_tokens: int, d: int, n_queries: int = 4) -> None:
        super().__init__()
        self.d = int(d)
        self.n_queries = int(n_queries)
        self.pos = nn.Parameter(torch.randn(n_tokens, d) * 0.02)
        self.query = nn.Parameter(torch.randn(n_queries, d) * 0.02)
        self.key = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # z (N, S, d)
        x = self.norm(z)
        k = self.key(x + self.pos)
        scores = torch.einsum("qd,nsd->nqs", self.query, k) / (self.d ** 0.5)
        attn = scores.softmax(dim=-1)
        pooled = torch.einsum("nqs,nsd->nqd", attn, x)  # (N, Q, d)
        mean = x.mean(dim=1, keepdim=True)  # (N, 1, d)
        return torch.cat([pooled, mean], dim=1).reshape(z.shape[0], -1)


class WorldModel(nn.Module):
    """Projector + transformer predictor + target path (see module docstring)."""

    def __init__(self, *, enc_dim: int, n_cams: int = 6, n_tokens: int = 8, d: int = 128, n_layers: int = 4,
                 n_heads: int = 4, history: int = 2, nav_dim: int = 11, action_dim: int = 2,
                 target_mode: str = "sigreg", stopgrad_target: bool = False, ema_momentum: float = 0.996,
                 lambda_sigreg: float = 0.01, sigreg_slices: int = 256, sigreg_max_samples: Optional[int] = 512,
                 mlp_ratio: int = 4, dropout: float = 0.0, seed: int = 0) -> None:
        super().__init__()
        if target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode must be one of {TARGET_MODES}, got {target_mode!r}")
        if d % n_heads:
            raise ValueError("d must be divisible by n_heads")
        if history < 1:
            raise ValueError("history must be >= 1")
        self.enc_dim = int(enc_dim)
        self.n_cams = int(n_cams)
        self.K = int(n_tokens)
        self.S = self.n_cams * self.K
        self.d = int(d)
        self.history = int(history)
        self.nav_dim = int(nav_dim)
        self.action_dim = int(action_dim)
        self.target_mode = target_mode
        self.stopgrad_target = bool(stopgrad_target)
        self.ema_momentum = float(ema_momentum)
        self.lambda_sigreg = float(lambda_sigreg)

        self.projector = TokenProjector(self.enc_dim, self.d, fixed=(target_mode == "frozen"), seed=seed)
        self.target_projector: Optional[TokenProjector] = None
        if target_mode == "ema":
            self.target_projector = copy.deepcopy(self.projector)
            self.target_projector.requires_grad_(False)

        self.action_emb = nn.Linear(self.action_dim, self.d)
        self.nav_emb = nn.Linear(self.nav_dim, self.d)
        seq_len = self.history * self.S + 2  # history frames, action token, nav token
        self.pos = nn.Parameter(torch.randn(1, seq_len, self.d) * 0.02)
        layer = nn.TransformerEncoderLayer(self.d, n_heads, self.d * mlp_ratio, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.predictor = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(self.d)
        self.head = nn.Linear(self.d, self.d)
        # small (not zero) init: the residual starts near identity, and gradients reach the predictor from step 0
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.sigreg = SIGReg(num_slices=sigreg_slices, max_samples=sigreg_max_samples)

    # ------------------------------------------------------------------ latents
    def latent(self, tokens: torch.Tensor, target: bool = False) -> torch.Tensor:
        """(..., 6, K, D_enc) -> (..., S, d) with the online projector, or with the target path if ``target``."""
        lead = tokens.shape[:-3]
        if target and self.target_mode == "ema":
            with torch.no_grad():
                z = self.target_projector(tokens)
        elif target and (self.target_mode == "frozen" or (self.target_mode == "sigreg" and self.stopgrad_target)):
            with torch.no_grad():
                z = self.projector(tokens)
        else:  # online path; for "sigreg"/"none" this is also the (gradient-carrying) target path
            z = self.projector(tokens)
        return z.reshape(*lead, self.S, z.shape[-1])

    # ------------------------------------------------------------------ prediction
    def predict_next(self, z_hist: torch.Tensor, action: torch.Tensor, nav: torch.Tensor) -> torch.Tensor:
        """One step: z_hist (B, h, S, d), action (B, 2), nav (B, nav_dim) -> z_next (B, S, d)."""
        b, h, s, d = z_hist.shape
        if h != self.history:
            raise ValueError(f"history length {h} != model history {self.history}")
        x = z_hist.reshape(b, h * s, d)
        a_tok = self.action_emb(action).unsqueeze(1)
        n_tok = self.nav_emb(nav).unsqueeze(1)
        seq = torch.cat([x, a_tok, n_tok], dim=1) + self.pos
        out = self.predictor(seq)
        last = out[:, (h - 1) * s: h * s]
        return z_hist[:, -1] + self.head(self.out_norm(last))

    def rollout(self, z_hist: torch.Tensor, actions: torch.Tensor, nav: torch.Tensor) -> torch.Tensor:
        """Autoregressive rollout. actions (B, H, 2); nav (B, H, nav_dim) per step or (B, nav_dim) constant.
        Returns (B, H, S, d)."""
        n_steps = actions.shape[1]
        hist = z_hist
        outs = []
        for k in range(n_steps):
            nav_k = nav if nav.dim() == 2 else nav[:, k]
            z_next = self.predict_next(hist, actions[:, k], nav_k)
            outs.append(z_next)
            hist = torch.cat([hist[:, 1:], z_next.unsqueeze(1)], dim=1)
        return torch.stack(outs, dim=1)

    # ------------------------------------------------------------------ training forward
    def forward(self, tokens: torch.Tensor, actions: torch.Tensor, nav: torch.Tensor,
                target_tokens: Optional[torch.Tensor] = None, *, nav_mode: str = "future",
                state_valid: Optional[torch.Tensor] = None) -> dict:
        """Teacher-forced one-step loss and H-step rollout loss over a window of T = history + H frames.

        ``nav_mode`` of the multi-step rollout: "current" holds the nav of frame h-1 for every step, as the planner does;
        "future" feeds the logged nav of each step (p6run1), which leaks the later ego speed (docs/P6_REPORT.md 5.1).
        ``state_valid`` (B, T) bool: frames without a real observation (absorbed states) are left out of every loss here.

        tokens (B, T, 6, K, D); actions (B, T-1, 2); nav (B, T, nav_dim); target_tokens optional (B, T, 6, K, D)
        (used by the EMA-scratch ablation; defaults to ``tokens``). Returns tensors (losses keep their graph).
        """
        h = self.history
        b, t = tokens.shape[0], tokens.shape[1]
        n_roll = t - h
        if n_roll < 1:
            raise ValueError(f"need T >= history + 1 (T={t}, history={h})")
        if nav_mode not in ("current", "future"):
            raise ValueError(f"nav_mode must be 'current' or 'future', got {nav_mode!r}")
        if actions.shape[1] != t - 1 or nav.shape[1] != t:
            raise ValueError("actions must be (B, T-1, 2) and nav (B, T, nav_dim)")
        z = self.latent(tokens)  # (B, T, S, d)
        zt = self.latent(target_tokens if target_tokens is not None else tokens, target=True)  # (B, T, S, d)
        tgt = zt[:, h:t]  # (B, K, S, d): frames h .. T-1

        # teacher-forced windows k = 0..K-1 : history frames k..k+h-1, action/nav index h-1+k, target frame h+k
        idx = torch.arange(n_roll, device=tokens.device)[:, None] + torch.arange(h, device=tokens.device)[None]
        hist_w = z[:, idx]  # (B, K, h, S, d)
        act_w = actions[:, h - 1:]  # (B, K, 2)
        nav_w = nav[:, h - 1:t - 1]  # (B, K, nav)
        pred1 = self.predict_next(hist_w.reshape(b * n_roll, h, self.S, self.d),
                                  act_w.reshape(b * n_roll, -1), nav_w.reshape(b * n_roll, -1))
        pred1 = pred1.reshape(b, n_roll, self.S, self.d)
        tgt_valid = None if state_valid is None else state_valid[:, h:t]
        loss_1 = prediction_loss(pred1, tgt, tgt_valid)

        # multi-step rollout from the first h ground-truth frames
        z_roll = self.rollout(z[:, :h], act_w, nav[:, h - 1] if nav_mode == "current" else nav_w)  # (B, K, S, d)
        loss_roll = prediction_loss(z_roll, tgt, tgt_valid)

        if self.target_mode == "sigreg":
            sig = self.sigreg(z if state_valid is None else z[state_valid])  # raw; lambda is applied by the trainer
        else:
            sig = z.new_zeros(())
        return {
            "z_online": z,
            "z_target": zt,
            "z_roll": z_roll,
            "pred_1step": loss_1,
            "pred_rollout": loss_roll,
            "sigreg_raw": sig,
        }

    @torch.no_grad()
    def update_target(self) -> None:
        if self.target_mode == "ema":
            ema_update(self.target_projector, self.projector, self.ema_momentum)
