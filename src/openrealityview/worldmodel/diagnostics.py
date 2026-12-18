"""Collapse diagnostics and parameter accounting (no training side effects).

embedding_stats(z (..., d)) -> dict:
    n, dim             number of samples (flattened leading dims) and latent dimension
    mean_std           mean over dims of the per-dim standard deviation across samples (0 = fully collapsed)
    min_std            smallest per-dim standard deviation
    effective_rank     exp(entropy) of the normalised singular values of the centred latent matrix (1 = rank-1,
                       d = isotropic). Roy & Vetterli (2007) effective rank.
    mean_norm          mean L2 norm of the (uncentred) latents
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

__all__ = ["embedding_stats", "count_parameters", "parameter_table", "collapse_gates"]


@torch.no_grad()
def embedding_stats(z: torch.Tensor) -> Dict[str, float]:
    x = z.detach().reshape(-1, z.shape[-1]).double()
    n, d = x.shape
    if n < 2:
        raise ValueError("need at least 2 samples for embedding statistics")
    std = x.std(dim=0, unbiased=True)
    xc = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    total = float(s.sum())
    if total <= 0.0:
        erank = 0.0
    else:
        p = s / total
        p = p[p > 0]
        erank = math.exp(float(-(p * p.log()).sum()))
    return {
        "n": float(n),
        "dim": float(d),
        "mean_std": float(std.mean()),
        "min_std": float(std.min()),
        "effective_rank": float(erank),
        "mean_norm": float(x.norm(dim=-1).mean()),
    }


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))


def parameter_table(modules: Dict[str, nn.Module]) -> Dict[str, Dict[str, int]]:
    """Per-component counts: {name: {"total": ..., "trainable": ...}}."""
    return {
        name: {"total": count_parameters(m), "trainable": count_parameters(m, trainable_only=True)}
        for name, m in modules.items()
    }


def collapse_gates(val_stats: Dict[str, float], *, step: int, warmup_steps: int, init_effective_rank: Optional[float],
                   min_z_mean_std: float = 0.5, min_erank_frac: float = 0.25) -> Dict[str, object]:
    """H3 collapse gates on validation latent statistics (P6_SPEC section 2).

    * z_mean_std >= ``min_z_mean_std`` after the warm-up (``step >= warmup_steps``);
    * effective rank >= ``min_erank_frac`` x the effective rank at initialisation (step 0, before any update).
    A gate is ``None`` (pending) while it cannot be evaluated yet (inside warm-up, or no initial rank was recorded).
    ``val_stats`` holds ``z_mean_std`` and ``z_effective_rank`` (validation means; see the trainer).
    """
    warm = int(step) >= int(warmup_steps)
    z = float(val_stats["z_mean_std"]) if "z_mean_std" in val_stats else None
    er = float(val_stats["z_effective_rank"]) if "z_effective_rank" in val_stats else None
    frac = None
    if er is not None and init_effective_rank and init_effective_rank > 0:
        frac = er / float(init_effective_rank)
    z_pass = None if (z is None or not warm) else bool(z >= min_z_mean_std)
    er_pass = None if (frac is None or not warm) else bool(frac >= min_erank_frac)
    return {
        "warmup_done": bool(warm), "warmup_steps": int(warmup_steps), "step": int(step),
        "z_mean_std": z, "z_mean_std_min": float(min_z_mean_std), "z_mean_std_pass": z_pass,
        "effective_rank": er, "effective_rank_init": (None if not init_effective_rank else float(init_effective_rank)),
        "effective_rank_frac_of_init": frac, "effective_rank_min_frac": float(min_erank_frac),
        "effective_rank_pass": er_pass,
    }
