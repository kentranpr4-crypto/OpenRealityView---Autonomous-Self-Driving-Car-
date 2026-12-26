"""Training glue for the world model, cost heads, occupancy probe and BC baseline.

Operates on in-memory batch dicts (no disk I/O). Keys (window of T = history + H_train frames):

    feats      (B, T, 6, K, D_enc)   cached frozen-encoder tokens            (or)
    images     (B, T, 6, 3, H, W) uint8  raw frames; needs an encoder (frozen or trainable)
    actions    (B, T-1, 2)           a_t between frames t and t+1
    nav        (B, T, nav_dim)
    collision  (B, T) float, offroad (B, T) float, progress (B, T) float (metres per step)   [optional cost targets]
    occupancy  (B, T, 2, 240, 160) uint8   [optional probe target; or (B, T, 2, gh, gw) already on the probe grid]
    state_valid (B, T) bool, expert_valid (B, T-1) bool, scene_index (B,)   [absorbing windows / ensemble / prior]

Training targets for the cost heads and probe are taken at the rollout frames h .. T-1 (what the planner later
evaluates). Gradients from the cost heads flow into the latent; probe gradients do not (detach_input=True).
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import yaml

from .bc import BCPolicy
from .diagnostics import embedding_stats
from ..methods.tdmpc_style.value import ValueHead, value_td_loss
from .heads import CostHeads, EnsembleCostHeads, OccupancyProbe, PolicyHead
from .losses import bc_loss, cost_losses, downsample_bev_targets, probe_loss
from .model import WorldModel, ema_update
from .planner import CEMPlanner, WorldModelCost, WorldModelPlanner
from .tokens import PooledEncoder

__all__ = [
    "DEFAULT_CONFIG",
    "load_config",
    "WorldModelSystem",
    "build_optimizer",
    "wm_train_step",
    "bc_train_step",
    "build_bc_policy",
    "build_planner",
    "seed_everything",
]

DEFAULT_CONFIG = {
    "seed": 0,
    # grid = MODEL token grid (K = grid[0]*grid[1] per camera). cache_grid = grid the encoder / feature cache uses;
    # if it differs, tokens are average-pooled at load time (worldmodel.tokens.pool_tokens). Cache format is fixed 2x4.
    "encoder": {"name": "stub", "enc_dim": 32, "n_cams": 6, "grid": [2, 4], "cache_grid": [2, 4]},
    "world_model": {
        "d": 128, "n_layers": 4, "n_heads": 4, "history": 2, "nav_dim": 11, "action_dim": 2, "mlp_ratio": 4,
        "dropout": 0.0, "target_mode": "sigreg", "stopgrad_target": False, "ema_momentum": 0.996,
        "lambda_sigreg": 0.01, "sigreg_slices": 256, "sigreg_max_samples": 512,
    },
    # ensemble > 1: a K-fold committee of cost heads (its disagreement can be a planner cost, planner.w_uncertainty)
    "heads": {"n_queries": 4, "hidden": 128, "nav_hidden": 32, "ensemble": 1},
    # behaviour prior in latent space (heads.PolicyHead), used by the planner when enabled (planner.w_prior)
    "prior": {"enabled": False, "hidden": 256},
    "probe": {"grid_hw": [60, 40], "dq": 32, "detach_input": True, "factor": 4},
    "train": {
        "H_train": 3, "batch_size": 16, "lr": 3.0e-4, "weight_decay": 0.01, "grad_clip": 1.0,
        "steps": 1000, "eval_every": 100, "checkpoint_every": 500, "val_max_windows": 256,
        "w_pred": 1.0, "w_rollout": 1.0, "w_cost": 1.0, "w_probe": 1.0,
        "cost_pos_weight_collision": 4.0, "cost_pos_weight_offroad": 4.0, "drv_pos_weight": 1.0,
        "progress_huber_delta": 1.0,
        # slice 2. "auto": BCE pos_weight = neg/pos from the TRAIN split label counts, capped (fixed values above are
        # used only when "fixed"). drop_first_frame: remove the first (non-reproducible) frame of every scene.
        "cost_pos_weight_mode": "auto", "cost_pos_weight_cap": 50.0, "drop_first_frame": True,
        # slice 3: horizon cost labels. collision/offroad of state q = 1 if the terminal event lies within the next k
        # control steps (the step producing q included). k = 1 is the slice-2 label, which has no positives on p6v2
        # (terminal flags sit on the last row of each episode). See worldmodel/data.py.
        "cost_label_horizon_k": 5,
        # nav of the imagined steps: "current" = the nav at planning time, held (what the planner can know); "future" =
        # the logged nav of each step (p6run1; leaks the later ego speed, docs/P6_REPORT.md 5.1).
        "nav_mode": "current",
        # v2: windows may run past an incident (absorbed states, worldmodel/data.py); incident_sample_frac > 0 draws that
        # share of the training windows from those with an incident label.
        "terminal_absorbing": False, "incident_sample_frac": 0.0, "w_prior": 1.0,
        # collapse gates (H3): z_mean_std >= min after warm-up (fraction of steps); effective rank >= frac x init.
        "collapse_warmup_frac": 0.1, "collapse_min_z_mean_std": 0.5, "collapse_min_erank_frac": 0.25,
        # best-checkpoint selection on val total (bc: val bc). patience 0 = no early stop (equal-budget ablations).
        "early_stop_patience": 0, "early_stop_min_delta": 0.0,
    },
    "planner": {
        "horizon": 10, "population": 256, "elites": 32, "iterations": 6, "action_low": -1.0, "action_high": 1.0,
        "init_std": 0.5, "min_std": 0.05, "smooth_weight": 0.0, "seed": 0, "top_k": 5, "gamma": 0.95,
        "w_collision": 1.0, "w_offroad": 1.0, "w_progress": 0.5, "w_smooth": 0.0, "disable_safety": False,
        # v2 (all off by default): absorbing = an imagined incident lasts to the end of the plan and stops progress;
        # w_uncertainty x std of the step cost over the cost-head ensemble; w_prior x mean ||a_k - prior(z_k)||^2.
        "absorbing": False, "w_uncertainty": 0.0, "w_prior": 0.0,
    },
    "bc": {"hidden": 256, "chunk": 1, "n_queries": 4, "nav_hidden": 32, "lr": 1.0e-3},
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, profile: Optional[str] = None) -> dict:
    """Load a YAML config: top-level sections are the default profile; ``profiles.<name>`` deep-merges over them.
    Missing keys fall back to ``DEFAULT_CONFIG``."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    profiles = raw.pop("profiles", {}) or {}
    cfg = _deep_merge(DEFAULT_CONFIG, raw)
    if profile is not None:
        if profile not in profiles:
            raise KeyError(f"profile {profile!r} not in {sorted(profiles)}")
        cfg = _deep_merge(cfg, profiles[profile])
    return cfg


def seed_everything(seed: int) -> None:
    torch.manual_seed(int(seed))


class WorldModelSystem(nn.Module):
    """Encoder (optional) + world model + cost heads + occupancy probe, with the training objective."""

    def __init__(self, cfg: dict, encoder: Optional[nn.Module] = None) -> None:
        super().__init__()
        wm_c, probe_c, train_c = cfg["world_model"], cfg["probe"], cfg["train"]
        self.cfg = cfg
        grid = cfg["encoder"]["grid"]
        n_tokens = int(grid[0]) * int(grid[1])
        n_cams = int(cfg["encoder"]["n_cams"])
        enc_dim = int(cfg["encoder"]["enc_dim"])
        cache_grid = tuple(int(x) for x in cfg["encoder"].get("cache_grid", grid))
        if encoder is not None:
            if int(encoder.enc_dim) != enc_dim:
                raise ValueError(f"encoder.enc_dim={encoder.enc_dim} != config enc_dim={enc_dim}")
            if tuple(encoder.grid) != cache_grid:
                raise ValueError(f"encoder grid {tuple(encoder.grid)} != config cache_grid {cache_grid}")
            if cache_grid != (int(grid[0]), int(grid[1])):
                encoder = PooledEncoder(encoder, grid)  # load-time pooling to the model grid
        if encoder is not None and encoder.n_tokens != n_tokens:
            raise ValueError("encoder grid does not match config")
        self.encoder = encoder
        self.target_encoder: Optional[nn.Module] = None
        if encoder is not None and wm_c["target_mode"] == "ema" and not encoder.frozen:
            self.target_encoder = copy.deepcopy(encoder)
            self.target_encoder.requires_grad_(False)
        self.wm = WorldModel(
            enc_dim=enc_dim, n_cams=n_cams, n_tokens=n_tokens, d=wm_c["d"], n_layers=wm_c["n_layers"],
            n_heads=wm_c["n_heads"], history=wm_c["history"], nav_dim=wm_c["nav_dim"], action_dim=wm_c["action_dim"],
            target_mode=wm_c["target_mode"], stopgrad_target=wm_c["stopgrad_target"],
            ema_momentum=wm_c["ema_momentum"], lambda_sigreg=wm_c["lambda_sigreg"],
            sigreg_slices=wm_c["sigreg_slices"], sigreg_max_samples=wm_c.get("sigreg_max_samples", 512),
            mlp_ratio=wm_c["mlp_ratio"], dropout=wm_c["dropout"],
            seed=int(cfg.get("seed", 0)),
        )
        s = n_cams * n_tokens
        heads_kw = dict(n_tokens=s, d=wm_c["d"], nav_dim=wm_c["nav_dim"], n_queries=cfg["heads"]["n_queries"],
                        hidden=cfg["heads"]["hidden"], nav_hidden=cfg["heads"]["nav_hidden"])
        n_ens = int(cfg["heads"].get("ensemble", 1))
        self.heads = CostHeads(**heads_kw) if n_ens == 1 else EnsembleCostHeads(n_ens, **heads_kw)
        self.probe = OccupancyProbe(n_tokens=s, d=wm_c["d"], grid_hw=tuple(probe_c["grid_hw"]), dq=probe_c["dq"],
                                    detach_input=probe_c["detach_input"])
        self.factor = int(probe_c["factor"])
        self.h = int(wm_c["history"])
        self.train_cfg = train_c
        # TD-MPC2-style value head (off by default: then no extra parameters and an unchanged state_dict)
        val_c = cfg.get("value") or {}
        self.value: Optional[ValueHead] = None
        if bool(val_c.get("enabled", False)):
            self.value = ValueHead(n_tokens=s, d=wm_c["d"], nav_dim=wm_c["nav_dim"],
                                   n_queries=cfg["heads"]["n_queries"], hidden=int(val_c.get("hidden", 128)),
                                   nav_hidden=cfg["heads"]["nav_hidden"])
        prior_c = cfg.get("prior") or {}
        self.prior: Optional[PolicyHead] = None
        if bool(prior_c.get("enabled", False)):
            self.prior = PolicyHead(n_tokens=s, d=wm_c["d"], nav_dim=wm_c["nav_dim"],
                                    n_queries=cfg["heads"]["n_queries"], hidden=int(prior_c.get("hidden", 256)),
                                    nav_hidden=cfg["heads"]["nav_hidden"], action_dim=wm_c["action_dim"])
        if self.value is not None and train_c.get("terminal_absorbing", False):
            raise ValueError("value.enabled with train.terminal_absorbing is not supported (no TD target is defined for "
                             "absorbed states)")

    # ----------------------------------------------------------------- inputs
    def _tokens(self, batch: dict) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if "feats" in batch:
            return batch["feats"], None
        if "images" not in batch:
            raise KeyError("batch needs 'feats' or 'images'")
        if self.encoder is None:
            raise ValueError("'images' batch given but the system has no encoder")
        imgs = batch["images"]
        b, t = imgs.shape[:2]
        flat = imgs.reshape(b * t, *imgs.shape[2:])
        tokens = self.encoder.encode(flat)
        tokens = tokens.reshape(b, t, *tokens.shape[1:])
        target = None
        if self.target_encoder is not None:
            with torch.no_grad():
                tgt = self.target_encoder.encode(flat)
            target = tgt.reshape(b, t, *tgt.shape[1:])
        return tokens, target

    # ----------------------------------------------------------------- objective
    def compute(self, batch: dict) -> dict:
        tc = self.train_cfg
        tokens, target_tokens = self._tokens(batch)
        b, t = tokens.shape[0], tokens.shape[1]
        h = self.h
        k = t - h
        nav_mode = tc.get("nav_mode", "future")  # a config without the key is from p6run1
        state_valid = batch.get("state_valid")
        out = self.wm(tokens, batch["actions"], batch["nav"], target_tokens=target_tokens, nav_mode=nav_mode,
                      state_valid=state_valid)
        z_roll = out["z_roll"]  # (B, K, S, d)
        s, d = z_roll.shape[-2], z_roll.shape[-1]
        zero = z_roll.new_zeros(())
        nav_roll = batch["nav"][:, h - 1:h].expand(b, k, -1) if nav_mode == "current" else batch["nav"][:, h:t]

        heads_out = self.heads(z_roll.reshape(b * k, s, d), nav_roll.reshape(b * k, -1))
        cost_total = zero
        cost_parts = {}
        if all(key in batch for key in ("collision", "offroad", "progress")):
            cl = self._cost_losses(heads_out, batch, h, t)
            cost_total = cl["total"]
            cost_parts = {"cost_collision": cl["collision"], "cost_offroad": cl["offroad"],
                          "cost_progress": cl["progress"]}

        probe_total = zero
        probe_parts = {}
        if "occupancy" in batch:
            occ = batch["occupancy"][:, h:t].reshape(b * k, *batch["occupancy"].shape[2:])
            if tuple(occ.shape[-2:]) == self.probe.grid_hw:  # a training pack: reduced to the probe grid already
                cls, drv = occ[:, 0].long(), occ[:, 1].float()
            else:
                cls, drv = downsample_bev_targets(occ, factor=self.factor)
            occ_logits, drv_logit = self.probe(z_roll.reshape(b * k, s, d))  # probe reads z.detach()
            if state_valid is not None:  # an absorbed state has no BEV target
                v = state_valid[:, h:t].reshape(-1)
                v = v if bool(v.any()) else torch.ones_like(v)
                occ_logits, drv_logit, cls, drv = occ_logits[v], drv_logit[v], cls[v], drv[v]
            pl = probe_loss(occ_logits, drv_logit, cls, drv, drv_pos_weight=tc["drv_pos_weight"])
            probe_total = pl["total"]
            probe_parts = {"probe_occ_ce": pl["occ_ce"], "probe_drv_bce": pl["drv_bce"]}

        value_total = zero
        if self.value is not None and t - h >= 2 and all(key in batch for key in ("collision", "offroad", "progress")):
            value_total = value_td_loss(self.value, self.cfg, out["z_online"], batch, h, t)

        prior_total = zero
        if self.prior is not None and "expert_actions" in batch:
            prior_total = self._prior_loss(out["z_online"], z_roll, batch, h, t)

        pred = tc["w_pred"] * out["pred_1step"] + tc["w_rollout"] * out["pred_rollout"]
        sig = self.wm.lambda_sigreg * out["sigreg_raw"]
        total = pred + sig + tc["w_cost"] * cost_total + tc["w_probe"] * probe_total
        if self.value is not None:
            total = total + float(tc.get("w_value", 1.0)) * value_total
        if self.prior is not None:
            total = total + float(tc.get("w_prior", 1.0)) * prior_total
        result = {
            "total": total,
            "pred": pred,
            "pred_1step": out["pred_1step"],
            "pred_rollout": out["pred_rollout"],
            "sigreg": sig,
            "sigreg_raw": out["sigreg_raw"],
            "cost": tc["w_cost"] * cost_total,
            "probe": tc["w_probe"] * probe_total,
        }
        result.update(cost_parts)
        result.update(probe_parts)
        if self.value is not None:
            result["value_td"] = value_total
        if self.prior is not None:
            result["prior_bc"] = prior_total
        with torch.no_grad():
            z_on = out["z_online"]
            st = embedding_stats(z_on if state_valid is None else z_on[state_valid].unsqueeze(1))
        for key, val in st.items():
            result[f"z_{key}"] = val
        return result

    def _cost_losses(self, heads_out: dict, batch: dict, h: int, t: int) -> dict:
        tc = self.train_cfg
        y = [batch[key][:, h:t].reshape(-1) for key in ("collision", "offroad", "progress")]
        kw = dict(pos_weight_collision=tc["cost_pos_weight_collision"], pos_weight_offroad=tc["cost_pos_weight_offroad"],
                  progress_huber_delta=tc["progress_huber_delta"])
        members = heads_out.get("members")
        if members is None:
            return cost_losses(heads_out, *y, **kw)
        m = members["progress"].shape[0]
        parts = []
        for i in range(m):
            keep = slice(None)
            if self.training and "scene_index" in batch:  # K-fold committee: member i never sees fold i
                keep = (batch["scene_index"] % m != i).repeat_interleave(t - h)
            parts.append(cost_losses({key: v[i][keep] for key, v in members.items()}, *(a[keep] for a in y), **kw))
        return {key: torch.stack([p[key] for p in parts]).mean() for key in parts[0]}

    def _prior_loss(self, z: torch.Tensor, z_roll: torch.Tensor, batch: dict, h: int, t: int) -> torch.Tensor:
        """MSE of the latent prior to the expert action, on real states (rows h-1 .. t-2, each with its own nav) and on the
        imagined states of the same rows h .. t-2 (nav of the current frame, as in planning)."""
        expert, nav = batch["expert_actions"], batch["nav"]
        ok = batch.get("expert_valid")
        ok = torch.ones(expert.shape[:2], dtype=torch.bool, device=expert.device) if ok is None else ok
        n_im = t - 1 - h
        zs = torch.cat([z[:, h - 1:t - 1], z_roll[:, :n_im]], dim=1)
        navs = torch.cat([nav[:, h - 1:t - 1], nav[:, h - 1:h].expand(-1, n_im, -1)], dim=1)
        y = torch.cat([expert[:, h - 1:t - 1], expert[:, h:t - 1]], dim=1)
        keep = torch.cat([ok[:, h - 1:t - 1], ok[:, h:t - 1]], dim=1)
        if not bool(keep.any()):
            return zs.new_zeros(())
        return bc_loss(self.prior(zs[keep], navs[keep]), y[keep])

    @torch.no_grad()
    def update_target(self) -> None:
        self.wm.update_target()
        if self.target_encoder is not None:
            ema_update(self.target_encoder, self.encoder, self.wm.ema_momentum)


def build_optimizer(system: nn.Module, lr: float, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    params = [p for p in system.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def wm_train_step(system: WorldModelSystem, batch: dict, optimizer: torch.optim.Optimizer,
                  grad_clip: Optional[float] = None) -> dict:
    """One optimisation step. Returns python floats (losses + latent statistics)."""
    system.train()
    optimizer.zero_grad(set_to_none=True)
    out = system.compute(batch)
    out["total"].backward()
    if grad_clip:
        params = [p for g in optimizer.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
    optimizer.step()
    system.update_target()  # EMA update after the optimiser step (no-op unless target_mode == "ema")
    return {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in out.items()}


def bc_train_step(policy: BCPolicy, optimizer: torch.optim.Optimizer, batch: dict, n_hist: int, chunk: int = 1,
                  grad_clip: Optional[float] = None) -> dict:
    """BC step on the current frame (index n_hist-1 of the window); target = expert actions[c : c+chunk]."""
    policy.train()
    c = int(n_hist) - 1
    if c + chunk > batch["actions"].shape[1]:
        raise ValueError("window too short for the requested action chunk")
    if "feats" in batch:
        tokens = batch["feats"][:, c]
    else:
        if policy.encoder is None:
            raise ValueError("'images' batch needs policy.encoder")
        tokens = policy.encoder.encode(batch["images"][:, c])
    nav = batch["nav"][:, c]
    expert = batch["actions"][:, c:c + chunk]
    optimizer.zero_grad(set_to_none=True)
    pred = policy(tokens, nav)
    loss = bc_loss(pred, expert)
    loss.backward()
    if grad_clip:
        params = [p for g in optimizer.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(params, float(grad_clip))
    optimizer.step()
    return {"bc": float(loss.detach())}


def build_bc_policy(cfg: dict, encoder: Optional[nn.Module] = None) -> BCPolicy:
    return BCPolicy(enc_dim=int(cfg["encoder"]["enc_dim"]), n_cams=int(cfg["encoder"]["n_cams"]),
                    n_tokens=int(cfg["encoder"]["grid"][0]) * int(cfg["encoder"]["grid"][1]),
                    d=int(cfg["world_model"]["d"]), n_queries=int(cfg["bc"]["n_queries"]),
                    nav_dim=int(cfg["world_model"]["nav_dim"]), nav_hidden=int(cfg["bc"]["nav_hidden"]),
                    hidden=int(cfg["bc"]["hidden"]), chunk=int(cfg["bc"]["chunk"]),
                    action_dim=int(cfg["world_model"]["action_dim"]), encoder=encoder)


def build_planner(cfg: dict, system: WorldModelSystem) -> WorldModelPlanner:
    pc = cfg["planner"]
    cem = CEMPlanner(horizon=pc["horizon"], population=pc["population"], elites=pc["elites"],
                     iterations=pc["iterations"], action_low=pc["action_low"], action_high=pc["action_high"],
                     init_std=pc["init_std"], min_std=pc["min_std"], smooth_weight=pc["smooth_weight"],
                     action_dim=int(cfg["world_model"]["action_dim"]), seed=pc["seed"])
    cost = WorldModelCost(system.wm, system.heads, gamma=pc["gamma"], w_collision=pc["w_collision"],
                          w_offroad=pc["w_offroad"], w_progress=pc["w_progress"], w_smooth=pc["w_smooth"],
                          use_collision=not pc["disable_safety"], use_offroad=not pc["disable_safety"],
                          value_head=getattr(system, "value", None), w_value=float(pc.get("w_value", 1.0)),
                          absorbing=bool(pc.get("absorbing", False)), w_uncertainty=float(pc.get("w_uncertainty", 0.0)),
                          prior=getattr(system, "prior", None), w_prior=float(pc.get("w_prior", 0.0)))
    return WorldModelPlanner(system.wm, system.heads, cost, cem, probe=system.probe, encoder=system.encoder,
                             nav_dim=int(cfg["world_model"]["nav_dim"]), top_k=int(pc["top_k"]))
