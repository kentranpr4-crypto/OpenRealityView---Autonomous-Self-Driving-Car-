"""Latent-space planning: cross-entropy method (CEM), world-model cost, and the inference-side planner.

Inference inputs are camera observations (uint8 images, optionally via a frozen encoder) or cached tokens, plus the
navigation vector. No simulator, oracle, or target data is accepted anywhere on this path.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn

__all__ = ["PlanResult", "CEMPlanner", "WorldModelCost", "WorldModelPlanner"]


@dataclass
class PlanResult:
    best_actions: torch.Tensor  # (H, 2)
    best_cost: float
    candidates: torch.Tensor  # (N, H, 2) from the last CEM iteration
    costs: torch.Tensor  # (N,) costs of ``candidates``
    elite_history: list = field(default_factory=list)  # per iteration: mean (H,2), std (H,2), best_cost


class CEMPlanner:
    """Cross-entropy method over action sequences in [action_low, action_high].

    ``plan(cost_fn)`` evaluates ``cost_fn(actions (N, H, 2)) -> (N,)`` for ``iterations`` rounds of ``population``
    samples. Each round refits a diagonal Gaussian to the ``elites`` lowest-cost samples. The best sample seen
    anywhere is returned. Determinism: a private ``torch.Generator`` seeded with ``seed``.
    """

    def __init__(self, *, horizon: int = 10, population: int = 256, elites: int = 32, iterations: int = 6,
                 action_low: float = -1.0, action_high: float = 1.0, init_std: float = 0.5, min_std: float = 0.05,
                 smooth_weight: float = 0.0, action_dim: int = 2, seed: int = 0) -> None:
        if elites > population:
            raise ValueError("elites must be <= population")
        if action_low >= action_high:
            raise ValueError("action_low must be < action_high")
        self.horizon = int(horizon)
        self.population = int(population)
        self.elites = int(elites)
        self.iterations = int(iterations)
        self.action_low = float(action_low)
        self.action_high = float(action_high)
        self.init_std = float(init_std)
        self.min_std = float(min_std)
        self.smooth_weight = float(smooth_weight)
        self.action_dim = int(action_dim)
        self.seed = int(seed)
        self._gen = torch.Generator().manual_seed(self.seed)

    def reset_rng(self) -> None:
        self._gen = torch.Generator().manual_seed(self.seed)

    def plan(self, cost_fn: Callable[[torch.Tensor], torch.Tensor],
             init_mean: Optional[torch.Tensor] = None) -> PlanResult:
        h, a, n = self.horizon, self.action_dim, self.population
        mean = torch.zeros(h, a) if init_mean is None else init_mean.detach().clone().float()
        std = torch.full((h, a), self.init_std)
        best_cost = float("inf")
        best_actions = None
        history = []
        cand = costs = None
        for _ in range(self.iterations):
            noise = torch.randn((n, h, a), generator=self._gen)
            cand = (mean + std * noise).clamp(self.action_low, self.action_high)
            costs = cost_fn(cand).reshape(-1).float()
            if costs.shape[0] != n:
                raise ValueError(f"cost_fn returned {costs.shape[0]} costs for {n} candidates")
            if self.smooth_weight:
                costs = costs + self.smooth_weight * (cand[:, 1:] - cand[:, :-1]).square().sum(dim=(1, 2))
            i = int(torch.argmin(costs))
            if float(costs[i]) < best_cost:
                best_cost = float(costs[i])
                best_actions = cand[i].clone()
            elite_idx = torch.topk(-costs, self.elites).indices
            elites = cand[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp_min(self.min_std)
            history.append({"mean": mean.clone(), "std": std.clone(), "best_cost": best_cost})
        return PlanResult(best_actions=best_actions, best_cost=best_cost, candidates=cand, costs=costs,
                          elite_history=history)


class WorldModelCost:
    """Discounted safety/progress cost of imagined rollouts.

    cost(a_1..H) = sum_k gamma^k [w_col * sigmoid(col_k) * use_col + w_off * sigmoid(off_k) * use_off - w_prog * prog_k]
                   + w_smooth * sum_k ||a_{k+1} - a_k||^2
                   + w_value * gamma^H * V(z_H, nav)           (only with a value head: TD-MPC2-style terminal value)
    ``bind(z_hist, nav)`` fixes the current latent history (1, h, S, d) and nav (1, nav_dim) and returns the
    ``cost_fn`` expected by ``CEMPlanner.plan``.
    """

    def __init__(self, world_model: nn.Module, heads: nn.Module, *, gamma: float = 0.95, w_collision: float = 1.0,
                 w_offroad: float = 1.0, w_progress: float = 0.5, w_smooth: float = 0.0,
                 use_collision: bool = True, use_offroad: bool = True, value_head: Optional[nn.Module] = None,
                 w_value: float = 1.0) -> None:
        self.world_model = world_model
        self.value_head = value_head
        self.w_value = float(w_value)
        self.heads = heads
        self.gamma = float(gamma)
        self.w_collision = float(w_collision)
        self.w_offroad = float(w_offroad)
        self.w_progress = float(w_progress)
        self.w_smooth = float(w_smooth)
        self.use_collision = bool(use_collision)
        self.use_offroad = bool(use_offroad)

    def bind(self, z_hist: torch.Tensor, nav: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        if z_hist.dim() == 3:
            z_hist = z_hist.unsqueeze(0)
        if z_hist.shape[0] != 1:
            raise ValueError("bind() expects a single current state, z_hist (1, h, S, d)")
        nav = nav.reshape(1, -1)

        def cost_fn(actions: torch.Tensor) -> torch.Tensor:
            # CEM samples on the CPU (its seeded generator); the model may be on a GPU: compute there, return on CPU
            actions = actions.to(z_hist.device)
            with torch.no_grad():
                n, horizon, _ = actions.shape
                hist = z_hist.expand(n, -1, -1, -1)
                nav_seq = nav.expand(n, -1).unsqueeze(1).expand(n, horizon, -1)
                z_roll = self.world_model.rollout(hist, actions, nav_seq)  # (N, H, S, d)
                s, d = z_roll.shape[-2], z_roll.shape[-1]
                out = self.heads(z_roll.reshape(n * horizon, s, d), nav_seq.reshape(n * horizon, -1))
                step = torch.zeros(n, horizon, device=actions.device)
                if self.use_collision:
                    step = step + self.w_collision * torch.sigmoid(out["collision_logit"]).reshape(n, horizon)
                if self.use_offroad:
                    step = step + self.w_offroad * torch.sigmoid(out["offroad_logit"]).reshape(n, horizon)
                step = step - self.w_progress * out["progress"].reshape(n, horizon)
                disc = self.gamma ** torch.arange(horizon, device=actions.device, dtype=step.dtype)
                total = (step * disc).sum(dim=1)
                if self.w_smooth:
                    total = total + self.w_smooth * (actions[:, 1:] - actions[:, :-1]).square().sum(dim=(1, 2))
                if self.value_head is not None:
                    v_last = self.value_head(z_roll[:, -1], nav_seq[:, -1])  # (N,) cost-to-go after the horizon
                    total = total + self.w_value * (self.gamma ** horizon) * v_last
                return total.cpu()

        return cost_fn


class WorldModelPlanner:
    """Inference-side planner. ``act(obs, nav)`` returns the first action of the CEM plan (MPC).

    obs: uint8 (6, 3, H, W) camera images (requires ``encoder``), or float (6, K, D_enc) cached tokens.
    nav: (nav_dim,) navigation vector. Keeps a rolling latent history of length ``world_model.history``; call
    ``reset()`` at episode start.
    """

    def __init__(self, world_model: nn.Module, heads: nn.Module, cost: WorldModelCost, cem: CEMPlanner, *,
                 probe: Optional[nn.Module] = None, encoder: Optional[nn.Module] = None, nav_dim: int = 11,
                 top_k: int = 5) -> None:
        self.world_model = world_model
        self.heads = heads
        self.cost = cost
        self.cem = cem
        self.probe = probe
        self.encoder = encoder
        self.nav_dim = int(nav_dim)
        self.top_k = int(top_k)
        self._hist: deque = deque(maxlen=world_model.history)

    def reset(self) -> None:
        """Start of an episode: clear the latent history and restart the CEM random stream (so an episode's actions do
        not depend on earlier episodes run in the same process)."""
        self._hist.clear()
        self.cem.reset_rng()

    def _tokens(self, obs: torch.Tensor) -> torch.Tensor:
        obs = torch.as_tensor(np.asarray(obs) if not torch.is_tensor(obs) else obs)
        obs = obs.to(next(self.world_model.parameters()).device)
        if obs.dtype == torch.uint8:
            if self.encoder is None:
                raise ValueError("uint8 images need an encoder; pass cached float tokens instead")
            return self.encoder.encode(obs.unsqueeze(0))[0]
        if obs.ndim != 3 or obs.shape[0] != self.world_model.n_cams:
            raise ValueError(f"tokens must be (6, K, D_enc), got {tuple(obs.shape)}")
        return obs.float()

    @torch.no_grad()
    def act(self, obs, nav) -> tuple:
        tokens = self._tokens(obs)
        z = self.world_model.latent(tokens.unsqueeze(0))  # (1, S, d)
        if not self._hist:
            for _ in range(self.world_model.history):  # warm start: repeat the first frame
                self._hist.append(z)
        else:
            self._hist.append(z)
        z_hist = torch.stack(list(self._hist), dim=1)  # (1, h, S, d)
        nav_t = torch.as_tensor(np.asarray(nav), dtype=torch.float32).reshape(1, self.nav_dim).to(z.device)
        cost_fn = self.cost.bind(z_hist, nav_t)
        res = self.cem.plan(cost_fn)
        best = res.best_actions  # (H, 2)
        k = min(self.top_k, res.costs.shape[0])
        top = torch.topk(-res.costs, k).indices
        info = {
            "best_cost": res.best_cost,
            "best_plan": best.clone(),
            "top_k_actions": res.candidates[top].clone(),
            "top_k_costs": res.costs[top].clone(),
        }
        if self.probe is not None:
            z_roll = self.world_model.rollout(z_hist, best.unsqueeze(0).to(z_hist.device), nav_t)  # (1, H, S, d)
            s, d = z_roll.shape[-2], z_roll.shape[-1]
            occ, drv = self.probe(z_roll.reshape(-1, s, d))
            info["imagined_occupancy"] = occ.argmax(dim=1).cpu().numpy()  # (H, gh, gw) classes 0/1/2
            info["imagined_drivable"] = torch.sigmoid(drv.squeeze(1)).cpu().numpy()  # (H, gh, gw) probability
        return best[0].cpu().numpy().astype(np.float32), info
