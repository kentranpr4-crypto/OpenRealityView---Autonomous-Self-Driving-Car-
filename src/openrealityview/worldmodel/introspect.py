"""Planner introspection for the Reality View (INFERENCE-SIDE, visualisation only).

Recomputes, for a set of candidate action sequences, the planner's cost terms with the SAME modules the planner
calls (``WorldModel.rollout``, ``CostHeads``, ``OccupancyProbe``) and the same weights (``WorldModelCost``,
``CEMPlanner.smooth_weight``). It also decodes the imagined occupancy of one plan. Nothing here changes the planner,
the checkpoint or any other worldmodel module.

Cost decomposition (must equal ``WorldModelCost.bind`` + the smoothing added in ``CEMPlanner.plan``; checked by
tests/test_p6_viz_introspect.py against the planner's own ``top_k_costs``)::

    total = sum_k gamma^k * [ w_col*use_col*sigmoid(col_k) + w_off*use_off*sigmoid(off_k) - w_prog*prog_k ]
          + w_smooth * sum_k ||a_{k+1} - a_k||^2             (WorldModelCost)
          + cem.smooth_weight * sum_k ||a_{k+1} - a_k||^2    (CEMPlanner.plan)

``prog_k`` is the predicted progress of step k in metres (the progress head). The occupancy probe grid is 60 x 40
cells at 1 m: row 0 is the front (+X) edge, column 0 the left (+Y) edge (configs/bev.yaml convention).

``kinematic_rollout`` is NOT a model prediction. It is a generic bicycle model that draws what an action sequence
would do to the ego pose; it is labelled KINEMATIC_APPROX everywhere it is shown. Its constants cite the MetaDrive
0.4.3 source that is installed with this repository (see the comments on the constants).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

__all__ = [
    "KINEMATIC_APPROX_LABEL",
    "MAX_STEER_DEG",
    "WHEELBASE_M",
    "ACCEL_MAX_MPS2",
    "SPEED_CAP_MPS",
    "CANDIDATE_TERMS",
    "history_from_planner",
    "candidate_breakdown",
    "imagined_occupancy",
    "quantize_probability",
    "kinematic_rollout",
]

KINEMATIC_APPROX_LABEL = "KINEMATIC_APPROX"

# --- kinematic approximation constants (MetaDrive 0.4.3, installed in .venv; line numbers verified) ---------------
#: max steering angle of the default vehicle, in DEGREES: metadrive/component/pg_space.py:241 (``max_steering=40``)
#: inside BASE_VEHICLE (:237), which DEFAULT_VEHICLE aliases (:244). The unit is degrees because the Panda3D
#: docstring of ``BulletVehicle.set_steering_value`` says "Sets the steering value (in degrees)"; base_vehicle.py:479
#: passes ``steering * max_steering`` to it.
MAX_STEER_DEG = 40.0
#: wheelbase = FRONT_WHEELBASE + REAR_WHEELBASE = 1.05234 + 1.4166 m: metadrive/component/vehicle/vehicle_type.py:21-22.
#: The ORV ego origin is the rear-axle ground point (sim/conventions.py), so the bicycle model uses the rear axle as
#: its reference point; metadrive_env.py:286 uses the same REAR_WHEELBASE for the ego origin.
WHEELBASE_M = 1.05234 + 1.4166
#: longitudinal acceleration at full throttle, ESTIMATE: 4 driven wheels x nominal 800 N (pg_space.py:239 range
#: 750-850 N; base_vehicle.py:497-506 applies max_engine_force to all four wheels) divided by MASS = 1100 kg
#: (vehicle_type.py:19). Drag, rolling resistance and tyre slip are ignored. Not fitted to data.
ACCEL_MAX_MPS2 = 4.0 * 800.0 / 1100.0
#: speed cap: max_speed_km_h = 80 (pg_space.py:242), in m/s.
SPEED_CAP_MPS = 80.0 / 3.6

#: per-candidate breakdown keys returned by :func:`candidate_breakdown`
CANDIDATE_TERMS = ("collision", "offroad", "progress", "smooth")


def history_from_planner(planner) -> torch.Tensor:
    """Latent history (1, h, S, d) that the planner used for its last ``act`` (the current frame is last).

    Reads the planner's rolling deque; this is the only way to get the exact history without re-encoding.
    """
    hist = getattr(planner, "_hist", None)
    if hist is None or len(hist) == 0:
        raise ValueError("planner has no latent history: call act() first")
    return torch.stack(list(hist), dim=1)


def _nav_row(nav) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(nav), dtype=torch.float32)
    return t.reshape(1, -1)


@torch.no_grad()
def candidate_breakdown(planner, z_hist: torch.Tensor, nav, actions: torch.Tensor) -> Dict[str, np.ndarray]:
    """Per-candidate cost terms for ``actions (K, H, 2)`` from the current latent history.

    Uses the planner's own world model, heads, cost weights and CEM smoothing weight. Returns numpy float64 arrays:
    ``total (K,)``, the four discounted terms ``collision / offroad / progress / smooth (K,)`` (``progress`` is the
    negative reward term, so lower is better like the others; ``uncertainty`` and ``prior`` are added only when their
    weights are set), and the per-step probabilities used by the warning
    flag: ``collision_prob (K, H)``, ``offroad_prob (K, H)``, plus ``progress_step (K, H)`` in metres.
    """
    cost = planner.cost
    cem = planner.cem
    wm = planner.world_model
    heads = planner.heads
    if z_hist.dim() == 3:
        z_hist = z_hist.unsqueeze(0)
    if z_hist.shape[0] != 1:
        raise ValueError("z_hist must describe one current state (1, h, S, d)")
    if actions.dim() != 3 or actions.shape[-1] != 2:
        raise ValueError(f"actions must be (K, H, 2), got {tuple(actions.shape)}")
    nav_t = _nav_row(nav)
    k, horizon, _ = actions.shape
    hist = z_hist.expand(k, -1, -1, -1)
    nav_seq = nav_t.expand(k, -1).unsqueeze(1).expand(k, horizon, -1)
    z_roll = wm.rollout(hist, actions, nav_seq)  # (K, H, S, d)
    s, d = z_roll.shape[-2], z_roll.shape[-1]
    out = heads(z_roll.reshape(k * horizon, s, d), nav_seq.reshape(k * horizon, -1))
    col_p, off_p, prog = cost.step_terms(*(out[n].reshape(k, horizon) for n in (
        "collision_logit", "offroad_logit", "progress")))
    disc = cost.gamma ** torch.arange(horizon, dtype=col_p.dtype)  # (H,)
    use_col = 1.0 if cost.use_collision else 0.0
    use_off = 1.0 if cost.use_offroad else 0.0
    term_col = cost.w_collision * use_col * (col_p * disc).sum(dim=1)
    term_off = cost.w_offroad * use_off * (off_p * disc).sum(dim=1)
    term_prog = -cost.w_progress * (prog * disc).sum(dim=1)
    sq = (actions[:, 1:] - actions[:, :-1]).square().sum(dim=(1, 2))
    term_smooth = cost.w_smooth * sq + cem.smooth_weight * sq
    total = term_col + term_off + term_prog + term_smooth
    extra = {}
    if cost.w_uncertainty:
        extra["uncertainty"] = cost.w_uncertainty * (cost.uncertainty(out, k, horizon) * disc).sum(dim=1)
    if cost.w_prior:
        extra["prior"] = cost.w_prior * cost.prior_gap(z_hist, z_roll, nav_t, actions)
    for v in extra.values():
        total = total + v
    return {
        **{name: v.double().cpu().numpy() for name, v in extra.items()},
        "total": total.double().cpu().numpy(),
        "collision": term_col.double().cpu().numpy(),
        "offroad": term_off.double().cpu().numpy(),
        "progress": term_prog.double().cpu().numpy(),
        "smooth": term_smooth.double().cpu().numpy(),
        "collision_prob": col_p.double().cpu().numpy(),
        "offroad_prob": off_p.double().cpu().numpy(),
        "progress_step": prog.double().cpu().numpy(),
    }


@torch.no_grad()
def imagined_occupancy(planner, z_hist: torch.Tensor, nav, best_actions: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Decode the imagined BEV occupancy along one plan ``best_actions (H, 2)``.

    Returns ``cls (H, 60, 40)`` uint8 (0 free, 1 static, 2 dynamic: argmax of the probe's class logits) and
    ``drivable_prob (H, 60, 40)`` float32 in [0, 1]. The probe reads ``z.detach()`` (OccupancyProbe), so this never
    touches the latent path. Requires a planner built with a probe.
    """
    probe = getattr(planner, "probe", None)
    if probe is None:
        raise ValueError("planner has no occupancy probe")
    if z_hist.dim() == 3:
        z_hist = z_hist.unsqueeze(0)
    nav_t = _nav_row(nav)
    best = torch.as_tensor(best_actions, dtype=torch.float32).reshape(1, -1, 2)
    z_roll = planner.world_model.rollout(z_hist, best, nav_t)  # (1, H, S, d)
    s, d = z_roll.shape[-2], z_roll.shape[-1]
    occ_logits, drv_logit = probe(z_roll.reshape(-1, s, d))  # (H, 3, gh, gw), (H, 1, gh, gw)
    cls = occ_logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
    drv = torch.sigmoid(drv_logit[:, 0]).cpu().numpy().astype(np.float32)
    return cls, drv


def quantize_probability(p: np.ndarray) -> np.ndarray:
    """Probabilities in [0, 1] -> uint8 (round(255 p)). Used for the drivable probability in the trace."""
    return np.rint(np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)


def kinematic_rollout(actions, v0_mps: float, dt_s: float = 0.2,
                      wheelbase_m: Optional[float] = None) -> Dict[str, np.ndarray]:
    """KINEMATIC_APPROX ego-frame trajectories of action sequences (not a model prediction).

    ``actions (..., H, 2)`` in [-1, 1] with [steering, throttle_brake]. The ego starts at the origin (rear-axle ground
    point) heading +X at speed ``v0_mps`` (nav[10] of the P6 nav vector, which is the 3-D speed norm, see
    sim/metadrive_env.py:395). Sign convention: steering > 0 gives a positive yaw rate, i.e. a turn to the LEFT (+Y),
    as in MetaDrive (manual_controller.py:86-88, idm_policy.py:299-300).

    Explicit Euler, step ``dt_s``: x' = v cos(th), y' = v sin(th), th' = v tan(delta) / L, v' = a. delta = steer x
    MAX_STEER_DEG; a = throttle x ACCEL_MAX_MPS2 (symmetric for braking, an ESTIMATE); v clipped to [0, SPEED_CAP_MPS].

    Returns ``xy (..., H+1, 2)`` metres (x forward, y left), ``speed (..., H+1)`` m/s, ``heading (..., H+1)`` rad.
    """
    a = np.asarray(actions, dtype=np.float64)
    if a.shape[-1] != 2:
        raise ValueError(f"actions must end with dimension 2, got {a.shape}")
    horizon = a.shape[-2]
    lead = a.shape[:-2]
    L = float(WHEELBASE_M if wheelbase_m is None else wheelbase_m)
    max_steer = np.deg2rad(MAX_STEER_DEG)
    xy = np.zeros(lead + (horizon + 1, 2))
    speed = np.zeros(lead + (horizon + 1,))
    heading = np.zeros(lead + (horizon + 1,))
    speed[..., 0] = float(v0_mps)
    for k in range(horizon):
        steer = np.clip(a[..., k, 0], -1.0, 1.0)
        thr = np.clip(a[..., k, 1], -1.0, 1.0)
        v = speed[..., k]
        th = heading[..., k]
        delta = max_steer * steer
        xy[..., k + 1, 0] = xy[..., k, 0] + v * np.cos(th) * dt_s
        xy[..., k + 1, 1] = xy[..., k, 1] + v * np.sin(th) * dt_s
        heading[..., k + 1] = th + v * np.tan(delta) / L * dt_s
        speed[..., k + 1] = np.clip(v + thr * ACCEL_MAX_MPS2 * dt_s, 0.0, SPEED_CAP_MPS)
    return {"xy": xy, "speed": speed, "heading": heading}
