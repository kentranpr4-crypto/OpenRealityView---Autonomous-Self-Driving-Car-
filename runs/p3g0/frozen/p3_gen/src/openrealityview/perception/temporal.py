"""Ego-motion-compensated temporal fusion of the BEV state (STATIC layers only).

State, stored in the ego frame of the previous frame
    l_occ    log-odds of static obstacle occupancy
    l_drv    log-odds of drivable ground
    n_eff    decayed observation count (for confidence)
    age_ms   milliseconds since the cell was last observed as static evidence (inf = never)

Each frame (strictly causal: uses only the previous state and the current frame)
    1. Warp the state from ego(t-1) into ego(t) with ``geometry.warp.warp_bev`` and
       ``relative_ego_transform`` (backward nearest-neighbour mapping). Cells that have no
       valid source are returned to unknown.
    2. Forget with factor gamma = 1 - 1/T (temporal window T, default 6 frames).
    3. Apply the current evidence: static obstacle cells +, observed free ground -,
       road ground +, non-road ground -, static-obstacle cells also reduce drivability.
       Cells of dynamic/tentative blobs never enter the static layers (see tracks.py).
    4. Cells in the clear mask (footprints of cars that just started moving) are pushed to
       "free" so they do not stay as static ghosts.
    5. Age: reset to 0 for cells observed this frame, otherwise age += dt.

Outputs are probabilities via a sigmoid of the log-odds, masked to unknown where age is inf.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..geometry.warp import BevGridSpec, relative_ego_transform, warp_bev

__all__ = ["TemporalBevFuser", "TEMPORAL_DEFAULTS"]

TEMPORAL_DEFAULTS: Dict[str, float] = {
    "temporal_window": 6.0,
    "lo_occ": 0.9,        # log-odds increment for static occupancy evidence
    "lo_free": -0.45,     # log-odds increment for observed free ground
    "lo_road": 0.5,
    "lo_other": -0.5,
    "lo_drv_occ": -0.5,
    "clip": 5.0,
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class TemporalBevFuser:
    def __init__(self, spec: BevGridSpec, config: Optional[Dict] = None):
        self.spec = spec
        self.cfg = {**TEMPORAL_DEFAULTS, **(config or {})}
        self.reset()

    def reset(self) -> None:
        H, W = self.spec.shape
        self.l_occ = np.zeros((H, W), dtype=np.float32)
        self.l_drv = np.zeros((H, W), dtype=np.float32)
        self.n_eff = np.zeros((H, W), dtype=np.float32)
        self.age = np.full((H, W), np.inf, dtype=np.float32)
        self._T_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    @property
    def window(self) -> float:
        return float(self.cfg["temporal_window"])

    def step(
        self,
        T_world_ego: np.ndarray,
        t_s: float,
        occ_static: np.ndarray,
        free: np.ndarray,
        road: np.ndarray,
        other: np.ndarray,
        occ_any: np.ndarray,
        observed_static: np.ndarray,
        clear: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Advance the fused state by one frame and return the static BEV layers.

        Args:
            occ_static: cells receiving static obstacle evidence this frame.
            free: cells observed as ground with no obstacle points.
            road / other: cells whose ground observations are road-like / non-road.
            occ_any: cells with any obstacle points (for drivability).
            observed_static: cells with static evidence (ground or static occupancy) this frame.
            clear: cells to push towards free (ghost removal).
        """
        c = self.cfg
        H, W = self.spec.shape
        dt_ms = 0.0
        observed_ever = np.isfinite(self.age)
        if self._T_prev is not None:
            dt_ms = float((t_s - self._t_prev) * 1000.0)
            T_rel = relative_ego_transform(T_world_ego, self._T_prev)
            stack = np.stack(
                [self.l_occ, self.l_drv, self.n_eff, np.where(observed_ever, self.age, 0.0).astype(np.float32)],
                axis=-1,
            ).astype(np.float32)
            out, ok = warp_bev(stack, self.spec, T_rel, valid=observed_ever, mode="nearest", fill_value=0.0)
            self.l_occ = out[..., 0].astype(np.float32)
            self.l_drv = out[..., 1].astype(np.float32)
            self.n_eff = out[..., 2].astype(np.float32)
            age = np.where(ok, out[..., 3] + dt_ms, np.inf).astype(np.float32)
        else:
            age = np.full((H, W), np.inf, dtype=np.float32)
            self.l_occ[:] = 0.0
            self.l_drv[:] = 0.0
            self.n_eff[:] = 0.0

        gamma = 1.0 - 1.0 / self.window
        self.l_occ *= gamma
        self.l_drv *= gamma
        self.n_eff *= gamma

        self.l_occ[clear] = np.minimum(self.l_occ[clear], -1.0)
        self.l_occ[occ_static] += float(c["lo_occ"])
        free_only = free & ~occ_any
        self.l_occ[free_only] += float(c["lo_free"])
        self.l_drv[road & ~occ_any] += float(c["lo_road"])
        self.l_drv[other & ~occ_any] += float(c["lo_other"])
        self.l_drv[occ_static] += float(c["lo_drv_occ"])
        clip = float(c["clip"])
        np.clip(self.l_occ, -clip, clip, out=self.l_occ)
        np.clip(self.l_drv, -clip, clip, out=self.l_drv)
        self.n_eff[observed_static] += 1.0

        age[observed_static] = 0.0
        self.age = age
        self._T_prev = np.asarray(T_world_ego, dtype=float).copy()
        self._t_prev = float(t_s)

        known = np.isfinite(self.age)
        p_occ = _sigmoid(self.l_occ)
        p_drv = _sigmoid(self.l_drv)
        conf = np.abs(2.0 * p_occ - 1.0) * (1.0 - np.exp(-self.n_eff / 2.0))
        return {
            "static_occupancy": np.where(known, p_occ, 0.0).astype(np.float32),
            "drivable": np.where(known, p_drv, 0.0).astype(np.float32),
            "confidence": np.where(known, conf, 0.0).astype(np.float32),
            "age_ms": self.age.astype(np.float32),
            "unknown": ~known,
        }
