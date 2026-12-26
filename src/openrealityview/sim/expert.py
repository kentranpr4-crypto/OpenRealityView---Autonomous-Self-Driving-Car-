"""Executed-action sampler for data collection (DAgger-lite). Pure numpy.

``executed_t = clip(expert_t + N(0, sigma_t^2), -1, 1)`` per component, where ``sigma_t = sigma`` normally
and ``burst_sigma`` inside one optional burst window per episode. The expert action is the BC label and
is recorded separately, so the executed (noisy) action and the clean expert label are both kept.

``ManeuverActionSampler`` (WM v2 data) adds scheduled maneuvers on top of the same noise: stretches of 8-20 steps in which
the executed action leaves the expert's on purpose (full throttle, hard braking, a steering bias, held random actions). They
show the world model what aggressive actions lead to, including collisions and leaving the road. The recorded expert action
stays the BC label of every visited state.

The expert itself is MetaDrive's built-in PPO expert (``metadrive.examples.ppo_expert.expert``,
deterministic mean, privileged LiDAR state input); see ``P6MetaDriveEnv.expert_action``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Optional, Tuple

import numpy as np

__all__ = ["P6NoiseConfig", "ExecutedActionSampler", "ManeuverConfig", "ManeuverActionSampler", "MANEUVER_KINDS"]

MANEUVER_KINDS = ("full_throttle", "hard_brake", "steer_bias", "random_hold")


@dataclass(frozen=True)
class P6NoiseConfig:
    """Noise on the executed action. ``sigma = 0`` and ``burst_prob = 0`` gives the pure expert."""

    sigma: float = 0.0
    burst_prob: float = 0.0
    burst_len_steps: int = 10
    burst_sigma: float = 0.5

    def __post_init__(self) -> None:
        if self.sigma < 0 or self.burst_sigma < 0:
            raise ValueError("noise sigmas must be >= 0")
        if not (0.0 <= self.burst_prob <= 1.0):
            raise ValueError("burst_prob must be in [0, 1]")
        if self.burst_len_steps < 1:
            raise ValueError("burst_len_steps must be >= 1")


class ExecutedActionSampler:
    """Per-episode noise process. Deterministic given ``episode_seed`` and ``max_steps``."""

    def __init__(self, cfg: P6NoiseConfig, episode_seed: int, max_steps: int):
        self.cfg = cfg
        self._rng = np.random.default_rng(int(episode_seed))
        has_burst = bool(self._rng.random() < cfg.burst_prob)
        self.burst_start = None
        if has_burst:
            hi = max(1, int(max_steps) - int(cfg.burst_len_steps))
            self.burst_start = int(self._rng.integers(0, hi))

    @property
    def has_burst(self) -> bool:
        return self.burst_start is not None

    def in_burst(self, t: int) -> bool:
        if self.burst_start is None:
            return False
        return self.burst_start <= t < self.burst_start + self.cfg.burst_len_steps

    def __call__(self, t: int, expert_action: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        """Return ``(executed_action (2,), sigma_used, in_burst)``."""
        e = np.asarray(expert_action, dtype=float).reshape(2)
        burst = self.in_burst(t)
        sigma = float(self.cfg.burst_sigma if burst else self.cfg.sigma)
        noise = self._rng.normal(0.0, sigma, size=2) if sigma > 0.0 else np.zeros(2)
        executed = np.clip(e + noise, -1.0, 1.0)
        return executed, sigma, burst


@dataclass(frozen=True)
class ManeuverConfig:
    """Schedule of deliberate departures from the expert action (``noise.maneuvers`` of a collection config).

    ``gap_steps`` / ``len_steps``: inclusive ranges of the expert stretch before each maneuver and of its length.
    ``weights``: relative frequency per kind of MANEUVER_KINDS. ``steer_bias``: inclusive range of |bias|.
    ``hold_steps``: how long a random_hold action is kept before it is redrawn.
    """

    gap_steps: Tuple[int, int] = (10, 40)
    len_steps: Tuple[int, int] = (8, 20)
    weights: Tuple[float, float, float, float] = (0.35, 0.10, 0.35, 0.20)
    steer_bias: Tuple[float, float] = (0.15, 0.5)
    hold_steps: int = 4

    def __post_init__(self) -> None:
        for name, lo in (("gap_steps", 0), ("len_steps", 1)):
            a, b = getattr(self, name)
            if not lo <= int(a) <= int(b):
                raise ValueError(f"maneuvers.{name} must be an increasing pair >= {lo}")
        if len(self.weights) != len(MANEUVER_KINDS) or min(self.weights) < 0 or sum(self.weights) <= 0:
            raise ValueError(f"maneuvers.weights needs one non-negative weight per kind {MANEUVER_KINDS}")
        if not 0.0 <= self.steer_bias[0] <= self.steer_bias[1] <= 2.0 or int(self.hold_steps) < 1:
            raise ValueError("maneuvers: bad steer_bias or hold_steps")

    @classmethod
    def from_mapping(cls, cfg: Optional[Mapping]) -> Optional["ManeuverConfig"]:
        if not cfg:
            return None
        cfg = dict(cfg)
        unknown = sorted(set(cfg) - {"gap_steps", "len_steps", "weights", "steer_bias", "hold_steps"})
        if unknown:
            raise ValueError(f"unknown noise.maneuvers keys {unknown}")
        if "weights" in cfg:
            w = dict(cfg["weights"])
            bad = sorted(set(w) - set(MANEUVER_KINDS))
            if bad:
                raise ValueError(f"unknown maneuver kinds {bad} (known: {MANEUVER_KINDS})")
            cfg["weights"] = tuple(float(w.get(k, 0.0)) for k in MANEUVER_KINDS)
        for k in ("gap_steps", "len_steps", "steer_bias"):
            if k in cfg:
                cfg[k] = tuple(cfg[k])
        return cls(**cfg)


class ManeuverActionSampler(ExecutedActionSampler):
    """The base noise process plus a schedule of maneuvers. Deterministic given ``episode_seed`` and ``max_steps``; the
    base noise stream is the one ExecutedActionSampler would draw. ``in_burst`` is True during a maneuver as well."""

    def __init__(self, cfg: P6NoiseConfig, maneuvers: ManeuverConfig, episode_seed: int, max_steps: int):
        super().__init__(cfg, episode_seed, max_steps)
        self.maneuvers = maneuvers
        rng = np.random.default_rng([int(episode_seed), 2])  # its own stream
        p = np.asarray(maneuvers.weights, dtype=float) / float(sum(maneuvers.weights))
        self.schedule: List[Tuple[int, int, str]] = []  # (first step, one past the last step, kind)
        self._param = {}
        t = 0
        while True:
            t += int(rng.integers(maneuvers.gap_steps[0], maneuvers.gap_steps[1] + 1))
            end = t + int(rng.integers(maneuvers.len_steps[0], maneuvers.len_steps[1] + 1))
            kind = MANEUVER_KINDS[int(rng.choice(len(MANEUVER_KINDS), p=p))]
            bias = float(rng.uniform(*maneuvers.steer_bias)) * (1.0 if rng.random() < 0.5 else -1.0)
            holds = rng.uniform(-1.0, 1.0, size=((end - t - 1) // maneuvers.hold_steps + 1, 2))
            if t >= int(max_steps):
                break
            self.schedule.append((t, min(end, int(max_steps)), kind))
            self._param[t] = (bias, holds)
            t = end

    def active(self, t: int) -> Optional[Tuple[int, str]]:
        for start, end, kind in self.schedule:
            if start <= t < end:
                return start, kind
        return None

    def __call__(self, t: int, expert_action: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        executed, sigma, burst = super().__call__(t, expert_action)
        hit = self.active(t)
        if hit is None:
            return executed, sigma, burst
        start, kind = hit
        bias, holds = self._param[start]
        executed = executed.copy()
        if kind == "full_throttle":
            executed[1] = 1.0
        elif kind == "hard_brake":
            executed[1] = -1.0
        elif kind == "steer_bias":
            executed[0] += bias
        else:
            executed[:] = holds[(t - start) // self.maneuvers.hold_steps]
        return np.clip(executed, -1.0, 1.0), sigma, True
