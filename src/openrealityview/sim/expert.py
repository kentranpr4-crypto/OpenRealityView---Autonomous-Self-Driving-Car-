"""Executed-action sampler for data collection (DAgger-lite). Pure numpy.

``executed_t = clip(expert_t + N(0, sigma_t^2), -1, 1)`` per component, where ``sigma_t = sigma`` normally
and ``burst_sigma`` inside one optional burst window per episode. The expert action is the BC label and
is recorded separately, so the executed (noisy) action and the clean expert label are both kept.

The expert itself is MetaDrive's built-in PPO expert (``metadrive.examples.ppo_expert.expert``,
deterministic mean, privileged LiDAR state input); see ``P6MetaDriveEnv.expert_action``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

__all__ = ["P6NoiseConfig", "ExecutedActionSampler"]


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
