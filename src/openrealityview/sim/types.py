"""Observation (inference-safe) and supervision (oracle) containers returned by ``P6MetaDriveEnv``.

RULE: ``P6Observation`` holds only what a deployed camera-only policy could see (six RGB images, ego
localisation, the GPS-like route vector). ``P6Supervision`` holds simulator ground truth and the
expert labels. The two never share a numpy array (the env copies every array), and the observation
never references the supervision object (tests check both).

Timing of ``P6Supervision`` returned by ``step(a_t)``:

* ``executed_action``, ``expert_action`` and ``occupancy`` describe the state BEFORE the step, i.e. the
  observation ``t`` that was returned previously (labels for frame ``t``).
* ``crash_*``, ``out_of_road``, ``arrive_dest``, ``route_completion``, ``progress_m`` describe the outcome
  of executing ``a_t`` (state ``t+1``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..datasets.schema import EgoState

__all__ = ["P6Observation", "P6Supervision"]


@dataclass
class P6Observation:
    """INFERENCE-SAFE observation of one control step.

    Attributes:
        frame_id: control-step index, starts at 0 after ``reset``.
        sim_time_s: simulated time of the capture (``frame_id * dt``).
        images: camera name -> (H, W, 3) uint8 RGB (ORV ``rig`` camera names, 256 x 144).
        ego: :class:`~openrealityview.datasets.schema.EgoState` (T_world_ego, ego-frame velocity, yaw rate).
        nav: ``(NAV_DIM,)`` float32 route vector (see ``datasets.p6_schema.nav_vector``).
    """

    frame_id: int
    sim_time_s: float
    images: Dict[str, np.ndarray]
    ego: EgoState
    nav: np.ndarray


@dataclass
class P6Supervision:
    """ORACLE supervision of one control step. Never an input to the policy.

    See the module docstring for the timing convention.
    """

    frame_id: int
    executed_action: np.ndarray  # (2,) float64 in [-1, 1]: [steering, throttle_brake] actually applied
    expert_action: np.ndarray  # (2,) float64 in [-1, 1]: privileged expert action for the same state
    crash_vehicle: bool
    crash_object: bool
    out_of_road: bool
    arrive_dest: bool
    route_completion: float  # 0..1 after the step
    progress_m: float  # travelled route length during the step (m)
    occupancy: np.ndarray  # (2, rows, cols) uint8, ORV BEV convention (channel 0 occupancy, 1 drivable)
    noise_sigma: float = 0.0
    noise_burst: bool = False
    actors: Optional[List[dict]] = None  # optional list of {actor_id, class_name, ...} records
    extra: Dict[str, float] = field(default_factory=dict)
