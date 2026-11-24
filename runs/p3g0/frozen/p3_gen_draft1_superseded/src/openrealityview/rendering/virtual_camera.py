"""Elevated virtual chase camera (render REQUEST, not inference data).

``VirtualCameraParams`` is what a UI sends: yaw / pitch / height / follow distance / field of view /
image size. :func:`virtual_camera_from_params` converts it into ``T_world_virtual`` (OpenCV optical
pose, maps virtual optical coordinates to world) and the intrinsics ``K``. It wraps
``geometry.projection.chase_camera_pose`` and ``K_from_fov``. Nothing here reads images or oracle data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.frames import check_se3
from ..geometry.projection import K_from_fov, chase_camera_pose

__all__ = ["VirtualCameraParams", "virtual_camera_from_params"]


@dataclass(frozen=True)
class VirtualCameraParams:
    """Chase-camera request. Angles in degrees; lengths in metres.

    yaw_deg: orbit azimuth from the ego heading (0 = behind the ego, +90 = ego's left, 180 = in front).
    pitch_deg: optical-axis tilt below the horizontal (positive looks down); must lie in (-89, 89).
    height_m: camera height above the ego origin. follow_distance_m: horizontal orbit radius.
    fov_h_deg: horizontal field of view. width, height: image size in pixels.
    """

    yaw_deg: float = 0.0
    pitch_deg: float = 35.0
    height_m: float = 7.0
    follow_distance_m: float = 12.0
    fov_h_deg: float = 70.0
    width: int = 512
    height: int = 288

    def __post_init__(self) -> None:
        if not (-89.0 < self.pitch_deg < 89.0):
            raise ValueError(f"pitch_deg must be in (-89, 89), got {self.pitch_deg}")
        if not (0.5 <= self.height_m <= 100.0):
            raise ValueError(f"height_m must be in [0.5, 100], got {self.height_m}")
        if not (0.5 <= self.follow_distance_m <= 200.0):
            raise ValueError(f"follow_distance_m must be in [0.5, 200], got {self.follow_distance_m}")
        if not (1.0 < self.fov_h_deg < 170.0):
            raise ValueError(f"fov_h_deg must be in (1, 170), got {self.fov_h_deg}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")


def virtual_camera_from_params(params: VirtualCameraParams, T_world_ego: np.ndarray):
    """Return ``(T_world_virtual, K)`` for the given request and current ego pose.

    ``T_world_virtual`` (4x4) maps virtual OPTICAL coordinates to world. ``K`` (3x3) is the pinhole
    intrinsics for ``params.width x params.height`` pixels.
    """
    T = np.asarray(T_world_ego, dtype=float)
    check_se3(T)
    T_wv = chase_camera_pose(
        T,
        yaw_deg=float(params.yaw_deg),
        pitch_deg=float(params.pitch_deg),
        height_m=float(params.height_m),
        follow_distance_m=float(params.follow_distance_m),
    )
    K = K_from_fov(int(params.width), int(params.height), float(params.fov_h_deg))
    return T_wv, K
