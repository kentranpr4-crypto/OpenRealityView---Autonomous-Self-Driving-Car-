"""Pinhole projection, unprojection, pixel grids and the full camera->virtual chain.

Pixel convention
    Pixel coordinates are ``(u, v)`` = (column, row) with PIXEL CENTERS at integer
    coordinates (OpenCV convention). The image area therefore spans
    ``u in [-0.5, width - 0.5)`` and ``v in [-0.5, height - 0.5)``.
    Principal point default: ``cx = (width - 1) / 2``, ``cy = (height - 1) / 2``.

Depth convention
    ``depth`` is always the Z-DEPTH: the coordinate along the optical axis, NOT the
    Euclidean ray length. ``unproject(uv, depth, K)`` returns the 3D point whose
    optical-frame z equals ``depth``.

Chain (camera pixel -> virtual pixel), all frames ``T_a_b`` as in ``frames.py``::

    q_c = depth * inv(K_i) @ [u, v, 1]          (unproject)
    q_e = T_ego_cam[i] @ q_c                    (camera optical -> ego)
    q_w = T_world_ego(t) @ q_e                  (ego -> world)
    q_v = inv(T_world_virtual(t)) @ q_w         (world -> virtual optical)
    p_v = project(K_virtual, q_v)               (pinhole, positive-depth check)

Distortion (``project_distorted``, ``undistort_pixels``) uses OpenCV's model with
coefficients ordered ``(k1, k2, p1, p2, k3)``. Synthetic fixtures use zeros, in which
case the distorted and undistorted paths are identical.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

from .frames import check_se3, heading_of, invert, look_at_pose, transform_points

__all__ = [
    "Projection",
    "K_from_fov",
    "make_K",
    "pixel_grid",
    "unproject",
    "unproject_depth_map",
    "project",
    "project_distorted",
    "undistort_pixels",
    "camera_pixels_to_frame",
    "frame_points_to_pixels",
    "chain_pixels_to_virtual",
    "chase_camera_pose",
]


class Projection(NamedTuple):
    """Result of projecting 3D points into an image.

    Attributes:
        uv: (N, 2) float64 pixel coordinates; NaN where the point is not projectable.
        depth: (N,) z-depth along the optical axis (same frame as the input points).
        valid: (N,) bool, True iff ``depth > eps`` and (if an image size was given) the
            pixel lies inside the image.
    """

    uv: np.ndarray
    depth: np.ndarray
    valid: np.ndarray


def make_K(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Assemble a 3x3 pinhole intrinsic matrix."""
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)


def K_from_fov(width: int, height: int, fov_h_deg: float) -> np.ndarray:
    """Square-pixel intrinsics from a horizontal field of view.

    ``fx = fy = (width / 2) / tan(fov_h / 2)``, principal point at the pixel-center
    midpoint ``((width-1)/2, (height-1)/2)``.

    Raises:
        ValueError: if ``fov_h_deg`` is not in (0, 180) or the size is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    if not (0.0 < fov_h_deg < 180.0):
        raise ValueError(f"horizontal FOV must be in (0, 180) degrees, got {fov_h_deg}")
    f = (width / 2.0) / math.tan(math.radians(fov_h_deg) / 2.0)
    return make_K(f, f, (width - 1) / 2.0, (height - 1) / 2.0)


def pixel_grid(width: int, height: int) -> np.ndarray:
    """Pixel-center grid of shape (height, width, 2) holding ``(u, v)`` = (col, row)."""
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    return np.stack([u, v], axis=-1)


def unproject(uv: Sequence, depth, K: np.ndarray) -> np.ndarray:
    """Lift pixels with known z-depth to 3D points in the camera optical frame.

    Args:
        uv: (N, 2) pixel coordinates ``(u, v)``.
        depth: scalar or (N,) z-depth along the optical axis (metres).
        K: 3x3 intrinsics.

    Returns:
        (N, 3) points ``q_c = depth * inv(K) @ [u, v, 1]``.
    """
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    z = np.broadcast_to(np.asarray(depth, dtype=float).reshape(-1), (uv.shape[0],))
    K = np.asarray(K, dtype=float)
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * z
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], axis=-1)


def unproject_depth_map(depth_map: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Unproject a dense (H, W) z-depth map to (H, W, 3) optical-frame points.

    Invalid pixels should be encoded by the caller (e.g. depth <= 0 or NaN); this
    function does not mask them.
    """
    depth_map = np.asarray(depth_map, dtype=float)
    if depth_map.ndim != 2:
        raise ValueError("depth_map must be 2-D (H, W)")
    H, W = depth_map.shape
    uv = pixel_grid(W, H).reshape(-1, 2)
    return unproject(uv, depth_map.reshape(-1), K).reshape(H, W, 3)


def project(
    points_cam: Sequence,
    K: np.ndarray,
    image_size: Optional[Tuple[int, int]] = None,
    eps: float = 1e-6,
) -> Projection:
    """Pinhole projection of optical-frame points (no distortion).

    Args:
        points_cam: (N, 3) or (..., 3) points in the camera optical frame.
        K: 3x3 intrinsics.
        image_size: optional ``(width, height)``. When given, ``valid`` additionally
            requires the pixel to lie inside the image.
        eps: minimum positive depth.

    Returns:
        :class:`Projection`. ``uv`` is NaN and ``valid`` False wherever ``depth <= eps``.
    """
    pts = np.asarray(points_cam, dtype=float).reshape(-1, 3)
    K = np.asarray(K, dtype=float)
    z = pts[:, 2]
    ok_depth = z > eps
    z_safe = np.where(ok_depth, z, 1.0)
    u = K[0, 0] * pts[:, 0] / z_safe + K[0, 2]
    v = K[1, 1] * pts[:, 1] / z_safe + K[1, 2]
    uv = np.stack([u, v], axis=-1)
    valid = ok_depth.copy()
    if image_size is not None:
        w, h = image_size
        valid &= (u >= -0.5) & (u < w - 0.5) & (v >= -0.5) & (v < h - 0.5)
    uv[~ok_depth] = np.nan
    return Projection(uv=uv, depth=z.copy(), valid=valid)


def project_distorted(
    points_cam: Sequence,
    K: np.ndarray,
    dist: Sequence[float],
    image_size: Optional[Tuple[int, int]] = None,
    eps: float = 1e-6,
) -> Projection:
    """Pinhole projection WITH OpenCV distortion ``dist = (k1, k2, p1, p2, k3)``.

    Points with ``depth <= eps`` are masked out; they are never passed to cv2 because
    OpenCV's model is undefined behind the camera.
    """
    pts = np.asarray(points_cam, dtype=float).reshape(-1, 3)
    K = np.asarray(K, dtype=float)
    dist_arr = np.asarray(dist, dtype=float).reshape(-1)
    ok_depth = pts[:, 2] > eps
    uv = np.full((pts.shape[0], 2), np.nan)
    if np.any(ok_depth):
        img, _ = cv2.projectPoints(
            pts[ok_depth].reshape(-1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            K,
            dist_arr,
        )
        uv[ok_depth] = img.reshape(-1, 2)
    valid = ok_depth.copy()
    if image_size is not None:
        w, h = image_size
        u, v = uv[:, 0], uv[:, 1]
        valid &= (u >= -0.5) & (u < w - 0.5) & (v >= -0.5) & (v < h - 0.5)
    return Projection(uv=uv, depth=pts[:, 2].copy(), valid=valid)


def undistort_pixels(uv: Sequence, K: np.ndarray, dist: Sequence[float]) -> np.ndarray:
    """Map distorted pixel coordinates to undistorted pixel coordinates (same K)."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 1, 2)
    out = cv2.undistortPoints(uv, np.asarray(K, dtype=float), np.asarray(dist, dtype=float), P=np.asarray(K, dtype=float))
    return out.reshape(-1, 2)


def camera_pixels_to_frame(uv: Sequence, depth, K: np.ndarray, T_frame_cam: np.ndarray) -> np.ndarray:
    """Pixels with z-depth -> 3D points in a parent frame (``T_frame_cam`` maps optical->frame).

    Example: ``camera_pixels_to_frame(uv, d, K, T_ego_cam)`` yields ego-frame points.
    """
    pc = unproject(uv, depth, K)
    return transform_points(T_frame_cam, pc)


def frame_points_to_pixels(
    points_frame: Sequence,
    T_frame_cam: np.ndarray,
    K: np.ndarray,
    image_size: Optional[Tuple[int, int]] = None,
    eps: float = 1e-6,
) -> Projection:
    """3D points in a parent frame -> pixels of the camera with pose ``T_frame_cam``."""
    pc = transform_points(invert(T_frame_cam), np.asarray(points_frame, dtype=float).reshape(-1, 3))
    return project(pc, K, image_size=image_size, eps=eps)


def chain_pixels_to_virtual(
    uv: Sequence,
    depth,
    K_cam: np.ndarray,
    T_ego_cam: np.ndarray,
    T_world_ego: np.ndarray,
    T_world_virtual: np.ndarray,
    K_virtual: np.ndarray,
    virtual_image_size: Tuple[int, int],
    eps: float = 1e-6,
) -> Projection:
    """Full chain: input camera pixel + z-depth -> virtual camera pixel.

    Returns the virtual-camera :class:`Projection` for the lifted world points. Points
    that are behind the virtual camera or outside its image are marked invalid. The
    intermediate world points are available via :func:`camera_pixels_to_frame`.
    """
    T_world_cam = T_world_ego @ T_ego_cam
    pw = camera_pixels_to_frame(uv, depth, K_cam, T_world_cam)
    return frame_points_to_pixels(pw, T_world_virtual, K_virtual, image_size=virtual_image_size, eps=eps)


def chase_camera_pose(
    T_world_ego: np.ndarray,
    yaw_deg: float = 0.0,
    pitch_deg: float = 30.0,
    height_m: float = 7.0,
    follow_distance_m: float = 12.0,
    look_at_world: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Elevated chase camera around the ego vehicle.

    The camera orbits the ego origin (projected onto the ground) at a horizontal
    distance ``follow_distance_m`` and height ``height_m`` above the ego origin.

    * ``yaw_deg`` is the orbit azimuth measured from the ego heading: 0 puts the camera
      BEHIND the ego, +90 puts it on the ego's LEFT, 180 in FRONT. Positive is
      counter-clockwise, consistent with the yaw convention in ``frames.py``.
    * ``pitch_deg`` is the optical-axis tilt BELOW the horizontal (positive = looking
      down). The camera faces the ego origin horizontally and is then tilted by
      ``pitch_deg``. Must lie in (-89, 89).
    * ``look_at_world``: if given, the camera instead looks at this world point and
      ``pitch_deg`` is ignored.

    Returns:
        ``T_world_virtual`` (4x4): maps virtual OPTICAL coordinates to world. Use
        ``invert(T_world_virtual)`` to map world points into the virtual camera.
    """
    T = np.asarray(T_world_ego, dtype=float)
    check_se3(T)
    anchor = T[:3, 3]
    phi = heading_of(T) + math.pi - math.radians(yaw_deg)
    u_dir = np.array([math.cos(phi), math.sin(phi), 0.0])  # anchor -> camera, horizontal
    position = anchor + follow_distance_m * u_dir + np.array([0.0, 0.0, height_m])
    if look_at_world is not None:
        return look_at_pose(position, np.asarray(look_at_world, dtype=float))
    if not (-89.0 < pitch_deg < 89.0):
        raise ValueError(f"pitch_deg must be in (-89, 89), got {pitch_deg}")
    p = math.radians(pitch_deg)
    fwd = np.array([-math.cos(p) * u_dir[0], -math.cos(p) * u_dir[1], -math.sin(p)])
    return look_at_pose(position, position + fwd)
