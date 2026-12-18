"""Frame and camera conventions shared by the MetaDrive adapter. Pure numpy (no simulator import).

Frames (see ``geometry/frames.py``; ``T_a_b`` maps coordinates in frame b into frame a):

* ORV ego: X forward, Y left, Z up. Origin = ground point below the REAR AXLE.
* ORV camera optical: X right, Y down, Z forward (OpenCV).
* MetaDrive world = Panda3D world (no axis flip): X, Y horizontal, Z up. Ground is z = 0.
* MetaDrive vehicle node (``vehicle.origin``, Panda local frame): +Y forward, +X right, +Z up.
  Its heading ``vehicle.heading_theta`` equals the Panda yaw + pi/2, so the vehicle's forward
  direction in the world is ``(cos heading_theta, sin heading_theta)`` (verified by
  ``tests/test_p6_sim_metadrive.py``).
* Panda camera node local frame: +Y view direction, +X right, +Z up.

Conversions (all documented here, nothing is hardcoded in the rig):

* ``M_EGO_FROM_VEHICLE``: ``p_ego = M @ p_vehicle_local`` (ego X = local Y, ego Y = -local X, ego Z = local Z).
* ``T_vehicle_ego(rear_wheelbase, drop)``: ego -> vehicle-local. The ego origin is the rear-axle
  ground point: local ``(0, -REAR_WHEELBASE, -drop)`` where ``drop`` is the height of the chassis
  node above the ground at rest (measured 0.537 m for ``metadrive DefaultVehicle``).
* ``T_PANDA_FROM_OPTICAL``: optical -> Panda camera-local. Optical +Z (forward) -> Panda +Y,
  optical +X (right) -> Panda +X, optical +Y (down) -> Panda -Z.
* Panda matrices are row-vector convention. For a column-convention 4x4 ``T``, the Panda matrix is
  ``T.T`` (``panda_matrix_rows(T)`` returns it flattened row-major for ``LMatrix4f``).
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

__all__ = [
    "M_EGO_FROM_VEHICLE",
    "P_PANDA_FROM_OPTICAL",
    "T_PANDA_FROM_OPTICAL",
    "vertical_fov_deg",
    "vfov_for_hfov",
    "orthonormal_rotation",
    "T_vehicle_ego",
    "T_from_panda_rows",
    "panda_rows_from_T",
    "T_world_ego_from_vehicle",
    "T_vehicle_camera_node",
    "ego_twist",
    "ego_planar_speed",
    "ego_planar_pose",
    "project_pinhole",
]

#: vehicle-local (Panda) -> ego rotation: p_ego = M @ p_local. det = +1.
M_EGO_FROM_VEHICLE = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

#: optical (x right, y down, z forward) -> Panda camera-local (x right, y forward, z up), rotation part.
P_PANDA_FROM_OPTICAL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
T_PANDA_FROM_OPTICAL = np.eye(4)
T_PANDA_FROM_OPTICAL[:3, :3] = P_PANDA_FROM_OPTICAL


def vfov_for_hfov(hfov_deg: float, width: int, height: int) -> float:
    """Vertical FOV (deg) giving square pixels: ``vfov = 2 atan(tan(hfov/2) * H / W)``."""
    if not (0.0 < hfov_deg < 180.0):
        raise ValueError(f"hfov must be in (0, 180) degrees, got {hfov_deg}")
    return math.degrees(2.0 * math.atan(math.tan(math.radians(hfov_deg) / 2.0) * height / width))


def vertical_fov_deg(hfov_deg: float, width: int, height: int) -> float:
    """Alias of :func:`vfov_for_hfov`."""
    return vfov_for_hfov(hfov_deg, width, height)


def orthonormal_rotation(R: np.ndarray) -> np.ndarray:
    """Nearest proper rotation to ``R`` (SVD polar projection). Needed because Panda stores float32."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    return U @ D @ Vt


def T_vehicle_ego(rear_wheelbase_m: float, drop_m: float) -> np.ndarray:
    """``T_vehicle_ego``: ego-frame point -> vehicle-local (Panda node) point.

    The ego origin (rear-axle ground point) sits at vehicle-local ``(0, -rear_wheelbase, -drop)``.
    """
    T = np.eye(4)
    T[:3, :3] = M_EGO_FROM_VEHICLE.T  # inverse of M (a rotation)
    T[:3, 3] = [0.0, -float(rear_wheelbase_m), -float(drop_m)]
    return T


def T_from_panda_rows(rows: Sequence[Sequence[float]]) -> np.ndarray:
    """Column-convention 4x4 from a Panda row-vector matrix (``LMatrix4``): ``T = M.T``."""
    return np.asarray(rows, dtype=float).reshape(4, 4).T.copy()


def panda_rows_from_T(T: np.ndarray) -> Tuple[float, ...]:
    """Flattened row-major 16-tuple for ``LMatrix4f`` from a column-convention 4x4 ``T``."""
    return tuple(float(v) for v in np.asarray(T, dtype=float).T.reshape(-1))


def T_world_ego_from_vehicle(T_world_vehicle: np.ndarray, T_vehicle_ego_: np.ndarray) -> np.ndarray:
    """``T_world_ego = T_world_vehicle @ T_vehicle_ego`` with the rotation re-orthonormalised (float32 safe)."""
    T = np.asarray(T_world_vehicle, dtype=float) @ np.asarray(T_vehicle_ego_, dtype=float)
    out = np.eye(4)
    out[:3, :3] = orthonormal_rotation(T[:3, :3])
    out[:3, 3] = T[:3, 3]
    return out


def T_vehicle_camera_node(T_vehicle_ego_: np.ndarray, T_ego_camera: np.ndarray) -> np.ndarray:
    """Camera node pose relative to the vehicle node: ``T_vehicle_ego @ T_ego_camera @ inv(T_PANDA_FROM_OPTICAL)``.

    ``T_ego_camera`` is the ORV optical -> ego transform (``RigParams.cameras[*].T_ego_cam``). The
    returned matrix is the Panda camera-node local -> vehicle-local transform.
    """
    T = np.asarray(T_vehicle_ego_, dtype=float) @ np.asarray(T_ego_camera, dtype=float)
    return T @ np.linalg.inv(T_PANDA_FROM_OPTICAL)


def ego_twist(T_world_ego: np.ndarray, v_world: Sequence[float], w_world: Sequence[float]) -> Tuple[np.ndarray, float]:
    """Ego-frame linear velocity (3,) and yaw rate (rad/s, about ego Z)."""
    R = np.asarray(T_world_ego, dtype=float)[:3, :3]
    v_ego = R.T @ np.asarray(v_world, dtype=float).reshape(3)
    w_ego = R.T @ np.asarray(w_world, dtype=float).reshape(3)
    return v_ego, float(w_ego[2])


def ego_planar_speed(v_ego: Sequence[float]) -> float:
    """Planar ego speed (m/s): the norm of the ego-frame ``(vx, vy)``; the vertical component (chassis bounce, about
    0.2 m/s at rest with the 3-D norm) is excluded. This is the speed written into the nav vector (dataset p6-0.2).
    """
    v = np.asarray(v_ego, dtype=float).reshape(-1)
    return float(math.hypot(v[0], v[1]))


def ego_planar_pose(T_world_ego: np.ndarray) -> Tuple[float, float, float]:
    """``(x, y, yaw)`` of the ego origin and forward axis in the world plane (for planar BEV work)."""
    T = np.asarray(T_world_ego, dtype=float)
    yaw = math.atan2(T[1, 0], T[0, 0])
    return float(T[0, 3]), float(T[1, 3]), yaw


def project_pinhole(K: np.ndarray, pts_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project optical-frame points ``(N, 3)`` -> ``(uv (N,2), z (N,))`` (no distortion)."""
    pts = np.asarray(pts_cam, dtype=float).reshape(-1, 3)
    z = pts[:, 2]
    uv = np.full((pts.shape[0], 2), np.nan)
    ok = z > 1e-9
    uv[ok, 0] = K[0, 0] * pts[ok, 0] / z[ok] + K[0, 2]
    uv[ok, 1] = K[1, 1] * pts[ok, 1] / z[ok] + K[1, 2]
    return uv, z
