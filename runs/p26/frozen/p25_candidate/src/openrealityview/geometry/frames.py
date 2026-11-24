"""Rigid-transform algebra and coordinate conventions for OpenRealityView.

Conventions (mirrored in docs/ARCHITECTURE.md, "Coordinate conventions"):

* ``world`` and ``ego`` frames: REP-103-like. X forward, Y left, Z up.
  Right-handed, meters, radians internally.
* ``camera optical`` frame: OpenCV. X right, Y down, Z forward (optical axis).
  The virtual camera uses the same optical convention.
* Transform naming: ``T_a_b`` is a 4x4 homogeneous matrix that maps coordinates
  expressed in frame ``b`` into frame ``a``::

      p_a = T_a_b @ p_b        and        compose(T_a_b, T_b_c) == T_a_c

* Yaw/pitch/roll (radians unless ``degrees=True``)::

      R = Rz(yaw) @ Ry(pitch) @ Rx(roll)      (ZYX intrinsic == XYZ extrinsic)

  Each angle is a right-hand rotation about its named body axis:
  yaw > 0 turns left (counter-clockwise seen from above),
  pitch > 0 pitches the nose DOWN (rotation about +Y, the left axis),
  roll > 0 lowers the right side (rotation about +X, the forward axis).

Nothing in this module reads configuration or hardcodes sensor poses.
"""

from __future__ import annotations

import math
from typing import Sequence, Union

import numpy as np

__all__ = [
    "AXIS_CONVENTION",
    "EGO_AXES",
    "OPTICAL_AXES",
    "R_BODY_OPTICAL",
    "T_BODY_OPTICAL",
    "ORTHO_TOL",
    "rot_x",
    "rot_y",
    "rot_z",
    "rotation_from_ypr",
    "ypr_from_rotation",
    "make_T",
    "pose_from_ypr",
    "rotation_of",
    "translation_of",
    "rotation_error",
    "is_rotation",
    "is_se3",
    "check_se3",
    "invert",
    "compose",
    "transform_points",
    "transform_vectors",
    "heading_of",
    "look_at_pose",
]

ArrayLike = Union[np.ndarray, Sequence]

#: Human-readable axis convention, stored verbatim in dataset calibration files.
AXIS_CONVENTION = "ego: x_forward,y_left,z_up; camera: opencv x_right,y_down,z_forward"
EGO_AXES = "x_forward,y_left,z_up"
OPTICAL_AXES = "x_right,y_down,z_forward"

#: Tolerance used for orthonormality / det checks on rotation matrices.
ORTHO_TOL = 1e-6

#: Rotation mapping OpenCV optical coordinates into a REP-103 body frame whose
#: +X axis is the camera viewing direction. Columns are the body-frame images of
#: the optical basis vectors: optical x (right) -> body -Y, optical y (down) ->
#: body -Z, optical z (forward) -> body +X. det = +1.
R_BODY_OPTICAL = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ]
)

#: Homogeneous form of ``R_BODY_OPTICAL`` with zero translation: T_body_optical.
T_BODY_OPTICAL = np.eye(4)
T_BODY_OPTICAL[:3, :3] = R_BODY_OPTICAL


def rot_x(angle: float) -> np.ndarray:
    """Right-hand rotation matrix about +X by ``angle`` radians."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    """Right-hand rotation matrix about +Y by ``angle`` radians (positive tilts +X down)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    """Right-hand rotation matrix about +Z by ``angle`` radians (positive turns left)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_from_ypr(yaw: float, pitch: float, roll: float, degrees: bool = False) -> np.ndarray:
    """Build R = Rz(yaw) @ Ry(pitch) @ Rx(roll) (ZYX intrinsic).

    Args:
        yaw: rotation about the body/world Z axis (positive = left).
        pitch: rotation about Y (positive = nose down).
        roll: rotation about X (positive = right side down).
        degrees: interpret the three angles as degrees instead of radians.

    Returns:
        3x3 proper rotation matrix (det +1).
    """
    if degrees:
        yaw, pitch, roll = math.radians(yaw), math.radians(pitch), math.radians(roll)
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def ypr_from_rotation(R: ArrayLike, degrees: bool = False) -> tuple[float, float, float]:
    """Inverse of :func:`rotation_from_ypr` (gimbal lock at |pitch|=90 deg is not handled).

    Returns:
        ``(yaw, pitch, roll)`` in radians (or degrees if ``degrees=True``).
    """
    R = np.asarray(R, dtype=float)
    pitch = math.asin(min(1.0, max(-1.0, -R[2, 0])))
    yaw = math.atan2(R[1, 0], R[0, 0])
    roll = math.atan2(R[2, 1], R[2, 2])
    if degrees:
        return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)
    return yaw, pitch, roll


def make_T(R: ArrayLike, t: ArrayLike = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Assemble a 4x4 homogeneous transform from a 3x3 rotation and a 3-vector translation.

    The rotation is NOT validated here; use :func:`check_se3` when input is untrusted.
    """
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def pose_from_ypr(
    t: ArrayLike, yaw: float, pitch: float, roll: float, degrees: bool = False
) -> np.ndarray:
    """Convenience: ``make_T(rotation_from_ypr(...), t)``."""
    return make_T(rotation_from_ypr(yaw, pitch, roll, degrees=degrees), t)


def rotation_of(T: ArrayLike) -> np.ndarray:
    """Return a copy of the 3x3 rotation block of ``T``."""
    return np.array(np.asarray(T, dtype=float)[:3, :3])


def translation_of(T: ArrayLike) -> np.ndarray:
    """Return a copy of the translation column of ``T`` as shape (3,)."""
    return np.array(np.asarray(T, dtype=float)[:3, 3])


def rotation_error(R: ArrayLike) -> float:
    """Maximum of ``|R^T R - I|`` entries and ``|det(R) - 1|``; zero for a proper rotation."""
    R = np.asarray(R, dtype=float)
    orth = np.abs(R.T @ R - np.eye(3)).max()
    det = abs(np.linalg.det(R) - 1.0)
    return float(max(orth, det))


def is_rotation(R: ArrayLike, tol: float = ORTHO_TOL) -> bool:
    """True if ``R`` is orthonormal with det +1 within ``tol``."""
    R = np.asarray(R, dtype=float)
    return R.shape == (3, 3) and rotation_error(R) <= tol


def check_se3(T: ArrayLike, tol: float = ORTHO_TOL) -> None:
    """Raise ``ValueError`` unless ``T`` is a finite 4x4 proper rigid transform."""
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4):
        raise ValueError(f"transform must be 4x4, got shape {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError("transform contains non-finite values")
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError("bottom row of transform must be [0, 0, 0, 1]")
    err = rotation_error(T[:3, :3])
    if err > tol:
        raise ValueError(f"rotation block is not a proper rotation (error {err:.3e})")


def is_se3(T: ArrayLike, tol: float = ORTHO_TOL) -> bool:
    """Boolean version of :func:`check_se3`."""
    try:
        check_se3(T, tol)
    except ValueError:
        return False
    return True


def invert(T: ArrayLike) -> np.ndarray:
    """Closed-form inverse of a rigid transform: ``[R^T, -R^T t; 0, 1]``.

    Uses the transpose of the rotation instead of ``np.linalg.inv`` so it is exact
    for orthonormal rotations and does not depend on a general matrix inverse.
    """
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def compose(*transforms: ArrayLike) -> np.ndarray:
    """Chain transforms left to right: ``compose(T_a_b, T_b_c) == T_a_b @ T_b_c``.

    The caller is responsible for frame-name consistency (the right-hand frame of
    each transform must equal the left-hand frame of the next).
    """
    result = np.eye(4)
    for T in transforms:
        result = result @ np.asarray(T, dtype=float)
    return result


def transform_points(T: ArrayLike, points: ArrayLike) -> np.ndarray:
    """Apply ``T`` to points: ``p_a = T_a_b @ p_b`` for a batch of points.

    Args:
        T: 4x4 transform (maps source frame b to target frame a).
        points: array whose last axis is 3, e.g. (3,), (N, 3) or (H, W, 3).

    Returns:
        Array of the same shape as ``points``, expressed in frame a.
    """
    T = np.asarray(T, dtype=float)
    pts = np.asarray(points, dtype=float)
    if pts.shape[-1] != 3:
        raise ValueError(f"points must have last dimension 3, got shape {pts.shape}")
    flat = pts.reshape(-1, 3)
    out = flat @ T[:3, :3].T + T[:3, 3]
    return out.reshape(pts.shape)


def transform_vectors(T: ArrayLike, vectors: ArrayLike) -> np.ndarray:
    """Rotate direction vectors by the rotation block of ``T`` (no translation)."""
    T = np.asarray(T, dtype=float)
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 3:
        raise ValueError(f"vectors must have last dimension 3, got shape {v.shape}")
    return (v.reshape(-1, 3) @ T[:3, :3].T).reshape(v.shape)


def heading_of(T: ArrayLike) -> float:
    """Heading (yaw, radians) of the +X axis of ``T``'s frame, measured about +Z in the parent frame."""
    R = np.asarray(T, dtype=float)[:3, :3]
    return math.atan2(R[1, 0], R[0, 0])


def look_at_pose(position: ArrayLike, target: ArrayLike, up: ArrayLike = (0.0, 0.0, 1.0)) -> np.ndarray:
    """Pose of an OPTICAL camera at ``position`` looking at ``target``.

    The returned matrix maps optical-frame coordinates into the parent frame of
    ``position``/``target`` (i.e. it is ``T_parent_optical``). Optical +Z points from
    position towards target; optical +X ("right") is ``forward x up``; optical +Y
    ("down") completes the right-handed frame.

    Raises:
        ValueError: if position and target coincide or the view direction is parallel to ``up``.
    """
    p = np.asarray(position, dtype=float).reshape(3)
    q = np.asarray(target, dtype=float).reshape(3)
    fwd = q - p
    n = np.linalg.norm(fwd)
    if n < 1e-12:
        raise ValueError("look_at: position and target coincide")
    fwd = fwd / n
    right = np.cross(fwd, np.asarray(up, dtype=float))
    nr = np.linalg.norm(right)
    if nr < 1e-9:
        raise ValueError("look_at: view direction is parallel to up vector")
    right = right / nr
    down = np.cross(fwd, right)
    return make_T(np.column_stack([right, down, fwd]), p)
