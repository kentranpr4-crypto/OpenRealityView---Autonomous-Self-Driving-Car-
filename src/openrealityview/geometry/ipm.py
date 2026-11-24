"""Ground-plane inverse perspective mapping (IPM) baseline.

FLAT_ROAD_ASSUMPTION (limited baseline, NOT general 3D geometry)
    Every function here intersects camera rays with the plane ``z = ground_z`` in a
    parent frame (the ego frame by default). This is only correct where the road is
    flat, and it is wrong for: curbs, ramps, bridges, vehicles (their tops are above the
    plane), pedestrians, and anything above ground. Use it as a fast drivable-surface
    baseline with an explicit coverage mask, NOT as a substitute for per-pixel depth
    lifting (see ``zbuffer.py`` and the depth-based pipeline).

    The BEV from IPM must be labelled ``FLAT_ROAD_ASSUMPTION`` wherever it is shown.

Rays
    A pixel defines a direction ``d_cam = normalize(inv(K) @ [u, v, 1])`` in the optical
    frame. The ray is valid only if it points DOWNWARD in the parent frame
    (``d_frame.z < -eps``), so rays at or above the horizon never hit the plane. The
    intersection distance is the Euclidean range along the unit ray and must lie in
    ``[min_range_m, max_range_m]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, NamedTuple, Sequence, Tuple

import numpy as np

from .calibration import CameraParams
from .frames import invert, transform_points
from .projection import project
from .warp import BevGridSpec

__all__ = [
    "FLAT_ROAD_ASSUMPTION",
    "GroundHits",
    "BevCoverage",
    "ground_points_from_pixels",
    "bev_coverage",
    "ipm_sample_image",
]

FLAT_ROAD_ASSUMPTION = (
    "FLAT_ROAD_ASSUMPTION: all results assume the ground is the plane z = ground_z in the "
    "parent frame. Limited baseline: invalid for slopes, curbs, bridges and any object "
    "above the ground; labels must say FLAT_ROAD_ASSUMPTION."
)


class GroundHits(NamedTuple):
    """Ground-plane intersections for a set of pixels.

    Attributes:
        points: (N, 3) intersection points in the parent frame (z == ground_z where valid).
        range_m: (N,) Euclidean distance from the camera centre to the hit (metres).
        valid: (N,) bool, ray points downward and range is within the configured limits.
    """

    points: np.ndarray
    range_m: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class BevCoverage:
    """Which BEV cells a camera set can observe under the flat-road assumption.

    Attributes:
        count: (rows, cols) int, number of cameras that see each cell.
        mask: (rows, cols) bool, True where ``count > 0``.
        per_camera: camera name -> (rows, cols) bool visibility mask.
    """

    count: np.ndarray
    mask: np.ndarray
    per_camera: Dict[str, np.ndarray]


def ground_points_from_pixels(
    uv: Sequence,
    K: np.ndarray,
    T_frame_cam: np.ndarray,
    ground_z: float = 0.0,
    min_range_m: float = 0.5,
    max_range_m: float = 60.0,
    eps: float = 1e-9,
) -> GroundHits:
    """Intersect pixel rays with the plane ``z = ground_z`` of the parent frame.

    Args:
        uv: (N, 2) pixel coordinates.
        K: 3x3 intrinsics.
        T_frame_cam: camera optical pose ``T_parent_cam`` (e.g. ``T_ego_cam``).
        ground_z: plane height in the parent frame (metres).
        min_range_m, max_range_m: accepted Euclidean range along the ray.
        eps: threshold on the downward component of the ray.

    Returns:
        :class:`GroundHits`. ``points`` are NaN where ``valid`` is False.
    """
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T_frame_cam, dtype=float)
    d_cam = np.column_stack(
        [(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))]
    )
    d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
    d = d_cam @ T[:3, :3].T  # unit ray directions in the parent frame
    o = T[:3, 3]
    dz = d[:, 2]
    downward = dz < -eps
    dz_safe = np.where(downward, dz, -1.0)
    rng = (ground_z - o[2]) / dz_safe
    valid = downward & (rng >= min_range_m) & (rng <= max_range_m)
    pts = o[None, :] + rng[:, None] * d
    pts[~valid] = np.nan
    rng_out = np.where(valid, rng, np.nan)
    return GroundHits(points=pts, range_m=rng_out, valid=valid)


def bev_coverage(
    spec: BevGridSpec,
    cameras: Mapping[str, CameraParams] | Iterable[CameraParams],
    ground_z: float = 0.0,
    min_range_m: float = 0.5,
    max_range_m: float = 60.0,
) -> BevCoverage:
    """Which BEV cells (ego frame, flat ground at ``ground_z``) fall inside each camera image.

    A cell is covered by a camera when its centre ``(x, y, ground_z)`` is in front of the
    optical plane, inside the image (pixel-centre convention of ``projection.py``), and
    within ``max_range_m`` of the camera centre. FLAT_ROAD_ASSUMPTION applies.
    """
    cams = list(cameras.values()) if isinstance(cameras, Mapping) else list(cameras)
    centers = spec.centers().reshape(-1, 2)
    pts = np.column_stack([centers, np.full(len(centers), ground_z)])
    H, W = spec.shape
    count = np.zeros(H * W, dtype=np.int32)
    per_camera: Dict[str, np.ndarray] = {}
    for cam in cams:
        pc = transform_points(invert(cam.T_ego_cam), pts)
        proj = project(pc, cam.K, image_size=cam.image_size)
        rng = np.linalg.norm(pts - cam.position_ego[None, :], axis=1)
        ok = proj.valid & (rng >= min_range_m) & (rng <= max_range_m)
        count += ok.astype(np.int32)
        per_camera[cam.name] = ok.reshape(H, W)
    count2d = count.reshape(H, W)
    return BevCoverage(count=count2d, mask=count2d > 0, per_camera=per_camera)


def ipm_sample_image(
    image: np.ndarray,
    spec: BevGridSpec,
    cam: CameraParams,
    ground_z: float = 0.0,
    min_range_m: float = 0.5,
    max_range_m: float = 60.0,
    fill_value: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample one camera image onto the BEV ground grid (nearest neighbour, backward mapping).

    Each BEV cell centre on the ground plane is projected into the camera; the pixel it
    lands on is copied. This is FLAT_ROAD_ASSUMPTION: objects above the ground appear
    smeared or mis-located in the result.

    Args:
        image: (height, width, 3) uint8 RGB image from ``cam``.
        spec: BEV grid (ego frame).
        cam: calibrated camera providing ``K``, ``T_ego_cam``, and image size.

    Returns:
        ``(bev_rgb, valid)``: (rows, cols, 3) uint8 with ``fill_value`` where unknown, and a
        (rows, cols) bool mask of cells that were sampled from this camera.
    """
    image = np.asarray(image)
    if image.shape[:2] != (cam.height, cam.width):
        raise ValueError(f"image shape {image.shape} does not match camera {cam.name} ({cam.height}x{cam.width})")
    centers = spec.centers().reshape(-1, 2)
    pts = np.column_stack([centers, np.full(len(centers), ground_z)])
    pc = transform_points(invert(cam.T_ego_cam), pts)
    proj = project(pc, cam.K, image_size=cam.image_size)
    rng = np.linalg.norm(pts - cam.position_ego[None, :], axis=1)
    ok = proj.valid & (rng >= min_range_m) & (rng <= max_range_m)
    u = np.floor(np.where(ok, proj.uv[:, 0], 0.0) + 0.5).astype(np.int64)
    v = np.floor(np.where(ok, proj.uv[:, 1], 0.0) + 0.5).astype(np.int64)
    u = np.clip(u, 0, cam.width - 1)
    v = np.clip(v, 0, cam.height - 1)
    H, W = spec.shape
    out = np.full((H * W, 3), fill_value, dtype=image.dtype)
    out[ok] = image[v[ok], u[ok]]
    return out.reshape(H, W, 3), ok.reshape(H, W)
