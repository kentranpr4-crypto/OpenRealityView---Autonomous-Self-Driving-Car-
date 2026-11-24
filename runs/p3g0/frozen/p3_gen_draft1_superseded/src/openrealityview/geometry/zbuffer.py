"""Vectorized z-buffered point splatting into a pinhole image.

Semantics
    * Points are given in the camera OPTICAL frame with per-point RGB colours.
    * Each point is rounded to its nearest pixel. With ``radius > 0`` it is also written
      to a disk of pixels of that radius (1-2 px is typical to close sampling gaps).
    * For every pixel the NEAREST candidate (smallest z-depth) wins. The result does not
      depend on the input order: winners are chosen by a lexicographic sort on
      ``(pixel, depth, colour)``. Exact depth ties are broken by colour, deterministically.
    * Pixels that received no candidate are HOLES: ``hit == False``, ``depth == inf``,
      ``rgb == 0``. A hole means "unknown", never "empty space".

This is a geometric baseline. Splatting does not model occlusion by unobserved
geometry, and a hit only proves that an observed point projected there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .projection import project

__all__ = ["ZBufferResult", "splat_points"]


@dataclass(frozen=True)
class ZBufferResult:
    """Output of :func:`splat_points`.

    Attributes:
        rgb: (H, W, 3) uint8 colours; 0 in holes.
        depth: (H, W) float32 z-depth of the winning point; ``inf`` in holes.
        hit: (H, W) bool, True where at least one point was splatted.
    """

    rgb: np.ndarray
    depth: np.ndarray
    hit: np.ndarray
    #: (H, W) uint8 flag of the winning point (only when ``flags`` was given); 0 in holes.
    flag: Optional[np.ndarray] = None


def _disk_offsets(radius: int) -> np.ndarray:
    """Integer (du, dv) offsets of a disk of the given radius, including the origin."""
    if radius <= 0:
        return np.zeros((1, 2), dtype=np.int64)
    r = int(radius)
    du, dv = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    keep = du * du + dv * dv <= r * r
    return np.stack([du[keep], dv[keep]], axis=-1).astype(np.int64)


def splat_points(
    points_cam: Sequence,
    colors: Sequence,
    K: np.ndarray,
    width: int,
    height: int,
    radius: int = 0,
    eps: float = 1e-6,
    max_depth: Optional[float] = None,
    flags: Optional[Sequence] = None,
) -> ZBufferResult:
    """Project colored optical-frame points into a z-buffered image.

    Args:
        points_cam: (N, 3) points in the camera optical frame (z = depth, metres).
        colors: (N, 3) colours; uint8 or any numeric (cast/clipped to uint8).
        K: 3x3 intrinsics.
        width, height: output image size.
        radius: splat radius in pixels (0 = single pixel).
        eps: minimum positive depth; points with ``z <= eps`` are discarded.
        max_depth: optional far cutoff in metres; points beyond it are discarded.
        flags: optional (N,) integer per-point flag (e.g. provenance); the winner's flag is returned in
            ``ZBufferResult.flag``. Does not change which point wins.

    Returns:
        :class:`ZBufferResult`.
    """
    pts = np.asarray(points_cam, dtype=float).reshape(-1, 3)
    cols = np.asarray(colors)
    if cols.shape[0] != pts.shape[0] or cols.shape[-1] != 3:
        raise ValueError("colors must be (N, 3) matching points_cam")
    cols = np.clip(np.rint(cols.reshape(-1, 3).astype(float)), 0, 255).astype(np.uint8)
    fl = None
    if flags is not None:
        fl = np.asarray(flags).reshape(-1)
        if fl.shape[0] != pts.shape[0]:
            raise ValueError("flags must have one entry per point")

    proj = project(pts, K, image_size=(width, height), eps=eps)
    keep = proj.valid.copy()
    if max_depth is not None:
        keep &= proj.depth <= max_depth
    uv = proj.uv[keep]
    z = proj.depth[keep]
    c = cols[keep]
    f = None if fl is None else fl[keep]

    offs = _disk_offsets(radius)  # (M, 2)
    # Nearest pixel of every point (pixel centres are integers).
    u0 = np.floor(uv[:, 0] + 0.5).astype(np.int64)
    v0 = np.floor(uv[:, 1] + 0.5).astype(np.int64)
    U = (u0[:, None] + offs[None, :, 0]).reshape(-1)
    V = (v0[:, None] + offs[None, :, 1]).reshape(-1)
    Z = np.repeat(z, len(offs))
    C = np.repeat(c, len(offs), axis=0)
    F = None if f is None else np.repeat(f, len(offs))

    inb = (U >= 0) & (U < width) & (V >= 0) & (V < height)
    U, V, Z, C = U[inb], V[inb], Z[inb], C[inb]
    if F is not None:
        F = F[inb]
    idx = V * width + U

    rgb = np.zeros((height * width, 3), dtype=np.uint8)
    depth = np.full(height * width, np.inf, dtype=np.float32)
    hit = np.zeros(height * width, dtype=bool)
    flag = None if F is None else np.zeros(height * width, dtype=np.uint8)
    if idx.size:
        # Sort by pixel, then depth ascending, then colour (deterministic tie-break).
        order = np.lexsort((C[:, 2], C[:, 1], C[:, 0], Z, idx))
        idx_s = idx[order]
        first = np.ones(idx_s.shape, dtype=bool)
        first[1:] = idx_s[1:] != idx_s[:-1]
        win = order[first]
        rgb[idx[win]] = C[win]
        depth[idx[win]] = Z[win].astype(np.float32)
        hit[idx[win]] = True
        if flag is not None:
            flag[idx[win]] = F[win].astype(np.uint8)

    return ZBufferResult(
        rgb=rgb.reshape(height, width, 3),
        depth=depth.reshape(height, width),
        hit=hit.reshape(height, width),
        flag=None if flag is None else flag.reshape(height, width),
    )
