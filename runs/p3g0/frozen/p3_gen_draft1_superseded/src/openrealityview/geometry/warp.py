"""BEV grid specification and ego-motion compensation.

BEV grid convention (ego frame, or any planar frame used with it)
    The grid covers ``x in [x_min, x_max)`` (forward) and ``y in [y_min, y_max)`` (left).
    Cell size is ``resolution`` metres. Indexing is ``grid[row, col]`` with

        row = floor((x_max - x) / resolution)    row 0 is the FRONT edge (top of image)
        col = floor((y_max - y) / resolution)    col 0 is the LEFT edge (+Y side)

    so a grid array displayed as an image has ego forward pointing up and ego left pointing
    left. Cell centers: ``x = x_max - (row + 0.5) * res``, ``y = y_max - (col + 0.5) * res``.
    A "continuous" index is center-based: integer values are cell centers.

Ego-motion compensation
    ``T_egot_egoprev = invert(T_world_ego_t) @ T_world_ego_prev`` maps points in the
    previous ego frame into the current one. ``warp_bev`` uses BACKWARD mapping: each
    current-frame cell center is pulled back into the previous grid, so no holes are
    created by forward splatting. Cells whose source falls outside the previous grid, or
    lands on an invalid source cell, are marked unknown (``valid=False``).

    The warp is planar: the 3D transform is applied to ``(x, y, 0)`` and the result's
    z is dropped (flat-ground assumption; see ``ipm.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import yaml

from .frames import check_se3, invert, transform_points

__all__ = [
    "BevGridSpec",
    "relative_ego_transform",
    "transform_points_between_egos",
    "warp_bev",
]


@dataclass(frozen=True)
class BevGridSpec:
    """Metric extent and resolution of a bird's-eye-view grid (ego frame by default).

    Attributes:
        x_min, x_max: forward extent in metres (x_max > x_min).
        y_min, y_max: leftward extent in metres (y_max > y_min).
        resolution: cell size in metres. The extents must be integer multiples of it.

    Default (configs/bev.yaml): 0.25 m cells, X in [-30, 30], Y in [-20, 20] -> 240 x 160.
    """

    x_min: float = -30.0
    x_max: float = 30.0
    y_min: float = -20.0
    y_max: float = 20.0
    resolution: float = 0.25

    def __post_init__(self) -> None:
        if not (self.x_max > self.x_min and self.y_max > self.y_min):
            raise ValueError("BEV extents must satisfy x_max > x_min and y_max > y_min")
        if self.resolution <= 0:
            raise ValueError("resolution must be positive")
        for name, span in (("x", self.x_max - self.x_min), ("y", self.y_max - self.y_min)):
            n = span / self.resolution
            if abs(n - round(n)) > 1e-6:
                raise ValueError(f"{name} extent {span} is not an integer multiple of resolution {self.resolution}")

    @property
    def rows(self) -> int:
        """Number of rows (X direction)."""
        return int(round((self.x_max - self.x_min) / self.resolution))

    @property
    def cols(self) -> int:
        """Number of columns (Y direction)."""
        return int(round((self.y_max - self.y_min) / self.resolution))

    @property
    def shape(self) -> Tuple[int, int]:
        """``(rows, cols)`` of a grid array."""
        return (self.rows, self.cols)

    def cell_center(self, row, col) -> Tuple[np.ndarray, np.ndarray]:
        """Metric ``(x, y)`` of cell center(s) ``(row, col)``. Accepts scalars or arrays."""
        row = np.asarray(row, dtype=float)
        col = np.asarray(col, dtype=float)
        x = self.x_max - (row + 0.5) * self.resolution
        y = self.y_max - (col + 0.5) * self.resolution
        return x, y

    def centers(self) -> np.ndarray:
        """(rows, cols, 2) array of metric ``(x, y)`` for every cell center."""
        r, c = np.meshgrid(np.arange(self.rows), np.arange(self.cols), indexing="ij")
        x, y = self.cell_center(r, c)
        return np.stack([x, y], axis=-1)

    def metric_to_continuous(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """Metric -> center-based continuous ``(row_f, col_f)``. Integers are cell centers."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        row_f = (self.x_max - x) / self.resolution - 0.5
        col_f = (self.y_max - y) / self.resolution - 0.5
        return row_f, col_f

    def metric_to_index(self, x, y) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Metric -> integer ``(row, col)`` by flooring, plus an ``inside`` mask.

        Out-of-grid entries get the (possibly negative or >= shape) raw indices with
        ``inside=False``; callers must check the mask before indexing.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        row = np.floor((self.x_max - x) / self.resolution).astype(np.int64)
        col = np.floor((self.y_max - y) / self.resolution).astype(np.int64)
        inside = (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        return row, col, inside

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BevGridSpec":
        """Build from a mapping with keys x_min, x_max, y_min, y_max, resolution."""
        keys = ("x_min", "x_max", "y_min", "y_max", "resolution")
        return cls(**{k: float(data[k]) for k in keys})

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "BevGridSpec":
        """Load from ``configs/bev.yaml``; the grid keys live under the top-level ``grid:`` mapping."""
        with Path(path).open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if "grid" not in data:
            raise ValueError(f"{path}: missing top-level 'grid' mapping")
        return cls.from_dict(data["grid"])


def relative_ego_transform(T_world_ego_t: np.ndarray, T_world_ego_prev: np.ndarray) -> np.ndarray:
    """``T_egot_egoprev = inv(T_world_ego_t) @ T_world_ego_prev``.

    Maps points expressed in the PREVIOUS ego frame into the CURRENT ego frame.
    """
    check_se3(T_world_ego_t)
    check_se3(T_world_ego_prev)
    return invert(T_world_ego_t) @ np.asarray(T_world_ego_prev, dtype=float)


def transform_points_between_egos(points: np.ndarray, T_egot_egoprev: np.ndarray) -> np.ndarray:
    """Map points from the previous ego frame into the current ego frame (thin wrapper)."""
    return transform_points(T_egot_egoprev, points)


def warp_bev(
    values: np.ndarray,
    spec: BevGridSpec,
    T_egot_egoprev: np.ndarray,
    valid: Optional[np.ndarray] = None,
    mode: str = "nearest",
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a BEV grid from ego(t-1) into ego(t) (backward mapping).

    Args:
        values: (rows, cols) or (rows, cols, C) array in the PREVIOUS ego frame.
        spec: grid specification shared by input and output.
        T_egot_egoprev: from :func:`relative_ego_transform`.
        valid: optional (rows, cols) bool mask of known source cells. Defaults to all True.
        mode: ``"nearest"`` or ``"bilinear"``. Bilinear requires all four neighbours to be
            in-grid and valid, otherwise the output cell is unknown (no partial fill).
        fill_value: value written into unknown output cells.

    Returns:
        ``(out_values, out_valid)``: arrays shaped like ``values`` but with the grid
        shape of ``spec`` for the first two axes, and a (rows, cols) bool mask.
    """
    values = np.asarray(values)
    if values.shape[:2] != spec.shape:
        raise ValueError(f"values shape {values.shape} does not match grid {spec.shape}")
    src_valid = np.ones(spec.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    check_se3(T_egot_egoprev)

    centers = spec.centers().reshape(-1, 2)
    pts_t = np.column_stack([centers, np.zeros(len(centers))])
    T_egoprev_egot = invert(T_egot_egoprev)
    pts_prev = transform_points(T_egoprev_egot, pts_t)
    row_f, col_f = spec.metric_to_continuous(pts_prev[:, 0], pts_prev[:, 1])

    H, W = spec.shape
    extra = values.shape[2:]
    out_shape = (H, W) + extra
    if mode == "nearest":
        r = np.floor(row_f + 0.5).astype(np.int64)
        c = np.floor(col_f + 0.5).astype(np.int64)
        inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
        rr = np.clip(r, 0, H - 1)
        cc = np.clip(c, 0, W - 1)
        ok = inside & src_valid[rr, cc]
        sampled = values[rr, cc]
    elif mode == "bilinear":
        r0 = np.floor(row_f).astype(np.int64)
        c0 = np.floor(col_f).astype(np.int64)
        fr = row_f - r0
        fc = col_f - c0
        ok = np.ones(len(row_f), dtype=bool)
        acc = np.zeros((len(row_f),) + extra, dtype=float)
        for dr, dc, w in (
            (0, 0, (1 - fr) * (1 - fc)),
            (0, 1, (1 - fr) * fc),
            (1, 0, fr * (1 - fc)),
            (1, 1, fr * fc),
        ):
            r = r0 + dr
            c = c0 + dc
            inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            rr = np.clip(r, 0, H - 1)
            cc = np.clip(c, 0, W - 1)
            ok &= inside & src_valid[rr, cc]
            wv = w.reshape((-1,) + (1,) * len(extra))
            acc += wv * values[rr, cc]
        sampled = acc
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'nearest' or 'bilinear'")

    ok_b = ok.reshape((-1,) + (1,) * len(extra))
    out = np.where(ok_b, sampled.reshape((H * W,) + extra), fill_value).reshape(out_shape)
    if np.issubdtype(values.dtype, np.integer):
        out = np.rint(out).astype(values.dtype)  # keep e.g. uint8 images uint8
    return out, ok.reshape(H, W)
