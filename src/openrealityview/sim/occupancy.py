"""Rasterise ego-frame polygons into the ORV BEV occupancy grid (``configs/bev.yaml``).

Grid convention (``geometry/warp.py BevGridSpec``): ``row = floor((x_max - x) / res)`` (row 0 = front edge),
``col = floor((y_max - y) / res)`` (col 0 = left edge, +Y). Polygons are given in the ORV ego frame
(X forward, Y left) and converted with ``BevGridSpec.metric_to_continuous`` (centre-based indices, so
integer values are cell centres, which is exactly the pixel-centre convention of ``cv2.fillPoly``).

Output: ``grid`` uint8 ``(2, rows, cols)``.

* channel 0 (occupancy class): 0 free, 1 static obstacle, 2 dynamic obstacle (dynamic overwrites static).
* channel 1 (drivable): 0/1 from lane polygons (road lanes only, no sidewalks).
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

from ..geometry.warp import BevGridSpec

__all__ = [
    "OCC_FREE",
    "OCC_STATIC",
    "OCC_DYNAMIC",
    "rasterize_polygons",
    "box_polygon",
    "build_occupancy",
    "OccupancyBuilder",
]

OCC_FREE = 0
OCC_STATIC = 1
OCC_DYNAMIC = 2
_SHIFT = 4  # cv2 fixed-point bits: sub-cell vertex accuracy of 1/16 cell


def box_polygon(cx: float, cy: float, yaw: float, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of a rectangle centred at ``(cx, cy)``; length along heading ``yaw`` (rad)."""
    c, s = np.cos(yaw), np.sin(yaw)
    hl, hw = 0.5 * float(length), 0.5 * float(width)
    local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([cx, cy])


def rasterize_polygons(polys: Iterable[np.ndarray], spec: BevGridSpec, out: Optional[np.ndarray] = None,
                       value: int = 1) -> np.ndarray:
    """Fill each polygon ``(N, 2)`` (ego x, y in metres) into a ``(rows, cols)`` uint8 mask.

    ``out`` (if given) is filled in place and returned. Polygons are clipped by OpenCV to the grid.
    """
    mask = np.zeros(spec.shape, dtype=np.uint8) if out is None else out
    for poly in polys:
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        if pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
            continue
        # cheap reject: polygon bbox does not touch the grid
        if (pts[:, 0].max() < spec.x_min or pts[:, 0].min() > spec.x_max
                or pts[:, 1].max() < spec.y_min or pts[:, 1].min() > spec.y_max):
            continue
        row_f, col_f = spec.metric_to_continuous(pts[:, 0], pts[:, 1])
        xy = np.stack([col_f, row_f], axis=-1)  # cv2 expects (x = col, y = row)
        fixed = np.round(xy * (1 << _SHIFT)).astype(np.int32)
        cv2.fillPoly(mask, [fixed], int(value), lineType=cv2.LINE_8, shift=_SHIFT)
    return mask


def build_occupancy(
    spec: BevGridSpec,
    static_polys: Sequence[np.ndarray] = (),
    dynamic_polys: Sequence[np.ndarray] = (),
    drivable_polys: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Assemble ``(2, rows, cols)`` uint8 from ego-frame polygon lists."""
    grid = np.zeros((2,) + spec.shape, dtype=np.uint8)
    rasterize_polygons(static_polys, spec, out=grid[0], value=OCC_STATIC)
    rasterize_polygons(dynamic_polys, spec, out=grid[0], value=OCC_DYNAMIC)
    rasterize_polygons(drivable_polys, spec, out=grid[1], value=1)
    return grid


class OccupancyBuilder:
    """Caches world-frame lane polygons of one map and rasterises them per ego pose.

    ``lane_polygons_world`` is a list of ``(N, 2)`` world-frame polygons (road lanes). Each call to
    :meth:`build` transforms the polygons whose bounding box overlaps the BEV window into the ego frame.
    """

    def __init__(self, spec: BevGridSpec, lane_polygons_world: Sequence[np.ndarray]):
        self.spec = spec
        self._polys = [np.asarray(p, dtype=float).reshape(-1, 2) for p in lane_polygons_world]
        self._bbox = np.array(
            [[p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()] for p in self._polys]
        ) if self._polys else np.zeros((0, 4))
        self._reach = float(np.hypot(max(abs(spec.x_min), abs(spec.x_max)),
                                     max(abs(spec.y_min), abs(spec.y_max))))

    def _to_ego(self, pts_world: np.ndarray, ego_xy: np.ndarray, c: float, s: float) -> np.ndarray:
        d = pts_world - ego_xy
        # world -> ego: rotate by -yaw
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=-1)

    def drivable_in_ego(self, ego_xy, yaw: float) -> list:
        c, s = np.cos(yaw), np.sin(yaw)
        ex, ey = float(ego_xy[0]), float(ego_xy[1])
        out = []
        r = self._reach + 5.0
        for poly, bb in zip(self._polys, self._bbox):
            if bb[1] < ex - r or bb[0] > ex + r or bb[3] < ey - r or bb[2] > ey + r:
                continue
            out.append(self._to_ego(poly, np.array([ex, ey]), c, s))
        return out

    def build(self, ego_xy, yaw: float, static_world: Sequence[np.ndarray] = (),
              dynamic_world: Sequence[np.ndarray] = ()) -> np.ndarray:
        """Occupancy grid for the ego pose ``(ego_xy, yaw)``. Obstacle polygons are WORLD-frame."""
        c, s = np.cos(yaw), np.sin(yaw)
        origin = np.asarray(ego_xy, dtype=float)
        static_ego = [self._to_ego(np.asarray(p, float), origin, c, s) for p in static_world]
        dynamic_ego = [self._to_ego(np.asarray(p, float), origin, c, s) for p in dynamic_world]
        return build_occupancy(self.spec, static_ego, dynamic_ego, self.drivable_in_ego(origin, yaw))
