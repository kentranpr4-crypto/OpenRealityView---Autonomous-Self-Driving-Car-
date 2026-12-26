"""BEV occupancy rasterisation: orientation, channels, world->ego transform. Pure numpy/cv2."""

from __future__ import annotations

import math

import numpy as np
import pytest

from openrealityview.geometry.warp import BevGridSpec
from openrealityview.sim.occupancy import (
    OCC_DYNAMIC,
    OCC_FREE,
    OCC_STATIC,
    OccupancyBuilder,
    box_polygon,
    build_occupancy,
    rasterize_polygons,
)

SPEC = BevGridSpec.from_yaml(__import__("pathlib").Path(__file__).resolve().parents[1] / "configs" / "bev.yaml")


def _ego_row() -> float:
    return (SPEC.x_max - 0.0) / SPEC.resolution - 0.5  # centre row of x = 0


def _ego_col() -> float:
    return (SPEC.y_max - 0.0) / SPEC.resolution - 0.5  # centre col of y = 0


def test_grid_shape_matches_bev_config():
    assert SPEC.shape == (240, 160)
    g = build_occupancy(SPEC)
    assert g.shape == (2, 240, 160) and g.dtype == np.uint8
    assert int(g.sum()) == 0


def test_obstacle_ten_metres_ahead_is_above_the_ego_row():
    poly = box_polygon(10.0, 0.0, 0.0, 4.0, 2.0)  # 4 m long car centred 10 m ahead
    grid = build_occupancy(SPEC, static_polys=[poly])
    rows, cols = np.nonzero(grid[0] == OCC_STATIC)
    assert rows.size > 0
    # cells are ahead of the ego: row index smaller than the ego row (row 0 = front edge)
    assert rows.max() < _ego_row()
    assert abs(rows.mean() - (SPEC.x_max - 10.0) / SPEC.resolution - 0.5) < 1.0
    # centred on the ego lateral axis
    assert abs(cols.mean() - _ego_col()) < 1.0


def test_obstacle_on_the_left_has_smaller_column():
    poly = box_polygon(0.0, 5.0, 0.0, 2.0, 2.0)  # 5 m to the LEFT (+Y)
    grid = build_occupancy(SPEC, static_polys=[poly])
    rows, cols = np.nonzero(grid[0] == OCC_STATIC)
    assert cols.size > 0
    assert cols.mean() < _ego_col()  # col 0 is the left edge (+Y)
    assert abs(rows.mean() - _ego_row()) < 1.0


def test_obstacle_on_the_right_has_larger_column():
    grid = build_occupancy(SPEC, static_polys=[box_polygon(0.0, -5.0, 0.0, 2.0, 2.0)])
    _, cols = np.nonzero(grid[0] == OCC_STATIC)
    assert cols.mean() > _ego_col()


def test_heading_rotates_the_footprint():
    # a long thin box along +X, rotated by 90 deg, becomes a long thin box along the lateral (column) axis
    g_x = build_occupancy(SPEC, static_polys=[box_polygon(10.0, 0.0, 0.0, 8.0, 0.5)])
    g_y = build_occupancy(SPEC, static_polys=[box_polygon(10.0, 0.0, math.pi / 2, 8.0, 0.5)])
    rx, cx = np.nonzero(g_x[0])
    ry, cy = np.nonzero(g_y[0])
    assert (rx.max() - rx.min()) > (cx.max() - cx.min())  # along X: spans rows
    assert (cy.max() - cy.min()) > (ry.max() - ry.min())  # rotated: spans columns


def test_dynamic_overwrites_static_and_channels_stay_separate():
    st = box_polygon(10.0, 0.0, 0.0, 4.0, 2.0)
    dy = box_polygon(10.0, 0.0, 0.0, 2.0, 2.0)
    g = build_occupancy(SPEC, static_polys=[st], dynamic_polys=[dy])
    vals = set(np.unique(g[0]).tolist())
    assert vals == {OCC_FREE, OCC_STATIC, OCC_DYNAMIC}
    assert int(np.count_nonzero(g[0] == OCC_DYNAMIC)) > 0
    assert set(np.unique(g[1]).tolist()) <= {0, 1}


def test_drivable_channel_from_lane_polygon():
    lane = np.array([[-20.0, -1.75], [20.0, -1.75], [20.0, 1.75], [-20.0, 1.75]])  # 3.5 m wide, ego-centred
    g = build_occupancy(SPEC, drivable_polys=[lane])
    assert g[1].sum() > 0
    rows, cols = np.nonzero(g[1])
    assert abs(cols.mean() - _ego_col()) < 1.0
    assert (rows.max() - rows.min()) * SPEC.resolution == pytest.approx(40.0, abs=0.6)


def test_rasterize_clips_outside_the_window():
    far = box_polygon(200.0, 200.0, 0.0, 4.0, 2.0)
    assert int(rasterize_polygons([far], SPEC).sum()) == 0


def test_occupancy_builder_world_to_ego():
    # ego at world (100, 50) heading +Y (yaw = pi/2): an obstacle 10 m ahead in the world (+Y) is 10 m ahead of ego
    builder = OccupancyBuilder(SPEC, lane_polygons_world=[])
    obstacle_world = box_polygon(100.0, 60.0, 0.0, 4.0, 2.0)
    g = builder.build(ego_xy=np.array([100.0, 50.0]), yaw=math.pi / 2, dynamic_world=[obstacle_world])
    rows, cols = np.nonzero(g[0] == OCC_DYNAMIC)
    assert rows.size > 0
    assert abs(rows.mean() - (SPEC.x_max - 10.0) / SPEC.resolution - 0.5) < 1.0
    # and a world obstacle 5 m to the WEST (-X) is 5 m to the LEFT of an ego heading +Y
    g2 = builder.build(ego_xy=np.array([100.0, 50.0]), yaw=math.pi / 2,
                       dynamic_world=[box_polygon(95.0, 50.0, 0.0, 2.0, 2.0)])
    _, cols2 = np.nonzero(g2[0] == OCC_DYNAMIC)
    assert cols2.mean() < _ego_col()


def test_occupancy_builder_drivable_mask_follows_ego_motion():
    lane_world = np.array([[-50.0, -2.0], [50.0, -2.0], [50.0, 2.0], [-50.0, 2.0]])  # road along world X
    builder = OccupancyBuilder(SPEC, [lane_world])
    g0 = builder.build(np.array([0.0, 0.0]), 0.0)
    g1 = builder.build(np.array([0.0, 0.0]), math.pi / 2)  # same ego pose, turned 90 deg: road now lateral
    rows0, cols0 = np.nonzero(g0[1])
    rows1, cols1 = np.nonzero(g1[1])
    assert (rows0.max() - rows0.min()) > (cols0.max() - cols0.min())
    assert (cols1.max() - cols1.min()) > (rows1.max() - rows1.min())


def test_rasterize_ignores_degenerate_polygons():
    grid = np.zeros(SPEC.shape, dtype=np.uint8)
    rasterize_polygons([np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([[np.nan, 0.0], [1, 1], [2, 0]])], SPEC, out=grid)
    assert int(grid.sum()) == 0
