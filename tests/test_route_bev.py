"""Unit tests for dense route-geometry BEV rasterization."""

from __future__ import annotations

import numpy as np

from memwam.memflow.action.route_bev import (
    ROUTE_BEV_CHANNELS,
    ROUTE_BEV_HEIGHT,
    ROUTE_BEV_WIDTH,
    point_on_geometry,
    route_bev_grid,
)


def _straight_geometry() -> dict:
    progress = np.linspace(0.0, 24.0, 9, dtype=np.float64)
    return {
        "progress": progress.tolist(),
        "x_mean": np.zeros_like(progress).tolist(),
        "z_mean": progress.tolist(),
        "yaw_mean": np.zeros_like(progress).tolist(),
        "speed_median": np.full_like(progress, 6.0).tolist(),
        "x_std": np.full_like(progress, 0.2).tolist(),
        "z_std": np.full_like(progress, 0.2).tolist(),
        "consistency": np.ones_like(progress).tolist(),
    }


def _query() -> dict:
    return {"pose": [0.0, 0.0, 0.0], "ego": [6.0, 0.0, 0.0, 0.0], "cmd": [0, 1, 0, 0]}


def test_point_on_geometry_extends_past_stored_progress():
    geometry = _straight_geometry()
    point = point_on_geometry(geometry, 12.0)
    assert point is not None
    assert abs(point[1] - 12.0) < 1e-6
    extended = point_on_geometry(geometry, 32.0)
    assert extended is not None
    assert abs(extended[1] - 32.0) < 1e-6
    assert abs(extended[2]) < 1e-6


def test_route_bev_grid_channels_for_straight_memory():
    geometry = _straight_geometry()
    result = {
        "segment_candidates": [
            {
                "score": 1.0,
                "geometry": geometry,
                "canonical_frame": [0.0, 0.0, 0.0],
                "current_progress": 0.0,
            }
        ]
    }
    grid = route_bev_grid(_query(), result)
    assert grid.shape == (ROUTE_BEV_CHANNELS, ROUTE_BEV_HEIGHT, ROUTE_BEV_WIDTH)
    assert np.isfinite(grid).all()
    assert grid[0].max() > 0.5
    assert grid[6].max() > 0.5
    assert grid[7].max() > 0.0
    occupied = grid[0] > 1e-3
    assert float(np.mean(grid[1][occupied])) > 0.99
    assert abs(float(np.mean(grid[2][occupied]))) < 1e-2
    assert abs(float(np.mean(grid[3][occupied])) - 0.4) < 0.05
    assert abs(float(np.mean(grid[5][occupied])) - 1.0) < 0.05


def test_route_bev_grid_empty_result_is_zero():
    grid = route_bev_grid(_query(), {})
    assert grid.shape == (ROUTE_BEV_CHANNELS, ROUTE_BEV_HEIGHT, ROUTE_BEV_WIDTH)
    assert float(np.abs(grid).max()) == 0.0
