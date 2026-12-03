"""Tests for the coastline route-repair operator."""

import numpy as np
import pytest
from shapely.geometry import LineString, box

from routetools.coast_repair import CoastRepair

CLEAR = 0.05


def _straight(n=60, y=0.0):
    return np.stack([np.linspace(-5, 5, n), np.full(n, y)], axis=1)


def _min_dist_to(geom, curve):
    return LineString(curve).distance(geom)


def test_route_through_island_is_detoured_with_clearance():
    island = box(-1, -1, 1, 1)
    rep = CoastRepair(island, clearance=CLEAR)
    curve = _straight()
    out = rep(curve)
    assert out.shape == curve.shape
    np.testing.assert_allclose(out[[0, -1]], curve[[0, -1]])
    assert not LineString(out).intersects(island)
    assert _min_dist_to(island, out) >= CLEAR - 1e-6
    assert rep.n_failed == 0


def test_route_clear_of_land_is_unchanged():
    rep = CoastRepair(box(-1, -1, 1, 1), clearance=CLEAR)
    curve = _straight(y=3.0)
    np.testing.assert_array_equal(rep(curve), curve)


def test_detour_takes_shorter_side():
    rep = CoastRepair(box(-1, -1, 1, 1), clearance=CLEAR)
    out = rep(_straight(y=0.6))  # crosses near the top edge
    assert out[:, 1].max() > 1.0 and out[:, 1].min() >= 0.6 - 1e-9


def test_narrow_strait_stays_open():
    # Two landmasses separated by a 0.3-degree channel at x in [-0.15, 0.15].
    west, east = box(-3, -3, -0.15, 3), box(0.15, -3, 3, 3)
    rep = CoastRepair(west.union(east), clearance=CLEAR)
    curve = np.stack([np.linspace(-0.05, 0.05, 40), np.linspace(-5, 5, 40)], 1)
    assert not rep.crossings(curve[None])[0]


@pytest.mark.parametrize("seed", range(20))
def test_random_routes_over_islands_never_touch_land(seed):
    rng = np.random.default_rng(seed)
    islands = [
        box(x - w, y - h, x + w, y + h)
        for x, y, w, h in rng.uniform([-4, -2, 0.1, 0.1], [4, 2, 1, 1], (6, 4))
    ]
    from shapely.ops import unary_union

    land = unary_union(islands)
    rep = CoastRepair(land, clearance=CLEAR)
    # Wiggly route from (-6, 0) to (6, 0)
    t = np.linspace(0, 1, 120)
    y = (
        np.sin(2 * np.pi * rng.uniform(0.5, 2) * t)
        * rng.uniform(0, 3)
        * np.sin(np.pi * t)
    )
    curve = np.stack([-6 + 12 * t, y], axis=1)
    out = rep(curve)
    if rep.n_failed == 0:
        assert not LineString(out).intersects(land)
        np.testing.assert_allclose(out[[0, -1]], curve[[0, -1]])
    else:  # unrepaired routes are returned untouched for the penalty
        np.testing.assert_array_equal(out, curve)


def test_port_inside_buffer_can_leave():
    coast = box(-10, -5, 0, 5)
    rep = CoastRepair(coast, clearance=CLEAR, ports=[(0.02, 0.0)], port_radius=0.2)
    curve = np.stack([np.linspace(0.02, 5, 30), np.zeros(30)], 1)
    assert not rep.crossings(curve[None])[0]
