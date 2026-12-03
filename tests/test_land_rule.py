"""Tests for the SWOPP3 official land rule."""

import numpy as np
from shapely.geometry import box

from routetools.land_rule import official_land_points, resample_track_gc


def test_resample_count_and_endpoints():
    curve = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    pts = resample_track_gc(curve, passage_hours=10.0)
    assert len(pts) == 21  # every 30 min over 10 h, both ends included
    np.testing.assert_allclose(pts[0], curve[0], atol=1e-9)
    np.testing.assert_allclose(pts[-1], curve[-1], atol=1e-9)


def test_resample_follows_great_circle_not_rhumb_line():
    # A long east-west leg at 60N: its great circle bulges north.
    curve = np.array([[-40.0, 60.0], [40.0, 60.0]])
    pts = resample_track_gc(curve, passage_hours=2.0, dt_minutes=60.0)
    assert pts[1, 1] > 65.0 and abs(pts[1, 0]) < 1e-9


def test_land_between_waypoints_is_caught():
    # Waypoints are at sea, but the leg's 30-min samples cross the island.
    island = box(4.0, -1.0, 6.0, 1.0)
    curve = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert official_land_points(curve, passage_hours=10.0, land=island) > 0
    assert official_land_points(curve + [0, 3.0], 10.0, land=island) == 0
