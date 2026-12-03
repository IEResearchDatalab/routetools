"""SWOPP3 official land rule.

"No part of the track may be on land. The scoring program resamples the track
every 30 minutes along the great-circle legs and checks every resampled point
against the Natural Earth 1:10m land polygons."

Waypoint times are taken as uniform over the passage, as File B tracks are
written by :func:`routetools.swopp3_output.waypoint_times`.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import shapely

__all__ = [
    "resample_track_gc",
    "official_land_points",
    "track_segments_on_land",
    "load_ne10m_land",
]


def resample_track_gc(
    curve: np.ndarray, passage_hours: float, dt_minutes: float = 30.0
) -> np.ndarray:
    """Resample a track every ``dt_minutes`` along its great-circle legs.

    Parameters
    ----------
    curve : np.ndarray
        Waypoints, shape ``(L, 2)`` as ``(lon, lat)`` degrees, evenly spaced
        in time over ``passage_hours``.

    Returns
    -------
    np.ndarray
        Resampled ``(lon, lat)`` points, shape ``(N, 2)``, including the
        departure and every multiple of ``dt_minutes`` up to arrival.
    """
    curve = np.asarray(curve, dtype=np.float64)
    n_leg = len(curve) - 1
    lon, lat = np.deg2rad(curve[:, 0]), np.deg2rad(curve[:, 1])
    xyz = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1
    )
    t = np.arange(0.0, passage_hours * 60.0 + 1e-9, dt_minutes) / 60.0
    pos = np.clip(t / passage_hours * n_leg, 0.0, n_leg)
    leg = np.minimum(pos.astype(int), n_leg - 1)
    f = (pos - leg)[:, None]
    a, b = xyz[leg], xyz[leg + 1]
    omega = np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0))[:, None]
    small = omega < 1e-12
    so = np.where(small, 1.0, np.sin(omega))
    p = np.where(
        small,
        a + f * (b - a),
        (np.sin((1 - f) * omega) * a + np.sin(f * omega) * b) / so,
    )
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    out_lon = np.rad2deg(np.arctan2(p[:, 1], p[:, 0]))
    out_lat = np.rad2deg(np.arcsin(np.clip(p[:, 2], -1.0, 1.0)))
    return np.stack([out_lon, out_lat], axis=1)


@cache
def load_ne10m_land():
    """Return the prepared union of Natural Earth 1:10m land polygons."""
    import cartopy.io.shapereader as shpreader
    from shapely.ops import unary_union

    reader = shpreader.Reader(
        shpreader.natural_earth(resolution="10m", category="physical", name="land")
    )
    land = unary_union(list(reader.geometries()))
    shapely.prepare(land)
    return land


def official_land_points(
    curve: np.ndarray,
    passage_hours: float,
    land=None,
    dt_minutes: float = 30.0,
) -> int:
    """Count 30-minute great-circle resampled points of a track on land."""
    land = load_ne10m_land() if land is None else land
    pts = resample_track_gc(curve, passage_hours, dt_minutes)
    lon = (pts[:, 0] + 180.0) % 360.0 - 180.0
    return int(shapely.contains_xy(land, lon, pts[:, 1]).sum())


def track_segments_on_land(curve: np.ndarray, land=None) -> bool:
    """Return whether any segment of a track touches land ("no part" rule).

    Segments are straight in ``(lon, lat)``; at 30-minute spacing they differ
    from the great-circle legs by metres.
    """
    land = load_ne10m_land() if land is None else land
    pts = np.asarray(curve, dtype=np.float64).copy()
    pts[:, 0] = (pts[:, 0] + 180.0) % 360.0 - 180.0
    return bool(shapely.intersects(land, shapely.linestrings(pts)))
