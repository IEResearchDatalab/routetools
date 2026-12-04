"""The polygon land checker must flag land east of 180 E in unwrapped tracks.

The SWOPP3 runner optimises Pacific routes in unwrapped longitudes (the
great-circle start turns -118 into 242) and writes File B tracks that way.
``load_default_land_checker`` tests ``Point(lon, lat)`` against polygons in
[-180, 180] without normalising the longitude, so ``count_land_violations``
can never count a land waypoint east of the antimeridian, including the
approach to Los Angeles.
"""

import csv

import pytest
import shapefile

from routetools.violations import count_land_violations, load_default_land_checker

LAT = 33.45
LON = -118.45  # on the toy island near Los Angeles


@pytest.fixture
def checker(tmp_path):
    path = tmp_path / "toy_land"
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as writer:
        writer.field("name", "C")
        writer.poly(
            [
                [
                    (-118.6, 33.3),
                    (-118.6, 33.6),
                    (-118.3, 33.6),
                    (-118.3, 33.3),
                    (-118.6, 33.3),
                ]
            ]
        )
        writer.record("island")
    return load_default_land_checker(tmp_path / "toy_land.shp")


def _track(tmp_path, lon: float):
    path = tmp_path / "IEUniversity-1-PO_WPS-20240101.csv"
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["time_utc", "lat_deg", "lon_deg"])
        writer.writeheader()
        for hour in range(10):
            writer.writerow(
                {
                    "time_utc": f"2024-01-01 {hour:02d}:00:00",
                    "lat_deg": f"{LAT:.6f}",
                    "lon_deg": f"{lon:.6f}",
                }
            )
    return path


def test_wrapped_track_on_land_is_counted(tmp_path, checker):
    assert count_land_violations(_track(tmp_path, LON), checker) == 10


@pytest.mark.parametrize("turns", [1, -1, 2, -2])
def test_unwrapped_track_on_land_is_counted(tmp_path, checker, turns):
    lon = LON + 360.0 * turns
    assert count_land_violations(_track(tmp_path, lon), checker) == 10


@pytest.mark.parametrize("lon", [LON + 1.0, LON + 361.0, LON - 359.0])
def test_track_at_sea_is_not_counted(tmp_path, checker, lon):
    assert count_land_violations(_track(tmp_path, lon), checker) == 0
