"""``validate_routes.py`` must judge Pacific tracks in either longitude form.

The script loads Natural Earth polygons in [-180, 180], clips them to the
tracks' raw bounding box and tests raw ``(lon, lat)`` segments:

- tracks in unwrapped longitudes (east of 180, as the SWOPP3 runner writes
  them) find no polygon east of 180, so a segment through land near Los
  Angeles passes, and the script exits 0 without checking anything;
- tracks in [-180, 180] give a planar segment from +179.5 to -179.5 that
  spans the globe and "crosses" unrelated land.

Natural Earth is replaced by two toy islands; nothing is downloaded.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import cartopy.io.shapereader as shpreader
import pytest
from shapely.geometry import box

LA_ISLAND = box(-118.6, 33.3, -118.3, 33.6)  # near Los Angeles
ATLANTIC_ISLAND = box(-30.0, 44.0, -29.0, 46.0)  # far from any Pacific route


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "validate_routes_antimeridian",
        Path(__file__).resolve().parent.parent
        / "scripts"
        / "validation"
        / "validate_routes.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(monkeypatch):
    def _run(track: Path, geometries=(LA_ISLAND, ATLANTIC_ISLAND)) -> int:
        class _FakeReader:
            def __init__(self, *_args, **_kwargs):
                pass

            def geometries(self):
                return list(geometries)

        monkeypatch.setattr(
            shpreader, "natural_earth", lambda **_kw: "/nonexistent/land.shp"
        )
        monkeypatch.setattr(shpreader, "Reader", _FakeReader)
        monkeypatch.setattr(sys, "argv", ["validate_routes.py", str(track)])
        try:
            _load_script().main()
        except SystemExit as exc:
            return 0 if exc.code is None else int(exc.code != 0)
        return 0

    return _run


def _track(path: Path, points: list[tuple[float, float]]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["time_utc", "lat_deg", "lon_deg"])
        writer.writeheader()
        for hour, (lon, lat) in enumerate(points):
            writer.writerow(
                {
                    "time_utc": f"2024-01-01 {hour:02d}:00:00",
                    "lat_deg": f"{lat:.6f}",
                    "lon_deg": f"{lon:.6f}",
                }
            )
    return path


@pytest.mark.xfail(strict=True, reason="bug: no polygon east of 180 is ever loaded")
def test_unwrapped_track_across_land_fails(tmp_path, run):
    track = _track(
        tmp_path / "unwrapped.csv",
        [(140.0, 35.0), (200.0, 40.0), (241.2, 33.45), (241.9, 33.45)],
    )
    assert run(track) == 1


@pytest.mark.xfail(strict=True, reason="bug: wrapped segment spans the globe")
def test_wrapped_track_at_sea_passes(tmp_path, run):
    track = _track(
        tmp_path / "wrapped.csv",
        [(170.0, 45.0), (179.5, 45.0), (-179.5, 45.0), (-170.0, 45.0)],
    )
    assert run(track) == 0


def test_wrapped_track_across_land_fails(tmp_path, run):
    track = _track(
        tmp_path / "wrapped_land.csv",
        [
            (140.0, 35.0),
            (179.5, 40.0),
            (-130.0, 38.0),
            (-118.8, 33.45),
            (-118.1, 33.45),
        ],
    )
    assert run(track) == 1


def test_atlantic_track_at_sea_passes(tmp_path, run):
    track = _track(tmp_path / "atlantic.csv", [(-10.0, 40.0), (-40.0, 40.0)])
    assert run(track) == 0


@pytest.mark.xfail(strict=True, reason="bug: no polygons loaded still exits 0")
def test_no_polygons_loaded_is_an_error(tmp_path, run):
    track = _track(tmp_path / "atlantic.csv", [(-10.0, 40.0), (-40.0, 40.0)])
    assert run(track, geometries=()) == 1
