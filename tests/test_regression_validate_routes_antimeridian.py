"""``validate_routes.py`` must judge Pacific tracks in either longitude form.

The script loads Natural Earth polygons in [-180, 180], clips them to the
tracks' raw bounding box and tests raw ``(lon, lat)`` segments:

- tracks in unwrapped longitudes (east of 180, as the SWOPP3 runner writes
  them) find no polygon east of 180, so a segment through land near Los
  Angeles passes, and the script exits 0 without checking anything;
- tracks in [-180, 180] give a planar segment from +179.5 to -179.5 that
  spans the globe and "crosses" unrelated land.

Natural Earth is replaced by three toy islands; nothing is downloaded.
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
# Near Tokyo, west of the Pacific tracks' first waypoint at (140, 35).
JAPAN_ISLAND = box(139.0, 34.5, 139.8, 35.5)
ISLANDS = (LA_ISLAND, ATLANTIC_ISLAND, JAPAN_ISLAND)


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
    def _run(track: Path, geometries=ISLANDS) -> int:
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


def test_unwrapped_track_across_land_fails(tmp_path, run, capsys):
    track = _track(
        tmp_path / "unwrapped.csv",
        [(140.0, 35.0), (200.0, 40.0), (241.2, 33.45), (241.9, 33.45)],
    )
    assert run(track) == 1
    out = capsys.readouterr().out
    assert "seg   2: ( 241.200,  33.450) → ( 241.900,  33.450)" in out
    assert "FAIL (1 segment(s))" in out


def test_wrapped_track_at_sea_passes(tmp_path, run):
    track = _track(
        tmp_path / "wrapped.csv",
        [(170.0, 45.0), (179.5, 45.0), (-179.5, 45.0), (-170.0, 45.0)],
    )
    assert run(track) == 0


def test_wrapped_track_across_land_fails(tmp_path, run, capsys):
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
    out = capsys.readouterr().out
    assert "seg   3: (-118.800,  33.450) → (-118.100,  33.450)" in out
    assert "FAIL (1 segment(s))" in out


def test_atlantic_track_at_sea_passes(tmp_path, run, capsys):
    track = _track(tmp_path / "atlantic.csv", [(-10.0, 40.0), (-40.0, 40.0)])
    assert run(track) == 0
    out = capsys.readouterr().out
    # No land in the tracks' box: every file is still checked and reported.
    assert "No land within the tracks' bounding box." in out
    assert "[PASS] atlantic.csv" in out


def test_no_polygons_loaded_is_an_error(tmp_path, run):
    track = _track(tmp_path / "atlantic.csv", [(-10.0, 40.0), (-40.0, 40.0)])
    assert run(track, geometries=()) == 1


def test_westbound_wrapped_track_across_land_fails(tmp_path, run, capsys):
    # From Los Angeles westwards, written in [-180, 180]: the track unwraps
    # below -180 and needs the copy of the land shifted by -360.
    track = _track(
        tmp_path / "westbound.csv",
        [(-121.0, 34.4), (-160.0, 40.0), (170.0, 40.0), (145.0, 35.0), (139.5, 35.0)],
    )
    assert run(track) == 1
    out = capsys.readouterr().out
    # The segment is reported with the file's longitudes, not the unwrapped.
    assert "seg   3: ( 145.000,  35.000) → ( 139.500,  35.000)" in out


def test_atlantic_track_across_land_fails(tmp_path, run, capsys):
    track = _track(tmp_path / "atlantic.csv", [(-10.0, 45.0), (-40.0, 45.0)])
    assert run(track) == 1
    assert "seg   0: ( -10.000,  45.000) → ( -40.000,  45.000)" in (
        capsys.readouterr().out
    )


def test_atlantic_track_in_0_360_across_land_fails(tmp_path, run, capsys):
    track = _track(tmp_path / "atlantic360.csv", [(350.0, 45.0), (320.0, 45.0)])
    assert run(track) == 1
    assert "seg   0: ( 350.000,  45.000) → ( 320.000,  45.000)" in (
        capsys.readouterr().out
    )


@pytest.mark.parametrize("bad", ["lon", "lat"])
def test_non_finite_coordinate_is_an_error(tmp_path, run, capsys, bad):
    track = _track(
        tmp_path / "nan.csv",
        [
            (170.0, 45.0),
            (float("nan"), 45.0) if bad == "lon" else (175.0, float("nan")),
            (-179.5, 45.0),
            (-170.0, 45.0),
        ],
    )
    assert run(track) == 1
    assert "nan.csv has a non-finite coordinate in data row 2" in (
        capsys.readouterr().err
    )


def test_missing_coordinate_is_an_error(tmp_path, run, capsys):
    track = tmp_path / "gap.csv"
    track.write_text(
        "time_utc,lat_deg,lon_deg\n"
        "2024-01-01 00:00:00,45.0,170.0\n"
        "2024-01-01 01:00:00,45.0,\n"
    )
    assert run(track) == 1
    assert "gap.csv has a missing or unreadable coordinate in data row 2" in (
        capsys.readouterr().err
    )


def test_header_only_file_in_a_folder_passes(tmp_path, run, capsys):
    _track(tmp_path / "a_empty.csv", [])
    _track(tmp_path / "b_sea.csv", [(170.0, 45.0), (-170.0, 45.0)])
    assert run(tmp_path) == 0
    out = capsys.readouterr().out
    assert "[PASS] a_empty.csv" in out
    assert "[PASS] b_sea.csv" in out


@pytest.mark.parametrize("turns", [1, -3])
def test_track_whole_turns_away_is_checked(tmp_path, run, turns):
    # 241.2 is near Los Angeles; 601.2 and -838.8 are the same place, beyond
    # the copies of the land at -360, 0 and +360 (241.4 is the +360 copy).
    lon = 241.2 + 360.0 * turns
    track = _track(tmp_path / "far.csv", [(lon, 33.45), (lon + 0.7, 33.45)])
    assert run(track) == 1
