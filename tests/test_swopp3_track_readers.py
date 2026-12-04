"""The SWOPP3 FMS scripts read tracks with continuous longitudes."""

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts" / "swopp3"


def _load(name, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    # The scripts define dataclasses, which look their module up by name.
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _write(path, columns, points):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_utc", *columns])
        for lon, lat in points:
            writer.writerow(["2024-01-01 00:00:00", lat, lon])
    return path


WRAPPED = [(140.0, 35.0), (179.5, 45.0), (-179.5, 45.0), (-121.0, 34.0)]


@pytest.mark.parametrize(
    "script, columns",
    [
        ("swopp3_apply_fms", ["lat_deg", "lon_deg"]),
        ("swopp3_apply_fms_to_scored_submissions", ["lat_deg", "lon_deg"]),
        ("swopp3_apply_fms_to_scored_submissions", ["lat", "lon"]),
    ],
)
def test_wrapped_track_is_read_continuous(tmp_path, monkeypatch, script, columns):
    reader = _load(script, monkeypatch)._read_track_curve
    curve = np.asarray(reader(_write(tmp_path / "track.csv", columns, WRAPPED)))
    np.testing.assert_allclose(curve[:, 0], [140.0, 179.5, 180.5, 239.0])
    np.testing.assert_allclose(curve[:, 1], [35.0, 45.0, 45.0, 34.0])


ATLANTIC_0_360 = [(356.0, 43.6), (330.0, 46.0), (291.0, 40.6)]


@pytest.mark.xfail(strict=True, reason="the first waypoint keeps its longitude")
@pytest.mark.parametrize(
    "script", ["swopp3_apply_fms", "swopp3_apply_fms_to_scored_submissions"]
)
def test_atlantic_track_in_0_360_is_read_in_minus_180_to_180(
    tmp_path, monkeypatch, script
):
    """The land masks and the runner's routes are in [-180, 180] there."""
    reader = _load(script, monkeypatch)._read_track_curve
    path = _write(tmp_path / "track.csv", ["lat_deg", "lon_deg"], ATLANTIC_0_360)
    curve = np.asarray(reader(path))
    np.testing.assert_allclose(curve[:, 0], [-4.0, -30.0, -69.0])
