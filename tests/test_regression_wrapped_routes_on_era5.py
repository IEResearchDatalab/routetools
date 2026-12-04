"""Routes in either longitude form must get the same, right ERA5 weather.

ERA5 files come with longitudes in [-180, 180] (the Atlantic files: CDS
writes them so, and the GCS download relabels them) or [0, 360] (the Pacific
files, which cross the antimeridian). Routes come in either form too: the
runner writes continuous longitudes (a Pacific route runs from 140 to 239),
other teams write [-180, 180] (the same route jumps from 180 to -180). When
the route and the grid disagree, a weather lookup falls outside the grid and
returns the edge of the data, or zeros.

These tests write small ERA5 files whose wind and waves are linear in
longitude and latitude, so the expected weather at any point is known, and
check every combination the loaders accept: the loaded fields, the SWOPP3
File A evaluator (``evaluate_energy``), the runner's great-circle departures
and the File B they write, and the Codabench scorer.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from routetools.era5.loader import load_era5_wavefield, load_era5_windfield
from routetools.swopp3 import SWOPP3_CASES, case_endpoints, great_circle_route
from routetools.swopp3_output import waypoint_times, write_file_b
from routetools.swopp3_runner import (
    evaluate_energy,
    run_gc_departure,
    run_optimised_departure,
)
from routetools.swopp3_validate import validate_file_b

EPOCH = np.datetime64("2024-01-01T00", "h")
DEPARTURE = datetime(2024, 1, 2, 12)
DEPARTURE_OFFSET_H = 36.0
LATS = np.arange(10.0, 60.01, 2.0)
TIMES = EPOCH + np.arange(0, 30 * 24 + 1, 6) * np.timedelta64(1, "h")

# Grids by corridor and longitude form. The Pacific corridor crosses the
# antimeridian, so its grid can only increase in [0, 360]. No downloader
# writes an Atlantic grid in [0, 360]; it is here in case one is.
GRIDS = {
    ("pacific", "0-360"): np.arange(120.0, 260.01, 2.0),
    ("atlantic", "-180-180"): np.arange(-90.0, 0.01, 2.0),
    ("atlantic", "0-360"): np.arange(270.0, 360.01, 2.0),
}
CASES = {"pacific": "PGC_WPS", "atlantic": "AGC_WPS"}


def _east(corridor: str, lon):
    """Longitude in one frame per corridor, whatever form it is written in."""
    if corridor == "pacific":
        return lon % 360.0  # 120 .. 260
    return (lon + 180.0) % 360.0 - 180.0  # -90 .. 0


def _weather(corridor: str, lon, lat):
    """``(u10, v10, swh, mwd)``: linear in longitude and latitude, never 0."""
    x = _east(corridor, lon) - (120.0 if corridor == "pacific" else -90.0)
    slope = 0.2 if corridor == "pacific" else 0.25
    # Wind above 20 m/s and waves above 7 m at the eastern end of each
    # corridor (the scorer's limits).
    return 2.0 + slope * x, 0.1 * (lat - 10.0), 0.5 + 0.08 * x, 30.0 + 2.0 * lat


def _write_era5(directory: Path, corridor: str, form: str) -> tuple[Path, Path]:
    lons = GRIDS[(corridor, form)]
    lon2, lat2 = np.meshgrid(lons, LATS)
    u10, v10, swh, mwd = (
        np.broadcast_to(np.asarray(v, np.float32), (len(TIMES), *lon2.shape))
        for v in _weather(corridor, lon2, lat2)
    )
    coords = {
        "valid_time": TIMES.astype("datetime64[ns]"),
        "latitude": LATS,
        "longitude": lons,
    }
    dims = ("valid_time", "latitude", "longitude")
    wind = directory / f"era5_wind_{corridor}_2024.nc"
    waves = directory / f"era5_waves_{corridor}_2024.nc"
    xr.Dataset({"u10": (dims, u10), "v10": (dims, v10)}, coords=coords).to_netcdf(
        wind, engine="scipy"
    )
    xr.Dataset({"swh": (dims, swh), "mwd": (dims, mwd)}, coords=coords).to_netcdf(
        waves, engine="scipy"
    )
    return wind, waves


def _fields(tmp_path: Path, corridor: str, form: str):
    wind, waves = _write_era5(tmp_path, corridor, form)
    return load_era5_windfield(wind), load_era5_wavefield(waves)


def _route(corridor: str, form: str) -> jnp.ndarray:
    """The case's great circle, with longitudes written in *form*."""
    src, dst = case_endpoints(CASES[corridor])
    curve = great_circle_route(src, dst, n_points=100)
    lon = curve[:, 0]
    if form == "-180-180":
        lon = (lon + 180.0) % 360.0 - 180.0
    elif form == "0-360":
        lon = lon % 360.0
    return jnp.stack([lon, curve[:, 1]], axis=1)


COMBINATIONS = [
    # (corridor, grid form, route form)
    ("pacific", "0-360", "continuous"),  # the runner's routes: 140 .. 239
    ("pacific", "0-360", "-180-180"),  # other teams' routes
    ("atlantic", "-180-180", "-180-180"),
    ("atlantic", "-180-180", "0-360"),
    ("atlantic", "0-360", "-180-180"),
    ("atlantic", "0-360", "0-360"),
]
IDS = [f"{c}-grid{g}-route{r}" for c, g, r in COMBINATIONS]


@pytest.mark.parametrize(("corridor", "grid", "form"), COMBINATIONS, ids=IDS)
def test_fields_return_the_weather_of_the_route(tmp_path, corridor, grid, form):
    windfield, wavefield = _fields(tmp_path, corridor, grid)
    route = _route(corridor, form)
    lon, lat = route[:, 0], route[:, 1]
    t = jnp.full(lon.shape, 100.0)
    u10, v10, swh, mwd = _weather(corridor, np.asarray(lon), np.asarray(lat))
    got_u, got_v = windfield(lon, lat, t)
    got_hs, got_dir = wavefield(lon, lat, t)
    assert np.all(np.asarray(got_u) > 1.9)
    np.testing.assert_allclose(np.asarray(got_u), u10, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_v), v10, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(got_hs), swh, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_dir), mwd, rtol=1e-5)


def _expected_maxima(corridor: str, route: jnp.ndarray) -> tuple[float, float]:
    """Largest wind speed and wave height at the route's segment midpoints."""
    lon = np.unwrap(np.asarray(route[:, 0], np.float64), period=360.0)
    lat = np.asarray(route[:, 1], np.float64)
    mid_lon, mid_lat = (lon[:-1] + lon[1:]) / 2, (lat[:-1] + lat[1:]) / 2
    u10, v10, swh, _ = _weather(corridor, mid_lon, mid_lat)
    return float(np.max(np.hypot(u10, v10))), float(np.max(swh))


@pytest.mark.parametrize(("corridor", "grid", "form"), COMBINATIONS, ids=IDS)
def test_evaluator_gets_the_weather_in_every_form(tmp_path, corridor, grid, form):
    windfield, wavefield = _fields(tmp_path, corridor, grid)
    case = SWOPP3_CASES[CASES[corridor]]
    native = "continuous" if corridor == "pacific" else "-180-180"

    def evaluate(route):
        return evaluate_energy(
            route,
            DEPARTURE,
            case["passage_hours"],
            wps=case["wps"],
            windfield=windfield,
            wavefield=wavefield,
            departure_offset_h=DEPARTURE_OFFSET_H,
        )

    energy, max_tws, max_hs = evaluate(_route(corridor, form))
    want_tws, want_hs = _expected_maxima(corridor, _route(corridor, native))
    assert max_tws == pytest.approx(want_tws, rel=1e-5)
    assert max_hs == pytest.approx(want_hs, rel=1e-5)
    assert energy == pytest.approx(evaluate(_route(corridor, native))[0], rel=1e-6)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["time_utc"])


def _wrap(path: Path, out: Path) -> Path:
    """Copy a File B with its longitudes written in [-180, 180]."""
    df = _read(path)
    df["lon_deg"] = (df["lon_deg"] + 180.0) % 360.0 - 180.0
    df["time_utc"] = df["time_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df.to_csv(out, index=False, float_format="%.6f")
    return out


def _curve(path: Path) -> jnp.ndarray:
    df = _read(path)
    return jnp.asarray(df[["lon_deg", "lat_deg"]].to_numpy(), dtype=jnp.float32)


@pytest.mark.parametrize("corridor", ["pacific", "atlantic"])
def test_runner_route_and_its_file_b_get_the_weather(tmp_path, corridor):
    grid = "0-360" if corridor == "pacific" else "-180-180"
    windfield, wavefield = _fields(tmp_path, corridor, grid)
    case_id = CASES[corridor]
    case = SWOPP3_CASES[case_id]
    result = run_gc_departure(
        case_id,
        DEPARTURE,
        windfield=windfield,
        wavefield=wavefield,
        departure_offset_h=DEPARTURE_OFFSET_H,
        n_points=100,
    )
    want_tws, want_hs = _expected_maxima(corridor, result.curve)
    assert result.max_tws_mps == pytest.approx(want_tws, rel=1e-5)
    assert result.max_hs_m == pytest.approx(want_hs, rel=1e-5)

    # The runner's route is in the grid's own form: every waypoint is inside it.
    lons = GRIDS[(corridor, grid)]
    assert lons[0] <= float(jnp.min(result.curve[:, 0]))
    assert float(jnp.max(result.curve[:, 0])) <= lons[-1]

    times = waypoint_times(result.curve, DEPARTURE, case["passage_hours"])
    file_b = tmp_path / "track.csv"
    write_file_b(result.curve, times, file_b)
    wrapped = _wrap(file_b, tmp_path / "track_wrapped.csv")
    for path in (file_b, wrapped):
        assert validate_file_b(str(path)) == []
        energy, max_tws, max_hs = evaluate_energy(
            _curve(path),
            DEPARTURE,
            case["passage_hours"],
            wps=case["wps"],
            windfield=windfield,
            wavefield=wavefield,
            departure_offset_h=DEPARTURE_OFFSET_H,
        )
        assert energy == pytest.approx(result.energy_mwh, rel=1e-4)
        assert max_tws == pytest.approx(want_tws, rel=1e-4)
        assert max_hs == pytest.approx(want_hs, rel=1e-4)


def test_optimised_route_gets_the_weather(tmp_path):
    windfield, wavefield = _fields(tmp_path, "pacific", "0-360")
    case = SWOPP3_CASES["PO_WPS"]
    result = run_optimised_departure(
        "PO_WPS",
        DEPARTURE,
        vectorfield=windfield,
        windfield=windfield,
        wavefield=wavefield,
        departure_offset_h=DEPARTURE_OFFSET_H,
        n_points=20,
        popsize=4,
        maxfevals=16,
        fms_maxfevals=5,
        seed=1,  # pycma reads 0 as "seed from the clock"
        verbosity=0,
    )
    # In the longitude range of the Pacific ERA5 files (120 to 240 E), and
    # inside the test grid's latitudes.
    assert float(jnp.min(result.curve[:, 0])) >= 120.0
    assert float(jnp.max(result.curve[:, 0])) <= 240.0
    assert LATS[0] <= float(jnp.min(result.curve[:, 1]))
    assert float(jnp.max(result.curve[:, 1])) <= LATS[-1]
    want_tws, want_hs = _expected_maxima("pacific", result.curve)
    assert result.max_tws_mps == pytest.approx(want_tws, rel=1e-5)
    assert result.max_hs_m == pytest.approx(want_hs, rel=1e-5)

    times = waypoint_times(result.curve, DEPARTURE, case["passage_hours"])
    file_b = write_file_b(result.curve, times, tmp_path / "track.csv")
    assert validate_file_b(file_b) == []
    energy, _, _ = evaluate_energy(
        _curve(file_b),
        DEPARTURE,
        case["passage_hours"],
        wps=case["wps"],
        windfield=windfield,
        wavefield=wavefield,
        departure_offset_h=DEPARTURE_OFFSET_H,
    )
    assert energy == pytest.approx(result.energy_mwh, rel=1e-4)


ROUTE_FORMS = [
    ("pacific", "continuous"),
    ("pacific", "-180-180"),
    ("pacific", "0-360"),
    ("atlantic", "-180-180"),
    ("atlantic", "0-360"),
]
FORM_PARAMS = [
    pytest.param(corridor, form, id=f"{corridor}-{form}")
    for corridor, form in ROUTE_FORMS
]


@pytest.mark.parametrize(("corridor", "form"), FORM_PARAMS)
def test_file_b_is_written_in_the_runner_form(tmp_path, corridor, form):
    """Every File B has continuous longitudes and starts in [-180, 180)."""
    native = "continuous" if corridor == "pacific" else "-180-180"
    want = _route(corridor, native)
    route = _route(corridor, form)
    case = SWOPP3_CASES[CASES[corridor]]
    times = waypoint_times(route, DEPARTURE, case["passage_hours"])
    got = _curve(write_file_b(route, times, tmp_path / "track.csv"))
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), atol=1e-4)


SCORER = Path(__file__).resolve().parent.parent / "codabench/scoring_program/scoring.py"


def _load_scorer(tmp_path, monkeypatch):
    """Import the Codabench scoring program (it reads its folders from argv)."""
    pytest.importorskip("netCDF4")
    monkeypatch.setattr(
        sys, "argv", ["scoring.py", str(tmp_path / "in"), str(tmp_path / "out")]
    )
    spec = importlib.util.spec_from_file_location("codabench_scoring", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores(result) -> tuple[float, int, int]:
    """Energy, wind and wave violations from ``evaluate_route``'s result.

    It is a tuple on main, and a dict once routetools#78 is merged.
    """
    if isinstance(result, dict):
        return (
            result["energy_mwh"],
            result["wind_violation_segs"],
            result["wave_violation_segs"],
        )
    return tuple(result)


def _waypoints(path: Path) -> list[tuple[datetime, float, float]]:
    df = _read(path)
    return [
        (t.to_pydatetime().replace(tzinfo=None), float(lat), float(lon))
        for t, lat, lon in zip(
            df["time_utc"], df["lat_deg"], df["lon_deg"], strict=True
        )
    ]


@pytest.mark.filterwarnings("ignore:numpy.ndarray size changed:RuntimeWarning")
@pytest.mark.parametrize(("corridor", "form"), FORM_PARAMS)
def test_scorer_gets_the_weather_of_every_file_b(tmp_path, monkeypatch, corridor, form):
    """The Codabench scorer scores a File B from routetools like the runner's.

    The runner's own route is the reference. Other teams' File B in
    [-180, 180] (a copy of the reference) must score the same too.
    """
    scoring = _load_scorer(tmp_path, monkeypatch)
    ref = tmp_path / "ref"
    ref.mkdir()
    grid = "0-360" if corridor == "pacific" else "-180-180"
    _write_era5(ref, corridor, grid)
    case_id = CASES[corridor]
    case = SWOPP3_CASES[case_id]
    native = "continuous" if corridor == "pacific" else "-180-180"

    def file_b(route, name):
        times = waypoint_times(route, DEPARTURE, case["passage_hours"])
        return write_file_b(route, times, tmp_path / name)

    reference = file_b(_route(corridor, native), "reference.csv")
    paths = [
        reference,
        file_b(_route(corridor, form), "track.csv"),
        _wrap(reference, tmp_path / "other_team.csv"),
    ]
    score = scoring.try_load_era5_scorer(ref)
    departure = DEPARTURE.strftime("%Y-%m-%d %H:%M:%S")
    results = []
    for path in paths:
        errors, _ = scoring.validate_file_b(path, case_id)
        assert errors == []
        results.append(_scores(score(case_id, _waypoints(path), departure)))
    (energy, wind_violations, wave_violations), *others = results
    # The scorer counts the wind above 20 m/s and the waves above 7 m at every
    # point of the track resampled every EVAL_DT_MINUTES: count them from the
    # known field.
    points = scoring._resample_waypoints(_waypoints(reference), scoring.EVAL_DT_MINUTES)
    lat = np.array([p[1] for p in points])
    lon = np.array([p[2] for p in points])
    u10, v10, swh, _ = _weather(corridor, lon, lat)
    assert wind_violations == int(np.sum(np.hypot(u10, v10) > 20.0)) > 0
    assert wave_violations == int(np.sum(swh > 7.0)) > 0
    for other in others:
        assert other[0] == pytest.approx(energy, rel=1e-6)
        assert other[1:] == (wind_violations, wave_violations)


@pytest.mark.parametrize(
    ("corridor", "grid", "lon", "edge"),
    [
        pytest.param("pacific", "0-360", -99.0, 260.0),
        pytest.param("pacific", "0-360", 119.0, 120.0),
        pytest.param("atlantic", "-180-180", 269.0, -90.0),
        pytest.param("atlantic", "-180-180", 1.0, 0.0),
        pytest.param("atlantic", "0-360", 1.0, 360.0),
        pytest.param("atlantic", "0-360", -91.0, 270.0),
    ],
)
def test_points_just_outside_the_grid_get_the_nearest_edge(
    tmp_path, corridor, grid, lon, edge
):
    windfield, wavefield = _fields(tmp_path, corridor, grid)
    lons, lats = jnp.array([lon]), jnp.array([40.0])
    u10, _, swh, _ = _weather(corridor, np.array([edge]), np.array([40.0]))
    got_u, _ = windfield(lons, lats, jnp.array([100.0]))
    got_hs, _ = wavefield(lons, lats, jnp.array([100.0]))
    np.testing.assert_allclose(np.asarray(got_u), u10, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(got_hs), swh, rtol=1e-5)
