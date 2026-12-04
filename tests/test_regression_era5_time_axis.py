"""The ERA5 loader must not assume a uniform, gap-free time axis.

``_prepare_grid`` used to map a query time to ``(t - t0) / dt`` with ``dt``
taken from the first two timestamps. ``_load_datasets`` used to concatenate
the base year with any continuation files without checking the result, so a
gap, a duplicated month, or a continuation file on another grid returned the
weather of a different time or a calm sea, with no error.  Forecast files,
whose step grows with lead time, must load and be interpolated in time.

The first tests accept either the right value or a ``ValueError`` that names
the problem; the later ones pin the check that fires.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from routetools.era5.loader import (
    load_era5_wavefield,
    load_era5_windfield,
    loadable_era5_paths,
)

LATS = np.array([40.0, 40.25])
LONS = np.array([-50.0, -49.75])
EPOCH = np.datetime64("2024-12-31T00", "h")


def _hourly(start: str, n: int) -> np.ndarray:
    return np.datetime64(start, "h") + np.arange(n) * np.timedelta64(1, "h")


def _write(path, times, lons, variables) -> None:
    xr.Dataset(
        {
            name: (("valid_time", "latitude", "longitude"), v)
            for name, v in variables.items()
        },
        coords={
            "valid_time": times.astype("datetime64[ns]"),
            "latitude": LATS,
            "longitude": lons,
        },
    ).to_netcdf(path, engine="scipy")


def _write_wind(path, times) -> None:
    """u10 encodes the true timestamp, in hours since EPOCH."""
    hours = ((times - EPOCH) / np.timedelta64(1, "h")).astype(np.float32)
    u10 = np.broadcast_to(hours[:, None, None], (len(times), 2, 2)).copy()
    _write(path, times, LONS, {"u10": u10, "v10": np.zeros_like(u10)})


def _wind_at(paths, t_hours: float) -> float | None:
    try:
        windfield = load_era5_windfield(paths)
    except ValueError:
        return None
    u10, _ = windfield(jnp.array([-50.0]), jnp.array([40.0]), jnp.array([t_hours]))
    return float(u10[0])


def test_gap_between_files_is_detected(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    # January 2025 is missing: the continuation starts on 1 February.
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_02.nc", _hourly("2025-02-01T00", 48)
    )
    got = _wind_at(loadable_era5_paths(base), 30.0)  # 2025-01-01T06
    assert got is None or got == pytest.approx(30.0, abs=0.5)


def test_overlapping_continuation_files_are_detected(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_01.nc", _hourly("2025-01-01T00", 24)
    )
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_01-02.nc", _hourly("2025-01-01T00", 48)
    )
    got = _wind_at(loadable_era5_paths(base), 36.0)  # 2025-01-01T12
    assert got is None or got == pytest.approx(36.0, abs=0.5)


def test_continuation_file_on_another_grid_is_rejected(tmp_path):
    base = tmp_path / "era5_waves_atlantic_2024.nc"
    hs = np.full((24, 2, 2), 3.0, np.float32)
    _write(base, _hourly("2024-12-31T00", 24), LONS, {"swh": hs, "mwd": hs * 90.0})
    wider = np.array([-50.0, -49.75, -49.5])
    hs_c = np.full((24, 2, 3), 3.0, np.float32)
    _write(
        tmp_path / "era5_waves_atlantic_2025_01.nc",
        _hourly("2025-01-01T00", 24),
        wider,
        {"swh": hs_c, "mwd": hs_c * 90.0},
    )
    with pytest.raises(ValueError, match="same longitude grid"):
        load_era5_wavefield(loadable_era5_paths(base))


def test_conflicting_duplicates_are_rejected(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_01.nc", _hourly("2025-01-01T00", 24)
    )
    # Same timestamps, different data: no way to tell which file is right.
    other = tmp_path / "era5_wind_atlantic_2025_01-02.nc"
    times = _hourly("2025-01-01T00", 48)
    u10 = np.full((48, 2, 2), -1.0, np.float32)
    _write(other, times, LONS, {"u10": u10, "v10": np.zeros_like(u10)})
    with pytest.raises(ValueError, match="different data.*2025_01-02.nc"):
        load_era5_windfield(loadable_era5_paths(base))


def test_identical_duplicates_are_dropped(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_01.nc", _hourly("2025-01-01T00", 24)
    )
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_01-02.nc", _hourly("2025-01-01T00", 48)
    )
    windfield = load_era5_windfield(loadable_era5_paths(base))
    t = jnp.array([0.0, 24.0, 36.0, 71.0])
    u10, _ = windfield(jnp.full(4, -50.0), jnp.full(4, 40.0), t)
    np.testing.assert_allclose(np.asarray(u10), np.asarray(t), atol=1e-4)


@pytest.mark.parametrize(
    "time_step",
    [1, 3, 5, 6, 7],
)
def test_gcs_time_step_is_uniform_across_months(time_step):
    from routetools.era5.download_gcs import _select_corridor

    times = _hourly("2024-01-01T00", 24 * 60)
    ds = xr.Dataset(
        {"u10": (("time", "latitude", "longitude"), np.zeros((len(times), 2, 2)))},
        coords={"time": times, "latitude": LATS, "longitude": LONS},
    )
    months = [
        _select_corridor(ds, "atlantic", "2024", [m], time_step)["time"].values
        for m in (1, 2)
    ]
    steps = np.diff(np.concatenate(months)) / np.timedelta64(1, "h")
    assert np.all(steps == time_step)


def _gcs_steps(start: str, n_days: int, selections, time_step: int) -> np.ndarray:
    from routetools.era5.download_gcs import _select_corridor

    times = _hourly(start, 24 * n_days)
    ds = xr.Dataset(
        {"u10": (("time", "latitude", "longitude"), np.zeros((len(times), 2, 2)))},
        coords={"time": times, "latitude": LATS, "longitude": LONS},
    )
    parts = [
        _select_corridor(ds, "atlantic", year, months, time_step)["time"].values
        for year, months in selections
    ]
    return np.diff(np.concatenate(parts)) / np.timedelta64(1, "h")


@pytest.mark.parametrize("time_step", [1, 3, 5, 6, 7, 10])
def test_gcs_time_step_is_uniform_across_years(time_step):
    steps = _gcs_steps("2024-12-01T00", 62, [("2024", [12]), ("2025", [1])], time_step)
    assert np.all(steps == time_step)


@pytest.mark.parametrize("time_step", [2, 3, 4, 6, 8, 12, 24])
def test_gcs_time_step_dividing_24_keeps_whole_hours_of_day(time_step):
    from routetools.era5.download_gcs import _select_corridor

    times = _hourly("2024-03-01T00", 24 * 31)
    ds = xr.Dataset(
        {"u10": (("time", "latitude", "longitude"), np.zeros((len(times), 2, 2)))},
        coords={"time": times, "latitude": LATS, "longitude": LONS},
    )
    got = _select_corridor(ds, "atlantic", "2024", [3], time_step)["time"]
    assert got.values[0] == np.datetime64("2024-03-01T00", "ns")
    assert np.all(got.dt.hour.values % time_step == 0)
    assert len(got) == 31 * 24 // time_step


def test_gap_names_the_time_axis(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_02.nc", _hourly("2025-02-01T00", 48)
    )
    with pytest.raises(
        ValueError,
        match="time axis has a gap: 2024-12-31T23:00 is followed by "
        "2025-02-01T00:00, 745 h later",
    ):
        load_era5_windfield(loadable_era5_paths(base))


def test_time_window_that_avoids_a_gap_loads(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_02.nc", _hourly("2025-02-01T00", 48)
    )
    windfield = load_era5_windfield(
        loadable_era5_paths(base),
        time_start="2025-02-01T00",
        time_end="2025-02-02T23",
    )
    u10, _ = windfield(jnp.array([-50.0]), jnp.array([40.0]), jnp.array([5.0]))
    assert float(u10[0]) == pytest.approx(32 * 24 + 5.0, abs=1e-3)


def test_identical_duplicates_with_land_nan_are_dropped(tmp_path):
    base = tmp_path / "era5_waves_atlantic_2024.nc"
    hs = np.full((24, 2, 2), 3.0, np.float32)
    hs[:, 0, 0] = np.nan  # a land cell
    _write(base, _hourly("2024-12-31T00", 24), LONS, {"swh": hs, "mwd": hs * 90.0})
    for name, n in (("2025_01", 24), ("2025_01-02", 48)):
        hs_c = np.full((n, 2, 2), 3.0, np.float32)
        hs_c[:, 0, 0] = np.nan
        _write(
            tmp_path / f"era5_waves_atlantic_{name}.nc",
            _hourly("2025-01-01T00", n),
            LONS,
            {"swh": hs_c, "mwd": hs_c * 90.0},
        )
    wavefield = load_era5_wavefield(loadable_era5_paths(base))
    hs_got, _ = wavefield(jnp.array([-49.75]), jnp.array([40.25]), jnp.array([40.0]))
    assert float(hs_got[0]) == pytest.approx(3.0)


def test_files_with_other_variable_names_are_rejected(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    u10 = np.ones((24, 2, 2), np.float32)
    _write(
        tmp_path / "era5_wind_atlantic_2025_01.nc",
        _hourly("2025-01-01T00", 24),
        LONS,
        {"10m_u_component_of_wind": u10, "10m_v_component_of_wind": u10},
    )
    with pytest.raises(ValueError, match="variables"):
        load_era5_windfield(loadable_era5_paths(base))


def test_latitude_in_the_opposite_order_is_aligned(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    cont = tmp_path / "era5_wind_atlantic_2025_01.nc"
    times = _hourly("2025-01-01T00", 24)
    hours = ((times - EPOCH) / np.timedelta64(1, "h")).astype(np.float32)
    u10 = np.broadcast_to(hours[:, None, None], (24, 2, 2)).copy()
    u10[:, 1, :] += 100.0  # the northern row, written first below
    xr.Dataset(
        {
            "u10": (("valid_time", "latitude", "longitude"), u10[:, ::-1, :]),
            "v10": (("valid_time", "latitude", "longitude"), np.zeros_like(u10)),
        },
        coords={
            "valid_time": times.astype("datetime64[ns]"),
            "latitude": LATS[::-1],
            "longitude": LONS,
        },
    ).to_netcdf(cont, engine="scipy")
    windfield = load_era5_windfield(loadable_era5_paths(base))
    u10_got, _ = windfield(
        jnp.array([-50.0, -50.0]), jnp.array([40.0, 40.25]), jnp.array([30.0, 30.0])
    )
    np.testing.assert_allclose(np.asarray(u10_got), [30.0, 130.0], atol=1e-3)


def test_irregular_latitude_axis_is_rejected(tmp_path):
    path = tmp_path / "wind.nc"
    times = _hourly("2024-12-31T00", 4)
    xr.Dataset(
        {
            "u10": (("valid_time", "latitude", "longitude"), np.zeros((4, 3, 2))),
            "v10": (("valid_time", "latitude", "longitude"), np.zeros((4, 3, 2))),
        },
        coords={
            "valid_time": times.astype("datetime64[ns]"),
            "latitude": np.array([40.0, 40.25, 41.0]),
            "longitude": LONS,
        },
    ).to_netcdf(path, engine="scipy")
    with pytest.raises(ValueError, match="latitude axis is not uniform"):
        load_era5_windfield(path)


def test_longitudes_wrapping_the_antimeridian_are_rejected(tmp_path):
    path = tmp_path / "wind.nc"
    times = _hourly("2024-12-31T00", 4)
    lons = np.array([179.5, 179.75, -180.0, -179.75])
    xr.Dataset(
        {
            "u10": (("valid_time", "latitude", "longitude"), np.zeros((4, 2, 4))),
            "v10": (("valid_time", "latitude", "longitude"), np.zeros((4, 2, 4))),
        },
        coords={
            "valid_time": times.astype("datetime64[ns]"),
            "latitude": LATS,
            "longitude": lons,
        },
    ).to_netcdf(path, engine="scipy")
    with pytest.raises(ValueError, match="longitude axis is not increasing"):
        load_era5_windfield(path)


def test_duplicates_with_another_expver_are_dropped(tmp_path):
    """Same data, but the CDS ``expver`` differs (ERA5T, then final)."""
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    files = (
        ("2024", "2024-12-31T00", 24, "0001"),
        ("2025_01", "2025-01-01T00", 24, "0005"),
        ("2025_01-02", "2025-01-01T00", 48, "0001"),
    )
    for name, start, n, expver in files:
        path = tmp_path / f"era5_wind_atlantic_{name}.nc"
        _write_wind(path, _hourly(start, n))
        with xr.open_dataset(path, engine="scipy") as ds:
            ds = ds.load().assign_coords(
                expver=("valid_time", np.full(n, expver, dtype="U4"))
            )
        ds.to_netcdf(path, engine="scipy")
    windfield = load_era5_windfield(loadable_era5_paths(base))
    t = jnp.array([0.0, 24.0, 36.0, 71.0])
    u10, _ = windfield(jnp.full(4, -50.0), jnp.full(4, 40.0), t)
    np.testing.assert_allclose(np.asarray(u10), np.asarray(t), atol=1e-4)


def _wind_on_latitudes(path, lats) -> None:
    times = _hourly("2024-12-31T00", 4)
    shape = (4, len(lats), 2)
    xr.Dataset(
        {
            "u10": (("valid_time", "latitude", "longitude"), np.zeros(shape)),
            "v10": (("valid_time", "latitude", "longitude"), np.zeros(shape)),
        },
        coords={
            "valid_time": times.astype("datetime64[ns]"),
            "latitude": lats,
            "longitude": LONS,
        },
    ).to_netcdf(path, engine="scipy")


def test_latitude_off_by_a_fifth_of_a_step_is_rejected(tmp_path):
    path = tmp_path / "wind.nc"
    _wind_on_latitudes(path, np.array([40.0, 40.25, 40.5, 40.8, 41.0]))
    with pytest.raises(ValueError, match="latitude axis is not uniform"):
        load_era5_windfield(path)


def test_latitude_that_drifts_slowly_is_rejected(tmp_path):
    # Every step is within 1% of the first, but the axis drifts by 0.4 step.
    steps = 0.25 * (1.0 + 0.01 * np.arange(40) / 40)
    path = tmp_path / "wind.nc"
    _wind_on_latitudes(path, 40.0 + np.concatenate([[0.0], np.cumsum(steps)]))
    with pytest.raises(ValueError, match="latitude axis is not uniform: it drifts"):
        load_era5_windfield(path)


# Forecast files change step with lead time: for example 3-hourly up to day 6,
# then 6-hourly.  The loader must accept a step that grows, map time through the
# timestamps, and still refuse the gaps the uniform check used to catch.


def _hours(*runs: tuple[float, float, float]) -> np.ndarray:
    """Concatenate ``(start, stop, step)`` runs of hours since EPOCH."""
    return np.unique(
        np.concatenate([np.arange(a, b + step / 2, step) for a, b, step in runs])
    )


def _at_hours(hours: np.ndarray) -> np.ndarray:
    return EPOCH + (np.asarray(hours) * 60).astype(int) * np.timedelta64(1, "m")


FORECAST_AXES = {
    # The three valid times of a forecast test elsewhere in the suite.
    "0-3-9": (_hours((0, 3, 3), (3, 9, 6)), [1.5, 6.0, 7.5]),
    # 15 days: 3-hourly up to day 6, then 6-hourly.
    "3h-6h": (_hours((0, 144, 3), (144, 360, 6)), [1.0, 100.5, 145.5, 150.0, 357.0]),
    # Hourly, then 3-hourly, then 6-hourly.
    "1h-3h-6h": (
        _hours((0, 90, 1), (90, 144, 3), (144, 240, 6)),
        [0.5, 89.5, 91.0, 100.0, 143.0, 147.0, 239.0],
    ),
    # Hourly, 3-hourly, 6-hourly, then 2-hourly: the step also shrinks.
    "1h-3h-6h-2h": (
        _hours((0, 3, 1), (3, 9, 3), (9, 27, 6), (27, 31, 2)),
        [0.5, 2.5, 4.5, 12.0, 24.0, 28.0, 30.0],
    ),
}


@pytest.mark.parametrize("axis", FORECAST_AXES, ids=list(FORECAST_AXES))
def test_wind_on_a_changing_step_is_interpolated_in_time(tmp_path, axis):
    hours, queries = FORECAST_AXES[axis]
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(hours))
    windfield = load_era5_windfield(path)
    t = jnp.asarray(queries)
    u10, _ = windfield(jnp.full(t.shape, -50.0), jnp.full(t.shape, 40.0), t)
    # u10 holds the hour of each sample, so linear interpolation in time
    # returns the query time itself.
    np.testing.assert_allclose(np.asarray(u10), queries, atol=1e-3)


def test_waves_on_a_growing_step_are_interpolated_in_time(tmp_path):
    hours, queries = FORECAST_AXES["3h-6h"]
    hs = np.broadcast_to(hours[:, None, None], (len(hours), 2, 2)).astype(np.float32)
    # The direction turns 10 degrees an hour: 30 per 3-hourly step, 60 per
    # 6-hourly one.
    mwd = (10.0 * hs) % 360.0
    path = tmp_path / "waves.nc"
    _write(path, _at_hours(hours), LONS, {"swh": hs, "mwd": mwd})
    wavefield = load_era5_wavefield(path)
    t = jnp.asarray(queries)
    hs_got, mwd_got = wavefield(jnp.full(t.shape, -50.0), jnp.full(t.shape, 40.0), t)
    np.testing.assert_allclose(np.asarray(hs_got), queries, atol=1e-3)
    # Directions are interpolated as unit vectors, linearly in time between
    # the two samples around each query.
    i = np.searchsorted(hours, queries, side="right") - 1
    w = (np.asarray(queries) - hours[i]) / (hours[i + 1] - hours[i])
    a, b = np.deg2rad(10.0 * hours[i]), np.deg2rad(10.0 * hours[i + 1])
    want = np.rad2deg(
        np.arctan2(
            (1 - w) * np.sin(a) + w * np.sin(b), (1 - w) * np.cos(a) + w * np.cos(b)
        )
    )
    diff = (np.asarray(mwd_got) - want + 180.0) % 360.0 - 180.0
    np.testing.assert_allclose(diff, 0.0, atol=1e-2)


def test_departure_time_inside_the_coarser_steps(tmp_path):
    hours, _ = FORECAST_AXES["3h-6h"]
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(hours))
    windfield = load_era5_windfield(path, departure_time="2025-01-06T06")  # +150 h
    t = jnp.array([0.0, 3.0, 50.0, 200.0])
    u10, _ = windfield(jnp.full(4, -50.0), jnp.full(4, 40.0), t)
    np.testing.assert_allclose(np.asarray(u10), np.asarray(t) + 150.0, atol=1e-3)


def test_cubic_order_on_a_growing_step_hits_the_samples(tmp_path):
    hours, _ = FORECAST_AXES["3h-6h"]
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(hours))
    windfield = load_era5_windfield(path, order=3)
    # At the samples and away from the change of step, a cubic spline through
    # linear data is the line itself.
    t = jnp.array([60.0, 61.5, 150.0, 156.0, 240.0, 243.0, 300.0])
    u10, _ = windfield(jnp.full(t.shape, -50.0), jnp.full(t.shape, 40.0), t)
    np.testing.assert_allclose(np.asarray(u10), np.asarray(t), atol=1e-2)


def test_a_missing_day_is_rejected(tmp_path):
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(_hours((0, 48, 3), (72, 96, 3))))
    with pytest.raises(
        ValueError,
        match=r"time axis has a gap: 2025-01-02T00:00 is followed by "
        r"2025-01-03T00:00, 24 h later, more than twice the steps next to it "
        r"\(3 h and 3 h\)",
    ):
        load_era5_windfield(path)


@pytest.mark.parametrize("where", [0, 3, 5])
def test_missing_timestamps_are_rejected(tmp_path, where):
    path = tmp_path / "wind.nc"
    times = _hourly("2024-12-31T00", 6).astype("datetime64[ns]")
    times[where] = np.datetime64("NaT")
    u10 = np.zeros((6, 2, 2), np.float32)
    _write(path, times, LONS, {"u10": u10, "v10": u10})
    with pytest.raises(ValueError, match="time axis has missing timestamps"):
        load_era5_windfield(path)


# A gap is a step much longer than the steps next to it.  Steps that change
# without such a jump (finer after coarser, a timestamp a minute off, one
# missing timestamp) load, and time is mapped through the timestamps.


@pytest.mark.parametrize(
    ("hours", "queries"),
    [
        (_hours((0, 12, 6), (12, 18, 3)), [3.0, 13.5, 16.0]),
        (_hours((0, 5, 1), (7, 12, 1)), [5.5, 6.0, 6.5, 8.0]),  # 6 h missing
        (np.array([0, 1, 2 + 1 / 60, 3, 4]), [1.5, 2.0, 2.5, 3.5]),  # 1 min off
    ],
    ids=["6h-then-3h", "one-missing", "one-minute-off"],
)
def test_a_change_of_step_without_a_jump_loads(tmp_path, hours, queries):
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(hours))
    windfield = load_era5_windfield(path)
    t = jnp.asarray(queries)
    u10, _ = windfield(jnp.full(t.shape, -50.0), jnp.full(t.shape, 40.0), t)
    np.testing.assert_allclose(np.asarray(u10), queries, atol=1e-3)


def test_two_missing_timestamps_are_rejected(tmp_path):
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(_hours((0, 5, 1), (8, 12, 1))))
    with pytest.raises(ValueError, match="3 h later, more than twice the steps"):
        load_era5_windfield(path)


def test_gap_before_the_last_timestamp_is_rejected(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_02.nc", _hourly("2025-02-01T00", 48)
    )
    with pytest.raises(
        ValueError, match="gap: 2024-12-31T23:00 is followed by 2025-02-01T00:00"
    ):
        load_era5_windfield(loadable_era5_paths(base), time_end="2025-02-01T00")


def test_a_gap_after_the_first_timestamp_is_rejected(tmp_path):
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(_hours((0, 0, 1), (24, 30, 1))))
    with pytest.raises(
        ValueError, match=r"24 h later, more than twice the step next to it \(1 h\)"
    ):
        load_era5_windfield(path)


# A time window cut just after a change of step ends (or starts) with a
# single step of the new length.  The data outside the window show that it
# is a change of step, not a gap.


@pytest.mark.xfail(strict=True, reason="unsorted data outside the window hide a gap")
def test_unsorted_data_outside_a_window_do_not_hide_a_gap(tmp_path):
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(np.concatenate([np.arange(11.0), [40.0, 100.0, 41.0]])))
    with pytest.raises(ValueError, match="30 h later, more than twice the step"):
        load_era5_windfield(path, time_end=str(_at_hours([40.0])[0]))


@pytest.mark.parametrize(
    ("hours", "start", "end", "queries"),
    [
        (_hours((0, 90, 1), (90, 144, 3)), None, 93.0, [88.5, 91.5, 93.0]),
        (_hours((0, 48, 1), (48, 96, 6)), None, 54.0, [47.5, 51.0, 54.0]),
        (_hours((0, 48, 6), (48, 72, 1)), 42.0, None, [42.0, 45.0, 48.5, 60.0]),
    ],
    ids=["1h-3h-ends-at-93h", "1h-6h-ends-at-54h", "6h-1h-starts-at-42h"],
)
def test_a_window_cut_after_a_change_of_step_loads(
    tmp_path, hours, start, end, queries
):
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(hours))
    windfield = load_era5_windfield(
        path,
        time_start=None if start is None else str(_at_hours([start])[0]),
        time_end=None if end is None else str(_at_hours([end])[0]),
    )
    # Times are in hours since the window's first timestamp.
    t = jnp.asarray(queries) - (0.0 if start is None else start)
    u10, _ = windfield(jnp.full(t.shape, -50.0), jnp.full(t.shape, 40.0), t)
    np.testing.assert_allclose(np.asarray(u10), queries, atol=1e-3)


def test_data_that_end_one_step_after_a_jump_are_refused(tmp_path):
    """At the end of the data, a change of step and a gap look the same."""
    path = tmp_path / "wind.nc"
    _write_wind(path, _at_hours(_hours((0, 90, 1), (90, 93, 3))))
    with pytest.raises(
        ValueError,
        match=r"If the step changes there and the data end one step later, load "
        r"a time window that ends before 2025-01-03T21:00",
    ):
        load_era5_windfield(path)


@pytest.mark.parametrize(
    "minutes",
    [7, 10, 15, 20, 60, 180],
)
@pytest.mark.parametrize("order", [1, 3])
def test_uniform_axes_keep_the_constant_step(tmp_path, minutes, order):
    """A uniform axis gives exactly what the constant-step mapping gives."""
    from routetools.era5.loader import _build_field_closure, _prepare_grid

    n = 50
    times = EPOCH + np.arange(n) * np.timedelta64(minutes, "m")
    rng = np.random.default_rng(minutes)
    u10 = rng.normal(size=(n, 2, 2)).astype(np.float32)
    path = tmp_path / "wind.nc"
    _write(path, times, LONS, {"u10": u10, "v10": -u10})
    departure = str(times[3])
    windfield = load_era5_windfield(path, order=order, departure_time=departure)

    with xr.open_dataset(path, engine="scipy") as ds:
        grid = _prepare_grid(ds.load(), departure)
    constant_step = _build_field_closure(
        jnp.asarray(grid["ds"]["u10"].values, dtype=jnp.float32),
        jnp.asarray(grid["ds"]["v10"].values, dtype=jnp.float32),
        grid["begin"],
        grid["spacing"],
        grid["departure_offset_h"],
        order=order,
    )
    span_h = (n - 1) * minutes / 60
    t = jnp.asarray(rng.uniform(-0.2 * span_h, 1.2 * span_h, 64), dtype=jnp.float32)
    lon = jnp.asarray(rng.uniform(-50.0, -49.75, 64), dtype=jnp.float32)
    lat = jnp.asarray(rng.uniform(40.0, 40.25, 64), dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(windfield(lon, lat, t)[0]), np.asarray(constant_step(lon, lat, t)[0])
    )


@pytest.mark.parametrize(
    "where",
    [0, 3, 5],
)
def test_missing_timestamps_are_counted(tmp_path, where):
    path = tmp_path / "wind.nc"
    times = _hourly("2024-12-31T00", 6).astype("datetime64[ns]")
    times[where] = np.datetime64("NaT")
    u10 = np.zeros((6, 2, 2), np.float32)
    _write(path, times, LONS, {"u10": u10, "v10": u10})
    with pytest.raises(ValueError, match=f"1 of 6, the first at position {where}"):
        load_era5_windfield(path)


def test_missing_timestamps_name_the_file(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    second = tmp_path / "era5_wind_atlantic_2025_01.nc"
    times = _hourly("2025-01-01T00", 24).astype("datetime64[ns]")
    times[2] = np.datetime64("NaT")
    u10 = np.zeros((24, 2, 2), np.float32)
    _write(second, times, LONS, {"u10": u10, "v10": u10})
    with pytest.raises(
        ValueError,
        match=r"missing timestamps \(NaT\): 1 of 24 in "
        r".*era5_wind_atlantic_2025_01\.nc",
    ):
        load_era5_windfield(loadable_era5_paths(base))
