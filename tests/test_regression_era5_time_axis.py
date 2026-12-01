"""The ERA5 loader must not assume a uniform, gap-free time axis.

``_prepare_grid`` maps a query time to ``(t - t0) / dt`` with ``dt`` taken
from the first two timestamps. ``_load_datasets`` used to concatenate the
base year with any continuation files without checking the result, so a gap,
a duplicated month, or a continuation file on another grid returned the
weather of a different time or a calm sea, with no error.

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
        ValueError, match="time axis is not uniform.*2024-12-31T23:00 is followed"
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
