"""The ERA5 loader must not assume a uniform, gap-free time axis.

``_prepare_grid`` maps a query time to ``(t - t0) / dt`` with ``dt`` taken
from the first two timestamps, and ``_load_datasets`` concatenates the base
year with any continuation files without checking the result. A gap, a
duplicated month, or a continuation file on another grid then returns the
weather of a different time or a calm sea, with no error.

Each test accepts either the right value or a ``ValueError`` that names the
problem: both are acceptable fixes.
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


@pytest.mark.xfail(strict=True, reason="bug: gaps in the time axis are not detected")
def test_gap_between_files_is_detected(tmp_path):
    base = tmp_path / "era5_wind_atlantic_2024.nc"
    _write_wind(base, _hourly("2024-12-31T00", 24))
    # January 2025 is missing: the continuation starts on 1 February.
    _write_wind(
        tmp_path / "era5_wind_atlantic_2025_02.nc", _hourly("2025-02-01T00", 48)
    )
    got = _wind_at(loadable_era5_paths(base), 30.0)  # 2025-01-01T06
    assert got is None or got == pytest.approx(30.0, abs=0.5)


@pytest.mark.xfail(strict=True, reason="bug: duplicated timestamps are not detected")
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


@pytest.mark.xfail(
    strict=True, reason="bug: continuation files on another grid are outer-joined"
)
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
    with pytest.raises(ValueError):
        load_era5_wavefield(loadable_era5_paths(base))


@pytest.mark.xfail(
    strict=True, reason="bug: conflicting duplicated timestamps are not detected"
)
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
    with pytest.raises(ValueError):
        load_era5_windfield(loadable_era5_paths(base))


@pytest.mark.xfail(strict=True, reason="bug: duplicated timestamps shift the axis")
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


_STRIDE_BUG = pytest.mark.xfail(
    strict=True, reason="bug: GCS time step restarts every month"
)


@pytest.mark.parametrize(
    "time_step",
    [1, 3, 6, pytest.param(5, marks=_STRIDE_BUG), pytest.param(7, marks=_STRIDE_BUG)],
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
