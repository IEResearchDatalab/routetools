"""Mean wave direction must be interpolated as an angle, not as a scalar.

``load_era5_wavefield`` interpolates the mean wave direction (degrees,
circular) with the same linear ``map_coordinates`` as the wave height.
Halfway between a cell at 350 deg and a cell at 10 deg it returns 180 deg,
so waves from the north become waves from the south, and the RISE power
model then sees following seas instead of head seas.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from routetools.era5.loader import load_era5_wavefield


def _circular_error_deg(angle: float, expected: float) -> float:
    return abs((angle - expected + 180.0) % 360.0 - 180.0)


def _write_waves(path, mwd_west: float, mwd_east: float) -> None:
    times = (
        np.datetime64("2024-01-01T00") + np.arange(3) * np.timedelta64(1, "h")
    ).astype("datetime64[ns]")
    lats = np.array([41.0, 40.0])  # ERA5 stores latitude descending
    lons = np.array([-30.0, -29.75])
    swh = np.full((3, 2, 2), 2.0)
    mwd = np.empty((3, 2, 2))
    mwd[:, :, 0] = mwd_west
    mwd[:, :, 1] = mwd_east
    xr.Dataset(
        {
            "swh": (("valid_time", "latitude", "longitude"), swh),
            "mwd": (("valid_time", "latitude", "longitude"), mwd),
        },
        coords={"valid_time": times, "latitude": lats, "longitude": lons},
    ).to_netcdf(path, engine="scipy")


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_away_from_north_is_interpolated_linearly(tmp_path, order):
    """Control case: 80 and 100 deg average to 90 deg."""
    path = tmp_path / "waves.nc"
    _write_waves(path, 80.0, 100.0)
    wavefield = load_era5_wavefield(path, order=order)
    hs, mwd = wavefield(jnp.array([-29.875]), jnp.array([40.5]), jnp.array([0.5]))
    assert float(hs[0]) == pytest.approx(2.0)
    assert _circular_error_deg(float(mwd[0]), 90.0) < 1.0


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_across_north_is_interpolated_as_an_angle(tmp_path, order):
    """350 and 10 deg must average to 0 deg, not 180 deg."""
    path = tmp_path / "waves.nc"
    _write_waves(path, 350.0, 10.0)
    wavefield = load_era5_wavefield(path, order=order)
    _, mwd = wavefield(jnp.array([-29.875]), jnp.array([40.5]), jnp.array([0.5]))
    assert _circular_error_deg(float(mwd[0]), 0.0) < 1.0
