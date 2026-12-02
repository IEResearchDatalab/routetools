"""Mean wave direction must be interpolated as an angle, not as a scalar.

``load_era5_wavefield`` used to interpolate the mean wave direction
(degrees, circular) with the same ``map_coordinates`` call as the wave
height.  Halfway between a cell at 350 deg and a cell at 10 deg it returned
180 deg, so waves from the north became waves from the south, and the RISE
power model then saw following seas instead of head seas.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from routetools.era5.loader import load_era5_wavefield


def _circular_error_deg(angle: float, expected: float) -> float:
    return abs((angle - expected + 180.0) % 360.0 - 180.0)


def _write(path, mwd: np.ndarray, swh: np.ndarray | None = None) -> None:
    """Write a (time, lat, lon) wave file on a 2 x 2 grid, hourly."""
    nt = mwd.shape[0]
    times = (
        np.datetime64("2024-01-01T00") + np.arange(nt) * np.timedelta64(1, "h")
    ).astype("datetime64[ns]")
    if swh is None:
        swh = np.full(mwd.shape, 2.0)
    xr.Dataset(
        {
            "swh": (("valid_time", "latitude", "longitude"), swh),
            "mwd": (("valid_time", "latitude", "longitude"), mwd),
        },
        coords={
            "valid_time": times,
            "latitude": [41.0, 40.0],  # ERA5 stores latitude descending
            "longitude": [-30.0, -29.75],
        },
    ).to_netcdf(path, engine="scipy")


def _write_waves(path, mwd_west: float, mwd_east: float) -> None:
    mwd = np.empty((3, 2, 2))
    mwd[:, :, 0] = mwd_west
    mwd[:, :, 1] = mwd_east
    _write(path, mwd)


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_away_from_north_control_midpoint(tmp_path, order):
    """Control case: 80 and 100 deg give 90 deg at the midpoint."""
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


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_across_north_in_time(tmp_path, order):
    """350 deg at t=0 h and 10 deg from t=1 h on must give 0 deg at t=0.5 h."""
    mwd = np.empty((3, 2, 2))
    mwd[0], mwd[1:] = 350.0, 10.0
    _write(tmp_path / "w.nc", mwd)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)
    _, d = wf(jnp.array([-29.875]), jnp.array([40.5]), jnp.array([0.5]))
    assert _circular_error_deg(float(d[0]), 0.0) < 1.0


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_gradient_across_north(tmp_path, order):
    """d(mwd)/d(lon) inside a 350|10 cell is about +20 deg per 0.25 deg."""
    _write_waves(tmp_path / "w.nc", 350.0, 10.0)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)

    def direction(lon):
        _, d = wf(jnp.atleast_1d(lon), jnp.array([40.5]), jnp.array([0.5]))
        return d[0]

    grad = float(jax.grad(direction)(jnp.float32(-29.9)))
    assert np.isfinite(grad)
    assert 40.0 < grad < 160.0  # scalar interpolation: -1360 (linear), -1579 (cubic)


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_hessian_across_north_is_finite(tmp_path, order):
    """FMS takes a Hessian (jacfwd of jacrev) through the wave field."""
    _write_waves(tmp_path / "w.nc", 350.0, 10.0)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)

    def direction(xy):
        _, d = wf(xy[:1], xy[1:], jnp.array([0.5]))
        return d[0]

    hess = jax.jacfwd(jax.jacrev(direction))(jnp.array([-29.9, 40.6]))
    assert np.all(np.isfinite(np.asarray(hess)))


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_batched_inputs(tmp_path, order):
    """(B, L) inputs, as cost_function_rise passes them, keep shape and value."""
    _write_waves(tmp_path / "w.nc", 350.0, 10.0)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)
    lon = jnp.full((4, 5), -29.875)
    lat = jnp.full((4, 5), 40.5)
    t = jnp.broadcast_to(jnp.linspace(0.0, 1.0, 5)[None, :], (4, 5))
    hs, d = wf(lon, lat, t)
    assert hs.shape == d.shape == (4, 5)
    err = np.abs((np.asarray(d) + 180.0) % 360.0 - 180.0)
    assert np.all(err < 1.0)


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_next_to_land_comes_from_the_sea(tmp_path, order):
    """Land (NaN) carries no direction: next to it, the sea cell's direction.

    With land read as 0 deg, a sea cell at 180 deg used to be pulled
    towards north, and as a unit vector it flipped from north to south.
    """
    mwd = np.full((3, 2, 2), 180.0)
    swh = np.full((3, 2, 2), 3.0)
    mwd[:, :, 0] = np.nan  # west column is land
    swh[:, :, 0] = np.nan
    _write(tmp_path / "w.nc", mwd, swh)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)
    lon = jnp.array([-29.9375, -29.875, -29.8125])  # 1/4, 1/2, 3/4 of the cell
    hs, d = wf(lon, jnp.full(3, 40.5), jnp.full(3, 0.5))
    for value in np.asarray(d):
        assert _circular_error_deg(float(value), 180.0) < 1.0
    if order == 1:  # Hs on land is 0 m, so it ramps linearly from the sea
        np.testing.assert_allclose(np.asarray(hs), [0.75, 1.5, 2.25], rtol=1e-5)

    def direction(x):
        _, d = wf(jnp.atleast_1d(x), jnp.array([40.5]), jnp.array([0.5]))
        return d[0]

    grad = float(jax.grad(direction)(jnp.float32(-29.875)))
    assert np.isfinite(grad)
    assert abs(grad) < 1.0


@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.parametrize(
    ("mwd_west", "mwd_east"), [(np.nan, np.nan), (90.0, 270.0)], ids=["land", "cancel"]
)
def test_wave_direction_without_a_direction_is_zero(
    tmp_path, order, mwd_west, mwd_east
):
    """All land, or opposite directions at the midpoint: 0 with zero derivatives."""
    mwd = np.empty((3, 2, 2))
    mwd[:, :, 0], mwd[:, :, 1] = mwd_west, mwd_east
    swh = np.where(np.isnan(mwd), np.nan, 2.0)
    _write(tmp_path / "w.nc", mwd, swh)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)

    def direction(x):
        _, d = wf(jnp.atleast_1d(x), jnp.array([40.5]), jnp.array([0.5]))
        return d[0]

    x = jnp.float32(-29.875)
    assert _circular_error_deg(float(direction(x)), 0.0) < 1e-3
    assert float(jax.grad(direction)(x)) == 0.0
    assert float(jax.jacfwd(direction)(x)) == 0.0  # forward mode, as jvp
    assert float(jax.jacfwd(jax.jacrev(direction))(x)) == 0.0


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_nearly_opposite_keeps_its_mean(tmp_path, order):
    """90 and 269.99 deg give 180 deg: a short mean vector is not zeroed.

    The mean vector's squared length is about 7.6e-9 here, so a zero-vector
    threshold above that would return 0 deg.
    """
    _write_waves(tmp_path / "w.nc", 90.0, 269.99)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)
    _, d = wf(jnp.array([-29.875]), jnp.array([40.5]), jnp.array([0.5]))
    assert _circular_error_deg(float(d[0]), 180.0) < 0.5


@pytest.mark.parametrize("order", [1, 3])
def test_wave_direction_nan_query_is_nan(tmp_path, order):
    """A NaN query point gives NaN, not the guard's 0 deg."""
    _write_waves(tmp_path / "w.nc", 80.0, 100.0)
    wf = load_era5_wavefield(tmp_path / "w.nc", order=order)
    nan = jnp.nan
    hs, d = wf(
        jnp.array([nan, -29.875, -29.875]),
        jnp.array([40.5, nan, 40.5]),
        jnp.array([0.5, 0.5, nan]),
    )
    assert np.all(np.isnan(np.asarray(hs)))
    assert np.all(np.isnan(np.asarray(d)))
