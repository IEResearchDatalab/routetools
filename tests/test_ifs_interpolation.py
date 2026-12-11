"""Tests for IFS ensemble forecast temporal interpolation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from jax.scipy.ndimage import map_coordinates

from routetools.ifs.interpolation import (
    interpolate_field_cubic,
    interpolate_field_linear,
    masked_rmse,
    relative_rmse_percent,
    resample_wind_at_resolutions,
    temporal_stride_for_resolution,
    valid_interpolation_mask,
)
from routetools.ifs.loader import load_ensemble_waves, load_ensemble_wind
from routetools.interpolate import map_coordinates_cubic, prefilter_cubic


@pytest.mark.parametrize(
    ("target_h", "expected_stride"),
    [(24.0, 8), (12.0, 4), (6.0, 2), (3.0, 1)],
)
def test_temporal_stride_for_resolution(
    target_h: float,
    expected_stride: int,
) -> None:
    """Resolution targets map to exact native 3-hour strides."""
    assert temporal_stride_for_resolution(3.0, target_h) == expected_stride


@pytest.mark.parametrize(
    ("source_h", "target_h"),
    [(0.0, 3.0), (3.0, 0.0), (3.0, 2.0), (3.0, 7.0)],
)
def test_temporal_stride_rejects_invalid_values(
    source_h: float,
    target_h: float,
) -> None:
    """Invalid or incompatible resolutions raise clear errors."""
    with pytest.raises(ValueError):
        temporal_stride_for_resolution(source_h, target_h)


def test_cubic_interpolation_reproduces_source_samples() -> None:
    """The routing B-spline reproduces values at its source time indices."""
    source_hours = np.array([0.0, 12.0, 24.0])
    values = np.arange(18, dtype=np.float64).reshape(3, 2, 3)
    target_hours = np.arange(0.0, 25.0, 3.0)

    result = interpolate_field_cubic(values, source_hours, target_hours)

    for source_index, source_hour in enumerate(source_hours):
        target_index = np.flatnonzero(target_hours == source_hour)[0]
        np.testing.assert_allclose(
            result[target_index],
            values[source_index],
            atol=1e-5,
        )


def test_linear_interpolation_matches_routing_default() -> None:
    """Linear forecast interpolation matches routing's order-1 sampler."""
    source_hours = np.array([0.0, 6.0, 12.0])
    values = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    target_hours = np.arange(0.0, 13.0, 3.0)

    result = interpolate_field_linear(values, source_hours, target_hours)

    coordinates = jnp.asarray(
        np.array(
            [
                np.repeat(target_hours / 6.0, 4),
                np.tile(np.repeat(np.arange(2), 2), len(target_hours)),
                np.tile(np.tile(np.arange(2), 2), len(target_hours)),
            ],
            dtype=np.float32,
        )
    )
    expected = np.asarray(
        map_coordinates(
            jnp.asarray(values),
            coordinates,
            order=1,
            mode="nearest",
        )
    ).reshape((len(target_hours), 2, 2))

    np.testing.assert_allclose(result, expected, atol=1e-5)


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_angle_interpolation_crosses_zero(method: Literal["linear", "cubic"]) -> None:
    """Angular fields interpolate 350 and 10 degrees as 0 degrees."""
    source_hours = np.array([0.0, 6.0])
    values = np.array([[[350.0]], [[10.0]]])
    target_hours = np.array([3.0])

    interpolate = {
        "linear": interpolate_field_linear,
        "cubic": interpolate_field_cubic,
    }[method]
    result = interpolate(
        values,
        source_hours,
        target_hours,
        is_angle=True,
    )

    assert abs((float(result[0, 0, 0]) + 180.0) % 360.0 - 180.0) < 1e-5


def test_angle_interpolation_uses_zero_for_cancelled_phase() -> None:
    """A cancelled sine/cosine pair returns the ERA5 zero-direction fallback."""
    result = interpolate_field_linear(
        np.array([[[90.0]], [[270.0]]]),
        np.array([0.0, 6.0]),
        np.array([3.0]),
        is_angle=True,
    )

    np.testing.assert_allclose(result, 0.0, atol=1e-5)


def test_forecast_interpolation_matches_routing_b_spline_with_missing_values() -> None:
    """Cubic results mask whole grid cells containing any missing source value."""
    source_hours = np.array([0.0, 6.0, 12.0, 18.0, 24.0])
    values = np.array(
        [
            [[0.0, np.nan, 0.0]],
            [[6.0, np.nan, np.nan]],
            [[12.0, np.nan, 12.0]],
            [[18.0, np.nan, 18.0]],
            [[24.0, np.nan, 24.0]],
        ]
    )
    target_hours = np.arange(0.0, 25.0, 3.0)

    result = interpolate_field_cubic(values, source_hours, target_hours)

    spatial_valid = np.all(np.isfinite(values), axis=0)
    filled_values = np.nan_to_num(values, nan=0.0)
    filled_values = np.where(spatial_valid[None, ...], filled_values, 0.0)
    coefficients, npad = prefilter_cubic(filled_values)
    time_indices, lat_indices, lon_indices = np.meshgrid(
        target_hours / 6.0,
        np.arange(values.shape[1]),
        np.arange(values.shape[2]),
        indexing="ij",
    )
    coordinates = jnp.asarray(
        np.stack(
            [
                time_indices.ravel(),
                lat_indices.ravel(),
                lon_indices.ravel(),
            ]
        )
    )
    expected = np.asarray(
        map_coordinates_cubic(coefficients, coordinates, npad=npad)
    ).reshape(result.shape)
    expected = np.where(spatial_valid[None, ...], expected, np.nan)

    np.testing.assert_allclose(result, expected, atol=1e-5, equal_nan=True)
    assert np.all(np.isfinite(result[:, 0, 0]))
    assert np.all(np.isnan(result[:, 0, 1:]))


def test_cubic_interpolation_rejects_nonuniform_source_hours() -> None:
    """Routing's spline requires a regular time axis."""
    with pytest.raises(ValueError, match="uniform"):
        interpolate_field_cubic(
            np.ones((3, 2, 2)),
            np.array([0.0, 6.0, 15.0]),
            np.array([0.0, 3.0, 6.0]),
        )


def test_valid_interpolation_mask_excludes_entire_missing_grid_cells() -> None:
    """A cell with a missing value is excluded at every forecast time."""
    values = np.array(
        [
            [[1.0, 1.0, 1.0]],
            [[2.0, np.nan, 2.0]],
            [[np.nan, 3.0, 3.0]],
            [[4.0, 4.0, 4.0]],
            [[5.0, 5.0, 5.0]],
        ]
    )

    valid = valid_interpolation_mask(values)

    np.testing.assert_array_equal(
        valid[:, 0, :],
        [
            [False, False, True],
            [False, False, True],
            [False, False, True],
            [False, False, True],
            [False, False, True],
        ],
    )


def test_masked_rmse_ignores_missing_and_masked_out_values() -> None:
    """NaNs and masked cells do not contribute to the RMSE or its denominator."""
    reference = np.array([[[1.0, np.nan], [3.0, 4.0]]])
    estimate = np.array([[[2.0, 1000.0], [5.0, np.nan]]])
    valid_mask = np.ones_like(reference, dtype=bool)

    result = masked_rmse(reference, estimate, valid_mask)

    np.testing.assert_allclose(result, [np.sqrt(2.5)])


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_resampling_masks_missing_grid_cells_at_all_resolutions(
    method: Literal["linear", "cubic"],
) -> None:
    """Land/missing cells stay masked in native and interpolated fields."""
    hours = np.arange(0.0, 25.0, 3.0)
    values = np.broadcast_to(hours[:, None, None], (len(hours), 2, 2)).copy()
    values[2, 0, 0] = np.nan

    fields = resample_wind_at_resolutions(
        hours,
        values,
        np.ones_like(values),
        method=method,
    )

    for u_field, _v_field in fields.values():
        assert np.all(np.isnan(u_field[:, 0, 0]))
        assert np.all(np.isfinite(u_field[:, 1, 1]))


def test_resample_contains_native_and_coarse_fields() -> None:
    """The resampler includes native 3-hour and three coarser resolutions."""
    hours = np.arange(0.0, 27.0, 3.0)
    u = np.broadcast_to(hours[:, None, None], (len(hours), 2, 2)).copy()
    v = np.zeros_like(u)

    fields = resample_wind_at_resolutions(hours, u, v)

    assert set(fields) == {24.0, 12.0, 6.0, 3.0}
    np.testing.assert_array_equal(fields[3.0][0], u)
    for resolution_h in (24.0, 12.0, 6.0):
        stride = int(resolution_h / 3.0)
        source_indices = np.arange(0, len(hours), stride)
        np.testing.assert_allclose(
            fields[resolution_h][0][source_indices],
            u[source_indices],
            atol=1e-5,
        )


def test_wind_speed_direction_representation_interpolates_phase_as_angle() -> None:
    """Speed/phase interpolation keeps phase circular and reconstructs U/V."""
    hours = np.arange(0.0, 25.0, 3.0)
    u = np.zeros((len(hours), 1, 1))
    v = np.zeros_like(u)
    u[0, 0, 0] = 10.0 * np.sin(np.deg2rad(350.0))
    v[0, 0, 0] = 10.0 * np.cos(np.deg2rad(350.0))
    u[-1, 0, 0] = 2.0 * np.sin(np.deg2rad(30.0))
    v[-1, 0, 0] = 2.0 * np.cos(np.deg2rad(30.0))

    fields = resample_wind_at_resolutions(
        hours,
        u,
        v,
        resolutions_h=(24.0, 3.0),
        method="linear",
        wind_representation="speed_direction",
    )
    interpolated_u, interpolated_v = fields[24.0]
    native_u, native_v = fields[3.0]

    np.testing.assert_allclose(
        [interpolated_u[4, 0, 0], interpolated_v[4, 0, 0]],
        [6.0 * np.sin(np.deg2rad(10.0)), 6.0 * np.cos(np.deg2rad(10.0))],
        atol=1e-5,
    )
    np.testing.assert_array_equal(native_u, u)
    np.testing.assert_array_equal(native_v, v)


def test_wind_speed_direction_cancelling_phase_returns_zero_vector() -> None:
    """Opposing phases cancel instead of assigning the wind an arbitrary angle."""
    hours = np.arange(0.0, 25.0, 3.0)
    u = np.zeros((len(hours), 1, 1))
    v = np.ones_like(u)
    v[-1, 0, 0] = -1.0

    fields = resample_wind_at_resolutions(
        hours,
        u,
        v,
        resolutions_h=(24.0,),
        method="linear",
        wind_representation="speed_direction",
    )

    np.testing.assert_allclose(fields[24.0][0][4, 0, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(fields[24.0][1][4, 0, 0], 0.0, atol=1e-5)


def test_wind_speed_direction_rejects_unknown_representation() -> None:
    """Unsupported vector interpolation modes fail with a clear error."""
    with pytest.raises(ValueError, match="wind_representation"):
        resample_wind_at_resolutions(
            np.array([0.0, 3.0]),
            np.ones((2, 1, 1)),
            np.ones((2, 1, 1)),
            resolutions_h=(3.0,),
            wind_representation="unknown",  # type: ignore[arg-type]
        )


def test_relative_rmse_is_normalized_by_reference_mean_speed() -> None:
    """Relative RMSE reports error as a percentage of reference mean speed."""
    result = relative_rmse_percent(
        np.array([2.0, 4.0]),
        np.array([10.0, 20.0]),
    )

    np.testing.assert_allclose(result, [20.0, 20.0])


def test_relative_rmse_rejects_zero_reference_speed() -> None:
    """Relative RMSE fails clearly when the normalization is undefined."""
    with pytest.raises(ValueError, match="greater than zero"):
        relative_rmse_percent(np.array([1.0]), np.array([0.0]))


def test_load_ensemble_wind_averages_members(tmp_path: Path) -> None:
    """Loader returns the ensemble mean over a cropped, time-bounded grid."""
    path = tmp_path / "ensemble.nc"
    step = np.arange(0, 27, 3).astype("timedelta64[h]")
    ds = xr.Dataset(
        {
            "10m_u_component_of_wind": (
                ("number", "step", "latitude", "longitude"),
                np.arange(2 * len(step) * 3 * 3, dtype=np.float32).reshape(
                    2, len(step), 3, 3
                ),
            ),
            "10m_v_component_of_wind": (
                ("number", "step", "latitude", "longitude"),
                np.ones((2, len(step), 3, 3), dtype=np.float32),
            ),
        },
        coords={
            "number": [1, 2],
            "step": step,
            "latitude": [60.0, 50.0, 40.0],
            "longitude": [-10.0, 0.0, 10.0],
        },
    )
    ds.to_netcdf(path, engine="scipy")

    hours, lats, lons, u, v = load_ensemble_wind(
        path,
        lon_bounds=(-10.0, 10.0),
        lat_bounds=(40.0, 60.0),
        max_hours=24.0,
    )

    assert hours.tolist() == [float(value) for value in range(0, 27, 3) if value <= 24]
    assert lats.tolist() == [60.0, 50.0, 40.0]
    assert lons.tolist() == [-10.0, 0.0, 10.0]
    assert u.shape == (9, 3, 3)
    np.testing.assert_allclose(v, 1.0)


def test_load_ensemble_waves_supports_mean_and_selected_member(
    tmp_path: Path,
) -> None:
    """Wave loader averages members by default or selects the requested one."""
    path = tmp_path / "waves.nc"
    step = np.arange(0, 27, 3).astype("timedelta64[h]")
    heights = np.stack(
        [
            np.full((len(step), 2, 2), 1.0, dtype=np.float32),
            np.full((len(step), 2, 2), 3.0, dtype=np.float32),
        ]
    )
    ds = xr.Dataset(
        {
            "significant_height_of_combined_wind_waves_and_swell": (
                ("number", "step", "latitude", "longitude"),
                heights,
            ),
        },
        coords={
            "number": [1, 2],
            "step": step,
            "latitude": [50.0, 40.0],
            "longitude": [-10.0, 0.0],
        },
    )
    ds.to_netcdf(path, engine="scipy")

    hours, _lats, _lons, mean_height = load_ensemble_waves(path, max_hours=24.0)
    _hours, _lats, _lons, member_height = load_ensemble_waves(
        path,
        ensemble_member=2,
        max_hours=24.0,
    )

    assert hours.shape == (9,)
    np.testing.assert_allclose(mean_height, 2.0)
    np.testing.assert_allclose(member_height, 3.0)
