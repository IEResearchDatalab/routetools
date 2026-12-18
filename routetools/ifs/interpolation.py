"""Temporal interpolation helpers for ECMWF IFS ensemble forecasts."""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from routetools.ifs.loader import (
    lead_time_hours,
    load_ensemble_waves,
    load_ensemble_wind,
)
from routetools.interpolate import map_coordinates_cubic, prefilter_cubic


@jax.jit
def _unit_vector_components(
    angle_deg: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return sine and cosine components, assigning NaN angles no direction."""
    radians = jnp.deg2rad(angle_deg)
    return (
        jnp.nan_to_num(jnp.sin(radians), nan=0.0),
        jnp.nan_to_num(jnp.cos(radians), nan=0.0),
    )


__all__ = [
    "NATIVE_FORECAST_RESOLUTION_H",
    "SUPPORTED_INTERPOLATION_RESOLUTIONS_H",
    "interpolate_field_cubic",
    "interpolate_field_linear",
    "lead_time_hours",
    "load_ensemble_waves",
    "load_ensemble_wind",
    "masked_rmse",
    "relative_rmse_percent",
    "resample_field_at_resolutions",
    "resample_wind_at_resolutions",
    "temporal_stride_for_resolution",
    "valid_interpolation_mask",
]

NATIVE_FORECAST_RESOLUTION_H = 3.0
SUPPORTED_INTERPOLATION_RESOLUTIONS_H = (24.0, 12.0, 6.0, 3.0)


def temporal_stride_for_resolution(
    source_resolution_h: float,
    target_resolution_h: float,
) -> int:
    """Convert forecast lead-time resolution into a timestep stride.

    Parameters
    ----------
    source_resolution_h : float
        Native interval between forecast lead times, in hours.
    target_resolution_h : float
        Coarser interval to retain, in hours.
    """
    if source_resolution_h <= 0 or target_resolution_h <= 0:
        raise ValueError("Forecast resolutions must be positive")

    ratio = target_resolution_h / source_resolution_h
    stride = round(ratio)
    if not np.isclose(ratio, stride) or stride < 1:
        raise ValueError(
            "Target resolution must be an exact multiple of the source resolution"
        )
    return int(stride)


def valid_interpolation_mask(
    values: np.ndarray,
) -> np.ndarray:
    """Mask every grid cell with a missing value anywhere in the forecast.

    This treats a spatial column containing any non-finite value as land or
    otherwise unavailable for the whole evaluation period.

    Parameters
    ----------
    values : np.ndarray
        Original forecast values, with time on axis 0.

    Returns
    -------
    np.ndarray
        Boolean mask with the same shape as *values*.
    """
    values = np.asarray(values)
    if values.ndim < 2 or values.shape[0] == 0:
        raise ValueError("Forecast values must have time and non-empty grid axes")
    spatial_valid = np.all(np.isfinite(values), axis=0)
    return np.broadcast_to(spatial_valid[None, ...], values.shape).copy()


def masked_rmse(
    reference: np.ndarray,
    estimate: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Calculate per-time RMSE while excluding invalid values.

    Parameters
    ----------
    reference : np.ndarray
        Reference forecast values with time on axis 0.
    estimate : np.ndarray
        Interpolated values with the same shape as *reference*.
    valid_mask : np.ndarray
        Boolean evaluation mask with the same shape as the fields.

    Returns
    -------
    np.ndarray
        RMSE at each forecast time.
    """
    reference = np.asarray(reference)
    estimate = np.asarray(estimate)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if reference.shape != estimate.shape or reference.shape != valid_mask.shape:
        raise ValueError("Reference, estimate, and mask must have matching shapes")
    if reference.ndim < 2:
        raise ValueError("Fields must have time and grid axes")

    valid = valid_mask & np.isfinite(reference) & np.isfinite(estimate)
    axes = tuple(range(1, reference.ndim))
    valid_counts = np.sum(valid, axis=axes)
    if np.any(valid_counts == 0):
        raise ValueError("Cannot calculate RMSE with no valid grid cells")
    differences = np.where(valid, estimate - reference, 0.0)
    return np.asarray(
        np.sqrt(np.sum(differences**2, axis=axes) / valid_counts),
        dtype=np.float64,
    )


def interpolate_field_cubic(
    values: np.ndarray,
    source_hours: np.ndarray,
    target_hours: np.ndarray,
    *,
    is_angle: bool = False,
) -> np.ndarray:
    """Interpolate fields with the routing's cubic B-spline implementation.

    Parameters
    ----------
    is_angle : bool
        Interpolate angular values through sine and cosine and return degrees
        modulo 360.
    """
    return _interpolate_field(
        values,
        source_hours,
        target_hours,
        method="cubic",
        is_angle=is_angle,
    )


def interpolate_field_linear(
    values: np.ndarray,
    source_hours: np.ndarray,
    target_hours: np.ndarray,
    *,
    is_angle: bool = False,
) -> np.ndarray:
    """Interpolate fields with the routing's default linear map_coordinates.

    Parameters
    ----------
    is_angle : bool
        Interpolate angular values through sine and cosine and return degrees
        modulo 360.
    """
    return _interpolate_field(
        values,
        source_hours,
        target_hours,
        method="linear",
        is_angle=is_angle,
    )


def _interpolate_field(
    values: np.ndarray,
    source_hours: np.ndarray,
    target_hours: np.ndarray,
    *,
    method: Literal["linear", "cubic"],
    is_angle: bool,
) -> np.ndarray:
    if values.shape[0] != len(source_hours):
        raise ValueError("First values axis must match the source lead times")
    if len(source_hours) < 2:
        raise ValueError("At least two forecast lead times are required")
    source_intervals = np.diff(source_hours)
    if np.any(source_intervals <= 0) or not np.allclose(
        source_intervals,
        source_intervals[0],
    ):
        raise ValueError("Source lead times must be strictly increasing and uniform")
    if np.any(target_hours < source_hours[0]) or np.any(
        target_hours > source_hours[-1]
    ):
        raise ValueError("Target lead times must lie within the source lead-time range")

    values = np.asarray(values, dtype=np.float32)
    spatial_valid = np.all(np.isfinite(values), axis=0)
    angle_values = values
    values = np.nan_to_num(values, nan=0.0)
    values = np.where(np.asarray(spatial_valid)[None, ...], values, 0.0)

    target_indices = ((target_hours - source_hours[0]) / source_intervals[0]).astype(
        np.float32
    )
    if values.ndim == 1:
        coordinates = jnp.asarray(target_indices[None, :])
    else:
        spatial_indices = np.indices(values.shape[1:], dtype=np.float32).reshape(
            values.ndim - 1,
            -1,
        )
        spatial_size = spatial_indices.shape[1]
        coordinates_np = np.empty(
            (values.ndim, len(target_hours) * spatial_size),
            dtype=np.float32,
        )
        coordinates_np[0] = np.repeat(target_indices, spatial_size)
        coordinates_np[1:] = np.tile(spatial_indices, (1, len(target_hours)))
        coordinates = jnp.asarray(coordinates_np)

    if is_angle:
        components = tuple(
            jnp.where(
                np.asarray(spatial_valid)[None, ...],
                component,
                0.0,
            )
            for component in _unit_vector_components(jnp.asarray(angle_values))
        )
    else:
        components = (jnp.asarray(values),)

    interpolated_components = []
    for component in components:
        if method == "cubic":
            coefficients, npad = prefilter_cubic(np.asarray(component))
            interpolated = map_coordinates_cubic(
                coefficients,
                coordinates,
                npad=npad,
            )
        else:
            interpolated = map_coordinates(
                component,
                tuple(coordinates[axis] for axis in range(values.ndim)),
                order=1,
                mode="nearest",
            )
        interpolated_components.append(interpolated)

    if is_angle:
        sin_angle, cos_angle = interpolated_components
        nonzero_direction = ~(sin_angle * sin_angle + cos_angle * cos_angle <= 1e-12)
        sin_angle = jnp.where(nonzero_direction, sin_angle, 0.0)
        cos_angle = jnp.where(nonzero_direction, cos_angle, 1.0)
        interpolated = jnp.mod(
            jnp.rad2deg(jnp.arctan2(sin_angle, cos_angle)),
            360.0,
        )
    else:
        interpolated = interpolated_components[0]

    result = np.asarray(interpolated).reshape((len(target_hours), *values.shape[1:]))
    return np.where(
        np.asarray(spatial_valid)[None, ...],
        result,
        np.float32(np.nan),
    )


def relative_rmse_percent(
    rmse: np.ndarray,
    reference_mean: np.ndarray,
) -> np.ndarray:
    """Normalize spatial RMSE by the reference's spatial mean, in percent.

    Parameters
    ----------
    rmse : np.ndarray
        Spatial RMSE at each forecast lead time.
    reference_mean : np.ndarray
        Spatial mean of the reference field at the same lead times.
    """
    rmse = np.asarray(rmse, dtype=np.float64)
    reference_mean = np.asarray(reference_mean, dtype=np.float64)
    if rmse.shape != reference_mean.shape:
        raise ValueError("RMSE and reference mean must have matching shapes")
    if np.any(~np.isfinite(reference_mean)) or np.any(reference_mean <= 0):
        raise ValueError("Reference mean must be finite and greater than zero")
    return np.asarray(rmse / reference_mean * 100.0, dtype=np.float64)


def resample_field_at_resolutions(
    hours: np.ndarray,
    values: np.ndarray,
    resolutions_h: tuple[float, ...] = SUPPORTED_INTERPOLATION_RESOLUTIONS_H,
    *,
    method: Literal["linear", "cubic"] = "cubic",
    is_angle: bool = False,
) -> dict[float, np.ndarray]:
    """Resample a scalar forecast field with routing interpolation.

    Parameters
    ----------
    is_angle : bool
        If ``True``, values are degrees and are interpolated through sine and
        cosine before conversion back to modulo-360 degrees.
    """
    interpolation = {
        "linear": interpolate_field_linear,
        "cubic": interpolate_field_cubic,
    }[method]
    fields: dict[float, np.ndarray] = {}
    spatial_valid = np.all(np.isfinite(values), axis=0)
    for resolution_h in resolutions_h:
        stride = temporal_stride_for_resolution(
            NATIVE_FORECAST_RESOLUTION_H,
            resolution_h,
        )
        if resolution_h == NATIVE_FORECAST_RESOLUTION_H:
            fields[resolution_h] = np.where(
                spatial_valid[None, ...],
                values,
                np.nan,
            )
            continue

        source_hours = hours[::stride]
        interpolated = interpolation(
            values[::stride],
            source_hours,
            hours,
            is_angle=is_angle,
        )
        fields[resolution_h] = np.where(
            spatial_valid[None, ...],
            interpolated,
            np.nan,
        )
    return fields


def resample_wind_at_resolutions(
    hours: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    resolutions_h: tuple[float, ...] = SUPPORTED_INTERPOLATION_RESOLUTIONS_H,
    *,
    method: Literal["linear", "cubic"] = "cubic",
    wind_representation: Literal["components", "speed_direction"] = "components",
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """Interpolate wind as U/V components or speed and direction.

    Parameters
    ----------
    wind_representation : {"components", "speed_direction"}
        ``"components"`` interpolates U and V independently. ``"speed_direction"``
        interpolates scalar speed and vector phase separately, with phase in
        degrees clockwise from north (0 north, 90 east), then reconstructs U/V.
        The phase is undefined for a zero vector and the reconstructed vector
        is set to zero when sine/cosine interpolation cancels exactly.
    """
    if wind_representation == "components":
        u_fields = resample_field_at_resolutions(
            hours,
            u,
            resolutions_h,
            method=method,
        )
        v_fields = resample_field_at_resolutions(
            hours,
            v,
            resolutions_h,
            method=method,
        )
        return {
            resolution_h: (u_fields[resolution_h], v_fields[resolution_h])
            for resolution_h in resolutions_h
        }
    if wind_representation != "speed_direction":
        raise ValueError(
            "wind_representation must be 'components' or 'speed_direction'"
        )

    u = np.asarray(u)
    v = np.asarray(v)
    if u.shape != v.shape:
        raise ValueError("U and V wind components must have matching shapes")
    speed = np.hypot(u, v)
    phase_sine = np.divide(u, speed, out=np.zeros_like(speed), where=speed > 0.0)
    phase_cosine = np.divide(v, speed, out=np.zeros_like(speed), where=speed > 0.0)
    speed_fields = resample_field_at_resolutions(
        hours,
        speed,
        resolutions_h,
        method=method,
    )
    phase_sine_fields = resample_field_at_resolutions(
        hours,
        phase_sine,
        resolutions_h,
        method=method,
    )
    phase_cosine_fields = resample_field_at_resolutions(
        hours,
        phase_cosine,
        resolutions_h,
        method=method,
    )

    result = {}
    spatial_valid = np.all(np.isfinite(u) & np.isfinite(v), axis=0)
    for resolution_h in resolutions_h:
        if resolution_h == NATIVE_FORECAST_RESOLUTION_H:
            result[resolution_h] = (
                np.where(spatial_valid[None, ...], u, np.nan),
                np.where(spatial_valid[None, ...], v, np.nan),
            )
            continue
        speed_at_resolution = speed_fields[resolution_h]
        sine_at_resolution = phase_sine_fields[resolution_h]
        cosine_at_resolution = phase_cosine_fields[resolution_h]
        phase_norm = np.hypot(sine_at_resolution, cosine_at_resolution)
        has_phase = phase_norm > 1e-6
        result[resolution_h] = (
            np.where(
                has_phase,
                speed_at_resolution
                * sine_at_resolution
                / np.where(
                    has_phase,
                    phase_norm,
                    1.0,
                ),
                0.0,
            ),
            np.where(
                has_phase,
                speed_at_resolution
                * cosine_at_resolution
                / np.where(
                    has_phase,
                    phase_norm,
                    1.0,
                ),
                0.0,
            ),
        )
    return result
