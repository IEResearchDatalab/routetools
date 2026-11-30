"""Weather constraint enforcement for route optimization.

Provides penalty functions that discourage routes from traversing regions
where weather conditions exceed safe operating limits.  The two SWOPP3
constraints are:

- True Wind Speed (TWS) < 20 m/s
- Significant Wave Height (Hs) < 7 m

The penalty functions follow the same pattern as ``Land.penalization`` and
are designed to be added to the cost in the CMA-ES optimization loop::

    cost += weather_penalty(curve, windfield, wavefield, ...)

The module also provides a ``RouteWeatherStats`` dataclass to report
per-route max TWS and max Hs (required columns in SWOPP3 File A).

Example
-------
>>> from routetools.weather import weather_penalty
>>> # penalty = weather_penalty(curve, windfield, wavefield)
>>> # cost += penalty
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp

from routetools._cost.haversine import haversine_meters_components

# ---------------------------------------------------------------------------
# Default SWOPP3 constraint thresholds
# ---------------------------------------------------------------------------
DEFAULT_TWS_LIMIT: float = 20.0
"""Maximum allowed true wind speed in m/s (SWOPP3 spec)."""

DEFAULT_HS_LIMIT: float = 7.0
"""Maximum allowed significant wave height in m (SWOPP3 spec)."""


def weather_limits_with_margin(
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    safety_margin: float = 0.0,
) -> tuple[float, float]:
    """Return effective limits after applying a fractional safety margin."""
    if not 0.0 <= safety_margin < 1.0:
        raise ValueError("safety_margin must be in [0, 1)")
    factor = 1.0 - float(safety_margin)
    return float(tws_limit) * factor, float(hs_limit) * factor

__all__ = [
    "DEFAULT_TWS_LIMIT",
    "DEFAULT_HS_LIMIT",
    "weather_limits_with_margin",
    "RouteWeatherStats",
    "evaluate_weather",
    "weather_penalty",
    "weather_penalty_smooth",
    "wind_penalty_smooth",
    "wave_penalty_smooth",
]


# ---------------------------------------------------------------------------
# Route weather statistics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RouteWeatherStats:
    """Per-route weather statistics for reporting.

    Attributes
    ----------
    max_tws : jnp.ndarray
        Maximum true wind speed along each route, shape ``(B,)``.
    max_hs : jnp.ndarray
        Maximum significant wave height along each route, shape ``(B,)``.
    tws_exceeded : jnp.ndarray
        Boolean array: whether any segment midpoint exceeded the TWS limit,
        shape ``(B,)``.
    hs_exceeded : jnp.ndarray
        Boolean array: whether any segment midpoint exceeded the Hs limit,
        shape ``(B,)``.
    """

    max_tws: jnp.ndarray
    max_hs: jnp.ndarray
    tws_exceeded: jnp.ndarray
    hs_exceeded: jnp.ndarray


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------
def _safe_mean(x: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Mean over *axis*, returning 0 when that axis is empty."""
    n = x.shape[axis]
    return jnp.where(n > 0, jnp.sum(x, axis=axis) / jnp.maximum(n, 1), 0.0)


def _safe_max(x: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Max over *axis*, returning 0 when that axis is empty."""
    n = x.shape[axis]
    return jnp.where(
        n > 0,
        jnp.max(x, axis=axis, initial=0.0, where=jnp.ones(x.shape, dtype=bool)),
        0.0,
    )


def _segment_midpoints(
    curve: jnp.ndarray,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = True,
    time_offset: float = 0.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute segment midpoint coordinates and timestamps.

    Parameters
    ----------
    curve : jnp.ndarray
        Shape ``(B, L, 2)`` with ``(lon, lat)``.
    travel_stw : float, optional
        Constant speed through water (m/s).  Used to estimate elapsed time
        per segment as ``distance / travel_stw``; ``t_mid`` will be in
        seconds when ``spherical_correction`` is ``True``.
    travel_time : float, optional
        Total travel time.  Time is distributed proportionally by segment
        distance.  The units of ``travel_time`` carry through to ``t_mid``
        (e.g. pass hours to get hours).
    spherical_correction : bool
        If ``True`` (default), use haversine distances (metres).
    time_offset : float
        Constant added to all midpoint timestamps (e.g. departure time
        offset in the same unit as *travel_time*).  Default ``0.0``.

    Returns
    -------
    mid_lon, mid_lat, t_mid : jnp.ndarray
        Each of shape ``(B, L-1)``.  ``t_mid`` is the estimated elapsed
        time at the midpoint of each segment, in the same units as
        ``travel_time`` or seconds when ``travel_stw`` is used.
    """
    mid_lon = (curve[:, :-1, 0] + curve[:, 1:, 0]) / 2
    mid_lat = (curve[:, :-1, 1] + curve[:, 1:, 1]) / 2

    if travel_stw is None and travel_time is None:
        # Fallback: no time information → time_offset only
        return mid_lon, mid_lat, jnp.full_like(mid_lon, time_offset)

    if curve.shape[1] < 2:
        return mid_lon, mid_lat, jnp.zeros_like(mid_lon)

    # Compute segment distances
    if spherical_correction:
        dx, dy = haversine_meters_components(
            curve[:, :-1, 1],
            curve[:, :-1, 0],
            curve[:, 1:, 1],
            curve[:, 1:, 0],
        )
    else:
        dx = jnp.diff(curve[:, :, 0], axis=1)
        dy = jnp.diff(curve[:, :, 1], axis=1)
    segment_dist = jnp.sqrt(dx**2 + dy**2)

    if travel_time is not None:
        # Uniform time per segment — matches the post-hoc energy
        # evaluation in cost.evaluate_route_energy which uses
        # dt = passage_hours / n_seg for each segment.
        n_seg = curve.shape[1] - 1
        segment_dt = jnp.broadcast_to(
            jnp.array(travel_time / n_seg), segment_dist.shape
        )
    else:
        # Constant STW: t = distance / speed
        segment_dt = segment_dist / travel_stw

    # Cumulative time at segment midpoints
    cumulative_t = jnp.cumsum(segment_dt, axis=1)
    t_mid = cumulative_t - segment_dt / 2 + time_offset

    return mid_lon, mid_lat, t_mid


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def evaluate_weather(
    curve: jnp.ndarray,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ]
    | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ]
    | None = None,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = True,
    time_offset: float = 0.0,
) -> RouteWeatherStats:
    """Evaluate weather conditions along routes and report statistics.

    Samples the windfield and wavefield at the **midpoints** of each
    route segment (same convention as the cost function) and computes
    per-route maxima.

    Parameters
    ----------
    curve : jnp.ndarray
        Batch of trajectories, shape ``(B, L, 2)`` with ``(lon, lat)``
        coordinates.
    windfield : Callable, optional
        ``(lon, lat, t) -> (u10, v10)`` closure.  If ``None``, TWS stats
        are returned as zeros.
    wavefield : Callable, optional
        ``(lon, lat, t) -> (hs, mwd)`` closure.  If ``None``, Hs stats
        are returned as zeros.
    tws_limit : float
        TWS threshold in m/s.
    hs_limit : float
        Hs threshold in m.
    travel_stw : float, optional
        Constant speed through water (m/s) for elapsed-time estimation.
    travel_time : float, optional
        Total travel time in the same units expected by the field closures.
        Each segment is assumed to occupy ``travel_time / (L - 1)``.
    spherical_correction : bool
        Use haversine distances (default ``True``).

    Returns
    -------
    RouteWeatherStats
        Per-route maxima and exceedance flags.
    """
    B = curve.shape[0]

    # Guard: curves with fewer than 2 points have no segments
    if curve.shape[1] < 2:
        return RouteWeatherStats(
            max_tws=jnp.zeros(B),
            max_hs=jnp.zeros(B),
            tws_exceeded=jnp.zeros(B, dtype=bool),
            hs_exceeded=jnp.zeros(B, dtype=bool),
        )

    # Midpoints of each segment
    mid_lon, mid_lat, t_mid = _segment_midpoints(
        curve,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )

    # Wind
    if windfield is not None:
        u10, v10 = windfield(mid_lon, mid_lat, t_mid)
        tws = jnp.sqrt(u10**2 + v10**2)
        max_tws = jnp.max(tws, axis=1)
    else:
        max_tws = jnp.zeros(B)

    # Waves
    if wavefield is not None:
        hs, _ = wavefield(mid_lon, mid_lat, t_mid)
        max_hs = jnp.max(hs, axis=1)
    else:
        max_hs = jnp.zeros(B)

    return RouteWeatherStats(
        max_tws=max_tws,
        max_hs=max_hs,
        tws_exceeded=max_tws > tws_limit,
        hs_exceeded=max_hs > hs_limit,
    )


# ---------------------------------------------------------------------------
# Hard penalty (step function — same pattern as Land.penalization)
# ---------------------------------------------------------------------------
def weather_penalty(
    curve: jnp.ndarray,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ]
    | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ]
    | None = None,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    penalty: float = 10.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = True,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Compute a hard penalty for weather constraint violations.

        For each route in the batch, counts the number of **segments** where
        TWS or Hs exceeds the threshold, multiplied by ``penalty``.  This is
        analogous to ``Land.penalization``.

    Parameters
    ----------
        curve : jnp.ndarray
            Batch of trajectories, shape ``(B, L, 2)``.
        windfield : Callable, optional
            ``(lon, lat, t) -> (u10, v10)``.
        wavefield : Callable, optional
            ``(lon, lat, t) -> (hs, mwd)``.
        tws_limit : float
            TWS threshold in m/s (default 20).
        hs_limit : float
            Hs threshold in m (default 7).
        penalty : float
            Penalty per violating segment (default 10).
        travel_stw : float, optional
            Constant speed through water (m/s) for elapsed-time estimation.
        travel_time : float, optional
            Total travel time with arbitrary time units; distributed
            proportionally by distance. Units must match those used by
            ``time_offset`` and the time coordinate expected by the field
            closures.
        spherical_correction : bool
            Use haversine distances (default ``True``).
        time_offset : float
            Offset added to ``t_mid`` before querying field closures.  Must
            be in the same units as ``travel_time`` (or seconds when using
            ``travel_stw``).  Typically the departure offset in hours when
            ``travel_time`` is also in hours.

    Returns
    -------
        jnp.ndarray
            Penalty per route, shape ``(B,)``.
    """
    mid_lon, mid_lat, t_mid = _segment_midpoints(
        curve,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )
    violations = jnp.zeros(curve.shape[0])

    if windfield is not None:
        u10, v10 = windfield(mid_lon, mid_lat, t_mid)
        tws = jnp.sqrt(u10**2 + v10**2)
        violations = violations + jnp.sum(tws > tws_limit, axis=1)

    if wavefield is not None:
        hs, _ = wavefield(mid_lon, mid_lat, t_mid)
        violations = violations + jnp.sum(hs > hs_limit, axis=1)

    return violations * penalty


# ---------------------------------------------------------------------------
# Smooth penalty (differentiable — useful for gradient-based methods)
# ---------------------------------------------------------------------------
def weather_penalty_smooth(
    curve: jnp.ndarray,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ]
    | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ]
    | None = None,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    penalty: float = 10.0,
    sharpness: float = 5.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = True,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Compute a smooth (differentiable) penalty for weather violations.

    Uses a squared ReLU ramp so that the penalty increases continuously
    as conditions worsen beyond the threshold.  For each segment:

        ``penalty_i = sharpness · max(0, (value - limit) / limit)²``

    The maximum over the segments of each route is scaled by ``penalty``,
    making the penalty independent of route resolution.

    Parameters
    ----------
    curve : jnp.ndarray
        Batch of trajectories, shape ``(B, L, 2)``.
    windfield : Callable, optional
        ``(lon, lat, t) -> (u10, v10)``.
    wavefield : Callable, optional
        ``(lon, lat, t) -> (hs, mwd)``.
    tws_limit : float
        TWS threshold in m/s (default 20).
    hs_limit : float
        Hs threshold in m (default 7).
    penalty : float
        Scaling factor (default 10).
    sharpness : float
        Linear multiplier on the squared excess (default 5).
    travel_stw : float, optional
        Constant speed through water (m/s) used to infer elapsed time from
        segment distances.  When provided, elapsed times are computed in
        seconds.
    travel_time : float, optional
        Total travel duration in arbitrary time units; distributed
        proportionally by segment distance.  Units are not interpreted by
        this function, but they are carried through to ``t_mid`` and must
        be consistent with what ``windfield``/``wavefield`` expect.
    spherical_correction : bool
        Use haversine distances (default ``True``).
    time_offset : float
        Offset added to ``t_mid`` before querying field closures.  Must
        be in the same units as the resulting time axis: seconds when
        using ``travel_stw``, or the same arbitrary units as
        ``travel_time`` when it is provided directly (for example, hours
        when ``travel_time`` is in hours).

    Returns
    -------
    jnp.ndarray
        Smooth penalty per route, shape ``(B,)``.
    """
    mid_lon, mid_lat, t_mid = _segment_midpoints(
        curve,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )
    total = jnp.zeros(curve.shape[0])

    if windfield is not None:
        u10, v10 = windfield(mid_lon, mid_lat, t_mid)
        tws = jnp.sqrt(u10**2 + v10**2)
        excess = jnp.maximum((tws - tws_limit) / tws_limit, 0.0)
        total = total + _safe_max(excess**2, axis=1) * sharpness

    if wavefield is not None:
        hs, _ = wavefield(mid_lon, mid_lat, t_mid)
        excess = jnp.maximum((hs - hs_limit) / hs_limit, 0.0)
        total = total + _safe_max(excess**2, axis=1) * sharpness

    return total * penalty


# ---------------------------------------------------------------------------
# Split penalties — independent wind and wave smooth penalties
# ---------------------------------------------------------------------------
def wind_penalty_smooth(
    curve: jnp.ndarray,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ],
    tws_limit: float = DEFAULT_TWS_LIMIT,
    weight: float = 50.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = True,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Smooth penalty for wind-speed constraint violations only.

    For each segment where TWS exceeds ``tws_limit``:

        ``penalty_i = max(0, (TWS_i - tws_limit) / tws_limit)²``

    The maximum per-segment penalty of each route is scaled by ``weight``,
    making the penalty independent of route resolution.

    Parameters
    ----------
    curve : jnp.ndarray
        Batch of trajectories, shape ``(B, L, 2)``.
    windfield : Callable
        ``(lon, lat, t) -> (u10, v10)``.
    tws_limit : float
        TWS threshold in m/s (default 20).
    weight : float
        Scaling factor applied to the maximum squared-excess penalty
        (default 50).
    travel_stw : float, optional
        Constant speed through water (m/s).
    travel_time : float, optional
        Total travel time (seconds).
    spherical_correction : bool
        Use haversine distances (default ``True``).

    Returns
    -------
    jnp.ndarray
        Smooth wind penalty per route, shape ``(B,)``.
    """
    mid_lon, mid_lat, t_mid = _segment_midpoints(
        curve,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )
    u10, v10 = windfield(mid_lon, mid_lat, t_mid)
    tws = jnp.sqrt(u10**2 + v10**2)
    excess = jnp.maximum((tws - tws_limit) / tws_limit, 0.0)
    return weight * _safe_max(excess**2, axis=1)


def wave_penalty_smooth(
    curve: jnp.ndarray,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray],
        tuple[jnp.ndarray, jnp.ndarray],
    ],
    hs_limit: float = DEFAULT_HS_LIMIT,
    weight: float = 50.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = True,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Smooth penalty for wave-height constraint violations only.

    For each segment where Hs exceeds ``hs_limit``:

        ``penalty_i = max(0, (Hs_i - hs_limit) / hs_limit)²``

    The maximum per-segment penalty of each route is scaled by ``weight``,
    making the penalty independent of route resolution.

    Parameters
    ----------
    curve : jnp.ndarray
        Batch of trajectories, shape ``(B, L, 2)``.
    wavefield : Callable
        ``(lon, lat, t) -> (hs, mwd)``.
    hs_limit : float
        Hs threshold in m (default 7).
    weight : float
        Scaling factor applied to the maximum squared-excess penalty
        (default 50).
    travel_stw : float, optional
        Constant speed through water (m/s).
    travel_time : float, optional
        Total travel time (seconds).
    spherical_correction : bool
        Use haversine distances (default ``True``).

    Returns
    -------
    jnp.ndarray
        Smooth wave penalty per route, shape ``(B,)``.
    """
    mid_lon, mid_lat, t_mid = _segment_midpoints(
        curve,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )
    hs, _ = wavefield(mid_lon, mid_lat, t_mid)
    excess = jnp.maximum((hs - hs_limit) / hs_limit, 0.0)
    return weight * _safe_max(excess**2, axis=1)
