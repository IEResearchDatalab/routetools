"""SWOPP3 distance and energy must not depend on how longitudes are written.

``sailed_distance_nm`` and ``evaluate_energy`` take raw longitude
differences. A Pacific track written in [-180, 180] (as other teams' tracks
and the starting kit write them) jumps from about +180 to about -180, and
that segment counts as 359 degrees of longitude: the distance is about four
times too long, the implied speed and the energy explode, and the weather of
that segment is sampled near longitude 0. The same route in unwrapped
longitudes (as the runner writes it) gives the right numbers.
"""

import jax.numpy as jnp
import pytest

from routetools.swopp3 import case_endpoints, great_circle_route
from routetools.swopp3_output import sailed_distance_nm
from routetools.swopp3_runner import evaluate_energy


@pytest.fixture
def pacific_routes():
    src, dst = case_endpoints("PGC_WPS")
    unwrapped = great_circle_route(src, dst, n_points=100)  # lon 140 .. 239
    wrapped_lon = (unwrapped[:, 0] + 180.0) % 360.0 - 180.0
    wrapped = jnp.stack([wrapped_lon, unwrapped[:, 1]], axis=1)
    return unwrapped, wrapped


@pytest.mark.xfail(strict=True, reason="bug: no longitude wrap in the distance")
def test_wrapped_track_has_the_same_distance(pacific_routes):
    unwrapped, wrapped = pacific_routes
    assert sailed_distance_nm(wrapped) == pytest.approx(
        sailed_distance_nm(unwrapped), abs=1.0
    )


@pytest.mark.xfail(strict=True, reason="bug: no longitude wrap in the energy")
def test_wrapped_track_has_the_same_calm_water_energy(pacific_routes):
    unwrapped, wrapped = pacific_routes
    energy_wrapped = evaluate_energy(wrapped, None, 583, wps=False)[0]
    energy_unwrapped = evaluate_energy(unwrapped, None, 583, wps=False)[0]
    assert energy_wrapped == pytest.approx(energy_unwrapped, rel=1e-3)


def _east_wind(lon, lat, t):
    """A 10 m/s westerly east of 150 E, calm elsewhere (lon in any frame)."""
    east = jnp.mod(lon, 360.0) > 150.0
    return jnp.where(east, 10.0, 0.0), jnp.zeros_like(lat)


@pytest.mark.xfail(strict=True, reason="bug: weather sampled near lon 0 at the jump")
def test_wrapped_track_samples_the_same_weather(pacific_routes):
    unwrapped, wrapped = pacific_routes
    energy_wrapped = evaluate_energy(wrapped, None, 583, True, _east_wind)[0]
    energy_unwrapped = evaluate_energy(unwrapped, None, 583, True, _east_wind)[0]
    assert energy_wrapped == pytest.approx(energy_unwrapped, rel=1e-6)


@pytest.mark.xfail(strict=True, reason="bug: no longitude wrap in the bearing")
def test_bearing_across_the_antimeridian_points_east():
    from routetools.cost import segment_bearings_deg

    bearing = segment_bearings_deg(jnp.array([[179.5, 30.0], [-179.5, 30.0]]))
    assert float(bearing[0]) == pytest.approx(90.0, abs=1e-6)
