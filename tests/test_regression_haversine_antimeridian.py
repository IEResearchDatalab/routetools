"""Segment distances must wrap the longitude difference at the antimeridian.

``haversine_meters_components`` (used by every cost function) takes the raw
longitude difference, so a 1-degree segment from 179.5 to -179.5 is measured
as 359 degrees of longitude. The pipeline avoids it today by unwrapping
longitudes, but any caller with wrapped longitudes gets a wrong distance.
"""

import jax.numpy as jnp
import pytest

from routetools._cost.haversine import (
    haversine_distance_from_curve,
    haversine_meters_module,
)


@pytest.mark.xfail(strict=True, reason="bug: no longitude wrap in the components")
def test_segment_across_the_antimeridian_is_short():
    wrapped = jnp.array([[179.5, 30.0], [-179.5, 30.0]])
    got_km = float(haversine_distance_from_curve(wrapped)[0]) / 1000
    true_km = haversine_meters_module(30.0, 179.5, 30.0, -179.5) / 1000
    assert got_km == pytest.approx(true_km, abs=1.0)
