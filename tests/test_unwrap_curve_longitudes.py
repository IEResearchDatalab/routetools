"""``unwrap_curve_longitudes`` makes wrapped tracks continuous."""

import jax.numpy as jnp
import numpy as np

from routetools._cost.haversine import unwrap_curve_longitudes


def test_wrapped_track_is_unwrapped_from_the_first_point():
    curve = jnp.array([[170.0, 40.0], [179.5, 41.0], [-179.5, 42.0], [-150.0, 43.0]])
    got = np.asarray(unwrap_curve_longitudes(curve))
    np.testing.assert_allclose(got[:, 0], [170.0, 179.5, 180.5, 210.0])
    np.testing.assert_array_equal(got[:, 1], np.asarray(curve[:, 1]))


def test_westward_crossing_goes_below_minus_180():
    curve = jnp.array([[-170.0, 40.0], [175.0, 41.0]])
    got = np.asarray(unwrap_curve_longitudes(curve))
    np.testing.assert_allclose(got[:, 0], [-170.0, -185.0])


def test_continuous_track_is_returned_unchanged():
    curve = jnp.array([[140.0, 35.0], [200.0, 45.0], [239.0, 34.0]], jnp.float32)
    assert unwrap_curve_longitudes(curve) is curve


def test_non_finite_track_is_returned_unchanged():
    curve = jnp.array([[170.0, 40.0], [jnp.nan, 41.0], [-170.0, 42.0]])
    assert unwrap_curve_longitudes(curve) is curve


def test_dtype_is_kept():
    curve = jnp.array([[179.0, 0.0], [-179.0, 0.0]], jnp.float32)
    assert unwrap_curve_longitudes(curve).dtype == jnp.float32
