"""``unwrap_curve_longitudes`` makes wrapped tracks continuous."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
    got = unwrap_curve_longitudes(curve)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(curve))
    assert got.dtype == jnp.float32


def test_numpy_input_gives_numpy_output_in_float64():
    curve = np.array([[179.98765432, 40.0], [-179.98765432, 41.0]])
    got = unwrap_curve_longitudes(curve)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    assert got[0, 0] == curve[0, 0]
    assert got[1, 0] == curve[1, 0] + 360.0
    np.testing.assert_array_equal(curve[:, 0], [179.98765432, -179.98765432])


@pytest.mark.parametrize("shape", [(2, 3, 2), (4,), (3, 3)])
def test_other_shapes_are_rejected(shape):
    with pytest.raises(ValueError, match=r"shape \(L, 2\)"):
        unwrap_curve_longitudes(jnp.zeros(shape))


def test_non_finite_track_is_returned_unchanged():
    curve = jnp.array([[170.0, 40.0], [jnp.nan, 41.0], [-170.0, 42.0]])
    got = unwrap_curve_longitudes(curve)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(curve))


def test_jax_input_gives_jax_output():
    curve = jnp.array([[179.0, 0.0], [-179.0, 0.0]], jnp.float32)
    got = unwrap_curve_longitudes(curve)
    assert isinstance(got, jax.Array)
    np.testing.assert_array_equal(np.asarray(got[:, 0]), [179.0, 181.0])


def test_jax_float64_is_kept():
    with jax.enable_x64(True):
        curve = jnp.array([[179.98765432, 0.0], [-179.98765432, 0.0]])
        assert curve.dtype == jnp.float64
        got = unwrap_curve_longitudes(curve)
        assert isinstance(got, jax.Array)
        assert got.dtype == jnp.float64
        assert float(got[1, 0]) == float(curve[1, 0]) + 360.0


def test_dtype_is_kept():
    curve = jnp.array([[179.0, 0.0], [-179.0, 0.0]], jnp.float32)
    assert unwrap_curve_longitudes(curve).dtype == jnp.float32


FIRST_IN_RANGE = pytest.mark.xfail(
    strict=True, reason="the first waypoint keeps its longitude"
)


@FIRST_IN_RANGE
@pytest.mark.parametrize(
    ("lon", "want"),
    [
        ([356.0, 330.0, 291.0], [-4.0, -30.0, -69.0]),  # Atlantic in [0, 360)
        ([180.0, 170.0], [-180.0, -190.0]),
        ([-200.0, -190.0], [160.0, 170.0]),
        ([500.0, 179.5, -179.5], [140.0, 179.5, 180.5]),
    ],
)
def test_track_is_moved_to_start_in_minus_180_to_180(lon, want):
    curve = jnp.array([[x, 40.0] for x in lon], jnp.float32)
    got = np.asarray(unwrap_curve_longitudes(curve))
    np.testing.assert_allclose(got[:, 0], want)


def test_non_finite_track_is_not_moved():
    curve = jnp.array([[356.0, 40.0], [jnp.nan, 41.0], [291.0, 42.0]])
    got = unwrap_curve_longitudes(curve)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(curve))
