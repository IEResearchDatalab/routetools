"""An integer land ``penalty`` must work like the same float value.

TOML gives ``penalty = 10000000000`` as a Python int. In the land penalty,
``penalty + land_count`` adds it to an int32 ``land_count`` (x64 is off),
which cannot hold it, so JAX raises ``OverflowError`` on the first evaluation
of every run, even without land on the route. ``penalty = 1e10`` (a float)
runs.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from routetools.cmaes import optimize
from routetools.land import Land
from routetools.vectorfield import vectorfield_fourvortices


def _stripe_land() -> Land:
    """Return a short land stripe across the straight route from src to dst.

    Short, so CMA-ES finds a water route within the budget: with a long one
    every candidate costs the bare penalty and the run stops after one
    generation.
    """
    array = np.zeros((40, 40), dtype=np.float32)
    array[16:18, 18:22] = 1.0
    return Land((0, 10), (0, 10), resolution=4, land_array=array, water_level=0.5)


def _run(monkeypatch, tmp_path, penalty) -> tuple[float, np.ndarray]:
    monkeypatch.chdir(tmp_path)
    curve, info = optimize(
        vectorfield_fourvortices,
        src=jnp.array([0.5, 5.0]),
        dst=jnp.array([9.5, 5.0]),
        land=_stripe_land(),
        penalty=penalty,
        travel_stw=1,
        K=6,
        L=64,
        popsize=10,
        sigma0=0.3,
        maxfevals=50,
        seed=1,
        verbose=False,
    )
    return info["cost"], np.asarray(curve)


def test_float_penalty_runs(monkeypatch, tmp_path):
    cost, _ = _run(monkeypatch, tmp_path, 1e10)
    assert np.isfinite(cost)


@pytest.mark.xfail(
    strict=True, raises=OverflowError, reason="bug: int penalty overflows int32"
)
def test_integer_penalty_runs_like_the_float_one(monkeypatch, tmp_path):
    cost, curve = _run(monkeypatch, tmp_path, 1e10)
    int_cost, int_curve = _run(monkeypatch, tmp_path, 10**10)
    assert int_cost == cost
    np.testing.assert_array_equal(int_curve, curve)
