"""CMA-ES seeds must give reproducible runs without touching numpy's global state.

``routetools.cmaes.optimize`` hands ``seed`` straight to pycma, which treats
``0`` as "seed from the clock": two runs with ``seed=0`` give different
routes, although the docstring calls the seed "Random seed for
reproducibility". The default seed (NaN) makes pycma draw from numpy's
global random state, and any explicit seed calls ``np.random.seed`` on that
global state, so ``optimize`` both depends on and resets the caller's random
numbers.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from routetools.cmaes import optimize
from routetools.vectorfield import vectorfield_fourvortices


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # keep any pycma output files out of the repo
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _run(**seed_kwargs) -> jnp.ndarray:
    curve, _ = optimize(
        vectorfield_fourvortices,
        src=jnp.array([0.0, 0.0]),
        dst=jnp.array([6.0, 2.0]),
        travel_stw=1,
        K=6,
        L=32,
        popsize=10,
        sigma0=1,
        maxfevals=200,
        verbose=False,
        **seed_kwargs,
    )
    return curve


def test_seed_one_is_reproducible():
    assert float(jnp.abs(_run(seed=1) - _run(seed=1)).max()) == 0.0


@pytest.mark.xfail(strict=True, reason="bug: pycma treats seed=0 as a clock seed")
def test_seed_zero_is_reproducible():
    assert float(jnp.abs(_run(seed=0) - _run(seed=0)).max()) == 0.0


@pytest.mark.xfail(strict=True, reason="bug: CMA-ES uses numpy's global RNG")
@pytest.mark.parametrize("seed_kwargs", [{}, {"seed": 1}], ids=["default", "seed=1"])
def test_optimize_leaves_numpy_global_random_state_alone(seed_kwargs):
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    _run(**seed_kwargs)
    assert np.random.rand() == expected
