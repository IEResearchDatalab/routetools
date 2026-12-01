"""An optimised SWOPP3 departure must give the same route every time it runs.

``run_optimised_departure`` passes no seed to CMA-ES, and ``cmaes.optimize``
then draws from numpy's global random state. Two identical calls in one
process give different routes, and a departure's route depends on which
departures ran before it, so ``--resume``, ``--max-departures`` and the batch
split all change the results. The runner should derive a seed per departure
(and record it).
"""

from datetime import UTC, datetime

import jax.numpy as jnp
import numpy as np
import pytest

import routetools.fms
from routetools.swopp3_runner import run_optimised_departure


def _wind(lon, lat, t):
    """A smooth, time-varying toy wind field in m/s."""
    u = 8.0 * jnp.sin(jnp.radians(lat * 3.0) + 0.01 * t)
    return u, 5.0 * jnp.cos(jnp.radians(lon * 2.0))


@pytest.fixture(autouse=True)
def _skip_fms_and_restore_numpy_state(monkeypatch):
    def no_fms(vectorfield, curve=None, **kwargs):
        return curve[None], {}

    monkeypatch.setattr(routetools.fms, "optimize_fms", no_fms)
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.mark.xfail(strict=True, reason="bug: CMA-ES unseeded in the SWOPP3 runner")
def test_same_departure_gives_the_same_route():
    departure = datetime(2024, 3, 1, 12, tzinfo=UTC)
    runs = [
        run_optimised_departure(
            "AO_WPS",
            departure,
            vectorfield=_wind,
            windfield=_wind,
            n_points=20,
            verbosity=0,
            K=5,
            popsize=8,
            maxfevals=80,
        )
        for _ in range(2)
    ]
    assert float(jnp.abs(runs[0].curve - runs[1].curve).max()) == 0.0
