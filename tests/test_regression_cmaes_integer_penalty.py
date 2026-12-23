"""An integer land ``penalty`` must work like the same float value.

TOML gives ``penalty = 10000000000`` as a Python int. In the land penalty,
``penalty + land_count`` added it to an int32 ``land_count`` (x64 is off),
which cannot hold it, so JAX raised ``OverflowError`` on the first evaluation
of every run, even without land on the route. ``penalty = 1e10`` (a float)
ran.
"""

import tomllib
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from routetools.cmaes import _apply_route_penalties, optimize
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


def test_integer_penalty_runs_like_the_float_one(monkeypatch, tmp_path):
    cost, curve = _run(monkeypatch, tmp_path, 1e10)
    int_cost, int_curve = _run(monkeypatch, tmp_path, 10**10)
    assert int_cost == cost
    np.testing.assert_array_equal(int_curve, curve)


@pytest.mark.parametrize(
    "penalty", [1e10, 10**10, np.int64(10**10), 1000, 1000.0], ids=repr
)
def test_land_routes_get_the_penalty_plus_their_land_count(penalty):
    """A land route costs ``penalty + count``; a water route keeps its cost."""
    land = _stripe_land()
    x = jnp.linspace(0.5, 9.5, 64)
    over_land = jnp.stack([x, jnp.full_like(x, 5.0)], axis=1)
    over_water = jnp.stack([x, jnp.full_like(x, 9.5)], axis=1)
    curve = jnp.stack([over_land, over_water])
    count = np.asarray(land.penalization(curve, penalty=1))
    assert count[0] > 0 and count[1] == 0

    cost = jnp.array([1.0, 2.0], dtype=jnp.float32)
    out = _apply_route_penalties(
        cost=cost,
        curve=curve,
        land=land,
        penalty=penalty,
        land_margin=0,
        land_distance_weight=0.0,
        land_distance_epsilon=1.0,
        weather_penalty_weight=0.0,
        weather_penalty_type="smooth",
        weather_penalty_sharpness=1.0,
        windfield=None,
        wavefield=None,
        tws_limit=20.0,
        hs_limit=7.0,
        travel_stw=1.0,
        travel_time=None,
        spherical_correction=False,
        time_offset=0.0,
        wind_penalty_weight=0.0,
        wave_penalty_weight=0.0,
        distance_penalty_weight=0.0,
    )

    assert out.dtype == cost.dtype
    expected = np.float32(float(penalty)) + np.float32(count[0])
    assert float(out[0]) == float(expected)
    assert float(out[1]) == 2.0


ROOT = Path(__file__).resolve().parents[1]
PINNED_CONFIGS = [
    ROOT / "config.toml",
    ROOT / "scripts/paper/synthetic/config_land.toml",
    ROOT / "scripts/paper/synthetic/config_noland.toml",
]


@pytest.mark.parametrize("path", PINNED_CONFIGS, ids=lambda p: p.name)
def test_pinned_configs_give_a_float_penalty(path):
    with path.open("rb") as f:
        land = tomllib.load(f)["land"]
    assert all(isinstance(value, float) for value in land["penalty"])
