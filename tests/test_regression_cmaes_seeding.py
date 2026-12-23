"""CMA-ES seeds must give reproducible runs without touching numpy's global state.

``routetools.cmaes.optimize`` handed ``seed`` straight to pycma, which treats
``0`` as "seed from the clock": two runs with ``seed=0`` gave different
routes, although the docstring called the seed "Random seed for
reproducibility". The default seed (NaN) made pycma draw from numpy's
global random state, and any explicit seed called ``np.random.seed`` on that
global state, so ``optimize`` both depended on and reset the caller's random
numbers.

The sampler now draws from a private ``RandomState(seed)``. It draws the
same numbers ``np.random.seed(seed)`` did, so nonzero seeds keep their runs.
"""

import cma
import jax.numpy as jnp
import numpy as np
import pytest

import routetools.cmaes as cmaes_module
from routetools.cmaes import optimize, optimize_with_increasing_penalization
from routetools.land import Land
from routetools.vectorfield import vectorfield_fourvortices


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # keep any pycma output files out of the repo
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _optimize(**seed_kwargs) -> tuple[jnp.ndarray, dict]:
    return optimize(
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


def _run(**seed_kwargs) -> jnp.ndarray:
    return _optimize(**seed_kwargs)[0]


def test_seed_one_is_reproducible():
    assert float(jnp.abs(_run(seed=1) - _run(seed=1)).max()) == 0.0


def test_seed_zero_is_reproducible():
    assert float(jnp.abs(_run(seed=0) - _run(seed=0)).max()) == 0.0


@pytest.mark.parametrize("seed_kwargs", [{}, {"seed": 1}], ids=["default", "seed=1"])
def test_optimize_leaves_numpy_global_random_state_alone(seed_kwargs):
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    _run(**seed_kwargs)
    assert np.random.rand() == expected


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_nonzero_seeds_keep_the_runs_of_pycma_seeding(monkeypatch, seed):
    """Seeds 1-4 give the routes that pycma's global seeding gave."""
    curve = _run(seed=seed)

    original = cma.CMAEvolutionStrategy

    def pycma_seeding(x0, sigma0, inopts):
        inopts = {k: v for k, v in inopts.items() if k != "randn"}
        return original(x0, sigma0, inopts=inopts | {"seed": seed})

    monkeypatch.setattr(cma, "CMAEvolutionStrategy", pycma_seeding)
    assert float(jnp.abs(_run(seed=seed) - curve).max()) == 0.0


@pytest.mark.parametrize(
    "seed_kwargs",
    [
        {},
        {"seed": None},
        {"seed": jnp.nan},
        {"seed": np.float32("nan")},
        {"seed": np.array(np.nan)},
        {"seed": jnp.array(jnp.nan)},
        {"seed": jnp.float32(jnp.nan)},
        {"seed": np.longdouble("nan")},
        {"seed": np.array(np.nan, dtype=np.longdouble)},
    ],
    ids=[
        "default",
        "None",
        "nan",
        "np.float32",
        "np 0-d",
        "jnp 0-d",
        "jnp.float32",
        "np.longdouble",
        "np.longdouble 0-d",
    ],
)
def test_unseeded_run_reports_a_seed_that_repeats_it(seed_kwargs):
    curve, info = _optimize(**seed_kwargs)
    again, info_again = _optimize(seed=info["seed"])
    assert info_again["seed"] == info["seed"]
    assert float(jnp.abs(again - curve).max()) == 0.0


def test_unseeded_runs_draw_different_seeds():
    """Two unseeded runs differ (a 2**-32 chance of a clash)."""
    assert _optimize()[1]["seed"] != _optimize()[1]["seed"]


@pytest.mark.parametrize(
    "seed",
    [1.5, -1, 2**32, 2**64, float("inf"), True, np.bool_(False), "1", np.array([3])],
    ids=repr,
)
def test_invalid_seed_is_refused(seed):
    with pytest.raises(ValueError, match="seed must be an integer"):
        _optimize(seed=seed)


def test_integer_like_seeds_are_accepted():
    curve = _run(seed=3)
    for seed in (3.0, np.int64(3), np.float32(3), np.array(3), jnp.array(3)):
        assert float(jnp.abs(_run(seed=seed) - curve).max()) == 0.0


def test_the_seed_is_printed_without_verbose(capsys):
    """pycma's banner no longer shows the seed, so routetools prints it."""
    _, info = _optimize()
    assert f"CMA-ES seed: {info['seed']}" in capsys.readouterr().out


def _penalization(**seed_kwargs) -> list[jnp.ndarray]:
    src, dst = jnp.array([0.0, 0.0]), jnp.array([6.0, 2.0])
    land = Land([0.0, 6.0], [0.0, 2.0], random_seed=1, resolution=10)
    curves, _ = optimize_with_increasing_penalization(
        vectorfield_fourvortices,
        src=src,
        dst=dst,
        land=land,
        travel_stw=1,
        K=6,
        L=32,
        popsize=10,
        sigma0=1,
        maxfevals=200,
        maxiter=3,
        verbose=False,
        **seed_kwargs,
    )
    return curves


@pytest.mark.parametrize("seed", [0, 1])
def test_increasing_penalization_is_reproducible(seed):
    first, second = _penalization(seed=seed), _penalization(seed=seed)
    assert len(first) == len(second)
    for a, b in zip(first, second, strict=True):
        assert float(jnp.abs(a - b).max()) == 0.0


@pytest.mark.parametrize("seed_kwargs", [{}, {"seed": 1}], ids=["default", "seed=1"])
def test_increasing_penalization_leaves_numpy_global_random_state_alone(
    seed_kwargs,
):
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    _penalization(**seed_kwargs)
    assert np.random.rand() == expected


def test_unseeded_increasing_penalization_uses_one_seed_for_every_round(
    monkeypatch,
):
    seeds = []
    original = cmaes_module._cma_evolution_strategy

    def spy(*args, **kwargs):
        seeds.append(kwargs["seed"])
        return original(*args, **kwargs)

    monkeypatch.setattr(cmaes_module, "_cma_evolution_strategy", spy)
    _penalization()
    assert len(seeds) >= 2  # the set-up reaches a second round
    assert isinstance(seeds[0], int)
    assert seeds == [seeds[0]] * len(seeds)


def test_unseeded_increasing_penalization_prints_its_seed(monkeypatch, capsys):
    seeds = []
    original = cmaes_module._cma_evolution_strategy

    def spy(*args, **kwargs):
        seeds.append(kwargs["seed"])
        return original(*args, **kwargs)

    monkeypatch.setattr(cmaes_module, "_cma_evolution_strategy", spy)
    _penalization()  # verbose=False
    assert isinstance(seeds[0], int)
    assert f"CMA-ES seed: {seeds[0]}" in capsys.readouterr().out
