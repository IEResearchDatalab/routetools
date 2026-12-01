"""``comp_time`` must be float seconds, with JIT compilation reported apart.

``cmaes.optimize`` and ``fms.optimize_fms`` return
``int(round(time.time() - start))``: whole seconds, which lose up to half a
second on runs of a few seconds. The time also includes JIT compilation,
with no way to tell how much. The first run in a process compiles; so does
every run of the synthetic runner, which clears JAX's caches after each one,
and every FMS call with the built-in cost, which builds new jitted solvers.
"""

import time

import jax
import jax.numpy as jnp
import pytest

from routetools.cmaes import optimize
from routetools.fms import optimize_fms
from routetools.vectorfield import vectorfield_fourvortices

TRACE_DELAY = 0.2  # seconds, paid each time JAX traces the field
SRC, DST = jnp.array([0.0, 0.0]), jnp.array([6.0, 2.0])


def _slow_to_compile_field():
    """A new four-vortices field that is slow only while JAX traces it."""

    def field(x, y, t):
        if isinstance(x, jax.core.Tracer):
            time.sleep(TRACE_DELAY)
        return vectorfield_fourvortices(x, y, t)

    return field


@pytest.fixture(autouse=True)
def _cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # keep pycma's output files out of the repo


def _check(info: dict, wall: float) -> None:
    assert isinstance(info["comp_time"], float)
    assert info["compile_time"] >= TRACE_DELAY
    assert info["comp_time"] <= wall
    assert info["run_time"] == pytest.approx(info["comp_time"] - info["compile_time"])
    assert info["run_time"] > 0.0


@pytest.mark.xfail(strict=True, reason="bug: int comp_time, compilation not reported")
def test_cmaes_reports_compilation_apart():
    start = time.perf_counter()
    _, info = optimize(
        _slow_to_compile_field(),
        src=SRC,
        dst=DST,
        travel_stw=1,
        K=6,
        L=32,
        popsize=10,
        sigma0=1,
        maxfevals=200,
        seed=1,
        verbose=False,
    )
    _check(info, time.perf_counter() - start)


@pytest.mark.xfail(strict=True, reason="bug: int comp_time, compilation not reported")
def test_fms_reports_compilation_apart():
    start = time.perf_counter()
    _, info = optimize_fms(
        _slow_to_compile_field(),
        curve=jnp.linspace(SRC, DST, 32),
        travel_stw=1,
        maxfevals=50,
        verbose=False,
    )
    _check(info, time.perf_counter() - start)
