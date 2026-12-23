"""``comp_time`` must be float seconds, with JIT compilation reported apart.

``cmaes.optimize`` and ``fms.optimize_fms`` returned
``int(round(time.time() - start))``: whole seconds, which lose up to half a
second on runs of a few seconds. The time also included JIT compilation,
with no way to tell how much. The first run in a process compiles; so does
every run of the synthetic runner, which clears JAX's caches after each one,
and every FMS call with the built-in cost, which builds new jitted solvers.
They now return the wall time in float seconds as ``comp_time``, the part
JAX spent compiling as ``compile_time``, and the rest as ``run_time``.
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from routetools._timing import CompileTimer, _record_compile_span, _union_length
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


@pytest.mark.parametrize("stop", [{"maxfevals": 0}, {"patience": 0}])
def test_fms_times_a_numpy_curve_that_runs_no_iteration(stop):
    """A NumPy curve stays NumPy when FMS stops before its first iteration."""
    curve = np.asarray(jnp.linspace(SRC, DST, 32))
    _, info = optimize_fms(
        vectorfield_fourvortices, curve=curve, travel_stw=1, verbose=False, **stop
    )
    assert info["niter"] == 0
    assert isinstance(info["comp_time"], float)


def test_union_length_counts_nested_and_overlapping_spans_once():
    spans = [(1.0, 4.0), (2.0, 3.0), (3.5, 5.0), (7.0, 8.0), (-1.0, 0.5)]
    # Clipped to [0, 7.5]: [0, 0.5] + [1, 5] + [7, 7.5]
    assert _union_length(spans, 0.0, 7.5) == pytest.approx(5.0)


def test_timer_stops_when_the_block_raises():
    with pytest.raises(RuntimeError), CompileTimer() as timer:
        jax.jit(lambda x: x * 7.0)(jnp.arange(3.0)).block_until_ready()
        raise RuntimeError("inside the timed block")
    collected = len(timer._spans)
    assert collected > 0
    jax.jit(lambda x: x * 11.0)(jnp.arange(3.0)).block_until_ready()
    assert len(timer._spans) == collected


def test_timer_listens_again_after_its_listener_is_removed():
    CompileTimer().start().stop()
    jax.monitoring.unregister_event_time_span_listener(_record_compile_span)
    with CompileTimer() as timer:
        jax.jit(lambda x: x * 13.0)(jnp.arange(3.0)).block_until_ready()
    assert timer.compile_time > 0.0


def test_timer_stops_collecting_when_stopped():
    timer = CompileTimer().start()
    jax.jit(lambda x: x * 3.0)(jnp.arange(3.0)).block_until_ready()
    timer.stop()
    assert timer.compile_time > 0.0
    collected = len(timer._spans)
    jax.jit(lambda x: x * 5.0)(jnp.arange(3.0)).block_until_ready()
    assert len(timer._spans) == collected


def test_timer_counts_tracing():
    """Tracing counts as compilation, not only XLA's own compile step."""

    def slow_to_trace(x):
        time.sleep(1.0)  # runs only while JAX traces
        return x + 1.0  # XLA compiles this in milliseconds

    with CompileTimer() as timer:
        jax.jit(slow_to_trace)(jnp.arange(3.0)).block_until_ready()
    assert timer.compile_time >= 1.0


def test_fms_times_the_whole_call():
    """FMS's timer spans its iterations, not only its setup."""
    curve = jnp.linspace(SRC, DST, 32)
    start = time.perf_counter()
    _, info = optimize_fms(
        vectorfield_fourvortices,
        curve=curve,
        travel_stw=1,
        maxfevals=50,
        verbose=False,
    )
    wall = time.perf_counter() - start
    # Only returning the result follows the timer; the iterations take most
    # of the call.
    assert info["comp_time"] >= 0.8 * wall
