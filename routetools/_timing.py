"""Run time of the optimizers, with JAX compilation measured apart.

A jitted function compiles on its first call for each array shape, and again
after ``jax.clear_caches()``; a function built anew on each call (as FMS
builds its solvers for the built-in cost) compiles on every call. For a
short optimization the wall time can be mostly compilation.
:class:`CompileTimer` measures the wall time of a block and the part of it
that JAX spent tracing, lowering and compiling, which JAX reports as time
spans through :mod:`jax.monitoring`.
"""

from __future__ import annotations

import contextlib
import threading
import time
import weakref

import jax

# JAX's tracing, lowering and XLA-compilation span events share this prefix
_COMPILE_EVENT_PREFIX = "/jax/core/compile/"

_active_timers: weakref.WeakSet[CompileTimer] = weakref.WeakSet()
_lock = threading.Lock()


def _record_compile_span(
    event: str, start_time: float, end_time: float, **_: str | int
) -> None:
    if event.startswith(_COMPILE_EVENT_PREFIX):
        with _lock:
            timers = list(_active_timers)
        for timer in timers:
            timer._spans.append((start_time, end_time))


def _listen() -> None:
    """Register the span listener exactly once, even if it was removed."""
    with contextlib.suppress(AssertionError, ValueError):  # not registered yet
        jax.monitoring.unregister_event_time_span_listener(_record_compile_span)
    jax.monitoring.register_event_time_span_listener(_record_compile_span)


def _union_length(spans: list[tuple[float, float]], start: float, end: float) -> float:
    """Return the length of the union of ``spans`` within ``[start, end]``."""
    total = 0.0
    covered_until = start
    for span_start, span_end in sorted(spans):
        lo = max(span_start, covered_until)
        hi = min(span_end, end)
        if hi > lo:
            total += hi - lo
            covered_until = hi
    return total


class CompileTimer:
    """Time a block and the part of it that JAX spent compiling.

    Use it as a context manager, or call :meth:`start` and :meth:`stop`. After
    :meth:`stop`, all in float seconds:

    - ``wall_time``: the elapsed time;
    - ``compile_time``: the time JAX spent tracing, lowering and compiling,
      with nested steps counted once;
    - ``run_time``: ``wall_time - compile_time``.

    ``compile_time`` counts only the spans JAX reports, so it is a lower
    bound: other first-call overhead stays in ``run_time``.

    Compilation in other threads during the block counts as well. Used as a
    context manager, the timer stops when the block raises; a timer that is
    never stopped stops collecting when it is garbage-collected.
    """

    wall_time: float
    compile_time: float
    run_time: float

    def start(self) -> CompileTimer:
        """Start the clock and collect JAX's compile spans."""
        self._spans: list[tuple[float, float]] = []
        with _lock:
            _listen()
            self._start = time.time()  # JAX stamps its spans with time.time()
            self._perf_start = time.perf_counter()
            _active_timers.add(self)
        return self

    def stop(self) -> CompileTimer:
        """Stop the clock and compute the times."""
        self.wall_time = time.perf_counter() - self._perf_start
        end = time.time()
        with _lock:
            _active_timers.discard(self)
        compile_time = _union_length(self._spans, self._start, end)
        self.compile_time = min(compile_time, self.wall_time)
        self.run_time = self.wall_time - self.compile_time
        return self

    def __enter__(self) -> CompileTimer:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
