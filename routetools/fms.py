"""Finite-difference route refinement utilities.

This module implements the FMS post-processing stage used after CMA-ES. Given
an initial route, `optimize_fms` repeatedly solves local Euler-Lagrange style
updates for the interior waypoints, applies land and optional hard weather
constraints, and tracks the best route found across iterations. It supports
both the built-in physics cost and custom objective callables, including the
SWOPP3 RISE energy objective forwarded through `costfun` and `costfun_kwargs`.

The file also contains the custom-cost caching helpers introduced for the
SWOPP3 speedup work. Those helpers memoize the travel-time evaluator and solver
stack when the custom objective and forwarded kwargs are hashable, avoiding a
fresh JAX build for every departure while preserving the same numerical update
rule.

New in this workflow is the optional `snapshot_callback` hook on
`optimize_fms`. The callback receives one dictionary per iteration with the
current routes, current costs, best-so-far routes, best-so-far costs, and the
early-stop counters. This makes the refinement loop observable for animation
and debugging, while keeping the normal API and solver behavior unchanged when
the hook is not used.
"""

import inspect
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import typer
from jax import grad, jacfwd, jacrev, jit, vmap

from routetools._timing import CompileTimer
from routetools.cost import cost_function
from routetools.land import Land
from routetools.vectorfield import vectorfield_fourvortices
from routetools.weather import (
    DEFAULT_HS_LIMIT,
    DEFAULT_TWS_LIMIT,
)
from routetools.weather import (
    weather_penalty as _weather_penalty,
)


class FmsCustomCostPositional(Protocol):
    """Custom FMS cost that takes the curve as a positional argument."""

    def __call__(self, curve: jnp.ndarray, /, **kwargs: Any) -> jnp.ndarray:
        """Evaluate a batch of routes."""


class FmsCustomCostKeyword(Protocol):
    """Custom FMS cost that takes the curve as a keyword argument."""

    def __call__(self, *, curve: jnp.ndarray, **kwargs: Any) -> jnp.ndarray:
        """Evaluate a batch of routes."""


type FmsCustomCostFunction = FmsCustomCostPositional | FmsCustomCostKeyword
type FmsCostFunction = Callable[..., jnp.ndarray] | FmsCustomCostFunction
type FmsSnapshot = dict[str, Any]
type FmsSnapshotCallback = Callable[[FmsSnapshot], None]


def clear_fms_caches() -> None:
    """Release cached custom-cost closures and solver builders.

    Custom SWOPP3 evaluators close over the active monthly ERA5 arrays.  A
    long multi-batch experiment must clear these Python-level LRU caches when
    the corresponding weather window is released; ``jax.clear_caches()``
    alone does not drop those closure references.
    """
    _build_custom_evaluate_cost.cache_clear()
    _build_travel_time_custom_solver.cache_clear()
    _build_travel_stw_custom_solver.cache_clear()


def _sorted_costfun_kwargs_items(
    costfun_kwargs: dict[str, Any],
) -> tuple[tuple[str, Any], ...] | None:
    """Return a hashable representation of custom cost kwargs when possible."""
    try:
        return tuple(sorted(costfun_kwargs.items()))
    except TypeError:
        return None


def _make_custom_evaluate_cost(
    user_costfun: FmsCostFunction,
    resolved_costfun_kwargs: dict[str, Any],
    custom_cost_accepts_kwargs: bool,
    custom_cost_accepts_curve_keyword: bool,
    custom_cost_parameter_names: set[str],
    weight_l1: float,
    weight_l2: float,
    spherical_correction: bool,
) -> Callable[..., jnp.ndarray]:
    """Build a custom cost wrapper for FMS (not cached).

    Constructs the internal ``_evaluate_cost`` closure that normalises the
    call to ``user_costfun``: it merges ``costfun_kwargs``, travel context,
    and metric weights into a single ``cost_kwargs`` dict, then filters it to
    the parameters the function actually accepts before dispatching positionally
    or by keyword based on the inspected signature.
    """
    # Take a snapshot so later mutations to the caller's dict do not affect the
    # closure.
    captured_kwargs = dict(resolved_costfun_kwargs)
    accepted_names = set(custom_cost_parameter_names)

    def _evaluate_cost(
        curve_eval: jnp.ndarray,
        *,
        travel_stw_eval: float | None = None,
        travel_time_eval: float | None = None,
        time_offset_eval: float = 0.0,
    ) -> jnp.ndarray:
        cost_kwargs = {
            **captured_kwargs,
            "travel_stw": travel_stw_eval,
            "travel_time": travel_time_eval,
            "weight_l1": weight_l1,
            "weight_l2": weight_l2,
            "spherical_correction": spherical_correction,
            "time_offset": time_offset_eval,
        }
        if not custom_cost_accepts_kwargs:
            cost_kwargs = {
                name: value
                for name, value in cost_kwargs.items()
                if name in accepted_names
            }
        if custom_cost_accepts_curve_keyword:
            return user_costfun(curve=curve_eval, **cost_kwargs)
        return user_costfun(curve_eval, **cost_kwargs)

    return _evaluate_cost


@lru_cache(maxsize=32)
def _build_custom_evaluate_cost(
    user_costfun: FmsCostFunction,
    costfun_kwargs_items: tuple[tuple[str, Any], ...],
    custom_cost_accepts_kwargs: bool,
    custom_cost_accepts_curve_keyword: bool,
    custom_cost_parameter_names: tuple[str, ...],
    weight_l1: float,
    weight_l2: float,
    spherical_correction: bool,
) -> Callable[..., jnp.ndarray]:
    """Build and cache a custom cost wrapper for FMS.

    Accepts only hashable arguments so the result can be memoised via
    lru_cache. Delegates to _make_custom_evaluate_cost for the actual closure
    construction.
    """
    return _make_custom_evaluate_cost(
        user_costfun,
        dict(costfun_kwargs_items),
        custom_cost_accepts_kwargs,
        custom_cost_accepts_curve_keyword,
        set(custom_cost_parameter_names),
        weight_l1,
        weight_l2,
        spherical_correction,
    )


def _resolve_evaluate_cost(
    *,
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None,
    costfun: FmsCostFunction | None,
    costfun_kwargs: dict[str, Any] | None,
    weight_l1: float,
    weight_l2: float,
    spherical_correction: bool,
) -> tuple[
    FmsCostFunction,
    bool,
    tuple[tuple[str, Any], ...] | None,
    Callable[..., jnp.ndarray],
]:
    """Normalize the user-facing cost configuration to ``_evaluate_cost``."""
    user_costfun = cost_function if costfun is None else costfun
    use_builtin_costfun = user_costfun is cost_function
    resolved_costfun_kwargs = {} if costfun_kwargs is None else dict(costfun_kwargs)
    costfun_kwargs_items: tuple[tuple[str, Any], ...] | None = None

    if use_builtin_costfun and resolved_costfun_kwargs:
        raise ValueError("costfun_kwargs requires a custom costfun")

    custom_cost_signature: inspect.Signature | None = None
    custom_cost_accepts_kwargs = False
    custom_cost_accepts_curve_keyword = False
    custom_cost_parameter_names: set[str] = set()
    if not use_builtin_costfun:
        try:
            custom_cost_signature = inspect.signature(user_costfun)
        except (TypeError, ValueError):
            custom_cost_signature = None
        if custom_cost_signature is not None:
            custom_cost_parameter_names = set(custom_cost_signature.parameters)
            custom_cost_accepts_kwargs = any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in custom_cost_signature.parameters.values()
            )
            custom_cost_accepts_curve_keyword = (
                "curve" in custom_cost_parameter_names or custom_cost_accepts_kwargs
            )

    if use_builtin_costfun:

        def _evaluate_cost(
            curve_eval: jnp.ndarray,
            *,
            travel_stw_eval: float | None = None,
            travel_time_eval: float | None = None,
            time_offset_eval: float = 0.0,
        ) -> jnp.ndarray:
            return user_costfun(
                vectorfield=vectorfield,
                curve=curve_eval,
                wavefield=wavefield,
                travel_stw=travel_stw_eval,
                travel_time=travel_time_eval,
                weight_l1=weight_l1,
                weight_l2=weight_l2,
                spherical_correction=spherical_correction,
                time_offset=time_offset_eval,
                **resolved_costfun_kwargs,
            )

        return user_costfun, use_builtin_costfun, costfun_kwargs_items, _evaluate_cost

    costfun_kwargs_items = _sorted_costfun_kwargs_items(resolved_costfun_kwargs)
    custom_cost_parameter_names_tuple = tuple(sorted(custom_cost_parameter_names))

    if costfun_kwargs_items is not None:
        _evaluate_cost = _build_custom_evaluate_cost(
            user_costfun,
            costfun_kwargs_items,
            custom_cost_accepts_kwargs,
            custom_cost_accepts_curve_keyword,
            custom_cost_parameter_names_tuple,
            weight_l1,
            weight_l2,
            spherical_correction,
        )
    else:
        _evaluate_cost = _make_custom_evaluate_cost(
            user_costfun,
            resolved_costfun_kwargs,
            custom_cost_accepts_kwargs,
            custom_cost_accepts_curve_keyword,
            custom_cost_parameter_names,
            weight_l1,
            weight_l2,
            spherical_correction,
        )

    return user_costfun, use_builtin_costfun, costfun_kwargs_items, _evaluate_cost


@lru_cache(maxsize=32)
def _build_travel_time_custom_solver(
    evaluate_cost: Callable[..., jnp.ndarray],
    damping: float,
    h: float,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Build a reusable travel-time FMS solver for cacheable custom costs."""

    def lagrangian(
        q0: jnp.ndarray,
        q1: jnp.ndarray,
        segment_time_offset: float,
    ) -> jnp.ndarray:
        q = jnp.vstack([q0, q1])[None, ...]
        lag = evaluate_cost(
            q,
            travel_time_eval=h,
            time_offset_eval=segment_time_offset,
        )
        return jnp.sum(h * lag)

    d1ld = grad(lagrangian, argnums=0)
    d2ld = grad(lagrangian, argnums=1)
    d11ld = hessian(lagrangian, argnums=0)
    d22ld = hessian(lagrangian, argnums=1)

    @jit  # type: ignore[misc]
    def jacobian(
        qkm1: jnp.ndarray,
        qk: jnp.ndarray,
        qkp1: jnp.ndarray,
        left_time_offset: float,
        right_time_offset: float,
    ) -> jnp.ndarray:
        b = -d2ld(qkm1, qk, left_time_offset) - d1ld(
            qk,
            qkp1,
            right_time_offset,
        )
        a = d22ld(qkm1, qk, left_time_offset) + d11ld(
            qk,
            qkp1,
            right_time_offset,
        )
        q: jnp.ndarray = jnp.linalg.solve(a, b)
        return jnp.nan_to_num(q)

    # Each tree-index is an integer; no need to wrap a single axis in a tuple.
    jac_vectorized = vmap(jacobian, in_axes=(0, 0, 0, 0, 0), out_axes=0)

    @jit  # type: ignore[misc]
    def solve_equation(
        curve: jnp.ndarray,
        segment_time_offsets: jnp.ndarray,
        q_max: jnp.ndarray,
    ) -> jnp.ndarray:
        # .at[].set() always returns a new array; no copy needed beforehand.
        q = jac_vectorized(
            curve[:-2],
            curve[1:-1],
            curve[2:],
            segment_time_offsets[:-1],
            segment_time_offsets[1:],
        )
        dq = (1 - damping) * q
        dq = jnp.clip(dq, -q_max, q_max)
        return curve.at[1:-1].set(dq + curve[1:-1])

    return jit(vmap(solve_equation, in_axes=(0, None, None), out_axes=0))


@lru_cache(maxsize=32)
def _build_travel_stw_custom_solver(
    evaluate_cost: Callable[..., jnp.ndarray],
    damping: float,
    h: float,
    travel_stw: float,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    """Build and cache a speed-through-water FMS solver for custom costs.

    Mirrors _build_travel_time_custom_solver for the STW mode. The Lagrangian
    squares the cost (L2 style) and passes travel_stw instead of travel_time
    to the cost evaluator. Caching avoids a fresh JAX trace for every
    departure that shares the same evaluator, damping, step size, and speed.
    """

    def lagrangian(
        q0: jnp.ndarray,
        q1: jnp.ndarray,
        segment_time_offset: float,
    ) -> jnp.ndarray:
        q = jnp.vstack([q0, q1])[None, ...]
        lag = evaluate_cost(
            q,
            travel_stw_eval=travel_stw,
            time_offset_eval=segment_time_offset,
        )
        return jnp.sum(h * lag**2)

    d1ld = grad(lagrangian, argnums=0)
    d2ld = grad(lagrangian, argnums=1)
    d11ld = hessian(lagrangian, argnums=0)
    d22ld = hessian(lagrangian, argnums=1)

    @jit  # type: ignore[misc]
    def jacobian(
        qkm1: jnp.ndarray,
        qk: jnp.ndarray,
        qkp1: jnp.ndarray,
        left_time_offset: float,
        right_time_offset: float,
    ) -> jnp.ndarray:
        b = -d2ld(qkm1, qk, left_time_offset) - d1ld(
            qk,
            qkp1,
            right_time_offset,
        )
        a = d22ld(qkm1, qk, left_time_offset) + d11ld(
            qk,
            qkp1,
            right_time_offset,
        )
        q: jnp.ndarray = jnp.linalg.solve(a, b)
        return jnp.nan_to_num(q)

    # Each tree-index is an integer; no need to wrap a single axis in a tuple.
    jac_vectorized = vmap(jacobian, in_axes=(0, 0, 0, 0, 0), out_axes=0)

    @jit  # type: ignore[misc]
    def solve_equation(
        curve: jnp.ndarray,
        segment_time_offsets: jnp.ndarray,
        q_max: jnp.ndarray,
    ) -> jnp.ndarray:
        # .at[].set() always returns a new array; no copy needed beforehand.
        q = jac_vectorized(
            curve[:-2],
            curve[1:-1],
            curve[2:],
            segment_time_offsets[:-1],
            segment_time_offsets[1:],
        )
        dq = (1 - damping) * q
        dq = jnp.clip(dq, -q_max, q_max)
        return curve.at[1:-1].set(dq + curve[1:-1])

    return jit(vmap(solve_equation, in_axes=(0, None, None), out_axes=0))


def _build_uncached_solver(
    evaluate_cost: Callable[..., jnp.ndarray],
    *,
    damping: float,
    h: float,
    segment_time_offsets: jnp.ndarray,
    q_max: jnp.ndarray,
    travel_stw: float | None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a non-cached FMS solver shared by both travel modes."""

    def lagrangian(
        q0: jnp.ndarray,
        q1: jnp.ndarray,
        segment_time_offset: float,
    ) -> jnp.ndarray:
        q = jnp.vstack([q0, q1])[None, ...]
        if travel_stw is None:
            lag = evaluate_cost(
                q,
                travel_time_eval=h,
                time_offset_eval=segment_time_offset,
            )
            return jnp.sum(h * lag)

        lag = evaluate_cost(
            q,
            travel_stw_eval=travel_stw,
            time_offset_eval=segment_time_offset,
        )
        return jnp.sum(h * lag**2)

    d1ld = grad(lagrangian, argnums=0)
    d2ld = grad(lagrangian, argnums=1)
    d11ld = hessian(lagrangian, argnums=0)
    d22ld = hessian(lagrangian, argnums=1)

    @jit  # type: ignore[misc]
    def jacobian(
        qkm1: jnp.ndarray,
        qk: jnp.ndarray,
        qkp1: jnp.ndarray,
        left_time_offset: float,
        right_time_offset: float,
    ) -> jnp.ndarray:
        b = -d2ld(qkm1, qk, left_time_offset) - d1ld(
            qk,
            qkp1,
            right_time_offset,
        )
        a = d22ld(qkm1, qk, left_time_offset) + d11ld(
            qk,
            qkp1,
            right_time_offset,
        )
        q: jnp.ndarray = jnp.linalg.solve(a, b)
        return jnp.nan_to_num(q)

    jac_vectorized = vmap(jacobian, in_axes=(0, 0, 0, 0, 0), out_axes=0)

    @jit  # type: ignore[misc]
    def solve_equation(curve: jnp.ndarray) -> jnp.ndarray:
        q = jac_vectorized(
            curve[:-2],
            curve[1:-1],
            curve[2:],
            segment_time_offsets[:-1],
            segment_time_offsets[1:],
        )
        dq = (1 - damping) * q
        dq = jnp.clip(dq, -q_max, q_max)
        return curve.at[1:-1].set(dq + curve[1:-1])

    return vmap(solve_equation, in_axes=0, out_axes=0)


def _weather_violation_mask(
    curve: jnp.ndarray,
    *,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    enforce_weather_limits: bool = False,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = False,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Return a per-route mask for weather-limit violations."""
    if not enforce_weather_limits or (windfield is None and wavefield is None):
        return jnp.zeros(curve.shape[0], dtype=bool)

    return (
        _weather_penalty(
            curve,
            windfield=windfield,
            wavefield=wavefield,
            tws_limit=tws_limit,
            hs_limit=hs_limit,
            penalty=1.0,
            travel_stw=travel_stw,
            travel_time=travel_time,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
        )
        > 0
    )


def _neighbor_mask(mask: jnp.ndarray) -> jnp.ndarray:
    """Expand a per-route boolean mask to immediate neighboring positions."""
    left = jnp.pad(mask[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    right = jnp.pad(mask[:, 1:], ((0, 0), (0, 1)), constant_values=False)
    return mask | left | right


def _rollback_land_increases(
    curve: jnp.ndarray,
    curve_old: jnp.ndarray,
    *,
    land: Land,
) -> jnp.ndarray:
    """Rollback only local changes that increase land-invalid route positions.

    The rollback is intentionally local: it reverts changed waypoints that are
    directly implicated in newly-invalid positions while preserving unrelated
    updates elsewhere on the route. If local rollback cannot restore a route to
    a non-increasing land count, the full route falls back to its previous
    iterate as a final safety check.
    """
    curve_constrained = curve
    land_old = land(curve_old) > 0
    old_counts = jnp.sum(land_old, axis=1)

    for _ in range(curve.shape[1]):
        land_new = land(curve_constrained) > 0
        increased = jnp.sum(land_new, axis=1) > old_counts
        if not bool(jnp.any(increased)):
            return curve_constrained

        changed = jnp.any(curve_constrained != curve_old, axis=-1)
        newly_invalid = (~land_old) & land_new & increased[:, None]
        revert_mask = changed & _neighbor_mask(newly_invalid) & land_new

        needs_fallback_mask = increased & (~jnp.any(revert_mask, axis=1))
        revert_mask = revert_mask | (needs_fallback_mask[:, None] & changed & land_new)

        if not bool(jnp.any(revert_mask)):
            break

        curve_constrained = jnp.where(
            revert_mask[..., None],
            curve_old,
            curve_constrained,
        )

    land_new = land(curve_constrained) > 0
    increased = jnp.sum(land_new, axis=1) > old_counts
    return jnp.where(increased[:, None, None], curve_old, curve_constrained)


def _apply_curve_constraints(
    curve: jnp.ndarray,
    curve_old: jnp.ndarray,
    *,
    land: Land | None = None,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    enforce_weather_limits: bool = False,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    spherical_correction: bool = False,
    time_offset: float = 0.0,
    penalty: float = 0.0,
) -> jnp.ndarray:
    """Reject updates that newly become invalid and keep previous valid states.

    Land updates are reverted point-wise only when a previously valid waypoint
    becomes invalid. Waypoints that were already invalid are allowed to keep
    moving, so FMS can escape an initially invalid route. Weather updates are
    reverted per route only when a previously weather-feasible route becomes
    weather-infeasible. Routes that were already weather-invalid are allowed to
    keep moving, so FMS can escape an initially violating route.
    """
    curve_constrained = curve

    if land is not None and penalty > 0:
        curve_constrained = _rollback_land_increases(
            curve_constrained,
            curve_old,
            land=land,
        )

    # Skip both mask evaluations when weather enforcement is inactive or no
    # field is provided; _weather_violation_mask already returns zeros in that
    # case, but calling it twice per iteration is wasteful.
    if not enforce_weather_limits or (windfield is None and wavefield is None):
        return curve_constrained

    weather_invalid_old = _weather_violation_mask(
        curve_old,
        windfield=windfield,
        wavefield=wavefield,
        enforce_weather_limits=enforce_weather_limits,
        tws_limit=tws_limit,
        hs_limit=hs_limit,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )
    weather_invalid_new = _weather_violation_mask(
        curve_constrained,
        windfield=windfield,
        wavefield=wavefield,
        enforce_weather_limits=enforce_weather_limits,
        tws_limit=tws_limit,
        hs_limit=hs_limit,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
    )
    newly_weather_invalid = (~weather_invalid_old) & weather_invalid_new
    return jnp.where(newly_weather_invalid[:, None, None], curve_old, curve_constrained)


def random_piecewise_curve(
    src: jnp.ndarray,
    dst: jnp.ndarray,
    num_curves: int = 1,
    num_points: int = 200,
    seed: int = 0,
) -> jnp.ndarray:
    """
    Generate random piecewise linear curves between src and dst.

    Parameters
    ----------
    src : jnp.ndarray
        Starting point of the curves.
    dst : jnp.ndarray
        Ending point of the curves.
    num_curves : int
        Number of curves to generate.
    num_points : int
        Total number of waypoints per curve.
    seed : int
        Integer seed for reproducible random curve generation.

    Returns
    -------
    jnp.ndarray
        Generated curves with shape (num_curves, num_points, 2).
    """
    key = jax.random.PRNGKey(seed)
    num_segments = jax.random.randint(key, (num_curves,), minval=2, maxval=5)
    ls_angs = jax.random.uniform(key, (num_curves * 5,), minval=-0.5, maxval=0.5)
    ls_dist = jax.random.uniform(key, (num_curves * 5,), minval=0.1, maxval=0.9)

    curves = []
    for idx_route in range(num_curves):
        x_start, y_start = src
        x_end, y_end = dst
        x_pts: list[jnp.ndarray] = [x_start]
        y_pts: list[jnp.ndarray] = [y_start]
        ls_d: list[jnp.ndarray] = []
        for idx_seg in range(num_segments[idx_route] - 1):
            dx = x_end - x_pts[-1]
            dy = y_end - y_pts[-1]
            ang = jnp.arctan2(dy, dx)
            ang_dev = 0.5 * ls_angs[idx_route * 5 + idx_seg]
            d = jnp.sqrt(dx**2 + dy**2) * ls_dist[idx_route * 5 + idx_seg]
            x_pts.append(x_pts[-1] + d * jnp.cos(ang + ang_dev))
            y_pts.append(y_pts[-1] + d * jnp.sin(ang + ang_dev))
            ls_d.append(d)
        x_pts.append(x_end)
        y_pts.append(y_end)
        ls_d.append(jnp.sqrt((x_end - x_pts[-2]) ** 2 + (y_end - y_pts[-2]) ** 2))
        dist = jnp.array(ls_d).flatten()
        # To ensure the points of the route are equi-distant,
        # the number of points per segment will depend on its distance
        # in relation to the total distance travelled
        num_points_seg = (num_points * dist / dist.sum()).astype(int)
        # Start generating the points
        x = jnp.array([x_start])
        y = jnp.array([y_start])
        for idx_seg in range(num_segments[idx_route]):
            nps: int = int(num_points_seg[idx_seg]) + 1
            x_new = jnp.linspace(x_pts[idx_seg], x_pts[idx_seg + 1], nps).flatten()
            x = jnp.concatenate([x, x_new[1:]])
            y_new = jnp.linspace(y_pts[idx_seg], y_pts[idx_seg + 1], nps).flatten()
            y = jnp.concatenate([y, y_new[1:]])
        # Ensure the total number of points matches num_points
        if len(x) < num_points:
            x = jnp.concatenate([x, jnp.full(num_points - len(x), x_end)])
            y = jnp.concatenate([y, jnp.full(num_points - len(y), y_end)])
        elif len(x) > num_points:
            x = jnp.concatenate([x[: num_points - 1], x_end])
            y = jnp.concatenate([y[: num_points - 1], y_end])
        curves.append(jnp.stack([x, y], axis=-1))

    return jnp.stack(curves)


def hessian(
    f: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray], argnums: int = 0
) -> Any:
    """
    Compute the Hessian of a function.

    Parameters
    ----------
    f : Callable
        Function to differentiate.
    argnums : int, optional
        Argument number to differentiate, by default 0

    Returns
    -------
    Callable
        Hessian of the function.
    """
    return jacfwd(jacrev(f, argnums=argnums), argnums=argnums)


def discrete_action_fixed_time(
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    curve: jnp.ndarray,
    travel_time: float,
    *,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    weight_l1: float = 1.0,
    weight_l2: float = 0.0,
    spherical_correction: bool = False,
    costfun: FmsCostFunction | None = None,
    costfun_kwargs: dict[str, Any] | None = None,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Compute the fixed-time discrete action used by the FMS travel-time solver.

    This assembles the same per-segment quantity used in the travel-time FMS
    update: for each segment, the helper evaluates the configured route cost on
    the two-point segment over a segment duration ``h = travel_time / (L-1)``
    and sums ``h * cost`` across segments.
    """
    if travel_time <= 0:
        raise ValueError("travel_time must be positive")
    if curve.ndim != 2 or curve.shape[-1] != 2:
        raise ValueError("curve must have shape (L, 2)")
    if curve.shape[0] < 2:
        raise ValueError("curve must contain at least two waypoints")

    _, _, _, evaluate_cost = _resolve_evaluate_cost(
        vectorfield=vectorfield,
        wavefield=wavefield,
        costfun=costfun,
        costfun_kwargs=costfun_kwargs,
        weight_l1=weight_l1,
        weight_l2=weight_l2,
        spherical_correction=spherical_correction,
    )

    n_seg = curve.shape[0] - 1
    h = travel_time / n_seg
    segment_time_offsets = time_offset + jnp.arange(n_seg, dtype=curve.dtype) * h

    terms = []
    for idx in range(n_seg):
        q = curve[idx : idx + 2][None, ...]
        lag = evaluate_cost(
            q,
            travel_time_eval=h,
            time_offset_eval=segment_time_offsets[idx],
        )
        terms.append(jnp.sum(h * lag))

    return jnp.sum(jnp.stack(terms))


def discrete_action_fixed_time_hessian(
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    curve: jnp.ndarray,
    travel_time: float,
    *,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    weight_l1: float = 1.0,
    weight_l2: float = 0.0,
    spherical_correction: bool = False,
    costfun: FmsCostFunction | None = None,
    costfun_kwargs: dict[str, Any] | None = None,
    time_offset: float = 0.0,
) -> jnp.ndarray:
    """Return the exact fixed-endpoint Hessian of the FMS fixed-time action.

    The Hessian is taken with respect to the flattened interior waypoint vector
    of a single route with fixed endpoints.
    """
    if curve.ndim != 2 or curve.shape[-1] != 2:
        raise ValueError("curve must have shape (L, 2)")
    if curve.shape[0] < 3:
        raise ValueError("curve must contain at least one interior waypoint")

    src = curve[0]
    dst = curve[-1]
    interior0 = curve[1:-1].reshape(-1)

    def _action_from_interior(interior_flat: jnp.ndarray) -> jnp.ndarray:
        interior = interior_flat.reshape((-1, 2))
        curve_eval = jnp.concatenate([src[None, :], interior, dst[None, :]], axis=0)
        return discrete_action_fixed_time(
            vectorfield,
            curve_eval,
            travel_time,
            wavefield=wavefield,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            spherical_correction=spherical_correction,
            costfun=costfun,
            costfun_kwargs=costfun_kwargs,
            time_offset=time_offset,
        )

    return jax.hessian(_action_from_interior)(interior0)


def optimize_fms(
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    src: jnp.ndarray | None = None,
    dst: jnp.ndarray | None = None,
    curve: jnp.ndarray | None = None,
    land: Land | None = None,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    penalty: float = 1e10,
    num_curves: int = 10,
    num_points: int = 200,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    patience: int = 50,
    damping: float = 0.9,
    maxfevals: int = 5000,
    weight_l1: float = 1.0,
    weight_l2: float = 0.0,
    spherical_correction: bool = False,
    costfun: FmsCostFunction | None = None,
    costfun_kwargs: dict[str, Any] | None = None,
    seed: int = 0,
    verbose: bool = True,
    snapshot_callback: FmsSnapshotCallback | None = None,
    time_offset: float = 0.0,
    enforce_weather_limits: bool = False,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
) -> tuple[jnp.ndarray, dict[str, Any]]:
    """
    Optimize a curve using the FMS algorithm.

    Source:
    https://doi.org/10.1016/j.ifacol.2021.11.097

    Parameters
    ----------
    vectorfield : Callable[[jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]
        Vector field function.
    src : jnp.ndarray | None, optional
        Origin point, by default None
    dst : jnp.ndarray | None, optional
        Destination point, by default None
    curve : jnp.ndarray | None, optional
        Curve to optimize, shape L x 2, by default None.  In longitude and
        latitude it must be continuous across the antimeridian (see
        :func:`routetools._cost.haversine.unwrap_curve_longitudes`).
    land : Land | None, optional
        Land mask used to reject updates that move waypoints onto land.
        By default None.
    windfield : Callable, optional
        Wind field closure used to enforce route weather limits.
    num_curves : int, optional
        Number of curves to optimize, only used when initial curves are not provided,
        by default 10
    num_points : int, optional
        Number of points per curve, only used when initial curves are not provided,
        by default 200
    travel_stw : float | None, optional
        Fixed speed through water, by default None
    travel_time : float | None, optional
        Fixed travel time, by default None
    patience : int, optional
        Number of iterations without improvement before stopping, by default 50
    damping : float, optional
        Damping factor, by default 0.9
    maxfevals : int, optional
        Maximum number of iterations, by default 5000
    weight_l1 : float, optional
        Weight for the L1 norm in the combined cost. Default is 1.0.
    weight_l2 : float, optional
        Weight for the L2 norm in the combined cost. Default is 0.0.
    spherical_correction : bool, optional
        Whether to apply spherical correction, by default False
    costfun : FmsCostFunction | None, optional
        Cost function used by FMS for both motion and best-route tracking.

        Two modes are supported.

        1. ``None`` or ``routetools.cost.cost_function``:
           FMS uses the built-in default cost and injects ``vectorfield``,
           ``wavefield``, travel parameters, weights, and spherical correction.

        2. Custom closure, like CMA-ES ``cost_fn``:
           the closure may capture any required vector, wind, or wave fields
           internally, or they may be supplied via ``costfun_kwargs``.
           FMS forwards the route plus generic travel context,
           namely ``travel_stw``, ``travel_time``, ``weight_l1``,
           ``weight_l2``, ``spherical_correction``, and ``time_offset``.
           The route may be accepted either positionally
           (``costfun(curve, ...)``) or by keyword (``costfun(curve=..., ...)``).
    costfun_kwargs : dict[str, Any] | None, optional
        Extra keyword arguments forwarded to a custom ``costfun`` on every
        evaluation. Ignored when using the built-in default cost.
    seed : int, optional
        Random seed for reproducibility, by default 0
    verbose : bool, optional
        Print optimization progress, by default True
    snapshot_callback : callable, optional
        Called after every FMS iteration with the current routes, their costs,
        and the best-so-far routes/costs. Default is ``None``.
    time_offset : float, optional
        Offset added to segment timestamps before querying time-variant
        fields, by default 0.0
    enforce_weather_limits : bool, optional
        Reject only FMS updates that newly violate the configured weather
        limits. Already-violating routes may keep moving so FMS can escape an
        initially infeasible route. By default False.
    tws_limit : float, optional
        Maximum allowed true wind speed in m/s when weather limits are enforced.
    hs_limit : float, optional
        Maximum allowed significant wave height in m when weather limits are
        enforced.

    Returns
    -------
    tuple[jnp.ndarray, dict[str, Any]]
        Optimized curves with shape num_curves x L x 2, and a dict with their
        ``cost``, the number of iterations ``niter``, ``comp_time``, the wall
        time in seconds, ``compile_time``, the part of it that JAX spent
        tracing and compiling, and ``run_time``, the rest. With the built-in
        cost, FMS builds new jitted solvers on every call, so every such call
        pays compilation; a custom cost reuses them.
    """
    # comp_time is the wall time; compile_time is the part JAX spent compiling
    timer = CompileTimer().start()

    # Initialize solution
    if (src is not None) and (dst is not None):
        curve = random_piecewise_curve(
            src, dst, num_curves=num_curves, num_points=num_points, seed=seed
        )
    elif curve is None:
        raise ValueError("Either src and dst or curve must be provided")
    if curve.ndim == 2:
        # Add an extra dimension
        curve = curve[None, ...]
    elif curve.ndim != 3:
        raise ValueError("Input curve must be 2D (L x 2) or 3D (B x L x 2)")
    assert curve.shape[-1] == 2, "Last dimension must be 2 (X, Y)"

    # Normalize costfun to the internal call signature used by _evaluate_cost.
    user_costfun, use_builtin_costfun, costfun_kwargs_items, _evaluate_cost = (
        _resolve_evaluate_cost(
            vectorfield=vectorfield,
            wavefield=wavefield,
            costfun=costfun,
            costfun_kwargs=costfun_kwargs,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            spherical_correction=spherical_correction,
        )
    )

    # Initialize lagrangians
    if travel_stw is not None:
        # Average distance between points, used as the per-segment time step.
        d = jnp.mean(jnp.linalg.norm(curve[:, 1:] - curve[:, :-1], axis=-1))
        h = float(d / travel_stw)
        # NOTE: segment_time_offsets is derived from the initial route geometry
        # and remains fixed throughout the optimization.  As the route evolves,
        # the actual per-segment travel times change, so the time offsets become
        # approximate.  This is acceptable for weakly time-variant fields but
        # may introduce drift for strongly time-variant fields over many fevals.
        segment_time_offsets = jnp.asarray(
            time_offset + jnp.arange(curve.shape[1] - 1) * h,
            dtype=jnp.float32,
        )

        q_max = jnp.mean(jnp.linalg.norm(curve[:, 1:] - curve[:, :-1], axis=-1))

        if not use_builtin_costfun and costfun_kwargs_items is not None:
            # All arguments are hashable; reuse a previously compiled solver.
            cached_solve_vectorized = _build_travel_stw_custom_solver(
                _evaluate_cost,
                damping,
                h,
                travel_stw,
            )

            def solve_vectorized(curve_eval: jnp.ndarray) -> jnp.ndarray:
                return cached_solve_vectorized(
                    curve_eval,
                    segment_time_offsets,
                    q_max,
                )

        else:
            solve_vectorized = _build_uncached_solver(
                _evaluate_cost,
                damping=damping,
                h=h,
                segment_time_offsets=segment_time_offsets,
                q_max=q_max,
                travel_stw=travel_stw,
            )

    elif travel_time is not None:
        assert travel_time > 0, "Travel time must be positive"
        h = float(travel_time / (curve.shape[1] - 1))
        segment_time_offsets = jnp.asarray(
            time_offset + jnp.arange(curve.shape[1] - 1) * h,
            dtype=jnp.float32,
        )

        q_max = jnp.mean(jnp.linalg.norm(curve[:, 1:] - curve[:, :-1], axis=-1))

        if not use_builtin_costfun and costfun_kwargs_items is not None:
            cached_solve_vectorized = _build_travel_time_custom_solver(
                _evaluate_cost,
                damping,
                h,
            )

            def solve_vectorized(curve_eval: jnp.ndarray) -> jnp.ndarray:
                return cached_solve_vectorized(
                    curve_eval,
                    segment_time_offsets,
                    q_max,
                )
        else:
            solve_vectorized = _build_uncached_solver(
                _evaluate_cost,
                damping=damping,
                h=h,
                segment_time_offsets=segment_time_offsets,
                q_max=q_max,
                travel_stw=None,
            )

    else:
        raise ValueError("Either travel_stw or travel_time must be provided")

    cost_now = _evaluate_cost(
        curve,
        travel_stw_eval=travel_stw,
        travel_time_eval=travel_time,
        time_offset_eval=time_offset,
    )
    cost_best = cost_now.copy()
    curve_best = curve.copy()
    early_stop = jnp.zeros(cost_now.shape)

    # Loop iterations
    idx = 0
    while (idx < maxfevals) & (early_stop < patience).any():
        curve_old = curve.copy()
        curve = solve_vectorized(curve)
        curve = _apply_curve_constraints(
            curve,
            curve_old,
            land=land,
            windfield=windfield,
            wavefield=wavefield,
            enforce_weather_limits=enforce_weather_limits,
            tws_limit=tws_limit,
            hs_limit=hs_limit,
            travel_stw=travel_stw,
            travel_time=travel_time,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
            penalty=penalty,
        )
        cost_now = _evaluate_cost(
            curve,
            travel_stw_eval=travel_stw,
            travel_time_eval=travel_time,
            time_offset_eval=time_offset,
        )

        # Update early stopping counter.
        # Only count stagnation once a feasible (finite-cost) solution exists;
        # while cost_best is still inf the optimizer is still searching.
        has_feasible_best = jnp.isfinite(cost_best)
        early_stop += jnp.where(has_feasible_best & (cost_now >= cost_best), 1, 0)
        early_stop = jnp.where(cost_best > cost_now, 0, early_stop)

        # Store best solution
        improved = cost_now < cost_best
        cost_best = jnp.where(improved, cost_now, cost_best)
        curve_best = jnp.where(improved[:, None, None], curve, curve_best)

        idx += 1
        if snapshot_callback is not None:
            snapshot_callback(
                {
                    "iteration": idx,
                    "curve": curve,
                    "cost": cost_now,
                    "best_curve": curve_best,
                    "best_cost": cost_best,
                    "early_stop": early_stop,
                }
            )
        if verbose and (idx % 500 == 0 or idx == 1):
            print(f"FMS - Iteration {idx}, cost: {cost_now.min():.4f}")

    # Wait for the last updates before timing; a NumPy curve that ran no
    # iteration is still a NumPy array, with nothing to wait for.
    for best in (curve_best, cost_best):
        if isinstance(best, jax.Array):
            best.block_until_ready()
    timer.stop()
    if verbose:
        print("FMS - Number of iterations:", idx)
        print("FMS - Optimization time:", timer.wall_time)
        print("FMS - Fuel cost:", cost_best.min())

    dict_fms = {
        "cost": cost_best.tolist(),
        "niter": idx,
        "comp_time": timer.wall_time,  # seconds, compilation included
        "compile_time": timer.compile_time,  # seconds JAX spent compiling
        "run_time": timer.run_time,  # comp_time - compile_time
    }

    return curve_best, dict_fms


def main(gpu: bool = True, optimize_time: bool = False) -> None:
    """
    Demonstrate usage of the optimization algorithm.

    The vector field is a superposition of four vortices.
    """
    if not gpu:
        jax.config.update("jax_platforms", "cpu")

    # Check if JAX is using the GPU
    print("JAX devices:", jax.devices())

    src = jnp.array([0, 0])
    dst = jnp.array([6, 2])

    curve, _ = optimize_fms(
        vectorfield_fourvortices,
        src=src,
        dst=dst,
        num_curves=50,
        num_points=200,
        travel_stw=None if optimize_time else 1,
        travel_time=10 if optimize_time else None,
        patience=50,
        damping=0.99,
    )

    xmin, xmax = curve[..., 0].min(), curve[..., 0].max()
    ymin, ymax = curve[..., 1].min(), curve[..., 1].max()

    x: jnp.ndarray = jnp.arange(xmin, xmax, 0.5)
    y: jnp.ndarray = jnp.arange(ymin, ymax, 0.5)
    X, Y = jnp.meshgrid(x, y)
    U, V = vectorfield_fourvortices(X, Y, None)

    plt.figure()
    plt.quiver(X, Y, U, V)
    plt.plot(src[0], src[1], "o", color="blue")
    plt.plot(dst[0], dst[1], "o", color="green")
    for idx in range(curve.shape[0]):
        plt.plot(curve[idx, :, 0], curve[idx, :, 1], color="red")
    label = "time" if optimize_time else "speed"
    plt.savefig(f"output/main_fms_{label}.png")
    plt.close()


if __name__ == "__main__":
    typer.run(main)
