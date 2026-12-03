"""CMA-ES route optimization utilities.

This module parameterizes vessel routes as Bezier curves and optimizes their
free control points with `pycma`. The main `optimize` entry point converts an
initial straight line or seed curve into control-point space, evaluates each
population as full routes, applies optional land and weather penalties, and
returns the best route in waypoint form together with summary metadata.

The default path minimizes `routetools.cost.cost_function`, but callers may
inject a custom batched `cost_fn` to align CMA-ES with another objective, such
as SWOPP3's RISE energy model. Land intersection penalties, distance-to-land
repulsion, and weather penalties are layered outside the custom objective so
the population loop can be reused across synthetic and real-weather scenarios.

New in this workflow is the optional `snapshot_callback` hook exposed on both
`_cma_evolution_strategy` and `optimize`. When provided, it receives one
dictionary per CMA-ES iteration containing the whole candidate population,
their costs, the generation-best route, and the global-best route so far. This
is intended for controlled visualizations and diagnostics, including the
single-departure SWOPP3 GIF script, without changing the optimizer's default
behavior or return type.
"""

import time
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import cma
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import scipy
import typer
from jax import jit

from routetools.cost import cost_function
from routetools.land import Land
from routetools.vectorfield import vectorfield_fourvortices
from routetools.weather import wave_penalty_smooth as _wave_penalty_smooth
from routetools.weather import weather_penalty as _weather_penalty
from routetools.weather import weather_penalty_smooth as _weather_penalty_smooth
from routetools.weather import wind_penalty_smooth as _wind_penalty_smooth

type CmaesSnapshot = dict[str, Any]
type CmaesSnapshotCallback = Callable[[CmaesSnapshot], None]
type RouteRepair = Callable[[np.ndarray], np.ndarray]


def _repair_curves(curve: jnp.ndarray, route_repair: RouteRepair | None) -> jnp.ndarray:
    """Apply an optional route-repair operator to a curve or a batch."""
    if route_repair is None:
        return curve
    return jnp.asarray(route_repair(np.asarray(curve)), dtype=curve.dtype)


def _compute_l_eval(
    *,
    L: int,
    dt_eval_minutes: float,
    travel_time: float | None,
    num_pieces: int,
) -> int:
    """Return the evaluation waypoint count used for objective quadrature."""
    if dt_eval_minutes <= 0 or travel_time is None:
        return L

    l_eval = int(travel_time * 60 / dt_eval_minutes) + 1
    if num_pieces > 1:
        remainder = (l_eval - 1) % num_pieces
        if remainder != 0:
            l_eval += num_pieces - remainder
    return max(l_eval, 3)


def _apply_route_penalties(
    *,
    cost: jnp.ndarray,
    curve: jnp.ndarray,
    land: Land | None,
    penalty: float,
    land_margin: int,
    land_distance_weight: float,
    land_distance_epsilon: float,
    weather_penalty_weight: float,
    weather_penalty_type: str,
    weather_penalty_sharpness: float,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None,
    tws_limit: float,
    hs_limit: float,
    travel_stw: float | None,
    travel_time: float | None,
    spherical_correction: bool,
    time_offset: float,
    wind_penalty_weight: float,
    wave_penalty_weight: float,
    distance_penalty_weight: float,
) -> jnp.ndarray:
    """Apply land/weather penalties to a batch cost tensor."""
    # Land penalization
    if land is not None and penalty > 0:
        if land_margin > 0 and curve.shape[1] > 2 * land_margin:
            curve_check = curve[:, land_margin:-land_margin, :]
        else:
            curve_check = curve
        land_count = land.penalization(curve_check, penalty=1)
        has_land = land_count > 0
        cost = jnp.where(has_land, penalty + land_count, cost)

    # Smooth distance-to-land penalty via EDT
    if land is not None and land_distance_weight > 0:
        cost += land.distance_penalty(
            curve,
            weight=land_distance_weight,
            epsilon=land_distance_epsilon,
        )

    # Weather constraint penalization
    if weather_penalty_weight > 0 and (windfield is not None or wavefield is not None):
        _wp_fn = (
            _weather_penalty_smooth
            if weather_penalty_type == "smooth"
            else _weather_penalty
        )
        _wp_kwargs: dict[str, Any] = {
            "windfield": windfield,
            "wavefield": wavefield,
            "tws_limit": tws_limit,
            "hs_limit": hs_limit,
            "penalty": weather_penalty_weight,
            "travel_stw": travel_stw,
            "travel_time": travel_time,
            "spherical_correction": spherical_correction,
            "time_offset": time_offset,
        }
        if weather_penalty_type == "smooth":
            _wp_kwargs["sharpness"] = weather_penalty_sharpness
        cost += _wp_fn(curve, **_wp_kwargs)

    # Split smooth wind penalty
    if wind_penalty_weight > 0 and windfield is not None:
        cost += _wind_penalty_smooth(
            curve,
            windfield=windfield,
            tws_limit=tws_limit,
            weight=wind_penalty_weight,
            travel_stw=travel_stw,
            travel_time=travel_time,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
        )

    # Split smooth wave penalty
    if wave_penalty_weight > 0 and wavefield is not None:
        cost += _wave_penalty_smooth(
            curve,
            wavefield=wavefield,
            hs_limit=hs_limit,
            weight=wave_penalty_weight,
            travel_stw=travel_stw,
            travel_time=travel_time,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
        )

    # EDT distance-to-land penalty
    if distance_penalty_weight > 0 and land is not None:
        cost += land.distance_penalty(curve, weight=distance_penalty_weight)

    return cost


def _output_land_penalty(
    cost: jnp.ndarray,
    curve: jnp.ndarray,
    land: Land,
    penalty: float,
    land_margin: int,
) -> jnp.ndarray:
    """Land-penalize candidates whose output-resolution route crosses land.

    This catches routes whose evaluation-resolution route does not.
    """
    if land_margin > 0 and curve.shape[1] > 2 * land_margin:
        curve = curve[:, land_margin:-land_margin, :]
    land_count = land.penalization(curve, penalty=1)
    return jnp.where(land_count > 0, jnp.maximum(cost, penalty + land_count), cost)


def _evaluate_curve_batch(
    *,
    curve: jnp.ndarray,
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    cost_fn: Callable[[jnp.ndarray], jnp.ndarray] | None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None,
    travel_stw: float | None,
    travel_time: float | None,
    weight_l1: float,
    weight_l2: float,
    spherical_correction: bool,
    time_offset: float,
    land: Land | None,
    penalty: float,
    land_margin: int,
    land_distance_weight: float,
    land_distance_epsilon: float,
    weather_penalty_weight: float,
    weather_penalty_type: str,
    weather_penalty_sharpness: float,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None,
    tws_limit: float,
    hs_limit: float,
    wind_penalty_weight: float,
    wave_penalty_weight: float,
    distance_penalty_weight: float,
) -> jnp.ndarray:
    """Evaluate objective and penalties for a batch of candidate routes."""
    if cost_fn is not None:
        base_cost = cost_fn(curve)
    else:
        base_cost = cost_function(
            vectorfield=vectorfield,
            curve=curve,
            wavefield=wavefield,
            travel_stw=travel_stw,
            travel_time=travel_time,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
        )

    return _apply_route_penalties(
        cost=base_cost,
        curve=curve,
        land=land,
        penalty=penalty,
        land_margin=land_margin,
        land_distance_weight=land_distance_weight,
        land_distance_epsilon=land_distance_epsilon,
        weather_penalty_weight=weather_penalty_weight,
        weather_penalty_type=weather_penalty_type,
        weather_penalty_sharpness=weather_penalty_sharpness,
        windfield=windfield,
        wavefield=wavefield,
        tws_limit=tws_limit,
        hs_limit=hs_limit,
        travel_stw=travel_stw,
        travel_time=travel_time,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
        wind_penalty_weight=wind_penalty_weight,
        wave_penalty_weight=wave_penalty_weight,
        distance_penalty_weight=distance_penalty_weight,
    )


@jit  # type: ignore[misc]
def batch_bezier(t: jnp.ndarray, control: jnp.ndarray) -> jnp.ndarray:
    """
    Evaluate a batch of Bézier curves (using de Casteljau's algorithm).

    Parameters
    ----------
    t : jnp.ndarray
        Evaluation points (vector of shape K), all between 0 and 1
    control : jnp.ndarray
        Batched matrix of control points, with shape B x P x N

    Returns
    -------
    jnp.ndarray
        Batch of curves (matrix of shape B x K x N)
    """
    control = jnp.tile(control[:, :, None, :], [1, 1, len(t), 1])
    while control.shape[1] > 1:
        control = (1 - t[None, None, :, None]) * control[:, :-1, :, :] + t[
            None, None, :, None
        ] * control[:, 1:, :, :]
    return control[:, 0, ...]


@partial(jit, static_argnums=(3, 4, 5))
def control_to_curve(
    control: jnp.ndarray,
    src: jnp.ndarray,
    dst: jnp.ndarray,
    L: int = 64,
    num_pieces: int = 1,
    force_L_multiple_of_num_pieces: bool = False,
) -> jnp.ndarray:
    """
    Convert a batch of free parameters into a batch of Bézier curves.

    Parameters
    ----------
    control : jnp.ndarray
        A B x 2K matrix, or a 2K vector.
        The first K columns are the x positions of the Bézier
        control points, and the last K are the y positions
    L : int, optional
        Number of points evaluated in each Bézier curve, by default 64
    num_pieces : int, optional
        Number of Bézier curves, by default 1
    force_L_multiple_of_num_pieces : bool, optional
        If True, ensures that L-1 is divisible by num_pieces. Raises ValueError if not.
        Default is False.

    Returns
    -------
    jnp.ndarray
        A B x L x 2 matrix with the batch of Bézier curves,
        or a L x 2 matrix if control is 1D.
    """
    # If control is 1D, add a batch dimension
    if control.ndim == 1:
        control = control[jnp.newaxis, :]
        one_dim = True
    else:
        one_dim = False
    # Reshape the control points
    control = control.reshape(control.shape[0], -1, 2)

    # Add the fixed endpoints
    first_point = jnp.broadcast_to(src, (control.shape[0], 1, 2))
    last_point = jnp.broadcast_to(dst, (control.shape[0], 1, 2))
    control = jnp.hstack([first_point, control, last_point])

    # Initialize the result
    result: jnp.ndarray
    if num_pieces > 1:
        # Ensure that the number of control points is divisible by the number of pieces
        control_per_piece = (control.shape[1] - 1) / num_pieces
        if control_per_piece < 2:
            raise ValueError(
                "The number of control points - 1 must be at least 3 per piece. "
                f"Got {control.shape[1]} control points and {num_pieces} pieces."
            )
        elif int(control_per_piece) != control_per_piece:
            control_rec = int(control_per_piece) * num_pieces + 1
            raise ValueError(
                "The number of control points must be divisible by num_pieces. "
                f"Got {control.shape[1]} control points and {num_pieces} pieces."
                f"Consider using {control_rec} control points."
            )
        else:
            control_per_piece = int(control_per_piece)
        # Ensure the number of waypoints is divisible by the number of pieces
        waypoints_per_piece = (L - 1) / num_pieces
        if int(waypoints_per_piece) != waypoints_per_piece:
            L_rec = int(waypoints_per_piece) * num_pieces + 1
            if force_L_multiple_of_num_pieces:
                waypoints_per_piece = L_rec
            else:
                raise ValueError(
                    "The number of waypoints - 1 must be divisible by num_pieces. "
                    f"Got {L} waypoints and {num_pieces} pieces. "
                    f"Consider using {L_rec} waypoints."
                )
        else:
            waypoints_per_piece = int(waypoints_per_piece) + 1

        # Split the control points into pieces
        ls_pieces: list[jnp.ndarray] = []
        for i in range(num_pieces):
            start = i * control_per_piece
            end = (i + 1) * control_per_piece + 1
            piece: jnp.ndarray = batch_bezier(
                t=jnp.linspace(0, 1, waypoints_per_piece),
                control=control[:, start:end, :],
            )[:, :-1]
            # The last point of each piece is omitted to avoid duplicates
            ls_pieces.append(piece)
        # Concatenate the pieces into a single curve
        result = jnp.hstack(ls_pieces)
        # Add the destination (last) point (was omitted in the loop)
        result = jnp.hstack([result, last_point])
    else:
        result = batch_bezier(t=jnp.linspace(0, 1, L), control=control)

    if one_dim:
        return result[0]
    else:
        return result


def _single_piece_to_control(curve: jnp.ndarray, K: int = 6) -> jnp.ndarray:
    """Fit Bézier control points from a sampled piece.

    Returns an array of control points with shape (2K-4), compatible with CMA-ES.
    The start and end control points are not included in the output,
    but are taken into account for the total K.

    Parameters
    ----------
    curve : jnp.ndarray
        The sampled curve, with shape (L, 2)
    K : int, optional
        Number of free Bézier control points, accounting for source and destination
        that will not be included in the output. By default 6

    Returns
    -------
    jnp.ndarray
        The fitted control points, with shape (2K-4)
    """
    if curve.ndim != 2 or curve.shape[1] != 2:
        raise ValueError("curve must be shape (L,2)")

    x = curve[:, 0]
    y = curve[:, 1]
    # parameterization: uniform t in [0,1]
    L = curve.shape[0]
    t = jnp.linspace(0.0, 1.0, L)

    # Convert timestamps to [0, 1] if needed
    if (t[0] != 0) or (t[-1] != 1):
        t = (t - t[0]) / (t[-1] - t[0])

    rhs = jnp.column_stack([x, y])

    # Subtract the contribution of the endpoints
    degree = K - 1

    assert (
        degree >= 1
    ), "The number of control points K must be at least 2 to match endpoints."
    A = jnp.zeros([len(x), degree - 1])
    for d in range(1, degree):
        A = A.at[:, d - 1].set(
            scipy.special.comb(degree, d) * (1 - t) ** (degree - d) * t**d
        )
    rhs = rhs.at[:, 0].set(rhs[:, 0] - ((1 - t) ** degree * x[0] + t**degree * x[-1]))
    rhs = rhs.at[:, 1].set(rhs[:, 1] - ((1 - t) ** degree * y[0] + t**degree * y[-1]))
    control = jnp.linalg.lstsq(A, rhs, rcond=None)[0]
    control = jnp.vstack(
        [jnp.column_stack([x[0], y[0]]), control, jnp.column_stack([x[-1], y[-1]])]
    )

    # Take the interior control points only
    # Return as a flattened array for compatibility with CMA-ES (x0)
    return control[1:-1].flatten()


def curve_to_control(
    curve: jnp.ndarray, K: int = 6, num_pieces: int = 1
) -> jnp.ndarray:
    """Fit Bézier control points from a sampled curve.

    Returns an array of control points with shape (2K), compatible with CMA-ES.

    Parameters
    ----------
    curve : jnp.ndarray
        The sampled curve, with shape (L, 2)
    K : int, optional
        Number of free Bézier control points, accounting for source and destination
        that will not be included in the output. By default 6

    Returns
    -------
    jnp.ndarray
        The fitted control points, with shape (2K-4)
    """
    if num_pieces == 1:
        return _single_piece_to_control(curve, K=K)
    else:
        # Ensure that the number of control points is divisible by the number of pieces
        control_per_piece = (K - 1) / num_pieces
        if control_per_piece < 2:
            raise ValueError(
                "The number of control points - 1 must be at least 3 per piece. "
                f"Got {K} control points and {num_pieces} pieces."
            )
        elif int(control_per_piece) != control_per_piece:
            control_rec = int(control_per_piece) * num_pieces + 1
            raise ValueError(
                "The number of control points must be divisible by num_pieces. "
                f"Got {K} control points and {num_pieces} pieces."
                f"Consider using {control_rec} control points."
            )
        else:
            control_per_piece = int(control_per_piece) + 1
        # Distribute the number of waypoints per piece (may be uneven)
        L = curve.shape[0]
        waypoints_per_piece = L // num_pieces
        remainder = L % num_pieces
        # Fit each piece separately
        ls_control: list[jnp.ndarray] = []
        start_idx = 0
        for i in range(num_pieces):
            end_idx = start_idx + waypoints_per_piece
            if i < remainder:
                end_idx += 1
            piece = curve[start_idx:end_idx, :]
            control_piece = _single_piece_to_control(piece, K=control_per_piece + 2)
            # Reshape to (control_per_piece, 2)
            control_piece = control_piece.reshape(-1, 2)
            # Keep the first control point. But not the last (will be repeated)
            # unless it is the final piece
            if i < num_pieces - 1:
                control_piece = control_piece[:-1, :]
            ls_control.append(control_piece)
            start_idx = end_idx
        # Concatenate the control points from all pieces and flatten
        control = jnp.vstack(ls_control)
        return control[1:-1].flatten()


def _cma_evolution_strategy(
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    src: jnp.ndarray,
    dst: jnp.ndarray,
    x0: jnp.ndarray,
    land: Land | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    penalty: float = 1e10,
    land_distance_weight: float = 0.0,
    land_distance_epsilon: float = 1.0,
    wind_penalty_weight: float = 0.0,
    wave_penalty_weight: float = 0.0,
    distance_penalty_weight: float = 0.0,
    weather_penalty_weight: float = 0.0,
    weather_penalty_type: str = "hard",
    weather_penalty_sharpness: float = 5.0,
    tws_limit: float = 20.0,
    hs_limit: float = 7.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    L: int = 64,
    force_L_multiple_of_num_pieces: bool = True,
    num_pieces: int = 1,
    popsize: int = 200,
    sigma0: float = 1,
    tolfun: float = 1e-4,
    damping: float = 1,
    maxfevals: int = 25000,
    seed: float = jnp.nan,
    weight_l1: float = 1.0,
    weight_l2: float = 0.0,
    keep_top: float = 0.0,
    spherical_correction: bool = False,
    time_offset: float = 0.0,
    cost_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    land_margin: int = 0,
    dt_eval_minutes: float = 0.0,
    verbose: bool = True,
    bounds: list[list[float]] | None = None,
    snapshot_callback: CmaesSnapshotCallback | None = None,
    route_repair: RouteRepair | None = None,
    check_output_land: bool = False,
    islands: int = 1,
    migration_interval: int = 0,
    **kwargs: dict[str, Any],
) -> cma.CMAEvolutionStrategy:
    curve: jnp.ndarray

    # Compute L_eval: evaluation waypoints for accurate energy quadrature.
    L_eval = _compute_l_eval(
        L=L,
        dt_eval_minutes=dt_eval_minutes,
        travel_time=travel_time,
        num_pieces=num_pieces,
    )

    # Initialize the optimizer
    inopts: dict[str, Any] = {
        "popsize": popsize,
        "tolfun": tolfun,
        "maxfevals": maxfevals,
        "seed": seed,
        "CSA_dampfac": damping,  # v positive multiplier for step-size damping
    }
    if bounds is not None:
        inopts["bounds"] = bounds
    inopts |= kwargs
    # Island model: independent CMA-ES instances, each with its own seed,
    # scored together in one batch.  Every ``migration_interval``
    # generations each island receives its ring neighbour's best solution
    # through pycma's ``inject``.  ``islands=1`` is the plain CMA-ES loop.
    if islands > 1 and (keep_top > 0 or snapshot_callback is not None):
        raise ValueError("islands > 1 does not support keep_top or snapshots")
    es_list = []
    for i in range(islands):
        opts = dict(inopts)
        if islands > 1 and not jnp.isnan(seed):
            opts["seed"] = int(seed) + 7919 * i
        es_list.append(cma.CMAEvolutionStrategy(x0, sigma0, inopts=opts))
    es = es_list[0]
    batch = popsize * islands
    generation = 0
    # Check if the land penalization is consistent
    if land is not None:
        assert penalty is not None, "penalty must be a number"

    # Turn the percentage into a number
    num_top = int(keep_top * popsize)
    # Initialize storage for the top solutions (at L_eval resolution)
    top_curves: jnp.ndarray = jnp.zeros((num_top, L_eval, 2))
    top_costs: jnp.ndarray = jnp.full((num_top,), jnp.inf)

    # Optimization loop
    while not all(e.stop() for e in es_list):
        active = [e for e in es_list if not e.stop()]
        X_parts = [e.ask() for e in active]  # sample candidate solutions
        X = [x for part in X_parts for x in part]
        n_real = len(X)
        if islands > 1:
            # Keep the batch shape fixed as islands stop (avoids re-JIT).
            X = X + [X[0]] * (batch - n_real)

        # Transform controls into curves at L_eval resolution for
        # accurate energy quadrature (Δt₂).
        curve = control_to_curve(
            jnp.array(X),
            src,
            dst,
            L=L_eval,
            num_pieces=num_pieces,
            force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
        )
        # Baldwinian repair: score the repaired route, keep X unchanged.
        curve = _repair_curves(curve, route_repair)

        cost = _evaluate_curve_batch(
            curve=curve,
            vectorfield=vectorfield,
            cost_fn=cost_fn,
            wavefield=wavefield,
            travel_stw=travel_stw,
            travel_time=travel_time,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
            land=land,
            penalty=penalty,
            land_margin=land_margin,
            land_distance_weight=land_distance_weight,
            land_distance_epsilon=land_distance_epsilon,
            weather_penalty_weight=weather_penalty_weight,
            weather_penalty_type=weather_penalty_type,
            weather_penalty_sharpness=weather_penalty_sharpness,
            windfield=windfield,
            tws_limit=tws_limit,
            hs_limit=hs_limit,
            wind_penalty_weight=wind_penalty_weight,
            wave_penalty_weight=wave_penalty_weight,
            distance_penalty_weight=distance_penalty_weight,
        )
        if check_output_land and land is not None and penalty > 0 and L_eval != L:
            # The returned route has only L waypoints; its straight segments
            # can cut corners the L_eval route goes round.
            curve_out = _repair_curves(
                control_to_curve(
                    jnp.array(X),
                    src,
                    dst,
                    L=L,
                    num_pieces=num_pieces,
                    force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
                ),
                route_repair,
            )
            cost = _output_land_penalty(cost, curve_out, land, penalty, land_margin)

        # Replace the worst solutions with the best found so far
        if keep_top > 0 and es.countiter > 1:
            num_replace = min(num_top, len(X))
            idx_sorted = jnp.argsort(cost)
            # Indices of the worst solutions in the current batch
            idx_worst = idx_sorted[-num_replace:]
            # Replace them with the top solutions found so far
            # only if they are better
            for i in range(num_replace):
                if top_costs[i] < cost[idx_worst[i]]:
                    cost = cost.at[idx_worst[i]].set(top_costs[i])
                    curve = curve.at[idx_worst[i], ...].set(top_curves[i, ...])

        X, cost, curve = X[:n_real], cost[:n_real], curve[:n_real]
        generation_best_index = int(jnp.argmin(cost))
        generation_best_curve = curve[generation_best_index]
        generation_best_cost = float(cost[generation_best_index])

        start = 0
        for e, part in zip(active, X_parts, strict=True):
            e.tell(part, cost[start : start + len(part)].tolist())  # update
            start += len(part)
        generation += 1
        migrate = migration_interval > 0 and len(active) > 1
        if migrate and generation % migration_interval == 0:
            bests = [e.best.x for e in active]
            for i, e in enumerate(active):
                e.inject([bests[i - 1]])
        es = min(es_list, key=lambda e: e.best.f)
        if verbose:
            es.disp()

        if snapshot_callback is not None:
            best_curve = _repair_curves(
                control_to_curve(
                    jnp.asarray(es.best.x),
                    src,
                    dst,
                    L=L,
                    num_pieces=num_pieces,
                    force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
                ),
                route_repair,
            )
            snapshot_callback(
                {
                    "iteration": es.countiter,
                    "population_curves": curve,
                    "population_costs": cost,
                    "generation_best_index": generation_best_index,
                    "generation_best_curve": generation_best_curve,
                    "generation_best_cost": generation_best_cost,
                    "best_curve": best_curve,
                    "best_cost": float(es.best.f),
                }
            )

        # Save the top solutions (use cost as fitness)
        if keep_top > 0:
            idx_sorted = jnp.argsort(cost)
            top_curves = curve[idx_sorted[:num_top], ...]
            top_costs = cost[idx_sorted[:num_top]]

    return es


def optimize(
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    src: jnp.ndarray,
    dst: jnp.ndarray,
    curve0: jnp.ndarray | None = None,
    land: Land | None = None,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    penalty: float = 1e10,
    land_distance_weight: float = 0.0,
    land_distance_epsilon: float = 1.0,
    wind_penalty_weight: float = 0.0,
    wave_penalty_weight: float = 0.0,
    distance_penalty_weight: float = 0.0,
    weather_penalty_weight: float = 0.0,
    weather_penalty_type: str = "hard",
    weather_penalty_sharpness: float = 5.0,
    tws_limit: float = 20.0,
    hs_limit: float = 7.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    K: int = 6,
    L: int = 64,
    num_pieces: int = 1,
    force_L_multiple_of_num_pieces: bool = False,
    popsize: int = 200,
    sigma0: float = 1,
    tolfun: float = 1e-4,
    damping: float = 1,
    maxfevals: int = 25000,
    weight_l1: float = 1.0,
    weight_l2: float = 0.0,
    keep_top: float = 0.0,
    spherical_correction: bool = False,
    seed: float = jnp.nan,
    time_offset: float = 0.0,
    cost_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    land_margin: int = 0,
    dt_eval_minutes: float = 0.0,
    verbose: bool = True,
    bounds: list[list[float]] | None = None,
    snapshot_callback: CmaesSnapshotCallback | None = None,
    route_repair: RouteRepair | None = None,
    lat_sigma_scale: float = 1.0,
    check_output_land: bool = False,
    islands: int = 1,
    migration_interval: int = 0,
) -> tuple[jnp.ndarray, dict[str, Any]]:
    """
    Solve the vessel routing problem for a given vector field.

    Two modes are supported:
        - Fixed speed-through-water. Optimize the vessel heading
        - Fixed total travel time. Optimize heading and speed-through-water

    Algorithm: parameterize the space of solutions with a Bézier curve,
    and optimize the control points using the CMA-ES optimization method.

    Parameters
    ----------
    vectorfield : callable
        A function that returns the horizontal and vertical components of the vector
    src : jnp.ndarray
        Source point (2D)
    dst : jnp.ndarray
        Destination point (2D)
    curve0 : jnp.ndarray | None, optional
        Initial curve to start the optimization from, with shape (L,2).
        If None, a straight line is used, by default None
    land : callable, optional
        A function that checks if points on a curve are on land, by default None
    wavefield : callable, optional
        A function that returns the height and direction of the wave field,
        by default None
    penalty : float, optional
        Large penalty applied to routes that intersect land (death-penalty
        scheme), by default 1e10
    land_distance_weight : float, optional
        Weight for the smooth distance-to-land penalty via EDT.
        Set to 0 (default) to disable.
    land_distance_epsilon : float, optional
        Regularisation constant for the EDT penalty (default 1.0).
    weather_penalty_weight : float, optional
        Penalty weight for weather constraint violations (TWS, Hs).
        Set to 0 (default) to disable weather penalties.
    wind_penalty_weight : float, optional
        Smooth wind penalty weight (TWS squared ramp). Set to 0 (default)
        to disable.
    wave_penalty_weight : float, optional
        Smooth wave penalty weight (Hs squared ramp). Set to 0 (default)
        to disable.
    distance_penalty_weight : float, optional
        EDT-based distance-to-land penalty weight. Set to 0 (default)
        to disable.
    weather_penalty_type : str, optional
        ``"hard"`` (step function, default) or ``"smooth"`` (squared-ReLU
        ramp from :func:`weather_penalty_smooth`).
    tws_limit : float, optional
        Maximum allowed true wind speed in m/s, by default 20.0
    hs_limit : float, optional
        Maximum allowed significant wave height in m, by default 7.0
    travel_stw : float, optional
        The boat will have this fixed speed through water (STW).
        If set, then `travel_time` must be None. By default None
    travel_time : float, optional
        The boat can regulate its STW but must complete the path in exactly this time.
        If set, then `travel_stw` must be None
    K : int, optional
        Number of free Bézier control points. By default 6
    L : int, optional
        Number of output waypoints in the final curve (Δt₁). By default 64
    dt_eval_minutes : float, optional
        Evaluation grid spacing in minutes (Δt₂). When positive and
        ``travel_time`` is set, the optimizer evaluates Bézier curves at
        a finer resolution than the output ``L`` for more accurate energy
        quadrature. Set to 0 (default) to use ``L`` for both evaluation
        and output (Δt₁ == Δt₂).
    force_L_multiple_of_num_pieces : bool, optional
        If True, ensures that L-1 is divisible by num_pieces. Raises ValueError if not.
        By default False
    popsize : int, optional
        Population size for the CMA-ES optimizer. By default 200
    sigma0 : float, optional
        Initial standard deviation to sample new solutions. By default 1
    tolfun : float, optional
        Tolerance for the optimizer. By default 1e-4
    damping : float, optional
        Damping factor for the optimizer. By default 1
    maxfevals : int, optional
        Maximum number of function evaluations. By default 25000
    weight_l1 : float, optional
        Weight for the L1 norm in the combined cost. Default is 1.0.
    weight_l2 : float, optional
        Weight for the L2 norm in the combined cost. Default is 0.0.
    keep_top : float, optional
        Percentage of top solutions to keep across generations (between 0 and 1).
        By default 0.0
    seed : int, optional
        Random seed for reproducibility. By default jnp.nan
    verbose : bool, optional
        By default True
    bounds : list[list[float]] | None, optional
        Per-dimension ``[lower, upper]`` bounds for CMA-ES control-point
        parameters.  Each list has length ``2*(K-2)``.  ``None`` disables
        bounds (default).
    islands : int, optional
        Number of independent CMA-ES populations (island model), each with
        ``popsize`` and ``maxfevals``, scored together in one batch; the best
        island's result is returned.  Default 1 (plain CMA-ES).
    migration_interval : int, optional
        Every this many generations, each island receives the best solution
        of its ring neighbour (pycma ``inject``).  0 disables migration.
    check_output_land : bool, optional
        Also apply the land penalty to each candidate's route at the output
        resolution ``L`` (when it differs from the evaluation resolution), so
        the returned route cannot cut a corner across land.  Default False.
    lat_sigma_scale : float, optional
        Multiplier on the initial sampling step of the latitude coordinate
        of every control point (longitude keeps ``sigma0``), via pycma's
        ``CMA_stds``.  Values > 1 explore wider in latitude.  Default 1.0.
    route_repair : callable, optional
        Maps a batch of routes ``(W, L, 2)`` (numpy) to repaired routes of
        the same shape, e.g. :class:`routetools.coast_repair.CoastRepair`.
        Candidates are scored on the repaired route while CMA-ES keeps the
        unrepaired control points; the returned curve is repaired too.
        Default is ``None`` (no repair).
    snapshot_callback : callable, optional
        Called after every CMA-ES iteration with the current population,
        per-candidate costs, the generation-best route, and the global-best
        route so far. Default is ``None``.

    Returns
    -------
    tuple[jnp.ndarray, float]
        The optimized curve (shape L x 2), and the fuel cost
    """
    if curve0 is None:
        # Initial solution as a straight line
        x0 = jnp.linspace(src, dst, K - 2).flatten()
    else:
        # Validate src and dst match endpoints of curve0
        if not jnp.allclose(curve0[0, :], src):
            raise ValueError(
                "The starting point of curve0 does not match src. "
                f"curve0[0,:]={curve0[0, :]}, src={src}"
            )
        if not jnp.allclose(curve0[-1, :], dst):
            raise ValueError(
                "The ending point of curve0 does not match dst. "
                f"curve0[-1,:]={curve0[-1, :]}, dst={dst}"
            )
        # Validate the given curve does not cross land if a land function is provided
        if land is not None and land(curve0).any():
            warnings.warn(
                "[WARNING] The provided initial curve0 crosses land.",
                category=UserWarning,
                stacklevel=2,
            )
        # Initial solution from provided curve
        x0 = curve_to_control(curve0, K=K, num_pieces=num_pieces)
        # Validate that, after conversion, it still does not cross land
        if land is not None:
            curve_check = control_to_curve(
                x0,
                src,
                dst,
                L=L,
                num_pieces=num_pieces,
                force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
            )
            is_land = land(curve_check)
            if is_land.any():
                ls_idx = jnp.where(is_land)[0].tolist()
                warnings.warn(
                    "[WARNING] The provided initial curve0 crosses land "
                    "after conversion to control points. "
                    f"Indices on land (out of {is_land.size}): {ls_idx}",
                    category=UserWarning,
                    stacklevel=2,
                )

    # Initial standard deviation to sample new solutions
    # One sigma is half the distance between src and dst
    sigma0 = float(jnp.linalg.norm(dst - src) * sigma0 / 2)

    time_start = time.time()
    es = _cma_evolution_strategy(
        vectorfield=vectorfield,
        src=src,
        dst=dst,
        x0=x0,
        land=land,
        wavefield=wavefield,
        windfield=windfield,
        penalty=penalty,
        land_distance_weight=land_distance_weight,
        land_distance_epsilon=land_distance_epsilon,
        weather_penalty_weight=weather_penalty_weight,
        wind_penalty_weight=wind_penalty_weight,
        wave_penalty_weight=wave_penalty_weight,
        distance_penalty_weight=distance_penalty_weight,
        weather_penalty_type=weather_penalty_type,
        weather_penalty_sharpness=weather_penalty_sharpness,
        tws_limit=tws_limit,
        hs_limit=hs_limit,
        travel_stw=travel_stw,
        travel_time=travel_time,
        L=L,
        force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
        num_pieces=num_pieces,
        popsize=popsize,
        sigma0=sigma0,
        tolfun=tolfun,
        damping=damping,
        maxfevals=maxfevals,
        weight_l1=weight_l1,
        weight_l2=weight_l2,
        seed=seed,
        keep_top=keep_top,
        spherical_correction=spherical_correction,
        time_offset=time_offset,
        cost_fn=cost_fn,
        land_margin=land_margin,
        dt_eval_minutes=dt_eval_minutes,
        verbose=verbose,
        bounds=bounds,
        snapshot_callback=snapshot_callback,
        route_repair=route_repair,
        check_output_land=check_output_land,
        islands=islands,
        migration_interval=migration_interval,
        **(
            {"CMA_stds": [1.0, float(lat_sigma_scale)] * (len(x0) // 2)}
            if lat_sigma_scale != 1.0
            else {}
        ),
    )
    time_end = time.time()
    if verbose:
        print("Optimization time:", time_end - time_start)
        print("Fuel cost:", es.best.f)

    curve_best = _repair_curves(
        control_to_curve(
            jnp.asarray(es.best.x),
            src,
            dst,
            L=L,  # output resolution (Δt₁)
            num_pieces=num_pieces,
            force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
        ),
        route_repair,
    )
    cost_best: float = es.best.f

    # Compute L_eval for fair comparison with curve0.
    L_eval = _compute_l_eval(
        L=L,
        dt_eval_minutes=dt_eval_minutes,
        travel_time=travel_time,
        num_pieces=num_pieces,
    )

    # Compare the best curve with the initial one if provided
    if curve0 is not None:
        # Evaluate initial curve at L_eval resolution so the comparison
        # uses the same quadrature accuracy as the optimizer.
        curve0_eval = _repair_curves(
            control_to_curve(
                x0,
                src,
                dst,
                L=L_eval,
                num_pieces=num_pieces,
                force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
            ),
            route_repair,
        )
        cost_initial = _evaluate_curve_batch(
            curve=curve0_eval[jnp.newaxis, :, :],
            vectorfield=vectorfield,
            cost_fn=cost_fn,
            wavefield=wavefield,
            travel_stw=travel_stw,
            travel_time=travel_time,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
            land=land,
            penalty=penalty,
            land_margin=land_margin,
            land_distance_weight=land_distance_weight,
            land_distance_epsilon=land_distance_epsilon,
            weather_penalty_weight=weather_penalty_weight,
            weather_penalty_type=weather_penalty_type,
            weather_penalty_sharpness=weather_penalty_sharpness,
            windfield=windfield,
            tws_limit=tws_limit,
            hs_limit=hs_limit,
            wind_penalty_weight=wind_penalty_weight,
            wave_penalty_weight=wave_penalty_weight,
            distance_penalty_weight=distance_penalty_weight,
        ).item()
        if cost_initial < cost_best:
            warnings.warn(
                "[WARNING] The optimized curve has a higher cost "
                f"than the initial curve0 provided "
                f"({cost_initial:.0f} < {cost_best:.0f}).",
                category=UserWarning,
                stacklevel=2,
            )
            # Then, take the initial curve as the best
            # Output at L resolution (Δt₁), not L_eval
            curve_best = _repair_curves(
                control_to_curve(
                    x0,
                    src,
                    dst,
                    L=L,
                    num_pieces=num_pieces,
                    force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
                ),
                route_repair,
            )
            cost_best = cost_initial

    dict_cmaes = {
        "cost": cost_best,
        "niter": es.countiter,
        "comp_time": int(round(time_end - time_start)),  # in seconds
    }
    return curve_best, dict_cmaes


def optimize_with_increasing_penalization(
    vectorfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    src: jnp.ndarray,
    dst: jnp.ndarray,
    land: Land,
    wavefield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    windfield: Callable[
        [jnp.ndarray, jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ]
    | None = None,
    penalty_init: float = 0,
    penalty_increment: float = 10,
    maxiter: int = 10,
    land_distance_weight: float = 0.0,
    land_distance_epsilon: float = 1.0,
    wind_penalty_weight: float = 0.0,
    wave_penalty_weight: float = 0.0,
    distance_penalty_weight: float = 0.0,
    weather_penalty_weight: float = 0.0,
    weather_penalty_type: str = "hard",
    weather_penalty_sharpness: float = 5.0,
    tws_limit: float = 20.0,
    hs_limit: float = 7.0,
    travel_stw: float | None = None,
    travel_time: float | None = None,
    K: int = 6,
    L: int = 64,
    num_pieces: int = 1,
    force_L_multiple_of_num_pieces: bool = False,
    popsize: int = 200,
    sigma0: float = 1,
    tolfun: float = 1e-4,
    damping: float = 1,
    maxfevals: int = 25000,
    weight_l1: float = 1.0,
    weight_l2: float = 0.0,
    spherical_correction: bool = False,
    seed: float = jnp.nan,
    time_offset: float = 0.0,
    cost_fn: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    land_margin: int = 0,
    dt_eval_minutes: float = 0.0,
    verbose: bool = True,
) -> tuple[list[jnp.ndarray], list[float]]:
    """
    Solve the vessel routing problem for a given vector field.

    Two modes are supported:
        - Fixed speed-through-water. Optimize the vessel heading
        - Fixed total travel time. Optimize heading and speed-through-water

    Algorithm: parameterize the space of solutions with a Bézier curve,
    and optimize the control points using the CMA-ES optimization method.

    Parameters
    ----------
    vectorfield : callable
        A function that returns the horizontal and vertical components of the vector
    src : jnp.ndarray
        Source point (2D)
    dst : jnp.ndarray
        Destination point (2D)
    land : callable, optional
        A function that checks if points on a curve are on land
    wavefield : callable, optional
        A function that returns the height and direction of the wave field,
        by default None
    penalty_init : float, optional
        Initial penalty for land points, by default 0
    penalty_increment : float, optional
        Increment in the penalty for land points. By default 10
    maxiter : int, optional
        Maximum number of iterations. By default 10
    weather_penalty_weight : float, optional
        Penalty weight for weather constraint violations (TWS, Hs).
        Set to 0 (default) to disable weather penalties.
    wind_penalty_weight : float, optional
        Smooth wind penalty weight (default 0).
    wave_penalty_weight : float, optional
        Smooth wave penalty weight (default 0).
    distance_penalty_weight : float, optional
        EDT-based distance-to-land penalty weight (default 0).
    weather_penalty_type : str, optional
        ``"hard"`` (step function, default) or ``"smooth"`` (squared-ReLU).
    tws_limit : float, optional
        Maximum allowed true wind speed in m/s, by default 20.0
    hs_limit : float, optional
        Maximum allowed significant wave height in m, by default 7.0
    travel_stw : float, optional
        The boat will have this fixed speed through water (STW).
        If set, then `travel_time` must be None. By default None
    travel_time : float, optional
        The boat can regulate its STW but must complete the path in exactly this time.
        If set, then `travel_stw` must be None
    K : int, optional
        Number of free Bézier control points. By default 6
    L : int, optional
        Number of output waypoints in the final curve (\u0394t\u2081). By default 64
    dt_eval_minutes : float, optional
        Evaluation grid spacing in minutes (\u0394t\u2082). When positive and
        ``travel_time`` is set, the optimizer evaluates B\u00e9zier curves at
        a finer resolution for more accurate energy quadrature.
        Set to 0 (default) to use ``L`` for both evaluation and output.
    popsize : int, optional
        Population size for the CMA-ES optimizer. By default 200
    sigma0 : float, optional
        Initial standard deviation to sample new solutions. By default 1
    tolfun : float, optional
        Tolerance for the optimizer. By default 1e-4
    damping : float, optional
        Damping factor for the optimizer. By default 1
    maxfevals : int, optional
        Maximum number of function evaluations. By default 25000
    weight_l1 : float, optional
        Weight for the L1 norm in the combined cost. Default is 1.0.
    weight_l2 : float, optional
        Weight for the L2 norm in the combined cost. Default is 0.0.
    seed : int, optional
        Random seed for reproducibility. By default jnp.nan
    verbose : bool, optional
        By default True

    Returns
    -------
    tuple[list[jnp.ndarray], list[float]]
        The list of optimized curves (each with shape L x 2), and the list of fuel costs
    """
    # Initial solution as a straight line
    x0 = jnp.linspace(src, dst, K - 2).flatten()
    # Initial standard deviation to sample new solutions
    # One sigma is half the distance between src and dst
    sigma0 = float(jnp.linalg.norm(dst - src) * sigma0 / 2)

    # Initializations
    penalty = penalty_init
    is_land = True
    niter = 1
    ls_curve = []
    ls_cost = []

    start = time.time()
    while is_land and (niter < maxiter):
        es = _cma_evolution_strategy(
            vectorfield=vectorfield,
            src=src,
            dst=dst,
            x0=x0,
            land=land,
            wavefield=wavefield,
            windfield=windfield,
            penalty=penalty,
            land_distance_weight=land_distance_weight,
            land_distance_epsilon=land_distance_epsilon,
            wind_penalty_weight=wind_penalty_weight,
            wave_penalty_weight=wave_penalty_weight,
            distance_penalty_weight=distance_penalty_weight,
            weather_penalty_weight=weather_penalty_weight,
            weather_penalty_type=weather_penalty_type,
            weather_penalty_sharpness=weather_penalty_sharpness,
            tws_limit=tws_limit,
            hs_limit=hs_limit,
            travel_stw=travel_stw,
            travel_time=travel_time,
            L=L,
            num_pieces=num_pieces,
            popsize=popsize,
            sigma0=sigma0,
            tolfun=tolfun,
            damping=damping,
            maxfevals=maxfevals,
            weight_l1=weight_l1,
            weight_l2=weight_l2,
            spherical_correction=spherical_correction,
            seed=seed,
            time_offset=time_offset,
            cost_fn=cost_fn,
            land_margin=land_margin,
            dt_eval_minutes=dt_eval_minutes,
            verbose=verbose,
        )
        if verbose:
            print("Optimization time:", time.time() - start)
            print("Fuel cost:", es.best.f)

        curve: jnp.ndarray = control_to_curve(
            es.best.x,
            src,
            dst,
            L=L,
            num_pieces=num_pieces,
            force_L_multiple_of_num_pieces=force_L_multiple_of_num_pieces,
        )
        # sigma0 = es.sigma0
        if land_margin > 0 and curve.shape[0] > 2 * land_margin:
            curve_check = curve[land_margin:-land_margin, :]
        else:
            curve_check = curve
        if land is not None and land(curve_check).any():
            penalty += penalty_increment
            x0 = es.best.x
        else:
            is_land = False

        niter += 1
        ls_curve.append(curve)
        ls_cost.append(es.best.f)

    return ls_curve, ls_cost


def main(gpu: bool = True, optimize_time: bool = False) -> None:
    """
    Demonstrate usage of the optimization algorithm.

    The vector field is a superposition of four vortices.
    """
    if not gpu:
        jax.config.update("jax_platforms", "cpu")

    # Check if JAX is using the GPU
    print("JAX devices:", jax.devices())

    # Create the output folder if needed
    output_folder = Path("output")
    output_folder.mkdir(exist_ok=True)

    src = jnp.array([0, 0])
    dst = jnp.array([6, 2])

    curve, _ = optimize(
        vectorfield_fourvortices,
        src=src,
        dst=dst,
        travel_stw=None if optimize_time else 1,
        travel_time=10 if optimize_time else None,
        K=13,
        L=64,
        num_pieces=3,
        popsize=500,
        sigma0=3,
        tolfun=1e-6,
    )

    xmin, xmax = curve[:, 0].min(), curve[:, 0].max()
    ymin, ymax = curve[:, 1].min(), curve[:, 1].max()

    x: jnp.ndarray = jnp.arange(xmin, xmax, 0.5)
    y: jnp.ndarray = jnp.arange(ymin, ymax, 0.5)
    X, Y = jnp.meshgrid(x, y)
    t = jnp.zeros_like(X)
    U, V = vectorfield_fourvortices(X, Y, t)

    plt.figure()
    plt.quiver(X, Y, U, V)
    plt.plot(curve[:, 0], curve[:, 1], color="red")
    plt.plot(src[0], src[1], "o", color="blue")
    plt.plot(dst[0], dst[1], "o", color="green")
    label = "time" if optimize_time else "speed"
    plt.savefig(output_folder / f"main_cmaes_{label}.png")
    plt.close()


if __name__ == "__main__":
    typer.run(main)
