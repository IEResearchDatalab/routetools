"""SWOPP3 runner — execute all 8 cases × 366 departures.

Orchestrates the end-to-end pipeline:

1. **Great-Circle (GC) cases** — fixed geodesic route, constant speed,
   energy evaluated via the RISE performance model.
2. **Optimised (O) cases** — CMA-ES route optimisation, FMS refinement
    (unless ``skip_fms`` stops after CMA-ES for a later FMS stage), and
    energy evaluation.

Both modes support WPS (wingsails on) and noWPS (engine only).

Main entry points:

- :func:`evaluate_energy` — evaluate energy along a route.
- :func:`run_gc_departure` — single GC departure.
- :func:`run_optimised_departure` — single optimised departure.
- :func:`run_case` — all departures for one case.
"""

from __future__ import annotations

import csv
import logging
import shlex
import time as _time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import jax.numpy as jnp

from routetools.cost import cost_function_rise, evaluate_route_energy
from routetools.cost import segment_bearings_deg as _segment_bearings_deg
from routetools.swopp3 import (
    SWOPP3_CASES,
    case_endpoints,
    great_circle_route,
)
from routetools.swopp3_output import (
    ROUTE_STAGE_FILE,
    TEAM,
    RouteStageError,
    file_a_name,
    file_a_row,
    file_b_name,
    read_route_stage,
    sailed_distance_nm,
    waypoint_times,
    write_file_a,
    write_file_b,
    write_route_stage,
)
from routetools.weather import (
    DEFAULT_HS_LIMIT,
    DEFAULT_TWS_LIMIT,
    wave_penalty_smooth,
    weather_penalty,
    weather_penalty_smooth,
    wind_penalty_smooth,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DepartureResult",
    "segment_bearings_deg",
    "evaluate_energy",
    "run_gc_departure",
    "run_optimised_departure",
    "run_case",
    "log_run_parameters",
]

# Type alias for field closures: (lon, lat, t) -> (comp1, comp2)
FieldClosure = Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]

_FILE_A_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _current_rss_mib() -> float | None:
    """Return the current resident set size in MiB when available."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return None

    try:
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    except OSError:
        return None

    return None


def _penalized_rise_cost(
    curve: jnp.ndarray,
    *,
    windfield: FieldClosure,
    wavefield: FieldClosure | None,
    travel_time: float,
    wps: bool,
    spherical_correction: bool,
    time_offset: float = 0.0,
    tws_limit: float = DEFAULT_TWS_LIMIT,
    hs_limit: float = DEFAULT_HS_LIMIT,
    weather_penalty_weight: float = 10.0,
    weather_penalty_type: str = "smooth",
    weather_penalty_sharpness: float = 5.0,
    wind_penalty_weight: float = 0.0,
    wave_penalty_weight: float = 0.0,
    land: Any | None = None,
    land_distance_weight: float = 0.0,
    land_distance_epsilon: float = 1.0,
    land_clearance_cells: float = 0.0,
    land_endpoint_margin: int = 0,
    distance_penalty_weight: float = 0.0,
) -> jnp.ndarray:
    """Return the SWOPP3 optimisation objective used by CMA-ES and FMS."""
    total_cost = cost_function_rise(
        windfield=windfield,
        curve=curve,
        travel_time=travel_time,
        wavefield=wavefield,
        wps=wps,
        time_offset=time_offset,
    )

    if weather_penalty_weight > 0:
        penalty_fn = (
            weather_penalty_smooth
            if weather_penalty_type == "smooth"
            else weather_penalty
        )
        penalty_kwargs: dict[str, Any] = {
            "curve": curve,
            "windfield": windfield,
            "wavefield": wavefield,
            "tws_limit": tws_limit,
            "hs_limit": hs_limit,
            "penalty": weather_penalty_weight,
            "travel_time": travel_time,
            "spherical_correction": spherical_correction,
            "time_offset": time_offset,
        }
        if weather_penalty_type == "smooth":
            penalty_kwargs["sharpness"] = weather_penalty_sharpness
        elif weather_penalty_type != "hard":
            raise ValueError("weather_penalty_type must be 'hard' or 'smooth'")
        total_cost = total_cost + penalty_fn(**penalty_kwargs)

    if wind_penalty_weight > 0:
        total_cost = total_cost + wind_penalty_smooth(
            curve,
            windfield=windfield,
            tws_limit=tws_limit,
            weight=wind_penalty_weight,
            travel_time=travel_time,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
        )

    if wavefield is not None and wave_penalty_weight > 0:
        total_cost = total_cost + wave_penalty_smooth(
            curve,
            wavefield=wavefield,
            hs_limit=hs_limit,
            weight=wave_penalty_weight,
            travel_time=travel_time,
            spherical_correction=spherical_correction,
            time_offset=time_offset,
        )

    if land is not None and land_distance_weight > 0:
        if land_clearance_cells > 0:
            total_cost = total_cost + land.clearance_penalty(
                curve,
                weight=land_distance_weight,
                clearance_cells=land_clearance_cells,
                endpoint_margin=land_endpoint_margin,
            )
        else:
            total_cost = total_cost + land.distance_penalty(
                curve,
                weight=land_distance_weight,
                epsilon=land_distance_epsilon,
            )

    if land is not None and distance_penalty_weight > 0:
        total_cost = total_cost + land.distance_penalty(
            curve,
            weight=distance_penalty_weight,
        )

    return total_cost


def _resolve_runner_verbosity(
    verbose: bool | None,
    verbosity: int | None,
    *,
    default: int = 1,
) -> int:
    """Resolve backward-compatible runner verbosity settings."""
    if verbosity is not None:
        if verbosity not in (0, 1, 2):
            raise ValueError("verbosity must be one of 0, 1, or 2")
        return verbosity
    if verbose is None:
        return default
    return 1 if verbose else 0


def _departure_key(departure: datetime) -> datetime:
    """Normalize a departure datetime for summary-file comparisons."""
    return departure.replace(tzinfo=None) if departure.tzinfo else departure


def _load_resumable_rows(
    case_id: str,
    output_dir: Path,
    submission: int = 1,
) -> tuple[list[dict[str, str]], set[datetime]]:
    """Return valid existing File A rows and their completed departures."""
    case = SWOPP3_CASES[case_id]
    fa_path = output_dir / file_a_name(submission, case["name"])
    if not fa_path.exists():
        return [], set()

    valid_rows: list[dict[str, str]] = []
    completed: set[datetime] = set()
    track_dir = output_dir / "tracks"

    with fa_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            departure_raw = row.get("departure_time_utc")
            details_filename = row.get("details_filename")
            if not departure_raw or not details_filename:
                continue
            try:
                departure = datetime.strptime(
                    departure_raw,
                    _FILE_A_DATETIME_FORMAT,
                )
            except ValueError:
                continue
            if departure in completed:
                continue
            if not (track_dir / details_filename).exists():
                continue
            valid_rows.append(row)
            completed.add(departure)

    return valid_rows, completed


# ---------------------------------------------------------------------------
# Parameter logging
# ---------------------------------------------------------------------------
def log_run_parameters(
    case_id: str,
    n_departures: int,
    n_points: int,
    **kwargs: object,
) -> None:
    """Log run configuration parameters at the start of a case.

    Parameters
    ----------
    case_id : str
        SWOPP3 case identifier.
    n_departures : int
        Number of departures to run.
    n_points : int
        Number of waypoints.
    **kwargs
        Additional parameters (penalty weights, CMA-ES settings, etc.).
    """
    case = SWOPP3_CASES[case_id]
    lines = [
        "=" * 60,
        f"SWOPP3 Run: {case['name']} ({case_id})",
        f"  strategy:    {case['strategy']}",
        f"  wps:         {case['wps']}",
        f"  passage_h:   {case['passage_hours']}",
        f"  departures:  {n_departures}",
        f"  n_points:    {n_points}",
    ]
    for key, val in sorted(kwargs.items()):
        lines.append(f"  {key}: {val}")
    lines.append("=" * 60)
    msg = "\n".join(lines)
    logger.info(msg)
    print(msg)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class DepartureResult:
    """Result for a single departure evaluation.

    Attributes
    ----------
    departure : datetime
        Departure datetime (UTC).
    curve : jnp.ndarray
        Optimised or GC route, shape ``(L, 2)`` with ``(lon, lat)``.
    energy_mwh : float
        Total energy consumption in MWh.
    max_tws_mps : float
        Maximum true wind speed encountered (m/s).
    max_hs_m : float
        Maximum significant wave height encountered (m).
    distance_nm : float
        Total sailed distance in nautical miles.
    comp_time_s : float
        Computation time in seconds.
    cmaes_result : DepartureResult, optional
        Pre-FMS CMA-ES result for an optimised departure. This is retained so
        the CMA-ES ablation and final BERS result can be written separately
        from the same run. It is ``None`` for GC results, and when FMS was
        skipped (the result is then the CMA-ES result).
    """

    departure: datetime
    curve: jnp.ndarray
    energy_mwh: float
    max_tws_mps: float
    max_hs_m: float
    distance_nm: float
    comp_time_s: float = 0.0
    cmaes_result: DepartureResult | None = field(
        default=None,
        repr=False,
        compare=False,
    )


# ---------------------------------------------------------------------------
# Ship bearing computation
# ---------------------------------------------------------------------------
def segment_bearings_deg(curve: jnp.ndarray) -> jnp.ndarray:
    """Compute true-north bearing (degrees) for each route segment.

    This wrapper is kept for backwards compatibility and delegates to
    :func:`routetools.cost.segment_bearings_deg`.
    """
    return _segment_bearings_deg(curve)


# ---------------------------------------------------------------------------
# Energy evaluation
# ---------------------------------------------------------------------------
def evaluate_energy(
    curve: jnp.ndarray,
    departure: datetime,
    passage_hours: float,
    wps: bool,
    windfield: FieldClosure | None = None,
    wavefield: FieldClosure | None = None,
    departure_offset_h: float = 0.0,
) -> tuple[float, float, float]:
    """Evaluate energy consumption along a route.

    This wrapper preserves the SWOPP3 runner API and delegates to
    :func:`routetools.cost.evaluate_route_energy`.
    """
    _ = departure
    return evaluate_route_energy(
        curve,
        passage_hours,
        wps=wps,
        windfield=windfield,
        wavefield=wavefield,
        departure_offset_h=departure_offset_h,
    )


# ---------------------------------------------------------------------------
# GC departure
# ---------------------------------------------------------------------------
def run_gc_departure(
    case_id: str,
    departure: datetime,
    windfield: FieldClosure | None = None,
    wavefield: FieldClosure | None = None,
    departure_offset_h: float = 0.0,
    n_points: int = 100,
) -> DepartureResult:
    """Evaluate a single Great-Circle departure.

    Parameters
    ----------
    case_id : str
        SWOPP3 case identifier (e.g. ``"AGC_WPS"``).
    departure : datetime
        Departure time (UTC).
    windfield, wavefield : FieldClosure, optional
        Pre-loaded closures.
    departure_offset_h : float
        Time offset (hours) from field origin to departure.
    n_points : int
        Number of waypoints on the great-circle route.

    Returns
    -------
    DepartureResult
    """
    case = SWOPP3_CASES[case_id]
    src, dst = case_endpoints(case_id)

    t0 = _time.time()
    curve = great_circle_route(src, dst, n_points=n_points)
    distance_nm = sailed_distance_nm(curve)

    energy_mwh, max_tws, max_hs = evaluate_energy(
        curve,
        departure,
        case["passage_hours"],
        wps=case["wps"],
        windfield=windfield,
        wavefield=wavefield,
        departure_offset_h=departure_offset_h,
    )
    comp_time = _time.time() - t0

    return DepartureResult(
        departure=departure,
        curve=curve,
        energy_mwh=energy_mwh,
        max_tws_mps=max_tws,
        max_hs_m=max_hs,
        distance_nm=distance_nm,
        comp_time_s=comp_time,
    )


# ---------------------------------------------------------------------------
# Optimised departure
# ---------------------------------------------------------------------------
def run_optimised_departure(
    case_id: str,
    departure: datetime,
    vectorfield: FieldClosure | None = None,
    windfield: FieldClosure | None = None,
    wavefield: FieldClosure | None = None,
    land=None,
    departure_offset_h: float = 0.0,
    n_points: int = 100,
    verbosity: int | None = None,
    *,
    skip_fms: bool = False,
    **cmaes_kwargs,
) -> DepartureResult:
    """Optimise and evaluate a single departure using CMA-ES and FMS.

    Both CMA-ES and FMS optimize the same SWOPP3 objective: RISE energy plus
    the configured weather and smooth land-distance penalties. The resulting
    route is then evaluated with the SWOPP3 performance model.
    Missing optimisation inputs are treated as an error; this function does
    not fall back to a great-circle route.

    Parameters
    ----------
    case_id : str
        SWOPP3 case identifier (e.g. ``"AO_WPS"``).
    departure : datetime
        Departure time (UTC).
    vectorfield : FieldClosure, optional
        Vector field for the CMA-ES cost function.  For SWOPP3 this is
        typically the ERA5 wind field.  If ``None``, this function raises
        ``ValueError`` instead of falling back to a great-circle route.
    windfield, wavefield : FieldClosure, optional
        Pre-loaded closures for energy evaluation.
    land : Land, optional
        Land mask for penalisation.
    departure_offset_h : float
        Time offset (hours) from field origin to departure.
    n_points : int
        Number of waypoints (CMA-ES ``L`` parameter).
    verbosity : int, optional
        Output level used to choose the default CMA-ES verbosity when
        ``verbose`` is not provided in ``cmaes_kwargs``. ``0`` disables
        routine output, ``1`` shows runner prints only, and ``2`` enables
        CMA-ES verbose printing.
    skip_fms : bool, optional
        Keyword only. Stop after CMA-ES and return its route, without FMS.
        Use it when a later stage applies FMS
        (``scripts/swopp3/swopp3_apply_fms.py``), so that FMS runs once. The
        result then has no separate ``cmaes_result``, and its ``comp_time_s``
        covers the whole departure. By default False.
    **cmaes_kwargs
        Additional keyword arguments passed to :func:`routetools.cmaes.optimize`.

    Returns
    -------
    DepartureResult

    Raises
    ------
    ValueError
        If ``vectorfield`` is ``None``. Optimised departures require an ERA5
        wind-derived vector field so CMA-ES cannot silently degrade to a
        great-circle route.
    """
    case = SWOPP3_CASES[case_id]
    src, dst = case_endpoints(case_id)
    travel_time = float(case["passage_hours"])
    resolved_verbosity = _resolve_runner_verbosity(None, verbosity)

    t0 = _time.time()

    if vectorfield is not None:
        import warnings

        if windfield is None:
            warnings.warn(
                "vectorfield provided without windfield; defaulting "
                "windfield to vectorfield for RISE energy cost.",
                stacklevel=2,
            )
            windfield = vectorfield
        # Lazy import to avoid circular dependency / heavy JAX load
        from routetools.cmaes import optimize as cmaes_optimize
        from routetools.fms import optimize_fms

        # Initialise from the great-circle route so CMA-ES starts near
        # the geodesic.
        gc_init = great_circle_route(src, dst, n_points=n_points)
        # great_circle_route may unwrap longitude through the
        # antimeridian (e.g. -121° becomes 239°).  Use the unwrapped
        # endpoints so the CMA-ES endpoint check passes and the Bézier
        # curve stays in a consistent longitude range.
        src_opt = jnp.array([gc_init[0, 0], gc_init[0, 1]])
        dst_opt = jnp.array([gc_init[-1, 0], gc_init[-1, 1]])

        _wps = case["wps"]

        defaults_cmaes: dict[str, Any] = dict(
            K=10,
            L=n_points,
            travel_time=travel_time,
            curve0=gc_init,
            sigma0=0.1,
            cost_fn=_penalized_rise_cost,
            penalty=1e6,
            land_margin=2,
            verbose=False,
            # Operational weather constraints (SWOPP3: TWS < 20 m/s, Hs < 7 m)
            windfield=windfield,
            wavefield=wavefield,
            weather_penalty_weight=100.0,
            weather_penalty_type="smooth",
            time_offset=departure_offset_h,
            # Smooth distance-to-land repulsion via EDT
            land_distance_weight=50.0,
        )
        defaults_fms: dict[str, Any] = {
            "patience": 50,
            "damping": 0.9,
            "maxfevals": 5000,
            "verbose": False,
        }

        # Allow explicit FMS overrides via fms_* kwargs.
        fms_override_keys = {
            "num_curves",
            "num_points",
            "travel_stw",
            "travel_time",
            "patience",
            "damping",
            "maxfevals",
            "weight_l1",
            "weight_l2",
            "spherical_correction",
            "seed",
            "verbose",
            "time_offset",
            "penalty",
        }
        fms_prefixed_overrides: dict[str, Any] = {}
        for key in fms_override_keys:
            prefixed = f"fms_{key}"
            if prefixed in cmaes_kwargs:
                fms_prefixed_overrides[key] = cmaes_kwargs.pop(prefixed)

        if cmaes_kwargs.pop("cmaes_verbose", False):
            cmaes_kwargs["verbose"] = True

        defaults_cmaes.update(cmaes_kwargs)
        for key in fms_override_keys:
            if key in cmaes_kwargs:
                defaults_fms[key] = cmaes_kwargs[key]
        defaults_fms.update(fms_prefixed_overrides)
        defaults_fms["verbose"] = bool(defaults_cmaes["verbose"])
        objective_travel_time = float(defaults_cmaes.get("travel_time", travel_time))
        objective_time_offset = float(
            defaults_cmaes.get("time_offset", departure_offset_h)
        )
        objective_spherical_correction = bool(
            defaults_cmaes.get("spherical_correction", True)
        )
        tws_limit = float(defaults_cmaes.pop("tws_limit", DEFAULT_TWS_LIMIT))
        hs_limit = float(defaults_cmaes.pop("hs_limit", DEFAULT_HS_LIMIT))
        weather_penalty_weight = float(
            defaults_cmaes.pop("weather_penalty_weight", 10.0)
        )
        weather_penalty_type = str(defaults_cmaes.pop("weather_penalty_type", "smooth"))
        weather_penalty_sharpness = float(
            defaults_cmaes.pop("weather_penalty_sharpness", 5.0)
        )
        wind_penalty_weight = float(defaults_cmaes.pop("wind_penalty_weight", 0.0))
        wave_penalty_weight = float(defaults_cmaes.pop("wave_penalty_weight", 0.0))
        land_distance_weight = float(defaults_cmaes.pop("land_distance_weight", 50.0))
        land_distance_epsilon = float(defaults_cmaes.pop("land_distance_epsilon", 1.0))
        land_clearance_cells = float(defaults_cmaes.pop("land_clearance_cells", 0.0))
        land_endpoint_margin = int(defaults_cmaes.pop("land_endpoint_margin", 0))
        distance_penalty_weight = float(
            defaults_cmaes.pop("distance_penalty_weight", 0.0)
        )

        def _shared_cost(
            curve: jnp.ndarray,
            *,
            travel_time: float | None = None,
            time_offset: float | None = None,
            spherical_correction: bool | None = None,
            **_: Any,
        ) -> jnp.ndarray:
            return _penalized_rise_cost(
                curve=curve,
                windfield=windfield,
                wavefield=wavefield,
                travel_time=(
                    objective_travel_time if travel_time is None else travel_time
                ),
                wps=_wps,
                spherical_correction=(
                    objective_spherical_correction
                    if spherical_correction is None
                    else spherical_correction
                ),
                time_offset=(
                    objective_time_offset if time_offset is None else time_offset
                ),
                tws_limit=tws_limit,
                hs_limit=hs_limit,
                weather_penalty_weight=weather_penalty_weight,
                weather_penalty_type=weather_penalty_type,
                weather_penalty_sharpness=weather_penalty_sharpness,
                wind_penalty_weight=wind_penalty_weight,
                wave_penalty_weight=wave_penalty_weight,
                land=land,
                land_distance_weight=land_distance_weight,
                land_distance_epsilon=land_distance_epsilon,
                land_clearance_cells=land_clearance_cells,
                land_endpoint_margin=land_endpoint_margin,
                distance_penalty_weight=distance_penalty_weight,
            )

        defaults_cmaes["cost_fn"] = _shared_cost
        fms_costfun_kwargs: dict[str, Any] = {
            "windfield": windfield,
            "wavefield": wavefield,
            "wps": _wps,
            "spherical_correction": objective_spherical_correction,
            "tws_limit": tws_limit,
            "hs_limit": hs_limit,
            "weather_penalty_weight": weather_penalty_weight,
            "weather_penalty_type": weather_penalty_type,
            "weather_penalty_sharpness": weather_penalty_sharpness,
            "wind_penalty_weight": wind_penalty_weight,
            "wave_penalty_weight": wave_penalty_weight,
            "land": land,
            "land_distance_weight": land_distance_weight,
            "land_distance_epsilon": land_distance_epsilon,
            "land_clearance_cells": land_clearance_cells,
            "land_endpoint_margin": land_endpoint_margin,
            "distance_penalty_weight": distance_penalty_weight,
        }

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Sampling standard deviation i=.*",
                category=UserWarning,
                module=r"cma\.evolution_strategy",
            )
            warnings.filterwarnings(
                "ignore",
                message=(
                    r"\[WARNING\] The optimized curve has a higher cost "
                    r"than the initial curve0 provided .*"
                ),
                category=UserWarning,
            )
            cmaes_t0 = _time.time()
            curve_cmaes, _ = cmaes_optimize(
                vectorfield=vectorfield,
                src=src_opt,
                dst=dst_opt,
                land=land,
                **defaults_cmaes,
            )
        cmaes_distance_nm = sailed_distance_nm(curve_cmaes)
        energy_cmaes, max_tws_cmaes, max_hs_cmaes = evaluate_energy(
            curve_cmaes,
            departure,
            case["passage_hours"],
            wps=case["wps"],
            windfield=windfield,
            wavefield=wavefield,
            departure_offset_h=departure_offset_h,
        )
        cmaes_comp_time_s = _time.time() - cmaes_t0
        cmaes_result = DepartureResult(
            departure=departure,
            curve=curve_cmaes,
            energy_mwh=energy_cmaes,
            max_tws_mps=max_tws_cmaes,
            max_hs_m=max_hs_cmaes,
            distance_nm=cmaes_distance_nm,
            comp_time_s=cmaes_comp_time_s,
        )
        if skip_fms:
            # A later stage applies FMS to this route: running it here too
            # would refine the route twice.
            if resolved_verbosity >= 1:
                print()
                print(
                    f"    CMA-ES  E={energy_cmaes:.2f} MWh  "
                    f"d={cmaes_distance_nm:.0f} nm  "
                    f"t={cmaes_comp_time_s:.1f}s  (FMS skipped)"
                )
            return replace(cmaes_result, comp_time_s=_time.time() - t0)
        fms_t0 = _time.time()
        curve_fms, _ = optimize_fms(
            vectorfield=vectorfield,
            curve=curve_cmaes,
            land=land,
            windfield=windfield,
            wavefield=wavefield,
            travel_time=objective_travel_time,
            spherical_correction=objective_spherical_correction,
            time_offset=objective_time_offset,
            # TWS and Hs are soft objective penalties in BERS, not hard
            # feasibility constraints. Land-increasing updates remain rolled
            # back by optimize_fms independently of this flag.
            enforce_weather_limits=False,
            tws_limit=tws_limit,
            hs_limit=hs_limit,
            costfun=_penalized_rise_cost,
            costfun_kwargs=fms_costfun_kwargs,
            **defaults_fms,
        )
        curve_fms = curve_fms[0]
        fms_distance_nm = sailed_distance_nm(curve_fms)
        energy_fms, max_tws_fms, max_hs_fms = evaluate_energy(
            curve_fms,
            departure,
            case["passage_hours"],
            wps=case["wps"],
            windfield=windfield,
            wavefield=wavefield,
            departure_offset_h=departure_offset_h,
        )
        fms_comp_time_s = _time.time() - fms_t0
        if resolved_verbosity >= 1:
            print()
            print(
                f"    CMA-ES  E={energy_cmaes:.2f} MWh  "
                f"d={cmaes_distance_nm:.0f} nm  "
                f"t={cmaes_comp_time_s:.1f}s"
            )
            print(
                f"    FMS     E={energy_fms:.2f} MWh  "
                f"d={fms_distance_nm:.0f} nm  "
                f"t={fms_comp_time_s:.1f}s"
            )
        # BERS is defined as CMA-ES followed by FMS. Always retain the FMS
        # stage as the final BERS result, even when its raw energy is higher or
        # a soft weather threshold is exceeded. The pre-FMS result is attached
        # separately for the CMA-ES ablation output.
        if resolved_verbosity >= 1 and energy_fms >= energy_cmaes:
            print(
                f"FMS energy change: {energy_fms - energy_cmaes:+.2f} MWh "
                "(retained as the final BERS stage)."
            )
        if resolved_verbosity >= 1 and max_tws_fms > tws_limit:
            print(
                f"FMS route exceeded the soft TWS threshold: "
                f"{max_tws_fms:.1f} m/s > {tws_limit:.1f} m/s."
            )
        if resolved_verbosity >= 1 and max_hs_fms > hs_limit:
            print(
                f"FMS route exceeded the soft Hs threshold: "
                f"{max_hs_fms:.1f} m > {hs_limit:.1f} m."
            )

        curve = curve_fms
        energy_mwh = energy_fms
        max_tws = max_tws_fms
        max_hs = max_hs_fms
    else:
        # No vectorfield → raise error
        raise ValueError(
            "Optimised departure requires a vectorfield for CMA-ES.  "
            "Provide a vectorfield or use run_gc_departure for a great-circle route.",
        )

    distance_nm = sailed_distance_nm(curve)
    comp_time = _time.time() - t0

    return DepartureResult(
        departure=departure,
        curve=curve,
        energy_mwh=energy_mwh,
        max_tws_mps=max_tws,
        max_hs_m=max_hs,
        distance_nm=distance_nm,
        comp_time_s=comp_time,
        cmaes_result=cmaes_result,
    )


# ---------------------------------------------------------------------------
# Case runner
# ---------------------------------------------------------------------------
def run_case(
    case_id: str,
    departures: list[datetime],
    vectorfield: FieldClosure | None = None,
    windfield: FieldClosure | None = None,
    wavefield: FieldClosure | None = None,
    land=None,
    output_dir: str | Path | None = None,
    cmaes_output_dir: str | Path | None = None,
    submission: int = 1,
    n_points: int = 100,
    verbose: bool | None = True,
    dataset_epoch: datetime | None = None,
    verbosity: int | None = None,
    log_memory: bool = False,
    resume: bool = False,
    **cmaes_kwargs,
) -> list[DepartureResult]:
    """Run all departures for a single SWOPP3 case.

    Dispatches to :func:`run_gc_departure` or :func:`run_optimised_departure`
    depending on the case strategy. When *output_dir* is provided, writes
    final BERS File A and File B CSVs. When *cmaes_output_dir* is also
    provided, writes the pre-FMS CMA-ES results there; GC results are mirrored
    unchanged so both output roots are complete analysis inputs.

    Parameters
    ----------
    case_id : str
        SWOPP3 case identifier (e.g. ``"AGC_WPS"``).
    departures : list[datetime]
        List of departure times.
    vectorfield : FieldClosure, optional
        Vector field for CMA-ES optimisation (optimised cases only).
    windfield, wavefield : FieldClosure, optional
        Pre-loaded closures for energy evaluation.
    land : Land, optional
        Land mask for penalisation.
    output_dir : str or Path, optional
        If provided, writes output CSVs to this directory.
    cmaes_output_dir : str or Path, optional
        If provided, writes pre-FMS CMA-ES outputs to this directory.
    submission : int
        Submission number for file naming.
    n_points : int
        Number of route waypoints.
    verbose : bool | None
        Backward-compatible runner progress flag. ``True`` maps to
        ``verbosity=1`` and ``False`` maps to ``verbosity=0``. Ignored when
        ``verbosity`` is provided.
    dataset_epoch : datetime, optional
        First timestamp of the loaded ERA5 dataset (UTC).  When provided,
        the departure-to-field time offset is computed automatically for
        each departure.  If ``None``, offset = 0 (suitable only when each
        departure loads its own field with ``departure_time``).
    verbosity : int, optional
        Output level. ``0`` silences routine prints, ``1`` prints runner
        progress, and ``2`` also enables CMA-ES verbose printing.
    log_memory : bool, optional
        Whether to print current process RSS after each completed departure.
    resume : bool, optional
        Whether to preserve valid existing outputs and skip already completed
        departures when appending to File A and File B.
    **cmaes_kwargs
        Extra arguments for CMA-ES (optimised cases only). Optimised cases
        require ``vectorfield`` to be provided. They are passed to
        :func:`run_optimised_departure`, so they may also set ``skip_fms``:
        ``output_dir`` then gets the CMA-ES routes, and ``cmaes_output_dir``
        must not be given.

    Notes
    -----
    For optimised cases, ``output_dir`` and ``cmaes_output_dir`` get a
    ``route_stage.json`` marker that records whether FMS refined their
    routes (see :func:`routetools.swopp3_output.write_route_stage`). A
    directory that records the other stage is refused before any output is
    touched, and so is CMA-ES output into one that holds optimised routes but
    no marker (they may be refined).

    Returns
    -------
    list[DepartureResult]
        One result per departure.
    """
    case = SWOPP3_CASES[case_id]
    casename = case["name"]
    is_gc = case["strategy"] == "gc"
    results: list[DepartureResult] = []
    resolved_verbosity = _resolve_runner_verbosity(verbose, verbosity)
    skip_fms = bool(cmaes_kwargs.get("skip_fms", False))
    _check_output_dirs(output_dir, cmaes_output_dir, skip_fms=skip_fms)
    if not is_gc:
        _mark_route_stages(output_dir, cmaes_output_dir, skip_fms=skip_fms)

    output_path: Path | None = None
    cmaes_output_path: Path | None = None
    completed_departures: set[datetime] = set()
    if output_dir is not None:
        output_path = Path(output_dir)
        completed_departures = _prepare_case_output(
            case_id,
            output_path,
            submission=submission,
            resume=resume,
        )
    if cmaes_output_dir is not None:
        cmaes_output_path = Path(cmaes_output_dir)
        cmaes_completed = _prepare_case_output(
            case_id,
            cmaes_output_path,
            submission=submission,
            resume=resume,
        )
        if output_path is not None and resume:
            if completed_departures == cmaes_completed:
                completed_departures &= cmaes_completed
            else:
                # The stage pair must remain departure-aligned. Rebuild this
                # case if one root is incomplete rather than appending
                # duplicate rows to the more-complete root.
                _prepare_case_output(
                    case_id,
                    output_path,
                    submission=submission,
                    resume=False,
                )
                _prepare_case_output(
                    case_id,
                    cmaes_output_path,
                    submission=submission,
                    resume=False,
                )
                completed_departures = set()

    if verbose:
        log_run_parameters(
            case_id,
            n_departures=len(departures),
            n_points=n_points,
            **{k: v for k, v in cmaes_kwargs.items() if v is not None and v != 0},
        )

    for i, dep in enumerate(departures):
        dep_key = _departure_key(dep)
        if dep_key in completed_departures:
            if resolved_verbosity >= 1:
                print(
                    f"[{casename}] Departure {i + 1}/{len(departures)}  "
                    f"{dep.strftime('%Y-%m-%d')}  skipped (already completed)"
                )
            continue

        if resolved_verbosity >= 1:
            print(
                f"[{casename}] Departure {i + 1}/{len(departures)}  "
                f"{dep.strftime('%Y-%m-%d')}",
                end="  ",
                flush=True,
            )

        # Compute time offset for this departure relative to field origin.
        # When fields are loaded once for the whole year (without a per-
        # departure reload), dataset_epoch tells us where t=0 lives.
        if dataset_epoch is not None:
            dep_naive = dep.replace(tzinfo=None) if dep.tzinfo else dep
            epoch_naive = (
                dataset_epoch.replace(tzinfo=None)
                if hasattr(dataset_epoch, "tzinfo") and dataset_epoch.tzinfo
                else dataset_epoch
            )
            departure_offset_h = (dep_naive - epoch_naive).total_seconds() / 3600.0
        else:
            departure_offset_h = 0.0

        if is_gc:
            result = run_gc_departure(
                case_id,
                dep,
                windfield=windfield,
                wavefield=wavefield,
                departure_offset_h=departure_offset_h,
                n_points=n_points,
            )
        else:
            result = run_optimised_departure(
                case_id,
                dep,
                vectorfield=vectorfield,
                windfield=windfield,
                wavefield=wavefield,
                land=land,
                departure_offset_h=departure_offset_h,
                n_points=n_points,
                verbosity=resolved_verbosity,
                **cmaes_kwargs,
            )

        results.append(result)
        if output_path is not None:
            _append_case_output(
                case_id,
                result,
                output_path,
                submission=submission,
            )
            completed_departures.add(dep_key)
        if cmaes_output_path is not None:
            _append_case_output(
                case_id,
                result.cmaes_result or result,
                cmaes_output_path,
                submission=submission,
            )
        if resolved_verbosity >= 1:
            # Flag constraint violations
            tws_flag = " [TWS!]" if result.max_tws_mps > 20.0 else ""
            hs_flag = " [Hs!]" if result.max_hs_m > 7.0 else ""
            status = (
                f"E={result.energy_mwh:.2f} MWh  "
                f"d={result.distance_nm:.0f} nm  "
                f"TWS={result.max_tws_mps:.1f}{tws_flag}  "
                f"Hs={result.max_hs_m:.1f}{hs_flag}  "
                f"t={result.comp_time_s:.1f}s"
            )
            if log_memory:
                rss_mib = _current_rss_mib()
                if rss_mib is not None:
                    status += f"  rss={rss_mib:.1f} MiB"
            print(status)

    return results


# ---------------------------------------------------------------------------
# Incremental output writing
# ---------------------------------------------------------------------------
def _check_output_dirs(
    output_dir: str | Path | None,
    cmaes_output_dir: str | Path | None,
    *,
    skip_fms: bool,
) -> None:
    """Refuse an output folder pair that :func:`run_case` cannot write.

    Raises
    ------
    ValueError
        If ``skip_fms`` comes with a ``cmaes_output_dir`` (``output_dir``
        already gets the CMA-ES routes), or if the two folders are the same.
    """
    if skip_fms and cmaes_output_dir is not None:
        raise ValueError(
            "cmaes_output_dir is redundant with skip_fms: output_dir already "
            "holds the CMA-ES routes"
        )
    if (
        output_dir is not None
        and cmaes_output_dir is not None
        and Path(cmaes_output_dir).resolve() == Path(output_dir).resolve()
    ):
        raise ValueError("cmaes_output_dir must differ from output_dir")


def _mark_route_stages(
    output_dir: str | Path | None,
    cmaes_output_dir: str | Path | None,
    *,
    skip_fms: bool,
) -> None:
    """Record the route stage of the folders of an optimised case.

    ``output_dir`` gets refined routes unless ``skip_fms``;
    ``cmaes_output_dir`` gets CMA-ES routes. Both folders are checked before
    either is marked, so a refusal touches nothing. This lets a later FMS
    stage tell refined routes from CMA-ES routes.

    Raises
    ------
    RouteStageError
        If a folder records the other stage, or would get CMA-ES routes but
        holds optimised routes of an unknown stage (see
        :func:`_check_route_stage`).
    """
    stages = [(output_dir, not skip_fms), (cmaes_output_dir, False)]
    roots = [(root, fms) for root, fms in stages if root is not None]
    for root, fms_applied in roots:
        _check_route_stage(root, fms_applied=fms_applied)
    for root, fms_applied in roots:
        write_route_stage(root, fms_applied=fms_applied)


def _check_route_stage(output_dir: str | Path, *, fms_applied: bool) -> None:
    """Check that *output_dir* can be marked with this run's route stage.

    Marking unknown routes as refined is safe (the FMS stage refuses them),
    but marking them as CMA-ES routes would let it refine them again.

    Raises
    ------
    RouteStageError
        If *output_dir* records the other stage, or if *fms_applied* is
        false and *output_dir* has no marker but holds File A of an optimised
        case: routes from a run that did not record whether FMS refined them.
    """
    recorded = read_route_stage(output_dir)
    if recorded is not None and recorded != fms_applied:
        raise RouteStageError(
            f"{output_dir} holds routes with fms_applied={recorded}; write the "
            f"routes with fms_applied={fms_applied} to another directory"
        )
    if not fms_applied and recorded is None:
        optimised = [
            case["name"] for case in SWOPP3_CASES.values() if case["strategy"] != "gc"
        ]
        found = sorted(
            path.name
            for name in optimised
            for path in Path(output_dir).glob(f"{TEAM}-*-{name}.csv")
        )
        if found:
            marker = shlex.quote(str(Path(output_dir) / ROUTE_STAGE_FILE))
            raise RouteStageError(
                f"{output_dir} holds optimised routes ({', '.join(found)}) from a "
                f"run that did not record whether FMS refined them (no "
                f"{ROUTE_STAGE_FILE}). Write to a new directory. If you know "
                "that FMS did not refine them, as in a cmaes_output_dir written "
                "before route stages were recorded, record that and run again:\n"
                f"  printf '{{\"fms_applied\": false}}\\n' > {marker}"
            )


def _prepare_case_output(
    case_id: str,
    output_dir: Path,
    submission: int = 1,
    resume: bool = False,
) -> set[datetime]:
    """Prepare case output files for incremental writes."""
    case = SWOPP3_CASES[case_id]
    fa_path = output_dir / file_a_name(submission, case["name"])
    if resume:
        valid_rows, completed_departures = _load_resumable_rows(
            case_id,
            output_dir,
            submission=submission,
        )
        if valid_rows:
            write_file_a(valid_rows, fa_path)
        elif fa_path.exists():
            fa_path.unlink()
        return completed_departures

    if fa_path.exists():
        fa_path.unlink()
    return set()


def _append_case_output(
    case_id: str,
    result: DepartureResult,
    output_dir: Path,
    submission: int = 1,
) -> None:
    """Persist a single departure result to File A and File B."""
    case = SWOPP3_CASES[case_id]
    casename = case["name"]
    passage_hours = case["passage_hours"]

    file_b_dir = output_dir / "tracks"
    output_dir.mkdir(parents=True, exist_ok=True)
    file_b_dir.mkdir(parents=True, exist_ok=True)

    fb_name = file_b_name(submission, casename, result.departure)
    times = waypoint_times(result.curve, result.departure, passage_hours)
    write_file_b(result.curve, times, file_b_dir / fb_name)

    row = file_a_row(
        departure=result.departure,
        passage_hours=passage_hours,
        energy_mwh=result.energy_mwh,
        max_wind_mps=result.max_tws_mps,
        max_hs_m=result.max_hs_m,
        distance_nm=result.distance_nm,
        details_filename=fb_name,
    )
    fa_path = output_dir / file_a_name(submission, casename)
    write_header = not fa_path.exists() or fa_path.stat().st_size == 0
    with fa_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------
def _write_case_outputs(
    case_id: str,
    results: list[DepartureResult],
    output_dir: Path,
    submission: int = 1,
) -> None:
    """Write File A and File B CSVs for a completed case."""
    case = SWOPP3_CASES[case_id]
    casename = case["name"]
    passage_hours = case["passage_hours"]

    file_b_dir = output_dir / "tracks"
    output_dir.mkdir(parents=True, exist_ok=True)
    file_b_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for res in results:
        # File B
        fb_name = file_b_name(submission, casename, res.departure)
        times = waypoint_times(res.curve, res.departure, passage_hours)
        write_file_b(res.curve, times, file_b_dir / fb_name)

        # File A row
        rows.append(
            file_a_row(
                departure=res.departure,
                passage_hours=passage_hours,
                energy_mwh=res.energy_mwh,
                max_wind_mps=res.max_tws_mps,
                max_hs_m=res.max_hs_m,
                distance_nm=res.distance_nm,
                details_filename=fb_name,
            )
        )

    # File A
    fa_path = output_dir / file_a_name(submission, casename)
    write_file_a(rows, fa_path)
