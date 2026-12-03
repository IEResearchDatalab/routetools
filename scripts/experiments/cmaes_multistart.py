#!/usr/bin/env python3
"""Multi-start CMA-ES: several initial routes per departure, keep the best.

For each departure (1st of each month, 12:00 UTC) CMA-ES runs once from
each initial route in ``STARTS`` (great circle, bends through several
latitudes, a route skimming Cape Race), all with production settings, the
1e6 land penalty, no distance-to-land penalty and ``check_output_land``.
The ``gc`` start alone is the single-start reference; ``multistart`` is the
cheapest start whose returned route has no point on land and stays within
the SWOPP3 limits (TWS <= 20 m/s, Hs <= 7 m).

Writes ``starts.csv`` (every run), ``results.csv`` and ``routes.npz`` (the
``gc`` and ``multistart`` arms, for ``coast_repair_ab_plot.py``).
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

from routetools.era5.loader import (
    load_dataset_epoch,
    load_era5_wavefield,
    load_era5_windfield,
    load_natural_earth_land_mask,
)
from routetools.land import route_crosses_land
from routetools.swopp3 import SWOPP3_CASES, case_endpoints
from routetools.swopp3_runner import run_optimised_departure

ROOT = Path(__file__).resolve().parents[2]
WIND = ROOT / "data/era5/era5_wind_atlantic_2024.nc"
WAVE = ROOT / "data/era5/era5_waves_atlantic_2024.nc"
LON_R, LAT_R = (-80.0, 10.0), (25.0, 60.0)
TWS_MAX, HS_MAX = 20.0, 7.0

# Intermediate waypoints (lon, lat) between Santander and New York.
STARTS: dict[str, list[tuple[float, float]] | None] = {
    "gc": None,
    "lat40": [(-35.0, 40.0)],
    "lat45": [(-35.0, 45.0)],
    "lat50": [(-35.0, 50.0), (-48.0, 46.5)],
    "lat55": [(-35.0, 55.0), (-48.0, 46.5)],
    "lat60": [(-35.0, 59.0), (-48.0, 47.5)],
    "cape_race": [(-35.0, 52.0), (-52.4, 46.4)],
    "south": [(-30.0, 37.0), (-55.0, 37.0)],
}

CMAES_KW = dict(
    K=10,
    popsize=200,
    maxfevals=25000,
    sigma0=0.1,
    dt_eval_minutes=30.0,
    weather_penalty_weight=0.0,
    wind_penalty_weight=50.0,
    wave_penalty_weight=50.0,
    distance_penalty_weight=0.0,
    land_distance_weight=0.0,
    penalty=1e6,
    check_output_land=True,
    fms_maxfevals=1,
)


def polyline(src, dst, mids, n: int) -> np.ndarray:
    """Return ``n`` points equally spaced along src -> mids -> dst."""
    pts = np.array([tuple(src), *mids, tuple(dst)], dtype=float)
    lat = np.deg2rad(pts[:, 1])
    dx = np.diff(pts[:, 0]) * np.cos(0.5 * (lat[1:] + lat[:-1]))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(dx, np.diff(pts[:, 1])))])
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def main() -> None:
    """Run every start for one departure per month and pick the best."""
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="AO_WPS")
    p.add_argument("--months", default="1,2,3,4,5,6,7,8,9,10,11,12")
    p.add_argument("--starts", default=",".join(STARTS))
    p.add_argument("--lat-sigma-scale", type=float, default=1.0)
    p.add_argument("--n-points", type=int, default=178)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    case = SWOPP3_CASES[args.case]
    hours = float(case["passage_hours"])
    src, dst = (np.asarray(x, dtype=float) for x in case_endpoints(args.case))
    land = load_natural_earth_land_mask(LON_R, LAT_R)
    starts = {}
    for name in args.starts.split(","):
        mids = STARTS[name]
        if mids is None:
            starts[name] = None
            continue
        c0 = polyline(src, dst, mids, args.n_points)
        if route_crosses_land(c0, land):
            print(f"skip start {name}: crosses land")
            continue
        starts[name] = jnp.asarray(c0, dtype=jnp.float32)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, rows, routes = [], [], {}
    for month in (int(m) for m in args.months.split(",")):
        dep = datetime(2024, month, 1, 12)
        win = dict(
            time_start=dep - timedelta(hours=6),
            time_end=dep + timedelta(hours=hours + 12),
        )
        wind = load_era5_windfield(WIND, **win)
        wave = load_era5_wavefield(WAVE, **win)
        off = (dep - load_dataset_epoch(WIND, **win)).total_seconds() / 3600.0
        curves = {}
        for k, (name, c0) in enumerate(starts.items()):
            t0 = time.time()
            kw = dict(CMAES_KW, lat_sigma_scale=args.lat_sigma_scale)
            if c0 is not None:
                kw["curve0"] = c0
            res = run_optimised_departure(
                args.case,
                dep,
                vectorfield=wind,
                windfield=wind,
                wavefield=wave,
                land=land,
                departure_offset_h=off,
                n_points=args.n_points,
                verbosity=0,
                seed=100 * month + k,
                **kw,
            )
            c = res.cmaes_result
            curve = np.asarray(c.curve)
            on_land = int(np.asarray(land(jnp.asarray(curve))).sum())
            run = {
                "departure": dep.strftime("%Y-%m-%d"),
                "start": name,
                "energy_mwh": c.energy_mwh,
                "distance_nm": c.distance_nm,
                "max_tws": c.max_tws_mps,
                "max_hs": c.max_hs_m,
                "max_lat": float(curve[:, 1].max()),
                "on_land_pts": on_land,
                "legal": bool(
                    on_land == 0 and c.max_tws_mps <= TWS_MAX and c.max_hs_m <= HS_MAX
                ),
                "wall_s": time.time() - t0,
            }
            runs.append(run)
            curves[name] = curve
            print(run, flush=True)
        df_m = pd.DataFrame([r for r in runs if r["departure"] == run["departure"]])
        legal = df_m[df_m.legal]
        best = legal.loc[legal.energy_mwh.idxmin()] if len(legal) else None
        for arm, row in (
            ("gc", df_m[df_m.start == "gc"].iloc[0]),
            ("multistart", best),
        ):
            if row is None:
                continue
            rows.append({**row.to_dict(), "arm": arm, "chosen_start": row["start"]})
            routes[f"{arm}_{month:02d}"] = curves[row["start"]]
        pd.DataFrame(runs).to_csv(out / "starts.csv", index=False)
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
        np.savez(out / "routes.npz", **routes)


if __name__ == "__main__":
    main()
