#!/usr/bin/env python3
"""Diagnostic: test whether Gulf-of-St-Lawrence routes beat our AO routes.

Builds a small family of hand-drawn Santander -> New York routes that pass
north of Newfoundland (Strait of Belle Isle) and leave the Gulf through the
Cabot Strait, repairs any residual land contact with ``reroute_around_land``,
and scores them with the same RISE energy evaluator used for submissions.
Each is compared with the submitted route for the same departure.

This is a feasibility probe, not an optimiser: a hand-drawn route that beats
an optimised one on some departures shows the search is missing that region.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from routetools.era5.loader import (  # noqa: E402
    load_dataset_epoch,
    load_era5_wavefield,
    load_era5_windfield,
    load_natural_earth_land_mask,
)
from routetools.land import reroute_around_land, route_crosses_land  # noqa: E402
from routetools.swopp3 import SWOPP3_CASES, case_endpoints  # noqa: E402
from routetools.swopp3_runner import evaluate_energy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIND = ROOT / "data/era5/era5_wind_atlantic_2024.nc"
WAVE = ROOT / "data/era5/era5_waves_atlantic_2024.nc"

# Gulf of St Lawrence path: Belle Isle in, Cabot Strait out (lon, lat).
GULF_WAYPOINTS = [
    (-53.0, 52.4),
    (-55.6, 51.75),
    (-57.0, 51.35),
    (-58.6, 50.2),
    (-59.6, 48.6),
    (-59.9, 47.3),
    (-59.0, 46.3),
    (-63.0, 43.2),
    (-66.5, 41.9),
    (-70.0, 40.8),
]


def resample_gc(poly: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline to ``n`` points equally spaced in arc length."""
    lat = np.deg2rad(poly[:, 1])
    dx = np.diff(poly[:, 0]) * np.cos(0.5 * (lat[1:] + lat[:-1]))
    dy = np.diff(poly[:, 1])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(dx, dy))])
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def build_route(src, dst, mid_lat: float, land, n: int) -> np.ndarray:
    """Build a land-free Gulf route via a mid-Atlantic waypoint."""
    pts = [tuple(src), (-30.0, mid_lat), *GULF_WAYPOINTS, tuple(dst)]
    dense = resample_gc(np.array(pts, dtype=float), 4 * n)
    dense = reroute_around_land(dense, land)
    return resample_gc(dense, n)


def main() -> None:
    """Score Gulf routes against submitted routes, one per month."""
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="AO_WPS")
    p.add_argument(
        "--baseline",
        default="output/bers_revision_corrected_20261130/bers",
    )
    p.add_argument("--mid-lats", default="47,50,53,56")
    p.add_argument("--day", type=int, default=1, help="day of month")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    case = SWOPP3_CASES[args.case]
    src, dst = (np.asarray(x, dtype=float) for x in case_endpoints(args.case))
    hours = float(case["passage_hours"])
    land = load_natural_earth_land_mask((-80.0, 10.0), (25.0, 60.0))
    wind = load_era5_windfield(WIND)
    wave = load_era5_wavefield(WAVE)
    epoch = load_dataset_epoch(WIND)

    base_dir = ROOT / args.baseline
    rows = []
    mid_lats = [float(x) for x in args.mid_lats.split(",")]
    n = 178
    routes = {m: build_route(src, dst, m, land, n) for m in mid_lats}
    for m, r in routes.items():
        print(f"mid_lat={m}: crosses land={route_crosses_land(r, land)}")

    for month in range(1, 12):
        dep = datetime(2024, month, args.day, 12)
        off = (dep - epoch).total_seconds() / 3600.0
        tag = dep.strftime("%Y%m%d")
        track = base_dir / "tracks" / f"IEUniversity-1-{args.case}-{tag}.csv"
        d = pd.read_csv(track)
        base_curve = jnp.asarray(d[["lon_deg", "lat_deg"]].to_numpy())
        e_base, *_ = evaluate_energy(
            base_curve, dep, hours, case["wps"], wind, wave, off
        )
        row = {"departure": tag, "baseline": float(e_base)}
        for m, r in routes.items():
            e, tws, hs = evaluate_energy(
                jnp.asarray(r), dep, hours, case["wps"], wind, wave, off
            )
            row[f"gulf_{m:g}"] = float(e)
            row[f"gulf_{m:g}_maxtws"] = float(tws)
            row[f"gulf_{m:g}_maxhs"] = float(hs)
        rows.append(row)
        print(row, flush=True)

    df = pd.DataFrame(rows)
    gulf_cols = [f"gulf_{m:g}" for m in mid_lats]
    df["best_gulf"] = df[gulf_cols].min(axis=1)
    df["gain_pct"] = 100 * (df.baseline - df.best_gulf) / df.baseline
    print(df[["departure", "baseline", "best_gulf", "gain_pct"]].to_string())
    if args.out:
        df.to_csv(args.out, index=False)
        np.savez(
            Path(args.out).with_suffix(".npz"),
            **{f"gulf_{m:g}": r for m, r in routes.items()},
        )


if __name__ == "__main__":
    main()
