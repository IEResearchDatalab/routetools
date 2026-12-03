#!/usr/bin/env python3
"""A/B test: CMA-ES with vs without coastline route repair.

One departure per month (the 1st, 12:00 UTC) of a SWOPP3 case.  Both arms
use identical settings and seeds, the 1e6 land-crossing penalty, and no
distance-to-land penalty; the ``repair`` arm additionally detours every
land-crossing candidate along the clearance-grown coastline before scoring.
Only the CMA-ES stage is compared (FMS is run with a token budget because the
runner always runs it, and its result is ignored).

Outputs ``results.csv`` and ``routes.npz`` in ``--out``; plot with
``coast_repair_ab_plot.py``.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

from routetools.coast_repair import CoastRepair
from routetools.era5.loader import (
    load_dataset_epoch,
    load_era5_wavefield,
    load_era5_windfield,
    load_natural_earth_land_mask,
)
from routetools.swopp3 import SWOPP3_CASES, case_endpoints
from routetools.swopp3_runner import run_optimised_departure

ROOT = Path(__file__).resolve().parents[2]
DATA = {
    "atlantic": (
        ROOT / "data/era5/era5_wind_atlantic_2024.nc",
        ROOT / "data/era5/era5_waves_atlantic_2024.nc",
        (-80.0, 10.0),
        (25.0, 60.0),
    ),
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
    land_distance_weight=0.0,  # distance-to-coast penalty off in both arms
    penalty=1e6,  # land-crossing penalty kept in both arms
    fms_maxfevals=1,
)


# arm name -> overrides of CMAES_KW; "repair" switches on coast repair.
ARM_SPECS: dict[str, dict] = {
    "baseline": {},
    "repair": {"repair": True},
    "lat2": {"lat_sigma_scale": 2.0},
    "lat3": {"lat_sigma_scale": 3.0},
    "repair_lat2": {"repair": True, "lat_sigma_scale": 2.0},
    "repair_lat3": {"repair": True, "lat_sigma_scale": 3.0},
    # check_output_land: the returned 178-point route is land-checked too
    "out": {"check_output_land": True},
    "out_lat3": {"check_output_land": True, "lat_sigma_scale": 3.0},
    "out_K15": {"check_output_land": True, "K": 15},
    "out_K20": {"check_output_land": True, "K": 20},
    "out_K15_lat3": {"check_output_land": True, "K": 15, "lat_sigma_scale": 3.0},
    "out_K20_lat3": {"check_output_land": True, "K": 20, "lat_sigma_scale": 3.0},
}
# Seed replicates of the K>=15 arms: "<arm>_s<n>" adds 1000 * n to the seed.
for _base in ("out_K15", "out_K20", "out_K15_lat3", "out_K20_lat3"):
    for _n in (1, 2, 3):
        ARM_SPECS[f"{_base}_s{_n}"] = ARM_SPECS[_base] | {"seed_offset": _n}


def main() -> None:
    """Run the selected arms for one departure per month."""
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="AO_WPS")
    p.add_argument("--months", default="1,2,3,4,5,6,7,8,9,10,11,12")
    p.add_argument("--maxfevals", type=int, default=CMAES_KW["maxfevals"])
    p.add_argument("--clearance", type=float, default=0.03)
    p.add_argument("--n-points", type=int, default=178)
    p.add_argument("--arms", default="baseline,repair")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    case = SWOPP3_CASES[args.case]
    wind_p, wave_p, lon_r, lat_r = DATA[case["route"]]
    land = load_natural_earth_land_mask(lon_r, lat_r)
    src, dst = (np.asarray(x, dtype=float) for x in case_endpoints(args.case))
    repair = CoastRepair.from_natural_earth(
        lon_r, lat_r, clearance=args.clearance, ports=[src, dst]
    )
    kw = dict(CMAES_KW, maxfevals=args.maxfevals)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, routes = [], {}
    for month in (int(m) for m in args.months.split(",")):
        dep = datetime(2024, month, 1, 12)
        # Load only this voyage's time window (as the production runner does).
        win = dict(
            time_start=dep - timedelta(hours=6),
            time_end=dep + timedelta(hours=float(case["passage_hours"]) + 12),
        )
        wind = load_era5_windfield(wind_p, **win)
        wave = load_era5_wavefield(wave_p, **win)
        epoch = load_dataset_epoch(wind_p, **win)
        off = (dep - epoch).total_seconds() / 3600.0
        for arm in args.arms.split(","):
            spec = dict(ARM_SPECS[arm])
            use_repair = spec.pop("repair", False)
            seed = month + 1000 * spec.pop("seed_offset", 0)
            repair.n_repaired = repair.n_failed = 0
            t0 = time.time()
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
                seed=seed,
                route_repair=repair if use_repair else None,
                **(kw | spec),
            )
            c = res.cmaes_result
            curve = np.asarray(c.curve)
            row = {
                "departure": dep.strftime("%Y-%m-%d"),
                "arm": arm,
                "energy_mwh": c.energy_mwh,
                "distance_nm": c.distance_nm,
                "max_tws": c.max_tws_mps,
                "max_hs": c.max_hs_m,
                "max_lat": float(curve[:, 1].max()),
                "on_land_pts": int(np.asarray(land(jnp.asarray(curve))).sum()),
                "n_repaired": repair.n_repaired,
                "n_repair_failed": repair.n_failed,
                "wall_s": time.time() - t0,
            }
            rows.append(row)
            routes[f"{arm}_{month:02d}"] = curve
            print(row, flush=True)
            pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
            np.savez(out / "routes.npz", **routes)


if __name__ == "__main__":
    main()
