#!/usr/bin/env python3
"""Plot the coast-repair A/B results written by ``coast_repair_ab.py``.

Writes ``energy.png`` (per-departure CMA-ES energy, both arms, and the
relative change) and ``routes.png`` (route maps per departure) into the
results directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from routetools.coast_repair import CoastRepair
from routetools.swopp3 import case_endpoints

BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ARMS = {
    "baseline": ("No repair (penalty only)", BLUE, "o"),
    "repair": ("Coast repair + penalty", ORANGE, "^"),
    "lat2": ("Latitude spread x2", "#00b894", "s"),
    "lat3": ("Latitude spread x3", "#6a4ce2", "D"),
    "repair_lat2": ("Repair + latitude x2", "#f2a600", "v"),
    "repair_lat3": ("Repair + latitude x3", "#ee7fac", "P"),
    "out": ("Output land check", "#257de0", "o"),
    "out_lat3": ("Output check + lat x3", "#00b894", "s"),
    "out_K15": ("Output check + K=15", "#f47230", "^"),
    "out_K20": ("Output check + K=20", "#6a4ce2", "D"),
    "out_K15_lat3": ("Output check + K=15 + lat x3", "#f2a600", "v"),
    "out_K20_lat3": ("Output check + K=20 + lat x3", "#ee7fac", "P"),
    "K15_indep8": ("K=15, best of 8 runs", "#257de0", "o"),
    "K15_big": ("K=15, one run, popsize x8", "#f47230", "^"),
    "K15_isl8": ("K=15, 8 islands", "#00b894", "s"),
    "K15_isl8_mig10": ("8 islands, migrate /10", "#f2a600", "D"),
    "K15_isl8_mig25": ("8 islands, migrate /25", "#ee7fac", "v"),
    "K15_ipop": ("K=15, IPOP restarts", "#6a4ce2", "P"),
    "K15_isl8_709": ("8 islands, 709 waypoints", "#008a17", "X"),
    "out_709": ("K=10, 709 waypoints", "#257de0", "o"),
    "out_K15_709": ("K=15, 709 waypoints", "#f47230", "^"),
}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_energy(df: pd.DataFrame, out: Path, title: str, ref: str = "baseline") -> None:
    """Plot per-departure energy for every arm and the change vs baseline."""
    piv = df.pivot(index="departure", columns="arm", values="energy_mwh")
    arms = [a for a in ARMS if a in piv.columns]
    piv = piv[arms].dropna()
    others = [a for a in arms if a != ref]
    labels = pd.to_datetime(piv.index).strftime("%b")
    x = np.arange(len(piv))

    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    for i in x:
        row = piv.iloc[i]
        a1.plot([i, i], [row.min(), row.max()], color=GRID, lw=2, zorder=1)
    for arm in arms:
        name, color, marker = ARMS[arm]
        a1.scatter(
            x,
            piv[arm],
            s=60,
            color=color,
            marker=marker,
            label=name,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
    a1.set_ylabel("CMA-ES energy (MWh)", color=INK)
    a1.set_title(title, color=INK, loc="left", fontsize=12)
    a1.legend(frameon=False, loc="upper right", labelcolor=INK, ncol=2)
    _style(a1)

    width = 0.8 / max(len(others), 1)
    summary = []
    for k, arm in enumerate(others):
        name, color, _ = ARMS[arm]
        change = 100 * (piv[arm] - piv[ref]) / piv[ref]
        pos = x - 0.4 + width * (k + 0.5)
        a2.bar(pos, change, width=width * 0.9, color=color, label=name)
        if len(others) == 1:
            for xi, v in zip(pos, change, strict=True):
                a2.annotate(
                    f"{v:+.1f}%",
                    (xi, v),
                    xytext=(0, 3 if v >= 0 else -11),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=INK,
                )
        total = 100 * (piv[arm].sum() / piv[ref].sum() - 1)
        summary.append(
            f"{name}: lower in {int((change < 0).sum())}/{len(change)}, "
            f"median {np.median(change):+.1f}%, total {total:+.1f}%"
        )
    a2.axhline(0, color=INK2, lw=1)
    a2.set_ylabel(f"Change vs {ARMS[ref][0]} (%)\nbelow 0 = better", color=INK)
    a2.set_xticks(x, labels)
    _style(a2)
    a2.set_title("\n".join(summary), color=INK2, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "energy.png", dpi=150)
    plt.close(fig)


def plot_routes(df, routes, out: Path, case: str) -> None:
    """Plot one map per departure with every arm's route."""
    src, dst = (np.asarray(x, float) for x in case_endpoints(case))
    coast = CoastRepair.from_natural_earth(
        (-80.0, 10.0), (25.0, 60.0), clearance=0.03, ports=[src, dst]
    )
    deps = sorted(df.departure.unique())
    ncol = 4
    nrow = int(np.ceil(len(deps) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(4.2 * ncol, 2.9 * nrow),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, dep in zip(axes.flat, deps, strict=False):
        for poly in coast._polys:
            xs, ys = poly.exterior.xy
            ax.fill(xs, ys, color="#e0e0e0", lw=0)
        sub = df[df.departure == dep].set_index("arm")
        month = int(dep[5:7])
        for arm, (name, color, _) in ARMS.items():
            key = f"{arm}_{month:02d}"
            if arm not in sub.index:
                continue
            if key in routes:
                r = routes[key]
                ax.plot(r[:, 0], r[:, 1], color=color, lw=2, label=name)
        e = sub.energy_mwh.reindex([a for a in ARMS if a in sub.index])
        ax.set_title(
            f"{dep}   " + " / ".join(f"{v:.0f}" for v in e) + " MWh",
            color=INK,
            fontsize=9,
            loc="left",
        )
        ax.set_xlim(-76, 0)
        ax.set_ylim(35, 62)
        ax.set_aspect(1 / np.cos(np.deg2rad(47)))
        ax.tick_params(labelsize=7, colors=INK2)
    for ax in axes.flat[len(deps) :]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "routes.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """Merge results directories and write the plots."""
    p = argparse.ArgumentParser()
    p.add_argument("results_dirs", nargs="+", help="first one receives the plots")
    p.add_argument("--case", default="AO_WPS")
    p.add_argument("--ref", default="baseline", help="arm others are compared to")
    p.add_argument("--arms", default=None, help="comma list; default all")
    args = p.parse_args()
    dirs = [Path(d) for d in args.results_dirs]
    out = dirs[0]
    df = pd.concat([pd.read_csv(d / "results.csv") for d in dirs])
    df = df.drop_duplicates(["departure", "arm"], keep="first")
    if args.arms:
        df = df[df.arm.isin(args.arms.split(","))]
    routes = {}
    for d in reversed(dirs):
        routes.update(dict(np.load(d / "routes.npz")))
    plot_energy(
        df,
        out,
        f"{args.case}: CMA-ES energy per departure (1st of month, 2024)",
        ref=args.ref,
    )
    plot_routes(df, routes, out, args.case)


if __name__ == "__main__":
    main()
