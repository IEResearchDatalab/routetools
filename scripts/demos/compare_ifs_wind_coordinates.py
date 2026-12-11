#!/usr/bin/env python
"""Compare Cartesian and polar IFS wind interpolation errors.

The demo resamples 6-hourly winds to the native 3-hour forecast times using
both U/V component interpolation and speed/direction interpolation. It plots
the distribution of each method's vector error and the pointwise difference
between those errors.

Example
-------
Using the shared GRIB archive::

    uv run scripts/demos/compare_ifs_wind_coordinates.py \
        --date 20250101 --cycle 00

Using NetCDF or GRIB U/V files directly::

    uv run scripts/demos/compare_ifs_wind_coordinates.py \
        --wind-path path/to/u-wind.grib2 --v-wind-path path/to/v-wind.grib2
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from routetools.ifs.interpolation import (
    resample_wind_at_resolutions,
    valid_interpolation_mask,
)
from routetools.ifs.loader import load_ensemble_wind


def _parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare 6-hour IFS wind interpolation in Cartesian and polar "
            "coordinates against the native 3-hour forecast."
        )
    )
    parser.add_argument("--wind-path", type=Path)
    parser.add_argument(
        "--v-wind-path",
        type=Path,
        help="Separate V-component file (required for GRIB U-component input).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/home/SHARED/weather-routing-data/ensambles"),
        help="Root of the shared GRIB archive.",
    )
    parser.add_argument("--date", default="20250101", help="Run date (YYYYMMDD).")
    parser.add_argument("--cycle", choices=("00", "12"), default="00")
    parser.add_argument("--ensemble-member", type=int)
    parser.add_argument("--lon-min", type=float, default=-80.0)
    parser.add_argument("--lon-max", type=float, default=10.0)
    parser.add_argument("--lat-min", type=float, default=25.0)
    parser.add_argument("--lat-max", type=float, default=60.0)
    parser.add_argument("--max-hours", type=float, default=144.0)
    parser.add_argument(
        "--method",
        choices=("linear", "cubic"),
        default="cubic",
        help="Temporal interpolation method (default: cubic B-spline).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/ifs_wind_coordinate_interpolation_comparison.png"),
        help="Path for the two-panel comparison plot.",
    )
    return parser


def _calculate_discrepancies(
    reference_u: np.ndarray,
    reference_v: np.ndarray,
    cartesian_u: np.ndarray,
    cartesian_v: np.ndarray,
    polar_u: np.ndarray,
    polar_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return paired vector-error magnitudes and their difference.

    The difference is Cartesian error magnitude minus polar error magnitude;
    positive values indicate lower error from polar interpolation.
    """
    fields = tuple(
        np.asarray(field)
        for field in (
            reference_u,
            reference_v,
            cartesian_u,
            cartesian_v,
            polar_u,
            polar_v,
        )
    )
    if any(field.shape != fields[0].shape for field in fields[1:]):
        raise ValueError("Reference and interpolated wind fields must match in shape")
    if fields[0].ndim < 2:
        raise ValueError("Wind fields must have time and grid axes")

    valid = np.ones(fields[0].shape, dtype=bool)
    for field in fields:
        valid &= valid_interpolation_mask(field)
    if not np.any(valid):
        raise ValueError("No grid cells have valid data for both interpolation methods")

    ref_u, ref_v, cart_u, cart_v, polar_u, polar_v = fields
    cartesian_error = np.hypot(cart_u - ref_u, cart_v - ref_v)
    polar_error = np.hypot(polar_u - ref_u, polar_v - ref_v)
    difference = cartesian_error - polar_error
    return (
        np.where(valid, cartesian_error, np.nan),
        np.where(valid, polar_error, np.nan),
        np.where(valid, difference, np.nan),
        valid,
    )


def _plot_discrepancies(
    cartesian_error: np.ndarray,
    polar_error: np.ndarray,
    difference: np.ndarray,
    *,
    date: str,
    cycle: str,
    method: str,
    output_path: Path,
) -> None:
    """Plot paired error-magnitude distributions and their pointwise difference."""
    cartesian_samples = cartesian_error[np.isfinite(cartesian_error)]
    polar_samples = polar_error[np.isfinite(polar_error)]
    difference_samples = difference[np.isfinite(difference)]
    if not cartesian_samples.size or not polar_samples.size:
        raise ValueError("No valid wind-error samples are available to plot")

    positive_samples = (
        cartesian_samples[cartesian_samples > 0],
        polar_samples[polar_samples > 0],
    )
    nonzero_errors = [samples for samples in positive_samples if samples.size]
    if nonzero_errors:
        min_error = min(float(samples.min()) for samples in nonzero_errors)
        max_error = max(float(samples.max()) for samples in nonzero_errors)
        if min_error == max_error:
            min_error /= 1.05
            max_error *= 1.05
        error_bins = np.geomspace(min_error, max_error, 81)

    max_difference = float(np.max(np.abs(difference_samples)))
    difference_limit = max_difference if max_difference > 0 else 1.0
    difference_bins = np.linspace(-difference_limit, difference_limit, 81)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for name, samples, positive, color in zip(
        ("Cartesian (U/V)", "Polar (speed/direction)"),
        (cartesian_samples, polar_samples),
        positive_samples,
        ("tab:blue", "tab:orange"),
        strict=True,
    ):
        label = (
            f"{name}: mean={np.mean(samples):.3g}, "
            f"median={np.median(samples):.3g}, "
            f"P95={np.percentile(samples, 95):.3g}; "
            f"positive={positive.size:,}/{samples.size:,}"
        )
        if positive.size:
            axes[0].hist(
                positive,
                bins=error_bins,
                density=True,
                histtype="step",
                linewidth=1.8,
                color=color,
                label=label,
            )
        else:
            axes[0].plot([], [], color=color, label=label)

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("6-hour interpolation error vs 3-hour forecast")
    axes[0].set_xlabel("Positive vector error magnitude (m/s; zeros omitted)")
    axes[0].set_ylabel("Probability density (log scale)")
    if not nonzero_errors:
        axes[0].set_xlim(1e-6, 1.0)
        axes[0].set_ylim(1e-6, 1.0)
        axes[0].text(
            0.5,
            0.5,
            "All error magnitudes are zero",
            ha="center",
            va="center",
            transform=axes[0].transAxes,
        )
    axes[0].legend(fontsize="small")

    axes[1].hist(
        difference_samples,
        bins=difference_bins,
        density=True,
        color="tab:purple",
        alpha=0.75,
        label=(
            "Cartesian error - polar error\n"
            f"mean={np.mean(difference_samples):.3g}, "
            f"median={np.median(difference_samples):.3g}"
        ),
    )
    axes[1].axvline(0.0, color="black", linewidth=1)
    axes[1].set_xscale("symlog", linthresh=max(max_difference * 1e-3, 1e-12))
    axes[1].set_yscale("log")
    axes[1].set_title("Pointwise difference (signed; symlog x)")
    axes[1].set_xlabel("Cartesian error - polar error (m/s; positive favors polar)")
    axes[1].set_ylabel("Probability density (log scale)")
    axes[1].legend(fontsize="small")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(
        f"IFS {date} {cycle}z {method} interpolation "
        f"(N={difference_samples.size:,} valid forecast-time/grid samples)"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Load IFS winds, compare coordinate representations, and save a plot."""
    parser = _parse_args()
    args = parser.parse_args(argv)
    try:
        run_date = datetime.strptime(args.date, "%Y%m%d").date()
    except ValueError:
        parser.error("--date must use YYYYMMDD format")

    if args.wind_path is not None:
        input_path = args.wind_path
        v_wind_path = args.v_wind_path
    else:
        if args.v_wind_path is not None:
            parser.error("--v-wind-path requires --wind-path")
        filename = f"{run_date:%Y%m%d}_{args.cycle}z.grib2"
        input_path = args.data_root / "enfo" / "10u" / filename
        v_wind_path = args.data_root / "enfo" / "10v" / filename

    paths_to_check = [input_path]
    if v_wind_path is not None:
        paths_to_check.append(v_wind_path)
    missing_paths = [path for path in paths_to_check if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing IFS forecast file(s): "
            + ", ".join(str(path) for path in missing_paths)
        )

    hours, _lats, _lons, u, v = load_ensemble_wind(
        input_path,
        v_path=v_wind_path,
        ensemble_member=args.ensemble_member,
        lon_bounds=(args.lon_min, args.lon_max),
        lat_bounds=(args.lat_min, args.lat_max),
        max_hours=args.max_hours,
    )
    wind_fields = {
        representation: resample_wind_at_resolutions(
            hours,
            u,
            v,
            resolutions_h=(6.0, 3.0),
            method=args.method,
            wind_representation=representation,
        )
        for representation in ("components", "speed_direction")
    }
    cartesian_error, polar_error, difference, _valid = _calculate_discrepancies(
        *wind_fields["components"][3.0],
        *wind_fields["components"][6.0],
        *wind_fields["speed_direction"][6.0],
    )
    _plot_discrepancies(
        cartesian_error,
        polar_error,
        difference,
        date=f"{run_date:%Y%m%d}",
        cycle=args.cycle,
        method=args.method,
        output_path=args.output,
    )
    print(f"Saved coordinate comparison: {args.output}")


if __name__ == "__main__":
    main()
