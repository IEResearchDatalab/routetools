#!/usr/bin/env python
"""Count missing IFS ensemble values by variable, member, and forecast hour."""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, TextIO

import cartopy.crs as ccrs
import matplotlib
import numpy as np
import xarray as xr

matplotlib.use("Agg")

import matplotlib.pyplot as plt

DEFAULT_DATA_ROOT = Path("/home/SHARED/weather-routing-data/ensambles")
VARIABLES = (
    ("10u", "enfo", "u10"),
    ("10v", "enfo", "v10"),
    ("swh", "waef", "swh"),
    ("mwd", "waef", "mwd"),
    ("mwp", "waef", "mwp"),
)


class CsvWriter(Protocol):
    """Minimal interface needed from a CSV writer."""

    def writerow(self, row: Sequence[object], /) -> None:
        """Write one CSV record."""


def _parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Count NaN grid values in each IFS ensemble variable, member, "
            "and forecast lead time."
        )
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--date", default="20250101", help="Run date (YYYYMMDD).")
    parser.add_argument("--cycle", choices=("00", "12"), default="00")
    parser.add_argument("--start-hour", type=float, default=0.0)
    parser.add_argument("--end-hour", type=float, default=144.0)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write CSV here instead of to standard output.",
    )
    parser.add_argument(
        "--map-output",
        type=Path,
        help=(
            "Save the spatial NaN-frequency map here "
            "(default: output/ifs_nan_frequency_<date>_<cycle>.png)."
        ),
    )
    return parser


def iter_nan_counts(
    ds: xr.Dataset,
    variable_name: str,
    start_hour: float,
    end_hour: float,
) -> Iterator[tuple[int, float, int, int, np.ndarray]]:
    """Yield NaN count, grid size, and mask per member and selected lead."""
    if variable_name not in ds.data_vars:
        raise KeyError(
            f"GRIB dataset has no {variable_name!r} variable; "
            f"available variables: {list(ds.data_vars)}"
        )
    if "number" not in ds[variable_name].dims or "number" not in ds.coords:
        raise ValueError("GRIB variable has no ensemble-member ('number') dimension")
    if "step" not in ds.coords:
        raise KeyError("GRIB dataset has no forecast lead-time ('step') coordinate")

    hours = np.asarray(ds["step"].values / np.timedelta64(1, "h"), dtype=np.float64)
    selected_steps = np.flatnonzero((hours >= start_hour) & (hours <= end_hour))
    if selected_steps.size == 0:
        raise ValueError(
            f"No forecast lead times fall within {start_hour:g}–{end_hour:g} hours"
        )

    members = np.asarray(ds["number"].values)
    for member_index, member in enumerate(members):
        for step_index in selected_steps:
            values = np.asarray(
                ds[variable_name].isel(number=member_index, step=step_index).values
            )
            nan_mask = np.isnan(values)
            yield (
                int(member),
                float(hours[step_index]),
                int(np.count_nonzero(nan_mask)),
                int(values.size),
                nan_mask,
            )


def _write_variable_counts(
    writer: CsvWriter,
    path: Path,
    short_name: str,
    variable_name: str,
    start_hour: float,
    end_hour: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    try:
        importlib.import_module("cfgrib")
    except ImportError as exc:
        raise ImportError(
            "Reading IFS GRIB files requires cfgrib. Install it with "
            "'uv sync --extra ifs'."
        ) from exc

    dataset = xr.open_dataset(
        path,
        engine="cfgrib",
        backend_kwargs={
            "indexpath": "",
            "filter_by_keys": {"shortName": short_name},
        },
    )
    try:
        latitudes = np.asarray(dataset["latitude"].values, dtype=np.float64)
        longitudes = np.asarray(dataset["longitude"].values, dtype=np.float64)
        member_totals: dict[int, list[int]] = {}
        variable_nan_count = 0
        variable_value_count = 0
        nan_grid_counts: np.ndarray | None = None
        sample_count = 0
        for member, hour, nan_count, value_count, nan_mask in iter_nan_counts(
            dataset,
            variable_name,
            start_hour,
            end_hour,
        ):
            if nan_grid_counts is None:
                nan_grid_counts = np.zeros(nan_mask.shape, dtype=np.uint32)
            if nan_mask.shape != nan_grid_counts.shape:
                raise ValueError(f"{short_name} has inconsistent grid shapes")
            nan_grid_counts += nan_mask
            sample_count += 1
            writer.writerow(
                [
                    "lead",
                    short_name,
                    member,
                    f"{hour:g}",
                    nan_count,
                    value_count,
                    f"{100 * nan_count / value_count:.6f}",
                ]
            )
            totals = member_totals.setdefault(member, [0, 0])
            totals[0] += nan_count
            totals[1] += value_count
            variable_nan_count += nan_count
            variable_value_count += value_count

        for member, (nan_count, value_count) in sorted(member_totals.items()):
            writer.writerow(
                [
                    "member_total",
                    short_name,
                    member,
                    "ALL",
                    nan_count,
                    value_count,
                    f"{100 * nan_count / value_count:.6f}",
                ]
            )
        writer.writerow(
            [
                "variable_total",
                short_name,
                "ALL",
                "ALL",
                variable_nan_count,
                variable_value_count,
                f"{100 * variable_nan_count / variable_value_count:.6f}",
            ]
        )
        if nan_grid_counts is None:
            raise ValueError(f"No ensemble member data found for {short_name}")
        return latitudes, longitudes, nan_grid_counts, sample_count
    finally:
        dataset.close()


def plot_nan_frequency_maps(
    results: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
    output_path: Path,
    start_hour: float,
    end_hour: float,
) -> None:
    """Plot how often each grid cell is NaN across members and selected leads."""
    import cartopy.feature as cfeature

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(15, 11),
        subplot_kw={"projection": ccrs.PlateCarree()},
        constrained_layout=True,
    )
    axes_flat = axes.ravel()
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(alpha=0)
    image = None
    expected_lats: np.ndarray | None = None
    expected_lons: np.ndarray | None = None
    sample_count: int | None = None

    for ax, (short_name, (lats, lons, nan_counts, n_samples)) in zip(
        axes_flat,
        results.items(),
        strict=False,
    ):
        if expected_lats is None:
            expected_lats = lats
            expected_lons = lons
            sample_count = n_samples
        elif (
            expected_lons is None
            or not np.array_equal(lats, expected_lats)
            or not np.array_equal(lons, expected_lons)
            or n_samples != sample_count
        ):
            raise ValueError("IFS variables have incompatible grids or sample counts")

        longitude_order = np.argsort((lons + 180.0) % 360.0 - 180.0)
        plot_lons = (lons[longitude_order] + 180.0) % 360.0 - 180.0
        frequency = 100.0 * nan_counts[:, longitude_order] / n_samples
        frequency[frequency == 0] = np.nan
        image = ax.pcolormesh(
            plot_lons,
            lats,
            frequency,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap=cmap,
            vmin=0,
            vmax=100,
        )
        ax.set_global()
        ax.set_facecolor("#dceef8")
        ax.add_feature(cfeature.LAND, facecolor="#eeeeea", zorder=0)
        ax.coastlines(resolution="110m", linewidth=0.45, color="#333333")
        cells_with_nan = np.count_nonzero(nan_counts)
        always_nan_cells = np.count_nonzero(nan_counts == n_samples)
        total_cells = nan_counts.size
        ax.set_title(
            f"{short_name}: {100 * cells_with_nan / total_cells:.1f}% cells "
            f"ever NaN; {100 * always_nan_cells / total_cells:.1f}% always NaN"
        )

    for ax in axes_flat[len(results) :]:
        ax.set_visible(False)
    if image is None:
        raise ValueError("No variables were available to plot")

    fig.suptitle(
        f"IFS NaN frequency across ensemble members and forecast leads "
        f"({start_hour:g}–{end_hour:g} h)\n"
        "Color: percent of member/lead samples that are NaN; "
        "gray: land; blue: ocean"
    )
    fig.colorbar(
        image,
        ax=axes_flat[: len(results)],
        orientation="horizontal",
        label="NaN samples per grid cell (%)",
        pad=0.04,
        shrink=0.8,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Count NaNs across IFS wind and wave ensemble GRIB files."""
    parser = _parse_args()
    args = parser.parse_args(argv)
    if len(args.date) != 8 or not args.date.isdigit():
        parser.error("--date must use YYYYMMDD format")
    if args.start_hour < 0 or args.end_hour < args.start_hour:
        parser.error("hours must satisfy 0 <= --start-hour <= --end-hour")

    map_output = args.map_output or Path(
        f"output/ifs_nan_frequency_{args.date}_{args.cycle}.png"
    )
    output: TextIO
    if args.output is None:
        output = sys.stdout
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output.open("w", newline="", encoding="utf-8")

    try:
        writer = csv.writer(output)
        writer.writerow(
            [
                "record_type",
                "variable",
                "ensemble_member",
                "forecast_hour",
                "nan_count",
                "grid_values",
                "nan_percent",
            ]
        )
        filename = f"{args.date}_{args.cycle}z.grib2"
        map_results = {}
        for short_name, product, variable_name in VARIABLES:
            path = args.data_root / product / short_name / filename
            if not path.is_file():
                raise FileNotFoundError(f"IFS GRIB file not found: {path}")
            print(f"Scanning {short_name}: {path}", file=sys.stderr)
            map_results[short_name] = _write_variable_counts(
                writer,
                path,
                short_name,
                variable_name,
                args.start_hour,
                args.end_hour,
            )
        plot_nan_frequency_maps(
            map_results,
            map_output,
            args.start_hour,
            args.end_hour,
        )
        print(f"Saved NaN frequency map: {map_output}", file=sys.stderr)
    finally:
        if args.output is not None:
            output.close()


if __name__ == "__main__":
    main()
