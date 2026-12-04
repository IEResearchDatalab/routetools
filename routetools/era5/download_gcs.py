"""Download ERA5 data from Google Cloud Storage (Zarr format).

Accesses ERA5 reanalysis data from the WeatherBench2 / Pangeo archive
hosted on Google Cloud.  No API key is required — the data is publicly
accessible.

References
----------
- WeatherBench2: https://weatherbench2.readthedocs.io/
- ERA5 on GCS: gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3
"""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    import xarray as xr

logger = logging.getLogger(__name__)

# Google Cloud Storage paths for ERA5 (ARCO-ERA5, 0.25° hourly)
GCS_ERA5_SINGLE_LEVEL = (
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)

# Route corridor bounds: {name: (lat_min, lat_max, lon_min, lon_max)}
# Longitudes in 0..360 convention for the Pacific to handle antimeridian.
CORRIDORS: dict[str, tuple[float, float, float, float]] = {
    "atlantic": (25.0, 60.0, -80.0, 10.0),
    "pacific": (15.0, 55.0, 120.0, 240.0),
}

# ERA5 variable names in the ARCO-ERA5 Zarr archive
WIND_U_VAR = "10m_u_component_of_wind"
WIND_V_VAR = "10m_v_component_of_wind"
WAVE_HS_VAR = "significant_height_of_combined_wind_waves_and_swell"
WAVE_DIR_VAR = "mean_wave_direction"


def _ensure_deps() -> None:
    """Check that xarray, gcsfs, and zarr are available."""
    missing = []
    for pkg in ("xarray", "gcsfs", "zarr"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise ImportError(
            f"The following packages are required for GCS downloads: "
            f"{', '.join(missing)}.  Install them with:\n"
            f"  pip install {' '.join(missing)}"
        )


def _open_era5_zarr(variables: list[str]) -> xr.Dataset:
    """Open the ERA5 Zarr store on GCS and select the given variables.

    Uses ``drop_variables`` to avoid loading metadata for the ~270
    other ERA5 fields, which cuts memory from ~16 GB to ~300 MB.
    """
    import gcsfs
    import xarray as xr

    fs = gcsfs.GCSFileSystem(token="anon")
    store_path = GCS_ERA5_SINGLE_LEVEL.removeprefix("gs://")

    # List top-level entries to discover all variable/coordinate names
    entries = fs.ls(store_path, detail=False)
    all_names = [
        e.split("/")[-1] for e in entries if not e.split("/")[-1].startswith(".")
    ]

    # Keep only the requested variables + coordinate dimensions
    coord_names = {"time", "valid_time", "latitude", "longitude", "lat", "lon"}
    keep = set(variables) | coord_names
    drop = [n for n in all_names if n not in keep]

    store = fs.get_mapper(GCS_ERA5_SINGLE_LEVEL)
    ds = xr.open_zarr(store, consolidated=True, drop_variables=drop)
    return ds[variables]


def _detect_time_dim(ds: xr.Dataset) -> str:
    """Return the name of the time dimension ('time' or 'valid_time')."""
    for name in ("time", "valid_time"):
        if name in ds.dims or name in ds.coords:
            return name
    raise KeyError(
        f"Cannot find time dimension in dataset. "
        f"Available dims: {list(ds.dims)}, coords: {list(ds.coords)}"
    )


def _normalize_time_dim(ds: xr.Dataset) -> xr.Dataset:
    """Rename the time dimension to 'valid_time' for CDS compatibility."""
    time_dim = _detect_time_dim(ds)
    if time_dim != "valid_time":
        ds = ds.rename({time_dim: "valid_time"})
    return ds


def _select_corridor(
    ds: xr.Dataset,
    corridor: str,
    year: str = "2024",
    months: list[int] | None = None,
    time_step: int = 1,
) -> xr.Dataset:
    """Subset dataset to a corridor, year, and temporal step.

    Parameters
    ----------
    ds : xarray.Dataset
        Full ERA5 dataset.
    corridor : str
        Name of the corridor (``"atlantic"`` or ``"pacific"``).
    year : str
        Year to select.
    months : list[int], optional
        Months to include (1-12). Default: all 12.
    time_step : int
        Hours between time steps (default 1 for hourly).

    Returns
    -------
    xarray.Dataset
        Subset dataset.
    """
    lat_min, lat_max, lon_min, lon_max = CORRIDORS[corridor]
    time_dim = _detect_time_dim(ds)

    # Time selection
    if months is not None:
        first_month = min(months)
        last_month = max(months)
        t_start = f"{year}-{first_month:02d}-01"
        # Use end of last month by selecting up to the start of next month
        if last_month == 12:
            t_end = f"{year}-12-31T23:59:59"
        else:
            t_end = f"{year}-{last_month + 1:02d}-01"
        ds = ds.sel({time_dim: slice(t_start, t_end)})
        # Filter to exact months in case non-contiguous months are requested
        ds = ds.sel({time_dim: ds[time_dim].dt.month.isin(months)})
    else:
        ds = ds.sel({time_dim: slice(f"{year}-01-01", f"{year}-12-31")})
    if time_step > 1:
        # Anchor the step at a fixed epoch, not at the start of the selection,
        # so that months and years downloaded separately join on a uniform
        # time axis even when time_step does not divide 24 (for steps that
        # divide 24 the selection is the same as before).
        epoch = np.datetime64("1970-01-01T00:00", "ns")
        hours = (ds[time_dim].values - epoch) // np.timedelta64(1, "h")
        ds = ds.isel({time_dim: np.flatnonzero(hours % time_step == 0)})

    # Spatial selection
    # ERA5 latitude is typically 90 to -90 (descending)
    lat_dim = "latitude" if "latitude" in ds.dims else "lat"
    lon_dim = "longitude" if "longitude" in ds.dims else "lon"

    lats = ds[lat_dim].values
    lons = ds[lon_dim].values

    # Latitude selection (ERA5 lat is often descending: 90 → -90)
    if lats[0] > lats[-1]:
        lat_slice = slice(lat_max, lat_min)
    else:
        lat_slice = slice(lat_min, lat_max)

    # Determine whether the dataset uses [0, 360) longitudes
    ds_uses_0_360 = float(np.min(lons)) >= 0 and float(np.max(lons)) > 180

    if lon_min < 0 and ds_uses_0_360:
        # Corridor spans negative longitudes but dataset is in [0, 360).
        # E.g. Atlantic (-80, 10) → need [280, 360) ∪ [0, 10] then
        # relabel to [-80, 10].
        import xarray as xr

        lon_min_360 = lon_min % 360  # -80 → 280
        part_west = ds.sel({lat_dim: lat_slice, lon_dim: slice(lon_min_360, 360.0)})
        part_east = ds.sel({lat_dim: lat_slice, lon_dim: slice(0.0, lon_max)})
        ds = xr.concat([part_west, part_east], dim=lon_dim)
        # Relabel longitudes to [-180, 180) convention
        new_lons = ds[lon_dim].values.copy()
        new_lons[new_lons >= 180] -= 360
        ds = ds.assign_coords({lon_dim: new_lons})
    elif lon_max > 180:
        # Pacific-style corridor already in [0, 360) range (e.g. 120–240)
        # Convert dataset lons from [-180, 180] to [0, 360] if needed
        if np.any(lons < 0):
            ds = ds.assign_coords({lon_dim: np.mod(lons, 360)})
            ds = ds.sortby(lon_dim)

        ds = ds.sel({lat_dim: lat_slice, lon_dim: slice(lon_min, lon_max)})
    else:
        # Both corridor and dataset are in compatible ranges
        ds = ds.sel({lat_dim: lat_slice, lon_dim: slice(lon_min, lon_max)})

    return ds


def _save_with_low_memory(ds: xr.Dataset, path: Path) -> None:
    """Save a dask-backed dataset to NetCDF with bounded memory usage.

    Uses a bounded thread pool (16 workers) instead of the default
    scheduler which launches too many concurrent tasks.  This caps
    the number of chunks held in RAM simultaneously while still
    downloading in parallel.
    """
    import dask
    from dask.threaded import get as threaded_get

    with dask.config.set(scheduler=threaded_get, num_workers=16):
        ds.to_netcdf(path)


def _save_in_one_worker(ds: xr.Dataset, path: Path) -> None:
    """Save a dataset to NetCDF with a single dask worker thread.

    Used to merge the month files.  Reading NetCDF and writing NetCDF in one
    threaded dask graph with several workers can deadlock: xarray takes the
    HDF5 and netCDF-C locks in an order that differs between the reader and
    the writer in some processes.  One worker runs the tasks one after the
    other.  It is not the calling thread, so a Ctrl-C cannot interrupt the
    worker inside xarray's locks and leave them held for the rest of an
    interactive session.  The month files are on local disk, so more
    threads would not make the merge faster.
    """
    import dask

    with dask.config.set(scheduler="threads", num_workers=1):
        ds.to_netcdf(path)


def _part_path(path: Path) -> Path:
    """Return the temporary name a file is written to before it is complete."""
    return path.with_name(path.name + ".part")


def _remove_quietly(path: Path) -> None:
    """Delete *path* if it exists, without raising.

    Used on cleanup paths, where an error must never replace the one being
    handled.
    """
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _save_atomic(
    ds: xr.Dataset,
    path: Path,
    save: Callable[[xr.Dataset, Path], None] | None = None,
) -> None:
    """Save *ds* to *path* only if the whole write succeeds.

    The data are written to ``<path>.part`` with *save* (by default
    :func:`_save_with_low_memory`) and renamed to *path* at the end, so a
    failed or interrupted write never leaves a file under the final name,
    which later runs would trust as complete.
    """
    if save is None:
        save = _save_with_low_memory
    part = _part_path(path)
    _remove_quietly(part)
    try:
        save(ds, part)
    except BaseException:
        _remove_quietly(part)
        raise
    part.replace(path)


def _download_by_month(
    variables: list[str],
    field: str,
    corridor: str,
    year: str,
    months: list[int],
    time_step: int,
    output_path: Path,
) -> None:
    """Download data month-by-month to bound peak memory usage.

    Opens a fresh Zarr connection per month so the dask graph stays small,
    writes each month to a temporary NetCDF file, then concatenates them
    into the final output.

    Every file is written atomically (see :func:`_save_atomic`): a month
    file exists only once it is complete, and the output only once the
    merge has succeeded.  If a month fails, the error propagates, the
    months already finished are kept, and a later call with the same
    arguments downloads only the missing months.  The temporary files are
    removed after a successful merge.
    """
    import xarray as xr

    tmp_dir = output_path.parent / f"_tmp_{output_path.stem}_{time_step}h"
    tmp_dir.mkdir(exist_ok=True)
    tmp_files: list[Path] = []

    try:
        for month in months:
            tmp_path = tmp_dir / f"m{month:02d}.nc"
            if tmp_path.exists():
                logger.info("  Month %02d/%s already downloaded", month, year)
                tmp_files.append(tmp_path)
                continue
            logger.info("  Month %02d/%s ...", month, year)
            ds = _open_era5_zarr(variables)
            ds = _select_corridor(ds, corridor, year, [month], time_step)
            ds = _normalize_time_dim(ds)
            _save_atomic(ds, tmp_path)
            del ds
            tmp_files.append(tmp_path)

        # Concatenate monthly files into final output
        logger.info("  Merging %d monthly files ...", len(tmp_files))
        ds_merged = xr.open_mfdataset(tmp_files, combine="by_coords")
        try:
            _save_atomic(ds_merged, output_path, save=_save_in_one_worker)
        finally:
            ds_merged.close()
    except BaseException:
        if tmp_files:
            logger.warning(
                "Could not finish %s; keeping %d finished month(s) in %s. "
                "A new run with the same arguments reuses them and downloads "
                "only the months that are missing.",
                output_path.name,
                len(tmp_files),
                tmp_dir,
            )
        else:
            with contextlib.suppress(OSError):
                tmp_dir.rmdir()
        raise

    # Success: the temporary files are no longer needed.
    for f in tmp_files:
        _remove_quietly(f)
    with contextlib.suppress(OSError):
        tmp_dir.rmdir()


def _output_filename(
    output_dir: Path,
    field: str,
    corridor: str,
    year: str,
    months: list[int] | None = None,
) -> Path:
    """Build the output filename, including month range for partial years."""
    if months is not None and sorted(months) != list(range(1, 13)):
        m_min, m_max = min(months), max(months)
        suffix = f"{m_min:02d}" if m_min == m_max else f"{m_min:02d}-{m_max:02d}"
        return output_dir / f"era5_{field}_{corridor}_{year}_{suffix}.nc"
    return output_dir / f"era5_{field}_{corridor}_{year}.nc"


def download_era5_wind_gcs(
    output_dir: str | Path = "data/era5",
    corridor: str = "atlantic",
    year: str = "2024",
    months: list[int] | None = None,
    time_step: int = 1,
) -> Path:
    """Download ERA5 10-m wind data from GCS and save as NetCDF.

    Parameters
    ----------
    output_dir : str or Path
        Output directory.
    corridor : str
        Route corridor name.
    year : str
        Year to download.
    months : list[int], optional
        Months to include (1-12). Default: all 12.
    time_step : int
        Hours between time steps (default 1 for hourly).

    Returns
    -------
    Path
        Path to saved NetCDF file.
    """
    _ensure_deps()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = _output_filename(output_dir, "wind", corridor, year, months)

    if filename.exists():
        logger.info("File already exists, skipping: %s", filename)
        return filename

    dl_months = months if months is not None else list(range(1, 13))

    if len(dl_months) == 1:
        # Single month — download directly without temp files
        logger.info("Opening ERA5 wind data on GCS for %s/%s ...", corridor, year)
        ds = _open_era5_zarr([WIND_U_VAR, WIND_V_VAR])
        ds = _select_corridor(ds, corridor, year, dl_months, time_step)
        ds = _normalize_time_dim(ds)
        logger.info("Downloading and saving to %s ...", filename)
        _save_atomic(ds, filename)
    else:
        logger.info(
            "Downloading ERA5 wind for %s/%s (%d months) ...",
            corridor,
            year,
            len(dl_months),
        )
        _download_by_month(
            [WIND_U_VAR, WIND_V_VAR],
            "wind",
            corridor,
            year,
            dl_months,
            time_step,
            filename,
        )

    logger.info("Saved: %s (%.1f MB)", filename, filename.stat().st_size / 1e6)
    return filename


def download_era5_waves_gcs(
    output_dir: str | Path = "data/era5",
    corridor: str = "atlantic",
    year: str = "2024",
    months: list[int] | None = None,
    time_step: int = 1,
) -> Path:
    """Download ERA5 wave data (Hs + direction) from GCS and save as NetCDF.

    Parameters
    ----------
    output_dir : str or Path
        Output directory.
    corridor : str
        Route corridor name.
    year : str
        Year to download.
    months : list[int], optional
        Months to include (1-12). Default: all 12.
    time_step : int
        Hours between time steps (default 1 for hourly).

    Returns
    -------
    Path
        Path to saved NetCDF file.
    """
    _ensure_deps()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = _output_filename(output_dir, "waves", corridor, year, months)

    if filename.exists():
        logger.info("File already exists, skipping: %s", filename)
        return filename

    dl_months = months if months is not None else list(range(1, 13))

    if len(dl_months) == 1:
        # Single month — download directly without temp files
        logger.info("Opening ERA5 wave data on GCS for %s/%s ...", corridor, year)
        ds = _open_era5_zarr([WAVE_HS_VAR, WAVE_DIR_VAR])
        ds = _select_corridor(ds, corridor, year, dl_months, time_step)
        ds = _normalize_time_dim(ds)
        logger.info("Downloading and saving to %s ...", filename)
        _save_atomic(ds, filename)
    else:
        logger.info(
            "Downloading ERA5 waves for %s/%s (%d months) ...",
            corridor,
            year,
            len(dl_months),
        )
        _download_by_month(
            [WAVE_HS_VAR, WAVE_DIR_VAR],
            "waves",
            corridor,
            year,
            dl_months,
            time_step,
            filename,
        )

    logger.info("Saved: %s (%.1f MB)", filename, filename.stat().st_size / 1e6)
    return filename


def download_all_gcs(
    output_dir: str | Path = "data/era5",
    year: str = "2024",
    months: list[int] | None = None,
    corridors: list[str] | None = None,
    time_step: int = 1,
) -> list[Path]:
    """Download all ERA5 data needed for SWOPP3 from GCS.

    Parameters
    ----------
    output_dir : str or Path
        Output directory.
    year : str
        Year to download.
    months : list[int], optional
        Months to include (1-12). Default: all 12.
    corridors : list[str], optional
        Corridors to download (default: both).
    time_step : int
        Hours between time steps.

    Returns
    -------
    list[Path]
        Paths to all downloaded NetCDF files.
    """
    corridors = corridors or ["atlantic", "pacific"]
    files: list[Path] = []
    for corridor in corridors:
        files.append(
            download_era5_wind_gcs(
                output_dir=output_dir,
                corridor=corridor,
                year=year,
                months=months,
                time_step=time_step,
            )
        )
        files.append(
            download_era5_waves_gcs(
                output_dir=output_dir,
                corridor=corridor,
                year=year,
                months=months,
                time_step=time_step,
            )
        )
    return files
