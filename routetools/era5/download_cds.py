"""Download ERA5 data from the Copernicus Climate Data Store (CDS).

Requires the ``cdsapi`` package and valid CDS API credentials.
See https://cds.climate.copernicus.eu/how-to-api for setup instructions.

The functions in this module download ERA5 reanalysis single-level and wave
data for the route corridors needed by SWOPP3 and store them as NetCDF files.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Route corridor bounding boxes (North, West, South, East)
# With generous padding around the actual route endpoints.
# ---------------------------------------------------------------------------
CORRIDORS: dict[str, list[float]] = {
    # Atlantic: Santander (43.6, -4.0) → New York (40.6, -69.0)
    # Pad: +10° N/S, +5° E/W
    "atlantic": [60, -80, 25, 10],
    # Pacific: Tokyo (34.8, 140.0) → Los Angeles (34.4, -121.0)
    # Great-circle goes up to ~50°N; pad generously
    # Split into two boxes? No — ERA5 handles wrap-around.
    # We use lon 120E to 240E (== -120W) via 0-360 convention.
    "pacific": [55, 120, 15, 240],
}

# ERA5 variables we need
WIND_VARIABLES = ["10m_u_component_of_wind", "10m_v_component_of_wind"]
WAVE_VARIABLES = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_direction",
]

# Default years / months for SWOPP3 (all of 2024)
DEFAULT_YEAR = "2024"
DEFAULT_MONTHS = [f"{m:02d}" for m in range(1, 13)]
DEFAULT_DAYS = [f"{d:02d}" for d in range(1, 32)]
DEFAULT_TIMES = [f"{h:02d}:00" for h in range(0, 24)]  # hourly


def _normalize_months(months: Sequence[int | str] | None) -> list[str]:
    """Return *months* as zero-padded strings (``1`` and ``"1"`` -> ``"01"``).

    ``None`` or an empty list means all twelve months, as before.

    Raises
    ------
    TypeError
        If *months* is a single string or integer rather than a list (a
        string such as ``"12"`` would otherwise be read as months 1 and 2),
        or if a month is neither an integer nor a string.
    ValueError
        If a month is not between 1 and 12.
    """
    if isinstance(months, str | int):
        raise TypeError(f"months must be a list of months, not {months!r}")
    if months is None or len(months) == 0:
        return list(DEFAULT_MONTHS)
    normalized = []
    for month in months:
        if isinstance(month, bool) or not isinstance(month, str | Integral):
            raise TypeError(f"months must be integers or strings, not {month!r}")
        number = int(month)
        if not 1 <= number <= 12:
            raise ValueError(f"months must be between 1 and 12, not {month!r}")
        normalized.append(f"{number:02d}")
    return normalized


def _output_filename(
    output_dir: Path,
    field: str,
    corridor: str,
    year: str,
    months: Sequence[int | str],
) -> Path:
    """Build the output filename, including month range for partial years.

    Months may be integers or strings; the name matches the GCS backend's
    (``..._2025_01.nc``, ``..._2025_01-02.nc``, or ``..._2025.nc`` for all
    twelve months).
    """
    sorted_months = sorted(int(m) for m in months)
    if sorted_months != list(range(1, 13)):
        m_min, m_max = sorted_months[0], sorted_months[-1]
        suffix = f"{m_min:02d}" if m_min == m_max else f"{m_min:02d}-{m_max:02d}"
        return output_dir / f"era5_{field}_{corridor}_{year}_{suffix}.nc"
    return output_dir / f"era5_{field}_{corridor}_{year}.nc"


def _retrieve_atomic(client: Any, request: dict[str, Any], path: Path) -> None:
    """Retrieve an ERA5 request into *path* only if the transfer completes.

    ``cdsapi`` writes to ``<path>.part``, which is renamed to *path* at the
    end, so an interrupted or failed transfer never leaves a file under the
    final name, which later runs would skip as already downloaded.
    """
    part = path.with_name(path.name + ".part")
    with contextlib.suppress(OSError):
        part.unlink(missing_ok=True)
    try:
        client.retrieve("reanalysis-era5-single-levels", request, str(part))
    except BaseException:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        raise
    part.replace(path)


def _ensure_cdsapi() -> Any:
    """Import and return a CDS API client, raising a clear error if missing."""
    try:
        import cdsapi
    except ImportError as exc:
        raise ImportError(
            "The 'cdsapi' package is required for CDS downloads.  "
            "Install it with:  pip install cdsapi\n"
            "Then configure your API key: https://cds.climate.copernicus.eu/how-to-api"
        ) from exc
    return cdsapi.Client()


def download_era5_wind(
    output_dir: str | Path = "data/era5",
    corridor: str = "atlantic",
    year: str = DEFAULT_YEAR,
    months: Sequence[int | str] | None = None,
    days: list[str] | None = None,
    times: list[str] | None = None,
    grid: list[float] | None = None,
) -> Path:
    """Download ERA5 10-m wind components for a route corridor.

    Parameters
    ----------
    output_dir : str or Path
        Directory to store downloaded files.
    corridor : str
        One of ``"atlantic"`` or ``"pacific"``.
    year : str
        Year to download (default ``"2024"``).
    months : list[int] or list[str], optional
        Months, as integers or strings (default: all 12).
    days : list[str], optional
        Days (default: all 31).
    times : list[str], optional
        Hours in ``"HH:00"`` format (default: hourly).
    grid : list[float], optional
        ``[lat_res, lon_res]`` in degrees (default ``[0.25, 0.25]``).

    Returns
    -------
    Path
        Path to the downloaded NetCDF file.
    """
    months = _normalize_months(months)  # before anything is created
    client = _ensure_cdsapi()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    days = days or DEFAULT_DAYS
    times = times or DEFAULT_TIMES
    grid = grid or [0.25, 0.25]

    area = CORRIDORS[corridor]
    filename = _output_filename(output_dir, "wind", corridor, year, months)

    if filename.exists():
        logger.info("File already exists, skipping download: %s", filename)
        return filename

    logger.info(
        "Downloading ERA5 wind data for %s corridor, year %s ...", corridor, year
    )

    _retrieve_atomic(
        client,
        {
            "product_type": "reanalysis",
            "variable": WIND_VARIABLES,
            "year": year,
            "month": months,
            "day": days,
            "time": times,
            "area": area,
            "grid": grid,
            "data_format": "netcdf",
        },
        filename,
    )

    logger.info("Downloaded: %s", filename)
    return filename


def download_era5_waves(
    output_dir: str | Path = "data/era5",
    corridor: str = "atlantic",
    year: str = DEFAULT_YEAR,
    months: Sequence[int | str] | None = None,
    days: list[str] | None = None,
    times: list[str] | None = None,
    grid: list[float] | None = None,
) -> Path:
    """Download ERA5 wave data (Hs and mean direction) for a route corridor.

    Parameters
    ----------
    output_dir : str or Path
        Directory to store downloaded files.
    corridor : str
        One of ``"atlantic"`` or ``"pacific"``.
    year : str
        Year to download (default ``"2024"``).
    months : list[int] or list[str], optional
        Months, as integers or strings (default: all 12).
    days : list[str], optional
        Days (default: all 31).
    times : list[str], optional
        Hours in ``"HH:00"`` format (default: hourly).
    grid : list[float], optional
        ``[lat_res, lon_res]`` in degrees (default ``[0.25, 0.25]``).

    Returns
    -------
    Path
        Path to the downloaded NetCDF file.
    """
    months = _normalize_months(months)  # before anything is created
    client = _ensure_cdsapi()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    days = days or DEFAULT_DAYS
    times = times or DEFAULT_TIMES
    grid = grid or [0.25, 0.25]

    area = CORRIDORS[corridor]
    filename = _output_filename(output_dir, "waves", corridor, year, months)

    if filename.exists():
        logger.info("File already exists, skipping download: %s", filename)
        return filename

    logger.info(
        "Downloading ERA5 wave data for %s corridor, year %s ...", corridor, year
    )

    _retrieve_atomic(
        client,
        {
            "product_type": "reanalysis",
            "variable": WAVE_VARIABLES,
            "year": year,
            "month": months,
            "day": days,
            "time": times,
            "area": area,
            "grid": grid,
            "data_format": "netcdf",
        },
        filename,
    )

    logger.info("Downloaded: %s", filename)
    return filename


def download_all(
    output_dir: str | Path = "data/era5",
    year: str = DEFAULT_YEAR,
    corridors: list[str] | None = None,
    **kwargs: object,
) -> list[Path]:
    """Download all ERA5 data needed for SWOPP3.

    Downloads wind and wave data for both Atlantic and Pacific corridors.

    Parameters
    ----------
    output_dir : str or Path
        Directory to store downloaded files.
    year : str
        Year to download.
    corridors : list[str], optional
        Corridors to download (default: both).
    **kwargs
        Forwarded to :func:`download_era5_wind` and
        :func:`download_era5_waves`.

    Returns
    -------
    list[Path]
        Paths to all downloaded NetCDF files.
    """
    corridors = corridors or ["atlantic", "pacific"]
    files: list[Path] = []
    for corridor in corridors:
        files.append(
            download_era5_wind(
                output_dir=output_dir, corridor=corridor, year=year, **kwargs
            )
        )
        files.append(
            download_era5_waves(
                output_dir=output_dir, corridor=corridor, year=year, **kwargs
            )
        )
    return files
