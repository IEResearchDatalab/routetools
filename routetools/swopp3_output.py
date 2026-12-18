"""SWOPP3 output formatters — File A (energy summary) and File B (tracks).

Produces CSV files in the exact format required by the SWOPP3 competition.

**File A** — one CSV per case, 366 rows (one per departure):

    departure_time_utc, arrival_time_utc, energy_cons_mwh,
    max_wind_mps, max_hs_m, sailed_distance_nm, details_filename

**File B** — one CSV per departure (referenced by ``details_filename``):

    time_utc, lat_deg, lon_deg

Naming convention::

    IEUniversity-{submission}-{casename}.csv      (File A)
    IEUniversity-{submission}-{casename}-{dep}.csv (File B)
"""

from __future__ import annotations

import csv
import errno
import json
import os
import secrets
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import jax.numpy as jnp

from routetools._cost.haversine import (
    curve_distance_nm,
    unwrap_curve_longitudes,
    waypoint_times_uniform,
)

if TYPE_CHECKING:
    import pandas as pd

# SWOPP3 datetime format
_DTFMT = "%Y-%m-%d %H:%M:%S"

# Team identifier
TEAM = "IEUniversity"

__all__ = [
    "TEAM",
    "file_a_row",
    "resolve_file_a_path",
    "resolve_file_b_path",
    "read_file_a_dataframe",
    "read_file_b_dataframe",
    "write_file_a",
    "write_file_b",
    "sailed_distance_nm",
    "waypoint_times",
    "ROUTE_STAGE_FILE",
    "RouteStageError",
    "read_route_stage",
    "write_route_stage",
]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def sailed_distance_nm(curve: jnp.ndarray) -> float:
    """Total sailed distance in nautical miles.

    Parameters
    ----------
    curve : jnp.ndarray
        Shape ``(L, 2)`` with ``(lon, lat)`` in degrees.

    Returns
    -------
    float
        Distance in nautical miles.
    """
    return curve_distance_nm(curve)


def waypoint_times(
    curve: jnp.ndarray,
    departure: datetime,
    passage_hours: float,
) -> list[datetime]:
    """Compute UTC timestamps at each waypoint assuming constant speed.

    Distributes waypoints uniformly in time over the passage duration.

    Parameters
    ----------
    curve : jnp.ndarray
        Shape ``(L, 2)`` waypoints in ``(lon, lat)`` order.
    departure : datetime
        Departure time (UTC).
    passage_hours : float
        Total passage time in hours.

    Returns
    -------
    list[datetime]
        ``L`` UTC datetimes, one per waypoint.

    Raises
    ------
    ValueError
        If *curve* has no waypoints.
    """
    return waypoint_times_uniform(curve, departure, passage_hours)


def resolve_file_a_path(
    input_dir: str | Path,
    casename: str,
    submission: int | None = None,
) -> Path:
    """Resolve File A path for a case.

    When *submission* is ``None``, returns the latest submission for the case.
    """
    input_dir = Path(input_dir)
    if submission is None:
        pattern = f"{TEAM}-*-{casename}.csv"
        candidates = sorted(input_dir.glob(pattern))
        if not candidates:
            raise FileNotFoundError(
                f"No summary CSV found for case '{casename}' in '{input_dir}'. "
                f"Tried pattern '{pattern}'."
            )

        def _submission_key(path: Path) -> int:
            parts = path.stem.split("-")
            if len(parts) >= 3:
                try:
                    return int(parts[1])
                except ValueError:
                    return -1
            return -1

        candidates.sort(key=lambda path: (_submission_key(path), path.name))
        return candidates[-1]

    path = input_dir / file_a_name(submission, casename)
    if not path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {path}")
    return path


def resolve_file_b_path(
    input_dir: str | Path,
    filename: str,
) -> Path:
    """Resolve File B path from details filename."""
    path = Path(input_dir) / "tracks" / filename
    if not path.exists():
        raise FileNotFoundError(f"Track CSV not found: {path}")
    return path


def read_file_a_dataframe(
    input_dir: str | Path,
    casename: str,
    submission: int | None = None,
) -> pd.DataFrame:
    """Read a File A CSV into a pandas DataFrame."""
    import pandas as pd

    path = resolve_file_a_path(input_dir, casename, submission=submission)
    return pd.read_csv(path, parse_dates=["departure_time_utc", "arrival_time_utc"])


def read_file_b_dataframe(
    input_dir: str | Path,
    filename: str,
) -> pd.DataFrame:
    """Read a File B CSV into a pandas DataFrame."""
    import pandas as pd

    path = resolve_file_b_path(input_dir, filename)
    return pd.read_csv(path, parse_dates=["time_utc"])


# ---------------------------------------------------------------------------
# File A — Energy summary
# ---------------------------------------------------------------------------
def file_a_row(
    departure: datetime,
    passage_hours: float,
    energy_mwh: float,
    max_wind_mps: float,
    max_hs_m: float,
    distance_nm: float,
    details_filename: str,
) -> dict[str, str]:
    """Build one row of File A as a dict.

    Parameters
    ----------
    departure : datetime
        Departure time UTC.
    passage_hours : float
        Passage time in hours.
    energy_mwh : float
        Total energy consumption in MWh.
    max_wind_mps : float
        Maximum true wind speed encountered (m/s).
    max_hs_m : float
        Maximum significant wave height encountered (m).
    distance_nm : float
        Sailed distance in nautical miles.
    details_filename : str
        Name of the corresponding File B CSV.

    Returns
    -------
    dict[str, str]
        Column-name → string-value mapping.
    """
    arrival = departure + timedelta(hours=passage_hours)
    return {
        "departure_time_utc": departure.strftime(_DTFMT),
        "arrival_time_utc": arrival.strftime(_DTFMT),
        "energy_cons_mwh": f"{energy_mwh:.6f}",
        "max_wind_mps": f"{max_wind_mps:.4f}",
        "max_hs_m": f"{max_hs_m:.4f}",
        "sailed_distance_nm": f"{distance_nm:.4f}",
        "details_filename": details_filename,
    }


_FILE_A_COLUMNS = [
    "departure_time_utc",
    "arrival_time_utc",
    "energy_cons_mwh",
    "max_wind_mps",
    "max_hs_m",
    "sailed_distance_nm",
    "details_filename",
]


def file_a_name(submission: int, casename: str) -> str:
    """Generate the File A filename.

    Parameters
    ----------
    submission : int
        Submission number (e.g. 1, 2, …).
    casename : str
        Case name (e.g. ``"AO_WPS"``).

    Returns
    -------
    str
        Filename like ``IEUniversity-1-AO_WPS.csv``.
    """
    return f"{TEAM}-{submission}-{casename}.csv"


def write_file_a(
    rows: list[dict[str, str]],
    path: str | Path,
) -> Path:
    """Write a File A CSV.

    Parameters
    ----------
    rows : list[dict]
        List of row dicts (from :func:`file_a_row`).
    path : str or Path
        Output file path.

    Returns
    -------
    Path
        The written path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FILE_A_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# File B — Track coordinates
# ---------------------------------------------------------------------------
_FILE_B_COLUMNS = ["time_utc", "lat_deg", "lon_deg"]


def file_b_name(submission: int, casename: str, departure: datetime) -> str:
    """Generate the File B filename.

    Parameters
    ----------
    submission : int
        Submission number.
    casename : str
        Case name (e.g. ``"AO_WPS"``).
    departure : datetime
        Departure date.

    Returns
    -------
    str
        Filename like ``IEUniversity-1-AO_WPS-20240101.csv``.
    """
    date_str = departure.strftime("%Y%m%d")
    return f"{TEAM}-{submission}-{casename}-{date_str}.csv"


def write_file_b(
    curve: jnp.ndarray,
    times: list[datetime],
    path: str | Path,
) -> Path:
    """Write a File B (track) CSV.

    Parameters
    ----------
    curve : jnp.ndarray
        Shape ``(L, 2)`` with ``(lon, lat)`` in degrees.
    times : list[datetime]
        ``L`` UTC timestamps (one per waypoint).
    path : str or Path
        Output file path.

    Returns
    -------
    Path
        The written path.

    Notes
    -----
    Every track is written in the form of the runner's routes: longitudes
    continuous across the antimeridian, the first one in ``[-180, 180)``
    (see :func:`routetools._cost.haversine.unwrap_curve_longitudes`).
    Atlantic tracks then lie in ``[-180, 0]`` and Pacific ones run from
    about 140 to 240, the longitude forms of the ERA5 files (Atlantic -80
    to 10, Pacific 120 to 240), so an evaluator that compares longitudes
    with its grid (the Codabench scorer) reads every File B the same way.
    The runner's routes are already in this form and are written unchanged;
    a track in another form (``[-180, 180]`` across the antimeridian, or
    ``[0, 360)`` in the Atlantic) is moved by multiples of 360 degrees.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    L = curve.shape[0]
    if len(times) != L:
        raise ValueError(f"Expected {L} times, got {len(times)}")

    curve = unwrap_curve_longitudes(curve)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FILE_B_COLUMNS)
        writer.writeheader()
        for i in range(L):
            writer.writerow(
                {
                    "time_utc": times[i].strftime(_DTFMT),
                    "lat_deg": f"{float(curve[i, 1]):.6f}",
                    "lon_deg": f"{float(curve[i, 0]):.6f}",
                }
            )
    return path


# ---------------------------------------------------------------------------
# Route stage marker
# ---------------------------------------------------------------------------
ROUTE_STAGE_FILE = "route_stage.json"
# link() errors that mean the file system has no hard links
_NO_HARD_LINKS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})


class RouteStageError(ValueError):
    """A folder's route stage forbids an FMS stage, or its record is invalid."""


def read_route_stage(output_dir: str | Path) -> bool | None:
    """Return whether FMS refined the optimised routes in *output_dir*.

    Reads ``route_stage.json``, written by :func:`write_route_stage`.
    Returns ``None`` when the directory has no marker (older outputs, or
    folders combined without it), so the stage is unknown.

    Raises
    ------
    RouteStageError
        If the marker is not JSON of the form ``{"fms_applied": true}`` or
        ``{"fms_applied": false}``.
    """
    path = Path(output_dir) / ROUTE_STAGE_FILE
    if not path.exists():
        return None
    expected = '{"fms_applied": true} or {"fms_applied": false}'
    try:
        value = json.loads(path.read_text())["fms_applied"]
    except (ValueError, KeyError, TypeError) as exc:
        raise RouteStageError(f"{path} is not {expected}") from exc
    if not isinstance(value, bool):
        raise RouteStageError(f"{path} is not {expected}: fms_applied is {value!r}")
    return value


def write_route_stage(output_dir: str | Path, *, fms_applied: bool) -> Path:
    """Record whether FMS refined the optimised routes in *output_dir*.

    The SWOPP3 runner and ``scripts/swopp3/swopp3_apply_fms.py`` write it, so
    that a later FMS stage can refuse routes that FMS already refined. The
    record is written once: completed in a temporary file of its own, then
    linked into place, which fails if another writer got there first. So a
    reader never sees half of it, and of two writers with different stages
    on one new directory, one is refused. (On a file system without hard
    links the record replaces any other, so that guarantee does not hold.)
    A directory that already records this stage is left as it is.

    Raises
    ------
    TypeError
        If *fms_applied* is not a bool.
    RouteStageError
        If *output_dir* already records the other stage (one directory must
        not mix refined and unrefined routes), or holds an invalid record.
    """
    if not isinstance(fms_applied, bool):
        raise TypeError(f"fms_applied must be a bool, got {fms_applied!r}")
    recorded = read_route_stage(output_dir)
    _refuse_other_stage(output_dir, recorded, fms_applied=fms_applied)
    path = Path(output_dir) / ROUTE_STAGE_FILE
    if recorded is not None:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{ROUTE_STAGE_FILE}.{secrets.token_hex(8)}.partial")
    try:
        partial.write_text(json.dumps({"fms_applied": fms_applied}) + "\n")
        try:
            # Unlike a replace, a link never overwrites another writer's record
            os.link(partial, path)
        except FileExistsError:
            pass  # another writer recorded a stage first: compared below
        except OSError as exc:
            if exc.errno not in _NO_HARD_LINKS:
                raise
            os.replace(partial, path)  # no two-writer guarantee without links
    finally:
        partial.unlink(missing_ok=True)
    _refuse_other_stage(
        output_dir, read_route_stage(output_dir), fms_applied=fms_applied
    )
    return path


def _refuse_other_stage(
    output_dir: str | Path, recorded: bool | None, *, fms_applied: bool
) -> None:
    """Raise if *output_dir* records the other route stage."""
    if recorded is not None and recorded != fms_applied:
        raise RouteStageError(
            f"{output_dir} holds routes with fms_applied={recorded}; write the "
            f"routes with fms_applied={fms_applied} to another directory"
        )
