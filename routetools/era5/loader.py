"""Load ERA5 NetCDF data into JAX-compatible field closures.

The closures returned by the ``load_*`` functions conform to the interface
expected by :func:`routetools.cost.cost_function`:

- **vectorfield** ``(lon, lat, t) -> (u, v)`` — ocean current components.
  For ERA5 wind data this returns 10-m wind components, which can be used
  by a ship performance / polar model.
- **wavefield** ``(lon, lat, t) -> (height, direction)`` — significant wave
  height (m) and mean wave direction (degrees from North).
- **windfield** ``(lon, lat, t) -> (u10, v10)`` — alias for the wind loader,
  separated from "vectorfield" to make the distinction explicit.

The ``t`` coordinate represents *hours elapsed since a reference epoch*
(typically the departure time).  The loader precomputes the mapping from
absolute NetCDF timestamps to a ``[0, N_t)`` integer index so that
interpolation via ``jax.scipy.ndimage.map_coordinates`` works correctly.
Latitude and longitude must be uniform.  The time step may change, as it
does with lead time in forecast files (for example 3-hourly, then
6-hourly), and time is then mapped through the timestamps.  The loaders
raise ``ValueError`` for data with gaps (a step more than twice as long as
the steps next to it), missing timestamps, overlaps with different data,
or files on different grids.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from routetools.interpolate import map_coordinates_cubic, prefilter_cubic
from routetools.vectorfield import time_variant

if TYPE_CHECKING:
    from routetools.land import Land

logger = logging.getLogger(__name__)

_ERA5_FILE_RE = re.compile(
    r"^(?P<prefix>era5_[^_]+_[^_]+_)(?P<year>\d{4})(?:_(?P<suffix>\d{2}(?:-\d{2})?))?\.nc$"
)


# ── helpers ───────────────────────────────────────────────────────────────


def _to_numpy_datetime64(
    value: datetime | str | np.datetime64,
) -> np.datetime64:
    """Normalize supported datetime inputs to ``numpy.datetime64``."""
    if isinstance(value, np.datetime64):
        return value
    return np.datetime64(value)


def _load_dataset(path: str | Path) -> xr.Dataset:
    """Open a NetCDF file with xarray.

    Tries the ``scipy`` engine first (pure-Python, no C-library
    compatibility issues), then falls back to ``netcdf4``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"ERA5 data file not found: {path}")
    last_exc: Exception | None = None
    for engine in ("scipy", "netcdf4", None):
        try:
            return xr.open_dataset(path, engine=engine)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            logger.debug(
                "Failed to open %s with engine %r", path, engine, exc_info=True
            )
            continue
    raise RuntimeError(
        f"Failed to open ERA5 data file {path!s} with engines "
        "('scipy', 'netcdf4', None)"
    ) from last_exc


def loadable_era5_paths(path: Path) -> list[Path]:
    """Return the base ERA5 file plus any next-year continuation files."""
    match = _ERA5_FILE_RE.match(path.name)
    if match is None:
        return [path]

    prefix = match.group("prefix")
    next_year = int(match.group("year")) + 1
    exact_next_year = path.with_name(f"{prefix}{next_year}.nc")
    if exact_next_year.exists():
        return [path, exact_next_year]

    continuation_paths = sorted(path.parent.glob(f"{prefix}{next_year}_*.nc"))
    return [path, *continuation_paths]


def _normalize_time_coord(ds: xr.Dataset) -> xr.Dataset:
    """Rename the time dimension to ``valid_time`` if it is called ``time``.

    CDS downloads produce ``valid_time`` while the GCS Zarr archive uses
    ``time``.  This helper normalises to ``valid_time`` so that multi-file
    concatenation works regardless of provenance.
    """
    if "time" in ds.dims and "valid_time" not in ds.dims:
        ds = ds.rename({"time": "valid_time"})
    return ds


def _load_datasets(
    paths: str | Path | Sequence[str | Path],
    temporal_stride: int = 1,
) -> xr.Dataset:
    """Open one or more NetCDF files and concatenate along the time axis.

    When multiple files are provided they are concatenated in order.  The
    time dimension is normalised to ``valid_time`` before concatenation so
    that files downloaded from CDS (``valid_time``) and GCS (``time``) can
    be freely mixed.

    Parameters
    ----------
    paths : str, Path, or list thereof
        Path(s) to ERA5 NetCDF file(s).
    temporal_stride : int
        Keep every *temporal_stride*-th timestep.  ``1`` loads all
        timesteps (default); ``3`` loads every 3rd timestep, etc.
        Useful for reducing JIT constant-capture size on GPU.

    Raises
    ------
    ValueError
        If several files hold different variables, lie on different
        latitude/longitude grids, or repeat a timestamp with different data.
    """
    if isinstance(paths, str | Path):
        ds = _normalize_time_coord(_load_dataset(paths))
    else:
        datasets = [_normalize_time_coord(_load_dataset(p)) for p in paths]
        if len(datasets) == 1:
            ds = datasets[0]
        else:
            names = [str(p) for p in paths]
            time_name = _get_coord_name(datasets[0], ["valid_time", "time"])
            _check_no_missing_times(datasets, names, time_name)
            # Files must hold the same variables on the same grid: an outer
            # join would pad the missing parts with NaN (read as calm sea).
            datasets = _match_files(datasets, names)
            sources = [
                (n, d[time_name].values) for n, d in zip(names, datasets, strict=True)
            ]
            ds = xr.concat(datasets, dim=time_name, join="exact")
            # Ensure monotonic time after concatenation
            ds = ds.sortby(time_name)
            ds = _drop_duplicate_times(ds, time_name, sources)

    if temporal_stride > 1:
        time_name = _get_coord_name(ds, ["valid_time", "time"])
        ds = ds.isel({time_name: slice(None, None, temporal_stride)})
        logger.info(
            "Applied temporal stride=%d: %d timesteps retained",
            temporal_stride,
            ds.sizes[time_name],
        )

    return ds


def _match_files(datasets: list[xr.Dataset], names: list[str]) -> list[xr.Dataset]:
    """Check that ERA5 files can be concatenated along time as they are.

    Every file must hold the same data variables and lie on the same
    latitude/longitude grid as the first one.  A file whose latitude or
    longitude runs in the opposite order is reversed to match.

    Raises
    ------
    ValueError
        Naming the first file that differs from the first one.
    """
    first, first_name = datasets[0], names[0]
    variables = sorted(first.data_vars)
    axes = [
        _get_coord_name(first, ["latitude", "lat"]),
        _get_coord_name(first, ["longitude", "lon"]),
    ]
    matched = [first]
    for ds, name in zip(datasets[1:], names[1:], strict=True):
        if sorted(ds.data_vars) != variables:
            raise ValueError(
                f"ERA5 file {name} holds variables {sorted(ds.data_vars)}, but "
                f"{first_name} holds {variables}; files with different variable "
                "names (for example from the CDS and from GCS) cannot be mixed"
            )
        for axis in axes:
            if axis not in ds.coords:
                raise ValueError(f"ERA5 file {name} has no {axis!r} coordinate")
            values, reference = ds[axis].values, first[axis].values
            if np.array_equal(values, reference):
                continue
            if np.array_equal(values[::-1], reference):
                ds = ds.isel({axis: slice(None, None, -1)})
                continue
            raise ValueError(
                f"ERA5 file {name} is not on the same {axis} grid as "
                f"{first_name}; files on different grids cannot be mixed"
            )
        matched.append(ds)
    return matched


def _drop_duplicate_times(
    ds: xr.Dataset,
    time_name: str,
    sources: list[tuple[str, np.ndarray]] | None = None,
) -> xr.Dataset:
    """Drop repeated timestamps whose data match the first occurrence.

    Overlapping files (for example ``*_2025_01.nc`` and ``*_2025_01-02.nc``)
    repeat timestamps after concatenation.  Repeats that hold the same data
    are dropped; repeats with different data raise ``ValueError``, since
    there is no way to tell which file is right.  *sources* (file name and
    time values per file) only serves to name the files in that error.
    """
    times = ds[time_name].values
    _, first = np.unique(times, return_index=True)
    if len(first) == len(times):
        return ds
    keep = np.zeros(len(times), dtype=bool)
    keep[first] = True
    kept = ds.isel({time_name: np.flatnonzero(keep)})
    # Compare the data only: other coordinates, such as the ``expver`` of
    # CDS files (preliminary ERA5T data later replaced by final data), may
    # differ between files that hold the same values.
    repeated = ds.isel({time_name: np.flatnonzero(~keep)}).reset_coords(drop=True)
    originals = kept.sel({time_name: repeated[time_name].values}).reset_coords(
        drop=True
    )
    if not repeated.equals(originals):
        same = (repeated == originals) | (repeated.isnull() & originals.isnull())
        dims = [d for d in repeated.dims if d != time_name]
        differs = ~same.to_array().all(dim=["variable", *dims]).values
        conflicting = np.unique(repeated[time_name].values[differs])
        if conflicting.size == 0:
            conflicting = np.unique(repeated[time_name].values)
        first_time = np.datetime_as_string(conflicting[0], unit="m")
        files = [n for n, t in (sources or []) if np.isin(conflicting[0], t)]
        raise ValueError(
            f"ERA5 files repeat {len(conflicting)} timestamp(s) with different "
            f"data, first {first_time} in {files or 'several files'}; "
            "keep only one file for each period"
        )
    logger.info(
        "Dropped %d repeated timestamp(s) with identical data", int((~keep).sum())
    )
    return kept


def _check_uniform_axis(values: np.ndarray, name: str, unit: str = "") -> None:
    """Raise ``ValueError`` unless *values* increase by a constant step.

    The field closures map latitude and longitude to a grid index as
    ``(x - x0) / step``, with the step taken from the first two values,
    which is only right on a uniform axis.  A gap, a repeated or unsorted
    value, or a change of step would silently return data from the wrong
    place.  Each value must lie within 5% of a step of its place on the
    regular axis.
    """
    if len(values) < 2:
        return

    def at(i: int) -> str:
        return f"{values[i]:g}"

    what = "place"
    steps = np.diff(values)
    backwards = np.flatnonzero(steps <= 0)
    if backwards.size:
        i = int(backwards[0])
        hint = {
            "longitude": "Check for longitudes that wrap around the antimeridian.",
        }.get(name, "Check the data files.")
        raise ValueError(
            f"ERA5 {name} axis is not increasing: {at(i)} is followed by "
            f"{at(i + 1)}. {hint}"
        )
    step = steps[0]
    offset = np.abs(values - (values[0] + step * np.arange(len(values))))
    bad = np.flatnonzero(offset > 0.05 * step)
    if bad.size:
        i = int(bad[0]) - 1
        if abs(steps[i] - step) <= 0.05 * step:
            # Every step is close to the first, but the axis drifts away from
            # the regular one (for example float32 coordinates finer than
            # 0.25 degree).
            raise ValueError(
                f"ERA5 {name} axis is not uniform: it drifts from the regular "
                f"axis of its first step ({step:g}{unit}), and {at(i + 1)} lies "
                f"{offset[i + 1] / step:.2f} step(s) off. The loader maps {name} "
                f"with that step, so it would return data from the wrong {what}."
            )
        raise ValueError(
            f"ERA5 {name} axis is not uniform: the first step is {step:g}{unit}, "
            f"but {at(i)} is followed by {at(i + 1)}, {steps[i]:g}{unit} "
            f"later. The loader maps {name} with a constant step, so a gap, an "
            f"overlap or a change of step would return data from the wrong "
            f"{what}. Check the data files."
        )


# A step longer than twice each step next to it, by more than this (one
# second), is read as a gap.
_TIME_GAP_TOLERANCE_H = 1.0 / 3600.0


def _check_no_missing_times(
    datasets: Sequence[xr.Dataset], names: Sequence[str], time_name: str
) -> None:
    """Raise ``ValueError`` naming the first file with a missing timestamp."""
    for name, ds in zip(names, datasets, strict=True):
        times = ds[time_name].values
        if not np.issubdtype(times.dtype, np.datetime64):
            continue
        missing = int(np.isnat(times).sum())
        if missing:
            raise ValueError(
                f"ERA5 time axis has missing timestamps (NaT): {missing} of "
                f"{len(times)} in {name}. Check the data files."
            )


def _outer_time_steps(full: xr.Dataset, window: xr.Dataset) -> tuple[float, float]:
    """Return the steps just outside *window*, a time window of *full*.

    The hours from the timestamp before the window to its first one, and
    from its last one to the timestamp after it; ``0.0`` where the window
    reaches the end of the data, or if the data are not sorted.
    ``_check_time_axis`` compares the steps at the ends of the window with
    them.
    """
    name = _get_coord_name(full, ["time", "valid_time"])
    times = full[name].values
    inside = window[name].values
    if (
        inside.size == 0
        or inside.size == times.size
        or not np.all(times[1:] > times[:-1])
    ):
        return 0.0, 0.0
    hour = np.timedelta64(1, "h")
    first = int(np.searchsorted(times, inside[0]))
    last = int(np.searchsorted(times, inside[-1]))
    before = float((inside[0] - times[first - 1]) / hour) if first > 0 else 0.0
    after = (
        float((times[last + 1] - inside[-1]) / hour) if last + 1 < times.size else 0.0
    )
    return (
        before if np.isfinite(before) and before > 0 else 0.0,
        after if np.isfinite(after) and after > 0 else 0.0,
    )


def _check_time_axis(
    times_hours: np.ndarray,
    times: np.ndarray,
    outer_steps_h: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Raise ``ValueError`` unless the time axis can be interpolated.

    The timestamps must be valid (no NaT) and strictly increasing.  The step
    may change: forecast files are often 3-hourly up to some lead time and
    6-hourly after it, and the field closures map time through the
    timestamps when the step changes.  A single step more than twice as long
    as each step next to it is a gap, such as a missing month between hourly
    files, and is refused: the loader would interpolate across it.

    At the ends of a time window, *outer_steps_h* gives the steps just
    outside it (``0.0`` where the data end), so a window cut one step after
    a change of step loads.  At the ends of the data, a step has one
    neighbour, and a change of step there looks like a gap: it is refused,
    and the message says so.  Not caught: one missing timestamp (a step
    twice as long as its neighbours), a gap, a lone timestamp, then another
    gap, and the step of data with only two timestamps.

    *times_hours* are the timestamps in hours since the first one, and
    *times* the timestamps themselves, used in the messages.
    """
    if np.issubdtype(times.dtype, np.datetime64):
        missing = np.flatnonzero(np.isnat(times))
    else:
        missing = np.flatnonzero(~np.isfinite(times_hours))
    if missing.size:
        raise ValueError(
            f"ERA5 time axis has missing timestamps (NaT): {missing.size} of "
            f"{len(times)}, the first at position {int(missing[0])}. "
            "Check the data files."
        )
    if len(times_hours) < 2:
        return

    def at(i: int) -> str:
        return str(np.datetime_as_string(times[i], unit="m"))

    steps = np.diff(times_hours)
    backwards = np.flatnonzero(steps <= 0)
    if backwards.size:
        i = int(backwards[0])
        raise ValueError(
            f"ERA5 time axis is not increasing: {at(i)} is followed by "
            f"{at(i + 1)}. Check the data files for overlaps."
        )
    before = np.concatenate([[outer_steps_h[0]], steps[:-1]])
    after = np.concatenate([steps[1:], [outer_steps_h[1]]])
    nearest = np.maximum(before, after)
    gaps = np.flatnonzero(
        (nearest > 0) & (steps > 2.0 * nearest + _TIME_GAP_TOLERANCE_H)
    )
    if gaps.size:
        i = int(gaps[0])
        neighbours = [f"{x:g} h" for x in (before[i], after[i]) if x > 0]
        if after[i] == 0:
            hint = (
                " If the step changes there and the data end one step later, "
                f"load a time window that ends before {at(i + 1)}."
            )
        elif before[i] == 0:
            hint = (
                " If the step changes there and the data start one step "
                f"earlier, load a time window that starts after {at(i)}."
            )
        else:
            hint = ""
        raise ValueError(
            f"ERA5 time axis has a gap: {at(i)} is followed by {at(i + 1)}, "
            f"{steps[i]:g} h later, more than twice the "
            f"{'steps' if len(neighbours) > 1 else 'step'} next to it "
            f"({' and '.join(neighbours)}). The loader would interpolate "
            f"across the missing data. Check the data files.{hint}"
        )


def _get_coord_name(ds: xr.Dataset, candidates: list[str]) -> str:
    """Return the first coordinate name that exists in *ds*."""
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(
        f"None of {candidates} found in dataset coordinates: {list(ds.coords)}"
    )


def _slice_dataset_time(
    ds: xr.Dataset,
    *,
    time_start: datetime | str | np.datetime64 | None = None,
    time_end: datetime | str | np.datetime64 | None = None,
) -> xr.Dataset:
    """Return a dataset sliced to the requested time window."""
    if time_start is None and time_end is None:
        return ds

    time_name = _get_coord_name(ds, ["time", "valid_time"])
    start_np = None if time_start is None else _to_numpy_datetime64(time_start)
    end_np = None if time_end is None else _to_numpy_datetime64(time_end)

    if start_np is not None and end_np is not None and end_np < start_np:
        raise ValueError("time_end must be greater than or equal to time_start")

    sliced = ds.sel({time_name: slice(start_np, end_np)})
    if sliced.sizes.get(time_name, 0) == 0:
        raise ValueError(
            "Requested ERA5 time window is empty: "
            f"start={time_start!s}, end={time_end!s}"
        )
    return sliced


def _prepare_grid(
    ds: xr.Dataset,
    departure_time: datetime | str | np.datetime64 | None = None,
    outer_time_steps_h: tuple[float, float] = (0.0, 0.0),
) -> dict:
    """Extract grid metadata and convert to JAX arrays.

    Returns a dict with keys:
        - ``lat``: 1-D numpy array of latitudes  (ascending)
        - ``lon``: 1-D numpy array of longitudes (ascending)
        - ``times_hours``: 1-D numpy array of the timestamps, in hours since
          the first one
        - ``begin``: ``jnp.array([t0, lat0, lon0])`` — grid origin
        - ``spacing``: ``jnp.array([dt, dlat, dlon])`` — grid step sizes;
          ``dt`` is the first time step, and the closures map time through
          ``times_hours`` when the step changes
        - ``departure_offset_h``: hours from first NetCDF timestamp to
          *departure_time* (0 if *departure_time* is ``None``).

    Raises ``ValueError`` if the latitude or longitude axis is not
    increasing and uniform, or if the time axis has missing timestamps, is
    not increasing, or has a gap (see ``_check_time_axis``).  If *ds* is a
    time window of longer data, *outer_time_steps_h* are the steps just
    outside it (``_outer_time_steps``).
    """
    lat_name = _get_coord_name(ds, ["latitude", "lat"])
    lon_name = _get_coord_name(ds, ["longitude", "lon"])
    time_name = _get_coord_name(ds, ["time", "valid_time"])

    lats = ds[lat_name].values.astype(np.float64)
    lons = ds[lon_name].values.astype(np.float64)
    times = ds[time_name].values  # numpy datetime64 array

    # Ensure ascending latitude
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        ds = ds.isel({lat_name: slice(None, None, -1)})

    # Ensure ascending longitude
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        ds = ds.isel({lon_name: slice(None, None, -1)})

    # Convert times to hours since first timestamp
    t0_np = times[0]
    times_hours = (times - t0_np) / np.timedelta64(1, "h")
    times_hours = times_hours.astype(np.float64)

    # Compute departure offset
    if departure_time is not None:
        if isinstance(departure_time, str | datetime):
            departure_time = np.datetime64(departure_time)
        departure_offset_h = float((departure_time - t0_np) / np.timedelta64(1, "h"))
    else:
        departure_offset_h = 0.0

    # Grid parameters
    dt = float(times_hours[1] - times_hours[0]) if len(times_hours) > 1 else 1.0
    dlat = float(lats[1] - lats[0]) if len(lats) > 1 else 1.0
    dlon = float(lons[1] - lons[0]) if len(lons) > 1 else 1.0

    # The closures assume uniform latitude and longitude axes
    # (index = (x - x0) / step); the time step may change.
    _check_time_axis(times_hours, times, outer_time_steps_h)
    _check_uniform_axis(lats, "latitude", " deg")
    _check_uniform_axis(lons, "longitude", " deg")

    begin = jnp.array([times_hours[0], lats[0], lons[0]], dtype=jnp.float32)[None, :]
    spacing = jnp.array([dt, dlat, dlon], dtype=jnp.float32)[None, :]

    return {
        "lat": lats,
        "lon": lons,
        "times_hours": times_hours,
        "begin": begin,
        "spacing": spacing,
        "departure_offset_h": departure_offset_h,
        "ds": ds,
        "lat_name": lat_name,
        "lon_name": lon_name,
        "time_name": time_name,
    }


def load_dataset_epoch(
    path: str | Path | Sequence[str | Path],
    *,
    time_start: datetime | str | np.datetime64 | None = None,
    time_end: datetime | str | np.datetime64 | None = None,
) -> datetime:
    """Return the first ERA5 timestamp as a naive UTC datetime.

    Parameters
    ----------
    path : str, Path, or list thereof
        Path(s) to ERA5 NetCDF dataset(s). When multiple paths are provided,
        they are concatenated and the earliest timestamp is returned.

    Returns
    -------
    datetime
        First dataset timestamp as timezone-naive UTC datetime.
    """
    ds = _slice_dataset_time(
        _load_datasets(path),
        time_start=time_start,
        time_end=time_end,
    )
    try:
        time_name = _get_coord_name(ds, ["time", "valid_time"])
        epoch_np = ds[time_name].values[0]
    finally:
        ds.close()

    ts = (epoch_np - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
    return datetime.fromtimestamp(float(ts), tz=UTC).replace(tzinfo=None)


@jax.jit
def _unit_vector_components(
    angle_deg: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(sin, cos)`` of an angle in degrees; NaN (land) gives ``(0, 0)``.

    Jitted so that the steps fuse and no full-size temporaries are kept.
    """
    rad = jnp.deg2rad(angle_deg)
    return (
        jnp.nan_to_num(jnp.sin(rad), nan=0.0),
        jnp.nan_to_num(jnp.cos(rad), nan=0.0),
    )


def _build_field_closure(
    data_a: jnp.ndarray,
    data_b: jnp.ndarray,
    begin: jnp.ndarray,
    spacing: jnp.ndarray,
    departure_offset_h: float,
    order: int = 1,
    mode: str = "nearest",
    add_time_variant_attr: bool = False,
    b_is_angle: bool = False,
    timestamps: np.ndarray | None = None,
) -> Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]:
    """Build a JAX-interpolated field closure.

    Parameters
    ----------
    data_a, data_b : jnp.ndarray
        3-D arrays of shape ``(T, lat, lon)`` for the two field components.
    begin, spacing : jnp.ndarray
        Grid origin and step size, each of shape ``(1, 3)`` — ``[t, lat, lon]``.
    departure_offset_h : float
        Offset in hours to add to the ``t`` argument so that ``t=0`` maps to
        the departure time within the dataset.
    order : int
        Interpolation order (1 = linear, 3 = cubic via B-spline prefilter).
    mode : str
        Boundary mode for ``map_coordinates``.
    add_time_variant_attr : bool
        If ``True``, mark the returned function as ``time_variant``.
    b_is_angle : bool
        If ``True``, ``data_b`` is an angle in degrees.  It is interpolated
        through its sine and cosine and returned in ``[0, 360]``: 350 and 10
        degrees give 0 (or 360) degrees, not 180.  NaN cells (land)
        contribute a zero vector.  With ``order=1`` the result is the
        interpolation-weighted mean of the stencil's unit vectors, so next
        to land it is the mean direction of the sea cells.  Where the
        interpolated vector is zero (all land, or directions that cancel
        exactly) the angle is 0 with a zero gradient; where it is short
        (nearly opposite directions) the gradient is steep.  With
        ``order=3`` the B-spline prefilter spreads the land zeros beyond one
        cell, and inside land the direction is arbitrary (Hs is about 0
        there).  A NaN query point gives NaN, as for ``data_a``.
    timestamps : np.ndarray, optional
        The time coordinates of the data, in hours since the first one
        (``times_hours`` from ``_prepare_grid``).  If the step between them
        changes, as in forecast files (3-hourly, then 6-hourly), time is
        mapped to a fractional index through them, piecewise linearly,
        instead of with the constant step in *spacing*; outside the data the
        index is clamped to the first or last timestamp.  With ``order=3``
        the B-spline is then fitted over the index, not over time: it goes
        through the samples, but near a change of step it is not the cubic
        spline in time (on data linear in time it is off by up to about
        0.26 h for 3-hourly then 6-hourly data, and 0.43 h for hourly then
        6-hourly data, and its time derivative jumps).  On a
        uniform axis (steps equal within 1e-9 h), or if omitted, the
        constant step is used.

    Returns
    -------
    Callable
        ``(lon, lat, t) -> (a, b)`` closure.
    """
    dep_offset = jnp.float32(departure_offset_h)
    use_cubic = order >= 3

    # Forecast files change step with lead time.  Map time through the
    # timestamps then; keep the constant step otherwise (ERA5 reanalysis), so
    # that uniform data give the same values as before.
    time_coords = None
    if timestamps is not None:
        timestamp_values = np.asarray(timestamps, dtype=np.float64)
        time_steps = np.diff(timestamp_values)
        if time_steps.size and np.ptp(time_steps) > 1e-9:
            time_coords = jnp.asarray(timestamp_values, dtype=jnp.float32)
            time_indices = jnp.arange(time_coords.shape[0], dtype=jnp.float32)

    if b_is_angle:
        components = [data_a, *_unit_vector_components(data_b)]
    else:
        components = [data_a, data_b]

    # For cubic interpolation, prefilter once at load time so that
    # the inner closure only needs JIT-compatible arithmetic.
    if use_cubic:
        prefiltered = [prefilter_cubic(np.asarray(c)) for c in components]
        coeffs = [c for c, _ in prefiltered]
        npad = prefiltered[0][1]
    else:
        coeffs = components
        npad = 0

    def _field(
        lon: jnp.ndarray,
        lat: jnp.ndarray,
        ts: jnp.ndarray | int | float,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        # Normalise ts
        if isinstance(ts, int | float):
            ts = jnp.array([ts], dtype=jnp.float32)
        ts = jnp.atleast_1d(ts)

        # Handle mismatched lengths (same pattern as benchmark.py)
        diff = lat.shape[0] - ts.shape[0]
        if diff > 0:
            ts_full = jnp.concatenate([ts, jnp.full(diff, ts[-1])])
        elif diff < 0:
            ts_full = ts[: lat.shape[0]]
        else:
            ts_full = ts

        # Offset: t=0 means departure time
        ts_full = ts_full + dep_offset

        # Handle 2D inputs
        if lat.ndim > 1:
            shape = lat.shape
            if ts_full.ndim < lat.ndim:
                ts_full = jnp.repeat(ts_full[:, None], lat.shape[1], axis=1)
            ts_full = ts_full.flatten()
            lat = lat.flatten()
            lon = lon.flatten()
        else:
            shape = None

        # Put equivalent wrapped longitudes into the dataset convention.  For
        # example, a Pacific point stored as -179 degrees is sampled at 181
        # degrees on a [100, 250] ERA5 grid.  Values with no modulo-360
        # equivalent inside the grid remain unchanged so the configured
        # boundary mode still governs genuinely out-of-domain queries.
        lon_equivalent = lon + 360.0 * jnp.round(
            (0.5 * (lon_min + lon_max) - lon) / 360.0
        )
        equivalent_in_bounds = (lon_equivalent >= lon_min) & (lon_equivalent <= lon_max)
        lon = jnp.where(equivalent_in_bounds, lon_equivalent, lon)

        # Build coordinates: [t, lat, lon]
        x = jnp.stack([ts_full, lat, lon], axis=-1)

        # Normalise to grid indices
        coords = (x - begin) / spacing  # shape (N, 3)
        if time_coords is not None:
            coords = coords.at[:, 0].set(jnp.interp(ts_full, time_coords, time_indices))

        # Interpolate
        if use_cubic:
            values = [map_coordinates_cubic(c, coords.T, npad=npad) for c in coeffs]
        else:
            values = [
                jax.scipy.ndimage.map_coordinates(c, coords.T, order=order, mode=mode)
                for c in coeffs
            ]
        a = values[0]
        if b_is_angle:
            s, c = values[1], values[2]
            # A zero vector has no direction: return 0 with a zero gradient,
            # not NaN.  The (0, 1) substitute keeps arctan2's derivatives
            # finite in both modes; (0, 0) would give NaN under jacfwd.
            # Written as ~(<=) so that NaN (from NaN query points) stays NaN.
            ok = ~(s * s + c * c <= 1e-12)
            s = jnp.where(ok, s, 0.0)
            c = jnp.where(ok, c, 1.0)
            b = jnp.mod(jnp.rad2deg(jnp.arctan2(s, c)), 360.0)
        else:
            b = values[1]

        # Reshape if needed
        if shape is not None:
            a = a.reshape(shape)
            b = b.reshape(shape)

        return a, b

    # Preserve the spatial grid extent on the callable.  Analysis code that
    # reads submitted tracks can then put equivalent longitudes (for example
    # -179 and 181 degrees) into the same convention as the ERA5 grid before
    # evaluating segment midpoints.  Without this metadata, JAX's ``nearest``
    # boundary mode can silently clamp a wrapped Pacific route to the edge of
    # the dataset.
    lat_min = float(begin[0, 1])
    lon_min = float(begin[0, 2])
    _field.latitude_bounds = (  # type: ignore[attr-defined]
        lat_min,
        lat_min + float(spacing[0, 1]) * (data_a.shape[1] - 1),
    )
    lon_max = lon_min + float(spacing[0, 2]) * (data_a.shape[2] - 1)
    _field.longitude_bounds = (lon_min, lon_max)  # type: ignore[attr-defined]

    if add_time_variant_attr:
        _field = time_variant(_field)

    return _field


# ── public API ────────────────────────────────────────────────────────────


def load_era5_windfield(
    path: str | Path | Sequence[str | Path],
    departure_time: datetime | str | np.datetime64 | None = None,
    voyage_hours: float | None = None,
    time_start: datetime | str | np.datetime64 | None = None,
    time_end: datetime | str | np.datetime64 | None = None,
    order: int = 1,
    u_var: str | None = None,
    v_var: str | None = None,
    temporal_stride: int = 1,
) -> Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]:
    """Load ERA5 10-m wind data and return a windfield closure.

    The returned function has the signature
    ``(lon, lat, t) -> (u10, v10)``
    where ``u10`` and ``v10`` are the 10-m wind components in m/s.

    Parameters
    ----------
    path : str, Path, or list thereof
        Path(s) to ERA5 wind NetCDF file(s).  When multiple paths are
        given they are concatenated along the time axis.
    departure_time : datetime or str or np.datetime64, optional
        The voyage departure time.  When provided, ``t = 0`` in the returned
        closure corresponds to this datetime; otherwise ``t = 0`` maps to the
        first timestamp in the dataset.
    voyage_hours : float, optional
        Expected voyage duration in hours.  If provided and the dataset does
        not cover the full voyage, a warning is logged.
    time_start, time_end : datetime or str or np.datetime64, optional
        Inclusive time window to load from the underlying ERA5 dataset before
        converting it to JAX arrays.  Use this to cap memory to a rolling
        subset of the full timeline.
    order : int
        Interpolation order (1 = linear, default).
    u_var : str, optional
        Name of the u-wind variable in the NetCDF file.
    v_var : str, optional
        Name of the v-wind variable in the NetCDF file.

    Returns
    -------
    Callable
        ``(lon, lat, t) -> (u10, v10)`` with ``.is_time_variant = True``.
    """
    full = _load_datasets(path, temporal_stride=temporal_stride)
    ds = _slice_dataset_time(full, time_start=time_start, time_end=time_end)

    # Auto-detect variable names
    if u_var is None:
        for candidate in ["u10", "10m_u_component_of_wind", "U10"]:
            if candidate in ds.data_vars:
                u_var = candidate
                break
        if u_var is None:
            ds.close()
            raise KeyError(
                f"Cannot find u-wind variable in {path}. "
                f"Available: {list(ds.data_vars)}"
            )
    if v_var is None:
        for candidate in ["v10", "10m_v_component_of_wind", "V10"]:
            if candidate in ds.data_vars:
                v_var = candidate
                break
        if v_var is None:
            ds.close()
            raise KeyError(
                f"Cannot find v-wind variable in {path}. "
                f"Available: {list(ds.data_vars)}"
            )

    grid = _prepare_grid(ds, departure_time, _outer_time_steps(full, ds))

    # Warn if the dataset does not cover the full voyage
    if voyage_hours is not None:
        coverage_h = float(grid["times_hours"][-1] - grid["times_hours"][0])
        needed_h = voyage_hours + grid["departure_offset_h"]
        if coverage_h < needed_h:
            logger.warning(
                "ERA5 wind data covers %.0f h but the voyage needs "
                "%.0f h (%.0f h voyage + %.0f h departure offset). "
                "Late-voyage interpolation will clamp to the last "
                "available timestep.",
                coverage_h,
                needed_h,
                voyage_hours,
                grid["departure_offset_h"],
            )
    ds = grid["ds"]  # use the reindexed dataset from _prepare_grid

    # Extract data as JAX arrays: shape (T, lat, lon)
    udata = ds[u_var]
    vdata = ds[v_var]

    umat = jnp.array(udata.values, dtype=jnp.float32)
    vmat = jnp.array(vdata.values, dtype=jnp.float32)

    ds.close()  # release file handles; data is now in JAX arrays

    logger.info(
        "Loaded ERA5 wind: shape=%s, lat=[%.1f, %.1f], lon=[%.1f, %.1f], "
        "t=[%.0f, %.0f] h",
        umat.shape,
        grid["lat"][0],
        grid["lat"][-1],
        grid["lon"][0],
        grid["lon"][-1],
        grid["times_hours"][0],
        grid["times_hours"][-1],
    )

    return _build_field_closure(
        umat,
        vmat,
        grid["begin"],
        grid["spacing"],
        grid["departure_offset_h"],
        order=order,
        mode="nearest",
        add_time_variant_attr=True,
        timestamps=grid["times_hours"],
    )


def load_era5_vectorfield(
    path: str | Path | Sequence[str | Path],
    departure_time: datetime | str | np.datetime64 | None = None,
    voyage_hours: float | None = None,
    time_start: datetime | str | np.datetime64 | None = None,
    time_end: datetime | str | np.datetime64 | None = None,
    order: int = 1,
    u_var: str | None = None,
    v_var: str | None = None,
    temporal_stride: int = 1,
) -> Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]:
    """Load ERA5 wind data and return a vectorfield-compatible closure.

    This is identical to :func:`load_era5_windfield` but named to align with
    the existing ``vectorfield`` interface used by ``cost_function``.

    The 10-m wind components are returned as ``(u, v)`` in m/s.  For SWOPP3,
    these are passed to the RISE polar model rather than being used directly
    as ocean currents, but the function signature is the same.

    See :func:`load_era5_windfield` for parameter docs.
    """
    return load_era5_windfield(
        path,
        departure_time=departure_time,
        voyage_hours=voyage_hours,
        time_start=time_start,
        time_end=time_end,
        order=order,
        u_var=u_var,
        v_var=v_var,
        temporal_stride=temporal_stride,
    )


def load_era5_wavefield(
    path: str | Path | Sequence[str | Path],
    departure_time: datetime | str | np.datetime64 | None = None,
    voyage_hours: float | None = None,
    time_start: datetime | str | np.datetime64 | None = None,
    time_end: datetime | str | np.datetime64 | None = None,
    order: int = 1,
    hs_var: str | None = None,
    dir_var: str | None = None,
    temporal_stride: int = 1,
) -> Callable[
    [jnp.ndarray, jnp.ndarray, jnp.ndarray],
    tuple[jnp.ndarray, jnp.ndarray],
]:
    """Load ERA5 wave data and return a wavefield closure.

    The returned function has the signature
    ``(lon, lat, t) -> (hs, mwd)``
    where ``hs`` is significant wave height in metres and ``mwd`` is mean wave
    direction in degrees from North, in ``[0, 360]``.  The direction is
    interpolated as an angle, through its sine and cosine; land cells
    carry no direction.

    Parameters
    ----------
    path : str, Path, or list thereof
        Path(s) to ERA5 wave NetCDF file(s).  When multiple paths are
        given they are concatenated along the time axis.
    departure_time : datetime or str or np.datetime64, optional
        The voyage departure time.  When provided, ``t = 0`` in the returned
        closure corresponds to this datetime.
    voyage_hours : float, optional
        Expected voyage duration in hours.  If provided and the dataset does
        not cover the full voyage, a warning is logged.
    time_start, time_end : datetime or str or np.datetime64, optional
        Inclusive time window to load from the underlying ERA5 dataset before
        converting it to JAX arrays.
    order : int
        Interpolation order (1 = linear, default).
    hs_var : str, optional
        Name of the significant wave height variable.
    dir_var : str, optional
        Name of the mean wave direction variable.

    Returns
    -------
    Callable
        ``(lon, lat, t) -> (hs, mwd)``.
    """
    full = _load_datasets(path, temporal_stride=temporal_stride)
    ds = _slice_dataset_time(full, time_start=time_start, time_end=time_end)

    # Auto-detect variable names
    if hs_var is None:
        for candidate in [
            "swh",
            "significant_height_of_combined_wind_waves_and_swell",
            "Hs",
            "hs",
        ]:
            if candidate in ds.data_vars:
                hs_var = candidate
                break
        if hs_var is None:
            ds.close()
            raise KeyError(
                f"Cannot find wave height variable in {path}. "
                f"Available: {list(ds.data_vars)}"
            )

    if dir_var is None:
        for candidate in ["mwd", "mean_wave_direction", "MWD"]:
            if candidate in ds.data_vars:
                dir_var = candidate
                break
        if dir_var is None:
            ds.close()
            raise KeyError(
                f"Cannot find wave direction variable in {path}. "
                f"Available: {list(ds.data_vars)}"
            )

    grid = _prepare_grid(ds, departure_time, _outer_time_steps(full, ds))

    # Warn if the dataset does not cover the full voyage
    if voyage_hours is not None:
        coverage_h = float(grid["times_hours"][-1] - grid["times_hours"][0])
        needed_h = voyage_hours + grid["departure_offset_h"]
        if coverage_h < needed_h:
            logger.warning(
                "ERA5 wave data covers %.0f h but the voyage needs "
                "%.0f h (%.0f h voyage + %.0f h departure offset). "
                "Late-voyage interpolation will clamp to the last "
                "available timestep.",
                coverage_h,
                needed_h,
                voyage_hours,
                grid["departure_offset_h"],
            )

    ds = grid["ds"]  # use the reindexed dataset from _prepare_grid

    hsdata = ds[hs_var]
    dirdata = ds[dir_var]

    hmat = jnp.array(hsdata.values, dtype=jnp.float32)
    dmat = jnp.array(dirdata.values, dtype=jnp.float32)

    ds.close()  # release file handles; data is now in JAX arrays

    # Replace NaN with 0 in Hs (land points in wave data).  NaN directions
    # stay: _build_field_closure gives them no direction.
    hmat = jnp.nan_to_num(hmat, nan=0.0)

    logger.info(
        "Loaded ERA5 waves: shape=%s, lat=[%.1f, %.1f], lon=[%.1f, %.1f], "
        "t=[%.0f, %.0f] h",
        hmat.shape,
        grid["lat"][0],
        grid["lat"][-1],
        grid["lon"][0],
        grid["lon"][-1],
        grid["times_hours"][0],
        grid["times_hours"][-1],
    )

    return _build_field_closure(
        hmat,
        dmat,
        grid["begin"],
        grid["spacing"],
        grid["departure_offset_h"],
        order=order,
        mode="nearest",
        add_time_variant_attr=False,
        b_is_angle=True,
        timestamps=grid["times_hours"],
    )


def load_era5_land_mask(
    wave_path: str | Path,
    hs_var: str | None = None,
) -> Land:
    """Create a :class:`~routetools.land.Land` mask from ERA5 wave NaN values.

    ERA5 wave variables (SWH, MWD) are NaN over land.  This function
    reads the first timestep, marks every grid cell that is NaN as land,
    and returns a ``Land`` object that can be passed to CMA-ES.

    Parameters
    ----------
    wave_path : str or Path
        Path to an ERA5 wave NetCDF file.
    hs_var : str, optional
        Name of the significant wave height variable.  Auto-detected if
        ``None``.

    Returns
    -------
    Land
        A ``Land`` object whose grid covers the ERA5 file extent.
    """
    from routetools.land import Land

    ds = _load_dataset(wave_path)

    # Auto-detect wave-height variable
    if hs_var is None:
        for candidate in [
            "swh",
            "significant_height_of_combined_wind_waves_and_swell",
            "Hs",
            "hs",
        ]:
            if candidate in ds.data_vars:
                hs_var = candidate
                break
        if hs_var is None:
            ds.close()
            raise KeyError(
                f"Cannot find wave height variable in {wave_path}. "
                f"Available: {list(ds.data_vars)}"
            )

    # Get grid coordinates
    lat_name = _get_coord_name(ds, ["latitude", "lat"])
    lon_name = _get_coord_name(ds, ["longitude", "lon"])

    lats = ds[lat_name].values.astype(np.float64)
    lons = ds[lon_name].values.astype(np.float64)

    # Ensure ascending
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        ds = ds.isel({lat_name: slice(None, None, -1)})
    if lons[0] > lons[-1]:
        lons = lons[::-1]
        ds = ds.isel({lon_name: slice(None, None, -1)})

    # First timestep of wave height: NaN → land
    hs_t0 = ds[hs_var].isel({_get_coord_name(ds, ["time", "valid_time"]): 0}).values

    ds.close()

    # hs_t0 shape is (lat, lon).  Land class expects (x, y) = (lon, lat).
    is_land_latlon = np.isnan(hs_t0)  # (lat, lon)
    is_land_lonlat = is_land_latlon.T  # (lon, lat)

    # Land class: values > water_level → land.
    # We use 1.0 for land, 0.0 for water, water_level = 0.5.
    land_array = is_land_lonlat.astype(np.float32)

    n_lon, n_lat = land_array.shape
    lon_min, lon_max = float(lons[0]), float(lons[-1])
    lat_min, lat_max = float(lats[0]), float(lats[-1])

    # Land.__init__ computes lenx = ceil(xlim[1] - xlim[0]) * resolution[0]
    # and expects land_array.shape == (lenx, leny).
    # To match the ERA5 grid exactly we construct the Land object directly,
    # bypassing the Perlin-noise generation path entirely.
    land = Land.__new__(Land)
    land._array = jnp.array(land_array)
    land.x = jnp.linspace(lon_min, lon_max, n_lon)
    land.y = jnp.linspace(lat_min, lat_max, n_lat)
    land.xmin = lon_min
    land.xmax = lon_max
    land.xnorm = (n_lon - 1) / (lon_max - lon_min) if lon_max > lon_min else 1.0
    land.ymin = lat_min
    land.ymax = lat_max
    land.ynorm = (n_lat - 1) / (lat_max - lat_min) if lat_max > lat_min else 1.0
    land.resolution = (1, 1)
    land.random_seed = None
    land.water_level = 0.5
    land.shape = land_array.shape
    land.interpolate = 10  # insert 10 sub-points between waypoints to catch narrow land
    land.outbounds_is_land = True
    land.penalize_segments = False
    land.avoidance_resolution_scale = 2
    land._map_mode = "nearest"
    land._map_order = 0

    land_indices = jnp.argwhere(land._array > land.water_level)
    if land_indices.size > 0:
        land._lats = land.y[land_indices[:, 1]]
        land._lons = land.x[land_indices[:, 0]]
    else:
        land._lats = jnp.array([])
        land._lons = jnp.array([])

    # Precompute EDT for distance_penalty()
    from scipy.ndimage import distance_transform_edt

    binary_land = np.asarray(land._array > land.water_level)
    edt = distance_transform_edt(~binary_land)
    land._edt = jnp.asarray(edt, dtype=jnp.float32)

    n_land = int(np.sum(is_land_lonlat))
    n_total = int(np.prod(is_land_lonlat.shape))
    logger.info(
        "ERA5 land mask: %d/%d cells are land (%.1f%%), "
        "lon=[%.1f, %.1f], lat=[%.1f, %.1f], shape=%s",
        n_land,
        n_total,
        100 * n_land / n_total,
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        land_array.shape,
    )

    return land


def load_natural_earth_land_mask(
    lon_range: tuple[float, float],
    lat_range: tuple[float, float],
    resolution: float = 0.01,
    ne_resolution: str = "10m",
    interpolate: int = 50,
    avoidance_resolution_scale: int = 2,
) -> Land:
    """Create a high-resolution land mask from Natural Earth shapefiles.

    Uses cartopy's Natural Earth 1:10m land polygons rasterized onto a
    regular grid.  This is much more accurate than the ERA5 wave-NaN
    approach for narrow land features (Cape Cod, Aleutian Islands,
    Channel Islands, narrow straits, etc.).

    Parameters
    ----------
    lon_range : tuple[float, float]
        ``(lon_min, lon_max)`` — longitude extent of the corridor in
        degrees East.  Values > 180 are supported (unwrapped antimeridian).
    lat_range : tuple[float, float]
        ``(lat_min, lat_max)`` — latitude extent in degrees North.
    resolution : float
        Grid cell size in degrees.  Default 0.01° ≈ 1.1 km at the equator.
    ne_resolution : str
        Natural Earth resolution: ``"10m"``, ``"50m"``, or ``"110m"``.
    interpolate : int
        Number of sub-points inserted between waypoints for segment
        checking (passed to ``Land``).  Default 50 gives ~1 km spacing
        with L=100 waypoints, matching the 0.01° mask resolution.
    avoidance_resolution_scale : int
        Shared A* grid scale used by rerouting on the returned ``Land``
        object. Lower values are faster and coarser.

    Returns
    -------
    Land
        A ``Land`` object compatible with CMA-ES.
    """
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.affinity import translate
        from shapely.geometry import box
        from shapely.validation import make_valid
    except ImportError as exc:
        raise ImportError(
            "Natural Earth land mask requires cartopy, shapely, and rasterio. "
            "Install them with:\n  pip install cartopy shapely rasterio"
        ) from exc

    try:
        import rasterio  # noqa: F401 — validate availability early
    except ImportError as exc:
        raise ImportError(
            "Natural Earth land mask requires rasterio. "
            "Install it with:\n  pip install rasterio"
        ) from exc

    from routetools.land import Land

    # Load Natural Earth land polygons
    shp_path = shpreader.natural_earth(
        resolution=ne_resolution, category="physical", name="land"
    )
    reader = shpreader.Reader(shp_path)
    land_geoms = list(reader.geometries())

    lon_min, lon_max = float(lon_range[0]), float(lon_range[1])
    lat_min, lat_max = float(lat_range[0]), float(lat_range[1])

    # Build a bounding box with a small buffer for clipping
    buf = 1.0  # degree buffer
    clip_box = box(lon_min - buf, lat_min - buf, lon_max + buf, lat_max + buf)

    # If the corridor uses longitudes > 180 (unwrapped antimeridian),
    # we need shifted copies of the NE geometries (which are in [-180, 180]).
    need_shift = lon_max > 180 or lon_min > 180

    # Clip geometries to the region of interest for efficiency
    clipped = []
    for geom in land_geoms:
        if geom is None or geom.is_empty:
            continue

        # Original geometry (NE coordinates in [-180, 180])
        try:
            g = make_valid(geom) if not geom.is_valid else geom
            intersection = g.intersection(clip_box)
            if not intersection.is_empty:
                clipped.append(intersection)
        except Exception as exc:
            logger.debug("NE geom intersection failed: %s", exc)

        # For antimeridian-crossing corridors, also shift by +360°
        # so that NE lon -180..-120 becomes 180..240, etc.
        if need_shift:
            try:
                shifted = translate(geom, xoff=360)
                shifted = make_valid(shifted) if not shifted.is_valid else shifted
                intersection = shifted.intersection(clip_box)
                if not intersection.is_empty:
                    clipped.append(intersection)
            except Exception as exc:
                logger.debug("NE shifted geom intersection failed: %s", exc)

    if not clipped:
        clipped = []

    # Build the raster grid dimensions
    n_lon = int(ceil((lon_max - lon_min) / resolution)) + 1
    n_lat = int(ceil((lat_max - lat_min) / resolution)) + 1

    # Rasterize using rasterio scan-line fill (O(pixels), very fast)
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds

    # rasterio transform: maps pixel (col, row) → (lon, lat).
    # rows = lat axis (n_lat), cols = lon axis (n_lon).
    # The Land object expects array shape (n_lon, n_lat) with
    # axis-0 = lon, axis-1 = lat, so we rasterize with
    # width=n_lon, height=n_lat, then transpose.
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, n_lon, n_lat)
    shapes = [(geom, 1) for geom in clipped if geom is not None and not geom.is_empty]

    if shapes:
        # rasterize returns (height=n_lat, width=n_lon) uint8 array
        # Row 0 = lat_max (north) in rasterio convention.
        raster = rasterize(
            shapes,
            out_shape=(n_lat, n_lon),
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=True,  # mark cells touched by polygon boundary
        )
        # Flip latitude so row 0 = lat_min (south), matching
        # Land.y = linspace(lat_min, lat_max, n_lat).
        raster = raster[::-1, :]
        # Transpose to (n_lon, n_lat) to match Land's (x=lon, y=lat) convention
        land_array = raster.T.astype(np.float32)
    else:
        land_array = np.zeros((n_lon, n_lat), dtype=np.float32)

    # Construct the Land object (same bypass pattern as load_era5_land_mask)
    land = Land.__new__(Land)
    land._array = jnp.array(land_array)
    land.x = jnp.linspace(lon_min, lon_max, n_lon)
    land.y = jnp.linspace(lat_min, lat_max, n_lat)
    land.xmin = lon_min
    land.xmax = lon_max
    land.xnorm = (n_lon - 1) / (lon_max - lon_min) if lon_max > lon_min else 1.0
    land.ymin = lat_min
    land.ymax = lat_max
    land.ynorm = (n_lat - 1) / (lat_max - lat_min) if lat_max > lat_min else 1.0
    land.resolution = (1, 1)
    land.random_seed = None
    land.water_level = 0.5
    land.shape = land_array.shape
    land.interpolate = interpolate
    land.outbounds_is_land = True
    land.penalize_segments = False
    if avoidance_resolution_scale < 1:
        raise ValueError("avoidance_resolution_scale must be >= 1")
    land.avoidance_resolution_scale = int(avoidance_resolution_scale)
    land._map_mode = "nearest"
    land._map_order = 0

    land_indices = jnp.argwhere(land._array > land.water_level)
    if land_indices.size > 0:
        land._lats = land.y[land_indices[:, 1]]
        land._lons = land.x[land_indices[:, 0]]
    else:
        land._lats = jnp.array([])
        land._lons = jnp.array([])

    # Precompute EDT for distance_penalty()
    from scipy.ndimage import distance_transform_edt

    binary_land = np.asarray(land._array > land.water_level)
    edt = distance_transform_edt(~binary_land)
    land._edt = jnp.asarray(edt, dtype=jnp.float32)

    n_land = int(np.sum(land_array > 0.5))
    n_total = n_lon * n_lat
    logger.info(
        "Natural Earth land mask (%s): %d/%d cells are land (%.1f%%), "
        "lon=[%.1f, %.1f], lat=[%.1f, %.1f], res=%.3f°, shape=%s",
        ne_resolution,
        n_land,
        n_total,
        100 * n_land / n_total,
        lon_min,
        lon_max,
        lat_min,
        lat_max,
        resolution,
        land_array.shape,
    )

    return land
