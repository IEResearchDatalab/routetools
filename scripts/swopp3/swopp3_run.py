#!/usr/bin/env python
r"""Run SWOPP3 cases — CLI entry-point.

Usage
-----
Default pipeline for the full 2024 SWOPP3 dataset:

    uv run scripts/data/download_era5.py
    uv run scripts/swopp3/swopp3_run.py

The defaults in this script expect the four NetCDF files written by
``scripts/data/download_era5.py`` for year 2024. If any required file is missing,
the command fails before execution and explains exactly which datasets are
missing and why they are required.

Run all 8 cases with explicit per-corridor paths:

    uv run scripts/swopp3/swopp3_run.py \
        --wind-path-atlantic "data/era5/era5_wind_atlantic_2024.nc" \
        --wave-path-atlantic "data/era5/era5_waves_atlantic_2024.nc" \
        --wind-path-pacific  "data/era5/era5_wind_pacific_2024.nc" \
        --wave-path-pacific  "data/era5/era5_waves_pacific_2024.nc" \
        --output-dir "output" \
        --n-points 500  --verbosity 2

Run only Atlantic cases after downloading Atlantic data:

    uv run python scripts/swopp3/swopp3_run.py \
    --cases AO_WPS --cases AO_noWPS --cases AGC_WPS --cases AGC_noWPS \
    --wind-path-atlantic "data/era5/era5_wind_atlantic_2024.nc" \
    --wave-path-atlantic "data/era5/era5_waves_atlantic_2024.nc" \
    --output-dir "output" \
    --n-points 355  --verbosity 2

Run only Pacific cases after downloading Pacific data:

    uv run python scripts/swopp3/swopp3_run.py \
    --cases PO_WPS --cases PO_noWPS --cases PGC_WPS --cases PGC_noWPS \
    --wind-path-pacific "data/era5/era5_wind_pacific_2024.nc" \
    --wave-path-pacific "data/era5/era5_waves_pacific_2024.nc" \
    --output-dir "output" \
    --n-points 584 --verbosity 2

Run only the first 3 departures (quick test):

    uv run scripts/swopp3/swopp3_run.py --max-departures 3 --output-dir output/swopp3
"""

from __future__ import annotations

import json
import re
import tomllib
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from routetools.swopp3_runner import FieldClosure

app = typer.Typer(
    help=(
        "SWOPP3 competition runner. Expects ERA5 files produced by "
        "scripts/data/download_era5.py unless explicit paths are provided."
    )
)

_ERA5_FILE_RE = re.compile(
    r"^(?P<prefix>era5_[^_]+_[^_]+_)(?P<year>\d{4})(?:_(?P<suffix>\d{2}(?:-\d{2})?))?\.nc$"
)
_CONFIG_PATH_KEYS = {
    "cmaes_output_dir",
    "output_dir",
    "wind_path",
    "wave_path",
    "wind_path_atlantic",
    "wave_path_atlantic",
    "wind_path_pacific",
    "wave_path_pacific",
}


def _resolve_cli_verbosity(verbosity: int) -> int:
    """Validate the CLI verbosity value."""
    if verbosity not in (0, 1, 2):
        raise ValueError("verbosity must be one of 0, 1, or 2")
    return verbosity


def _selected_corridors(case_ids: list[str]) -> list[str]:
    """Return the sorted set of route corridors required by ``case_ids``."""
    from routetools.swopp3 import SWOPP3_CASES

    return sorted({str(SWOPP3_CASES[cid]["route"]) for cid in case_ids})


def _loadable_era5_paths(path: Path) -> list[Path]:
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


def _validate_required_data_paths(
    case_ids: list[str],
    corridor_wind: dict[str, Path],
    corridor_wave: dict[str, Path],
) -> None:
    """Fail fast when the ERA5 inputs required by the selected cases are missing."""
    required_corridors = _selected_corridors(case_ids)
    missing: list[str] = []

    for corridor in required_corridors:
        wind = corridor_wind.get(corridor)
        wave = corridor_wave.get(corridor)

        if wind is None:
            missing.append(f"{corridor} wind dataset path is not configured")
        elif not Path(wind).exists():
            missing.append(f"{corridor} wind dataset not found: {wind}")

        if wave is None:
            missing.append(f"{corridor} wave dataset path is not configured")
        elif not Path(wave).exists():
            missing.append(f"{corridor} wave dataset not found: {wave}")

    if not missing:
        return

    corridor_list = ", ".join(required_corridors)
    missing_lines = "\n".join(f"- {item}" for item in missing)
    raise FileNotFoundError(
        "SWOPP3 input validation failed.\n\n"
        f"Selected cases require ERA5 datasets for corridor(s): {corridor_list}.\n"
        "This CLI requires weather data for every selected case:\n"
        "- GC cases use wind and wave data during SWOPP3 energy evaluation.\n"
        "- Optimised cases use wind data to build the CMA-ES vectorfield "
        "and use wind/wave data during energy evaluation.\n"
        "- Missing ERA5 files are a hard error; there is no fallback "
        "to GC or no-weather mode.\n\n"
        f"Missing inputs:\n{missing_lines}\n\n"
        "Fix:\n"
        "- Run `uv run scripts/data/download_era5.py` to download the default "
        "2024 Atlantic and Pacific datasets, then rerun "
        "`uv run scripts/swopp3/swopp3_run.py`.\n"
        "- If you downloaded a different year or only one corridor, "
        "pass matching `--wind-path*` and `--wave-path*` options."
    )


def _resolve_case_ids(
    cases: list[str] | None,
    strategy: str | None,
) -> list[str]:
    """Return the case IDs selected by the given filters."""
    from routetools.swopp3 import SWOPP3_CASES

    if cases is not None:
        case_ids = cases
        for cid in case_ids:
            if cid not in SWOPP3_CASES:
                raise ValueError(f"Unknown case: {cid}")
    else:
        case_ids = list(SWOPP3_CASES.keys())

    if strategy is not None:
        case_ids = [
            cid for cid in case_ids if SWOPP3_CASES[cid]["strategy"] == strategy
        ]
        if not case_ids:
            raise ValueError(f"No cases match strategy '{strategy}'")

    return case_ids


def _prepare_output_dirs(
    case_ids: list[str],
    output_dir: Path,
    cmaes_output_dir: Path | None,
    *,
    skip_fms: bool,
) -> None:
    """Check the output folders and record their route stage.

    ``run_case`` does the same for each case. Doing it first refuses a bad
    folder before any weather is loaded, and also when ``--resume`` finds
    every departure complete and never calls ``run_case``.
    """
    from routetools.swopp3 import SWOPP3_CASES
    from routetools.swopp3_runner import _check_output_dirs, _mark_route_stages

    _check_output_dirs(output_dir, cmaes_output_dir, skip_fms=skip_fms)
    if any(SWOPP3_CASES[cid]["strategy"] != "gc" for cid in case_ids):
        _mark_route_stages(output_dir, cmaes_output_dir, skip_fms=skip_fms)


def _run_cmaes_output_dir(run: dict[str, Any], default: Path | None) -> Path | None:
    """Return the folder for the pre-FMS routes of one profile run."""
    value = run.get("cmaes_output_dir")
    return Path(value) if value is not None else default


def _check_profile_output_dirs(
    profile: dict[str, Any], cmaes_output_dir: Path | None
) -> None:
    """Check the output folders of every run of a profile before the first.

    Each run checks and marks its own folders when it starts. Checking them
    all first refuses a bad profile before the manifest is written and
    before the earlier runs spend hours, and also refuses runs that would
    record different route stages in one folder.
    """
    from routetools.swopp3 import SWOPP3_CASES
    from routetools.swopp3_output import RouteStageError
    from routetools.swopp3_runner import _check_output_dirs, _check_route_stage

    output_dir = Path(profile["output_dir"])
    stages: dict[Path, tuple[bool, str]] = {}
    for index, run in enumerate(profile["runs"], start=1):
        name = str(run.get("name", index))
        case_ids = _resolve_case_ids(run.get("cases"), run.get("strategy"))
        cmaes_dir = _run_cmaes_output_dir(run, cmaes_output_dir)
        skip_fms = run["skip_fms"]
        _check_output_dirs(output_dir, cmaes_dir, skip_fms=skip_fms)
        if all(SWOPP3_CASES[cid]["strategy"] == "gc" for cid in case_ids):
            continue
        for root, fms_applied in ((output_dir, not skip_fms), (cmaes_dir, False)):
            if root is None:
                continue
            key = root.resolve()
            if key not in stages:
                _check_route_stage(root, fms_applied=fms_applied)
                stages[key] = (fms_applied, name)
            elif stages[key][0] != fms_applied:
                first_stage, first_name = stages[key]
                raise RouteStageError(
                    f"runs {first_name!r} and {name!r} of this profile would "
                    f"write routes with fms_applied={first_stage} and "
                    f"fms_applied={fms_applied} to {root}"
                )


def _resolve_config_value_path(config_path: Path, value: str | Path) -> Path:
    """Resolve a path-like config value relative to the config file."""
    path = Path(value)
    if path.is_absolute():
        return path
    return (config_path.parent / path).resolve()


def _resolve_profile_paths(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Resolve path-like fields in a profile or run dictionary."""
    resolved = dict(config)
    for key in _CONFIG_PATH_KEYS:
        if key in resolved and resolved[key] is not None:
            resolved[key] = _resolve_config_value_path(config_path, resolved[key])
    return resolved


def _month_start(dep: datetime) -> datetime:
    """Return the first day of departure month at midnight."""
    return dep.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _add_months(ts: datetime, months: int) -> datetime:
    """Return ``ts`` shifted by ``months`` while keeping day=1 semantics."""
    month_index = (ts.month - 1) + months
    year = ts.year + month_index // 12
    month = (month_index % 12) + 1
    return ts.replace(year=year, month=month, day=1)


def _monthly_departure_batches(
    departures: list[datetime],
) -> list[tuple[datetime | None, datetime | None, list[datetime]]]:
    """Group departures by month and attach a configurable weather window.

    When ``dataload_limit`` is:
    - ``0``: return one batch with no time slicing (full available timeline).
    - ``X > 0``: group departures by month, then for each month M load weather
      from start(M) through start(M + X + 1). This means "current month and the
      following X months".
    """
    return _departure_batches(departures, dataload_limit=1)


def _departure_batches(
    departures: list[datetime],
    *,
    dataload_limit: int,
) -> list[tuple[datetime | None, datetime | None, list[datetime]]]:
    """Return departure batches and ERA5 load windows.

    Parameters
    ----------
    departures : list[datetime]
        Departure datetimes to process.
    dataload_limit : int
        Number of months to *process* in one batch. The loader adds one
        extra month for safety. ``0`` means no time limit (single
        full-timeline load).
    """
    if dataload_limit < 0:
        raise ValueError("dataload_limit must be >= 0")

    if dataload_limit == 0:
        return [(None, None, departures)]

    sorted_deps = sorted(departures)
    batches: list[tuple[datetime | None, datetime | None, list[datetime]]] = []

    i = 0
    while i < len(sorted_deps):
        start = _month_start(sorted_deps[i])
        work_end = _add_months(start, dataload_limit)
        load_end = _add_months(start, dataload_limit + 1)

        j = i
        while j < len(sorted_deps):
            dep_month = _month_start(sorted_deps[j])
            if dep_month >= work_end:
                break
            j += 1

        batches.append((start, load_end, sorted_deps[i:j]))
        i = j

    return batches


def _load_experiment_profile(config_path: Path, experiment: str) -> dict[str, Any]:
    """Load and resolve one SWOPP3 experiment profile from TOML."""
    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")

    with config_path.open("rb") as handle:
        config = tomllib.load(handle)

    experiments = config.get("swopp3", {}).get("experiments", {})
    if experiment not in experiments:
        available = ", ".join(sorted(experiments)) or "(none)"
        raise KeyError(
            f"Unknown SWOPP3 experiment '{experiment}'. Available profiles: {available}"
        )

    raw_profile = experiments[experiment]
    defaults = _resolve_profile_paths(
        config_path,
        dict(raw_profile.get("defaults", {})),
    )
    raw_runs = raw_profile.get("runs", [])
    if not raw_runs:
        raise ValueError(f"Experiment '{experiment}' does not define any runs")

    resolved_runs: list[dict[str, Any]] = []
    for index, raw_run in enumerate(raw_runs, start=1):
        run = _resolve_profile_paths(config_path, {**defaults, **raw_run})
        cases = run.get("cases")
        if isinstance(cases, str):
            run["cases"] = [cases]
        elif cases is not None:
            run["cases"] = list(cases)

        run.setdefault("name", f"run_{index}")
        resolved_runs.append(run)

    resolved_output_dir = raw_profile.get("output_dir", f"output/{experiment}")
    return {
        "name": experiment,
        "description": raw_profile.get("description", ""),
        "source_script": raw_profile.get("source_script", ""),
        "output_dir": _resolve_config_value_path(config_path, resolved_output_dir),
        "runs": resolved_runs,
        "raw_profile": raw_profile,
    }


def _write_experiment_manifest(
    *,
    config_path: Path,
    profile: dict[str, Any],
) -> Path:
    """Write a resolved experiment manifest alongside the output files."""
    output_dir = Path(profile["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "experiment_manifest.json"
    manifest = {
        "experiment": profile["name"],
        "description": profile.get("description", ""),
        "source_script": profile.get("source_script", ""),
        "config_path": str(config_path),
        "output_dir": str(output_dir),
        "runs": [
            {
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in run.items()
            }
            for run in profile["runs"]
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def _run_swopp3_configuration(
    *,
    cases: list[str] | None,
    strategy: str | None,
    wind_path: Path | None,
    wave_path: Path | None,
    wind_path_atlantic: Path | None,
    wave_path_atlantic: Path | None,
    wind_path_pacific: Path | None,
    wave_path_pacific: Path | None,
    output_dir: Path,
    cmaes_output_dir: Path | None,
    submission: int,
    n_points: int,
    max_departures: int | None,
    weather_penalty_weight: float,
    wind_penalty_weight: float,
    wave_penalty_weight: float,
    distance_penalty_weight: float,
    land_distance_weight: float,
    land_distance_epsilon: float,
    land_clearance_cells: float,
    land_endpoint_margin: int,
    land_crossing_penalty: float,
    dt_eval_minutes: float,
    cmaes_k: int,
    sigma0: float,
    popsize: int,
    maxfevals: int,
    skip_fms: bool,
    fms_patience: int,
    fms_damping: float,
    fms_maxfevals: int,
    dataload_limit: int,
    cmaes_verbose: bool,
    log_memory: bool,
    resume: bool,
    quiet: bool,
) -> None:
    """Execute one resolved SWOPP3 run configuration."""
    import xarray as xr

    from routetools.era5.loader import (
        load_dataset_epoch,
        load_era5_wavefield,
        load_era5_windfield,
        load_natural_earth_land_mask,
    )
    from routetools.swopp3 import SWOPP3_CASES, departures_2024
    from routetools.swopp3_runner import _load_resumable_rows, run_case

    case_ids = _resolve_case_ids(cases, strategy)
    _prepare_output_dirs(case_ids, output_dir, cmaes_output_dir, skip_fms=skip_fms)

    departures = departures_2024()
    if max_departures is not None:
        departures = departures[:max_departures]

    typer.echo(f"Running {len(case_ids)} case(s) × {len(departures)} departure(s)")

    corridor_wind: dict[str, Path] = {}
    corridor_wave: dict[str, Path] = {}

    if wind_path_atlantic is not None:
        corridor_wind["atlantic"] = wind_path_atlantic
    if wave_path_atlantic is not None:
        corridor_wave["atlantic"] = wave_path_atlantic
    if wind_path_pacific is not None:
        corridor_wind["pacific"] = wind_path_pacific
    if wave_path_pacific is not None:
        corridor_wave["pacific"] = wave_path_pacific

    # Shared paths intentionally override corridor defaults so the one-flag
    # workflow still works for single-corridor runs.
    if wind_path is not None:
        corridor_wind["atlantic"] = wind_path
        corridor_wind["pacific"] = wind_path
    if wave_path is not None:
        corridor_wave["atlantic"] = wave_path
        corridor_wave["pacific"] = wave_path

    _validate_required_data_paths(case_ids, corridor_wind, corridor_wave)

    _loaded_wind: dict[
        tuple[str, datetime | None, datetime | None], tuple[FieldClosure, datetime]
    ] = {}
    _loaded_wave: dict[
        tuple[str, datetime | None, datetime | None], tuple[FieldClosure, datetime]
    ] = {}
    _loaded_vf: dict[tuple[str, datetime | None, datetime | None], FieldClosure] = {}
    _loaded_land: dict[str, object] = {}

    def _get_wind(
        corridor: str,
        time_start: datetime | None,
        time_end: datetime | None,
    ) -> tuple[FieldClosure, datetime]:
        """Return the windfield closure and dataset epoch for one corridor."""
        key = (corridor, time_start, time_end)
        if key in _loaded_wind:
            return _loaded_wind[key]
        wp = corridor_wind.get(corridor)
        if wp is None:
            raise ValueError(f"No wind path available for corridor '{corridor}'")
        load_paths = _loadable_era5_paths(wp)
        load_target = load_paths if len(load_paths) > 1 else load_paths[0]
        typer.echo(
            f"Loading wind field for {corridor} from "
            f"{', '.join(str(path) for path in load_paths)} …"
        )
        epoch = load_dataset_epoch(
            load_target,
            time_start=time_start,
            time_end=time_end,
        )
        wf = load_era5_windfield(
            load_target,
            time_start=time_start,
            time_end=time_end,
        )
        _loaded_wind[key] = (wf, epoch)
        return wf, epoch

    def _get_vectorfield(
        corridor: str,
        time_start: datetime | None,
        time_end: datetime | None,
    ) -> FieldClosure:
        """Return the wind closure through the vectorfield interface.

        ``load_era5_vectorfield`` is an alias of ``load_era5_windfield``.
        Reusing the already-loaded closure avoids putting a second copy of
        the same high-resolution ERA5 arrays into each JAX executable.
        """
        key = (corridor, time_start, time_end)
        if key in _loaded_vf:
            return _loaded_vf[key]
        vf, _ = _get_wind(corridor, time_start, time_end)
        _loaded_vf[key] = vf
        return vf

    def _get_wave(
        corridor: str,
        time_start: datetime | None,
        time_end: datetime | None,
    ) -> tuple[FieldClosure, datetime]:
        """Return the wavefield closure and dataset epoch for one corridor."""
        key = (corridor, time_start, time_end)
        if key in _loaded_wave:
            return _loaded_wave[key]
        wp = corridor_wave.get(corridor)
        if wp is None:
            raise ValueError(f"No wave path available for corridor '{corridor}'")
        load_paths = _loadable_era5_paths(wp)
        load_target = load_paths if len(load_paths) > 1 else load_paths[0]
        typer.echo(
            f"Loading wave field for {corridor} from "
            f"{', '.join(str(path) for path in load_paths)} …"
        )
        epoch = load_dataset_epoch(
            load_target,
            time_start=time_start,
            time_end=time_end,
        )
        wvf = load_era5_wavefield(
            load_target,
            time_start=time_start,
            time_end=time_end,
        )
        _loaded_wave[key] = (wvf, epoch)
        return wvf, epoch

    def _get_land(corridor: str):
        """Build and cache the Natural Earth land mask for one corridor."""
        if corridor in _loaded_land:
            return _loaded_land[corridor]
        # Infer the spatial extent from the weather files so the land mask only
        # covers the active corridor.
        wp = corridor_wave.get(corridor) or corridor_wind.get(corridor)
        if wp is None:
            raise ValueError(f"No wind/wave path available for corridor '{corridor}'")
        wp = _loadable_era5_paths(wp)[0]

        with xr.open_dataset(wp) as ds:
            for cname in ("longitude", "lon"):
                if cname in ds.coords:
                    lons = ds[cname].values
                    break
            else:
                raise KeyError(f"No longitude coordinate found in {wp}")
            for cname in ("latitude", "lat"):
                if cname in ds.coords:
                    lats = ds[cname].values
                    break
            else:
                raise KeyError(f"No latitude coordinate found in {wp}")
        lon_range = (float(lons.min()), float(lons.max()))
        lat_range = (float(lats.min()), float(lats.max()))
        typer.echo(
            f"Building Natural Earth land mask for {corridor} "
            f"lon={lon_range}, lat={lat_range} …"
        )
        land = load_natural_earth_land_mask(lon_range, lat_range)
        _loaded_land[corridor] = land
        return land

    def _release_weather_batch(
        corridor: str,
        time_start: datetime | None,
        time_end: datetime | None,
    ) -> None:
        """Release one completed weather window and its JAX executables."""
        key = (corridor, time_start, time_end)
        _loaded_vf.pop(key, None)
        _loaded_wind.pop(key, None)
        _loaded_wave.pop(key, None)

        import gc

        import jax

        from routetools.fms import clear_fms_caches

        clear_fms_caches()
        gc.collect()
        if hasattr(jax, "clear_caches"):
            jax.clear_caches()

    for cid in case_ids:
        case = SWOPP3_CASES[cid]
        corridor = case["route"]
        is_gc = case["strategy"] == "gc"
        typer.echo(f"\n{'=' * 60}")
        typer.echo(f"Case {cid}: {case['label']}")
        typer.echo(
            f"  strategy={case['strategy']}  wps={case['wps']}  route={corridor}"
        )
        typer.echo(f"{'=' * 60}")

        if resume:
            requested = {
                departure.replace(tzinfo=None) if departure.tzinfo else departure
                for departure in departures
            }
            _, bers_completed = _load_resumable_rows(
                cid,
                output_dir,
                submission=submission,
            )
            if cmaes_output_dir is None:
                cmaes_completed = bers_completed
            else:
                _, cmaes_completed = _load_resumable_rows(
                    cid,
                    cmaes_output_dir,
                    submission=submission,
                )
            if requested.issubset(bers_completed & cmaes_completed):
                typer.echo(f"[{cid}] all {len(requested)} departures already complete")
                continue

        land = None
        results = []
        for batch_i, (batch_start, batch_end, batch_departures) in enumerate(
            _departure_batches(departures, dataload_limit=dataload_limit),
            start=1,
        ):
            if not quiet:
                if batch_start is None or batch_end is None:
                    typer.echo(
                        f"[{cid}] Loading weather batch {batch_i}: "
                        f"full timeline for {len(batch_departures)} departure(s)"
                    )
                else:
                    typer.echo(
                        f"[{cid}] Loading weather batch {batch_i}: "
                        f"{batch_start.date()} -> {batch_end.date()} "
                        f"for {len(batch_departures)} departure(s)"
                    )

            windfield, wind_epoch = _get_wind(corridor, batch_start, batch_end)
            wavefield, wave_epoch = _get_wave(corridor, batch_start, batch_end)
            if wave_epoch != wind_epoch:
                raise ValueError(
                    "Wind and wave dataset epochs differ for corridor "
                    f"'{corridor}': {wind_epoch.isoformat()} "
                    f"!= {wave_epoch.isoformat()}"
                )
            if not is_gc and land is None:
                land = _get_land(corridor)
            vectorfield = (
                None if is_gc else _get_vectorfield(corridor, batch_start, batch_end)
            )

            batch_results = run_case(
                cid,
                batch_departures,
                vectorfield=vectorfield,
                windfield=windfield,
                wavefield=wavefield,
                land=land,
                output_dir=output_dir,
                cmaes_output_dir=cmaes_output_dir,
                submission=submission,
                n_points=n_points,
                verbose=not quiet,
                dataset_epoch=wind_epoch,
                log_memory=log_memory,
                resume=resume or batch_i > 1,
                weather_penalty_weight=weather_penalty_weight,
                wind_penalty_weight=wind_penalty_weight,
                wave_penalty_weight=wave_penalty_weight,
                distance_penalty_weight=distance_penalty_weight,
                land_distance_weight=land_distance_weight,
                land_distance_epsilon=land_distance_epsilon,
                land_clearance_cells=land_clearance_cells,
                land_endpoint_margin=land_endpoint_margin,
                penalty=land_crossing_penalty,
                dt_eval_minutes=dt_eval_minutes,
                K=cmaes_k,
                sigma0=sigma0,
                popsize=popsize,
                maxfevals=maxfevals,
                skip_fms=skip_fms,
                fms_patience=fms_patience,
                fms_damping=fms_damping,
                fms_maxfevals=fms_maxfevals,
                cmaes_verbose=cmaes_verbose,
            )
            results.extend(batch_results)
            # The high-resolution arrays are captured in JAX executables.
            # Keep only the active monthly window so the full year does not
            # accumulate on the host/GPU across batches and cases.
            del batch_results, vectorfield, windfield, wavefield
            _release_weather_batch(corridor, batch_start, batch_end)

        energies = [r.energy_mwh for r in results]
        total_time = sum(r.comp_time_s for r in results)
        typer.echo(
            f"  {len(results)} departures  "
            f"mean E={sum(energies) / len(energies):.2f} MWh  "
            f"total comp time={total_time:.1f}s"
        )

    typer.echo(f"\nOutputs written to {output_dir}")
    if cmaes_output_dir is not None:
        typer.echo(f"Pre-FMS CMA-ES outputs written to {cmaes_output_dir}")


@app.command()
def main(
    experiment: str | None = typer.Argument(  # noqa: B008
        None,
        help=(
            "Experiment profile name from config.toml. When provided, the "
            "profile drives all run parameters."
        ),
    ),
    config_path: Path = typer.Option(  # noqa: B008
        "config.toml",
        "--config-path",
        help="Path to the TOML file that stores named experiment profiles.",
    ),
    cases: list[str] | None = typer.Option(  # noqa: B008
        None,
        "--cases",
        "-c",
        help="Case IDs to run (e.g. AGC_WPS PO_noWPS).  Default: all 8.",
    ),
    strategy: str | None = typer.Option(  # noqa: B008
        None,
        "--strategy",
        "-s",
        help="Filter by strategy: 'gc' or 'optimised'.  Default: both.",
    ),
    wind_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--wind-path",
        help=(
            "Path to ERA5 wind NetCDF used for all selected corridors. "
            "Overrides the built-in corridor defaults when provided."
        ),
    ),
    wave_path: Path | None = typer.Option(  # noqa: B008
        None,
        "--wave-path",
        help=(
            "Path to ERA5 wave NetCDF used for all selected corridors. "
            "Overrides the built-in corridor defaults when provided."
        ),
    ),
    wind_path_atlantic: Path | None = typer.Option(  # noqa: B008
        "data/era5/era5_wind_atlantic_2024.nc",
        "--wind-path-atlantic",
        help=(
            "Path to ERA5 wind NetCDF for Atlantic corridor. Defaults to the "
            "file written by scripts/data/download_era5.py for year 2024."
        ),
    ),
    wave_path_atlantic: Path | None = typer.Option(  # noqa: B008
        "data/era5/era5_waves_atlantic_2024.nc",
        "--wave-path-atlantic",
        help=(
            "Path to ERA5 wave NetCDF for Atlantic corridor. Defaults to the "
            "file written by scripts/data/download_era5.py for year 2024."
        ),
    ),
    wind_path_pacific: Path | None = typer.Option(  # noqa: B008
        "data/era5/era5_wind_pacific_2024.nc",
        "--wind-path-pacific",
        help=(
            "Path to ERA5 wind NetCDF for Pacific corridor. Defaults to the "
            "file written by scripts/data/download_era5.py for year 2024."
        ),
    ),
    wave_path_pacific: Path | None = typer.Option(  # noqa: B008
        "data/era5/era5_waves_pacific_2024.nc",
        "--wave-path-pacific",
        help=(
            "Path to ERA5 wave NetCDF for Pacific corridor. Defaults to the "
            "file written by scripts/data/download_era5.py for year 2024."
        ),
    ),
    output_dir: Path = typer.Option(  # noqa: B008
        "output/swopp3",
        "--output-dir",
        "-o",
        help="Output directory for CSV files.",
    ),
    cmaes_output_dir: Path | None = typer.Option(  # noqa: B008
        None,
        "--cmaes-output-dir",
        help=(
            "Optional directory for pre-FMS CMA-ES outputs. GC outputs are "
            "mirrored so this is a complete analysis root."
        ),
    ),
    submission: int = typer.Option(  # noqa: B008
        1,
        "--submission",
        help="Submission number for file naming.",
    ),
    n_points: int = typer.Option(  # noqa: B008
        100,
        "--n-points",
        help="Number of route waypoints.",
    ),
    max_departures: int | None = typer.Option(  # noqa: B008
        None,
        "--max-departures",
        "-n",
        help="Limit number of departures (for quick testing).",
    ),
    wind_penalty_weight: float = typer.Option(  # noqa: B008
        0.0,
        "--wind-penalty-weight",
        help="Smooth wind (TWS) penalty weight. 0 to disable.",
    ),
    wave_penalty_weight: float = typer.Option(  # noqa: B008
        0.0,
        "--wave-penalty-weight",
        help="Smooth wave (Hs) penalty weight. 0 to disable.",
    ),
    distance_penalty_weight: float = typer.Option(  # noqa: B008
        0.0,
        "--distance-penalty-weight",
        help="EDT distance-to-land penalty weight. 0 to disable.",
    ),
    land_distance_weight: float = typer.Option(  # noqa: B008
        50.0,
        "--land-distance-weight",
        help=("Shared CMA-ES/FMS coast-clearance penalty weight."),
    ),
    land_distance_epsilon: float = typer.Option(  # noqa: B008
        1.0,
        "--land-distance-epsilon",
        min=0.000001,
        help="Regularisation epsilon for the inverse-distance coast penalty.",
    ),
    land_clearance_cells: float = typer.Option(  # noqa: B008
        0.0,
        "--land-clearance-cells",
        min=0.0,
        help=(
            "When positive, replace the unbounded inverse-distance term with "
            "a resolution-independent penalty inside this EDT-cell buffer."
        ),
    ),
    land_endpoint_margin: int = typer.Option(  # noqa: B008
        0,
        "--land-endpoint-margin",
        min=0,
        help="Route points excluded at each port from the smooth coast penalty.",
    ),
    land_crossing_penalty: float = typer.Option(  # noqa: B008
        1e6,
        "--land-crossing-penalty",
        min=0.0,
        help="Finite CMA-ES penalty assigned to routes intersecting the land mask.",
    ),
    dt_eval_minutes: float = typer.Option(  # noqa: B008
        0.0,
        "--dt-eval-minutes",
        help=(
            "Evaluation grid spacing in minutes (\u0394t\u2082). "
            "When positive, the optimizer evaluates B\u00e9zier curves at a "
            "finer resolution than --n-points for more accurate energy "
            "quadrature. 0 = use --n-points for both."
        ),
    ),
    cmaes_k: int = typer.Option(  # noqa: B008
        10,
        "--cmaes-k",
        help="Number of B\u00e9zier control points for CMA-ES.",
    ),
    sigma0: float = typer.Option(  # noqa: B008
        0.1,
        "--sigma0",
        help="Initial CMA-ES step size (sigma0).",
    ),
    popsize: int = typer.Option(  # noqa: B008
        200,
        "--popsize",
        help="CMA-ES population size.",
    ),
    maxfevals: int = typer.Option(  # noqa: B008
        25000,
        "--maxfevals",
        help="Maximum number of CMA-ES function evaluations.",
    ),
    skip_fms: bool = typer.Option(  # noqa: B008
        False,
        "--skip-fms",
        help=(
            "Stop after CMA-ES: --output-dir gets the CMA-ES routes and FMS "
            "does not run. Use it when a later stage applies FMS "
            "(scripts/swopp3/swopp3_apply_fms.py), so that FMS runs once."
        ),
    ),
    dataload_limit: int = typer.Option(  # noqa: B008
        0,
        "--dataload-limit",
        min=0,
        help=(
            "Weather loading window in months. 0 = no limit (full timeline). "
            "X>0 = process departures in X-month chunks and load one extra "
            "month for safety."
        ),
    ),
    cmaes_verbose: bool = typer.Option(  # noqa: B008
        False,
        "--cmaes-verbose",
        help="Print per-generation CMA-ES diagnostics.",
    ),
    verbosity: int = typer.Option(  # noqa: B008
        1,
        "--verbosity",
        min=0,
        max=2,
        help="Output level: 0=silent, 1=progress, 2=progress + CMA-ES details.",
    ),
    quiet: bool = typer.Option(  # noqa: B008
        False,
        "--quiet",
        "-q",
        help="Suppress routine progress output.",
    ),
    log_memory: bool = typer.Option(  # noqa: B008
        False,
        "--log-memory",
        help="Print current process RSS after each completed departure.",
    ),
    resume: bool = typer.Option(  # noqa: B008
        False,
        "--resume",
        help="Resume a case from existing valid File A/File B outputs.",
    ),
    control_points: int | None = typer.Option(  # noqa: B008
        None,
        "--control-points",
        "-K",
        help="Number of Bézier control points (K). Overrides runner default (10).",
    ),
    weather_penalty_type: str | None = typer.Option(  # noqa: B008
        None,
        "--weather-penalty-type",
        help="Weather penalty: 'smooth' (squared-ReLU, default) or 'hard' (step).",
    ),
    weather_penalty_weight: float | None = typer.Option(  # noqa: B008
        None,
        "--weather-penalty-weight",
        help=(
            "Weather constraint penalty weight.  "
            "Default (100) penalises TWS > 20 m/s and Hs > 7 m.  "
            "Set to 0 to disable operational constraints entirely."
        ),
    ),
    temporal_stride: int = typer.Option(  # noqa: B008
        1,
        "--temporal-stride",
        help=(
            "Keep every N-th ERA5 timestep (1 = all, 3 = every 3rd).  "
            "Reduces GPU memory for hourly data."
        ),
    ),
) -> None:
    """Run SWOPP3 competition cases.

    The default invocation expects the 2024 ERA5 files produced by
    ``scripts/data/download_era5.py``. The command validates those inputs before
    loading any corridor and exits with a precise message if a required file
    is missing.
    """
    import xarray as xr

    from routetools.era5.loader import (
        load_dataset_epoch,
        load_era5_wavefield,
        load_era5_windfield,
        load_natural_earth_land_mask,
    )
    from routetools.swopp3 import SWOPP3_CASES, departures_2024
    from routetools.swopp3_runner import run_case

    # Typer descriptors appear when main() is called directly in tests.
    if not isinstance(experiment, str):
        experiment = None
    if not isinstance(config_path, Path):
        config_path = Path("config.toml")

    try:
        resolved_verbosity = _resolve_cli_verbosity(verbosity)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    if quiet:
        resolved_verbosity = 0
    show_progress = resolved_verbosity >= 1

    # ---- Select cases ----
    if cases is not None:
        case_ids = cases
        for cid in case_ids:
            if cid not in SWOPP3_CASES:
                typer.echo(f"Unknown case: {cid}", err=True)
                raise typer.Exit(1)
    else:
        case_ids = list(SWOPP3_CASES.keys())

    if strategy is not None:
        case_ids = [
            cid for cid in case_ids if SWOPP3_CASES[cid]["strategy"] == strategy
        ]
        if not case_ids:
            typer.echo(f"No cases match strategy '{strategy}'", err=True)
            raise typer.Exit(1)

    # ---- Departures ----
    departures = departures_2024()
    if max_departures is not None:
        departures = departures[:max_departures]

    if show_progress:
        typer.echo(f"Running {len(case_ids)} case(s) × {len(departures)} departure(s)")

    # ---- Build per-corridor field map ----
    corridor_wind: dict[str, Path] = {}
    corridor_wave: dict[str, Path] = {}

    if wind_path_atlantic is not None:
        corridor_wind["atlantic"] = wind_path_atlantic
    if wave_path_atlantic is not None:
        corridor_wave["atlantic"] = wave_path_atlantic
    if wind_path_pacific is not None:
        corridor_wind["pacific"] = wind_path_pacific
    if wave_path_pacific is not None:
        corridor_wave["pacific"] = wave_path_pacific

    # Shared paths intentionally override the corridor defaults so the
    # simplest one-flag workflow still works for single-corridor runs.
    if wind_path is not None:
        corridor_wind["atlantic"] = wind_path
        corridor_wind["pacific"] = wind_path
    if wave_path is not None:
        corridor_wave["atlantic"] = wave_path
        corridor_wave["pacific"] = wave_path

    try:
        if experiment is None:
            _validate_required_data_paths(case_ids, corridor_wind, corridor_wave)
            _prepare_output_dirs(
                case_ids, output_dir, cmaes_output_dir, skip_fms=skip_fms
            )

        if experiment is not None:
            profile = _load_experiment_profile(config_path, experiment)
            # Record in the manifest whether each run stops after CMA-ES
            for run in profile["runs"]:
                run["skip_fms"] = bool(run.get("skip_fms", skip_fms))
            _check_profile_output_dirs(profile, cmaes_output_dir)
            manifest_path = _write_experiment_manifest(
                config_path=config_path,
                profile=profile,
            )
            if not quiet:
                typer.echo(
                    f"Loaded experiment '{experiment}' from {config_path} "
                    f"-> {profile['output_dir']}"
                )
                typer.echo(f"Wrote experiment manifest to {manifest_path}")

            for run_index, run in enumerate(profile["runs"], start=1):
                if not quiet:
                    typer.echo(
                        f"\n--- Experiment run {run_index}/{len(profile['runs'])}: "
                        f"{run['name']} ---"
                    )
                _run_swopp3_configuration(
                    cases=run.get("cases"),
                    strategy=run.get("strategy"),
                    wind_path=run.get("wind_path", wind_path),
                    wave_path=run.get("wave_path", wave_path),
                    wind_path_atlantic=run.get(
                        "wind_path_atlantic",
                        wind_path_atlantic,
                    ),
                    wave_path_atlantic=run.get(
                        "wave_path_atlantic",
                        wave_path_atlantic,
                    ),
                    wind_path_pacific=run.get(
                        "wind_path_pacific",
                        wind_path_pacific,
                    ),
                    wave_path_pacific=run.get(
                        "wave_path_pacific",
                        wave_path_pacific,
                    ),
                    output_dir=Path(profile["output_dir"]),
                    cmaes_output_dir=_run_cmaes_output_dir(run, cmaes_output_dir),
                    submission=int(run.get("submission", submission)),
                    n_points=int(run.get("n_points", n_points)),
                    max_departures=run.get("max_departures", max_departures),
                    weather_penalty_weight=float(
                        run.get("weather_penalty_weight", weather_penalty_weight)
                    ),
                    wind_penalty_weight=float(
                        run.get("wind_penalty_weight", wind_penalty_weight)
                    ),
                    wave_penalty_weight=float(
                        run.get("wave_penalty_weight", wave_penalty_weight)
                    ),
                    distance_penalty_weight=float(
                        run.get(
                            "distance_penalty_weight",
                            distance_penalty_weight,
                        )
                    ),
                    land_distance_weight=float(
                        run.get("land_distance_weight", land_distance_weight)
                    ),
                    land_distance_epsilon=float(
                        run.get("land_distance_epsilon", land_distance_epsilon)
                    ),
                    land_clearance_cells=float(
                        run.get("land_clearance_cells", land_clearance_cells)
                    ),
                    land_endpoint_margin=int(
                        run.get("land_endpoint_margin", land_endpoint_margin)
                    ),
                    land_crossing_penalty=float(
                        run.get("land_crossing_penalty", land_crossing_penalty)
                    ),
                    dt_eval_minutes=float(run.get("dt_eval_minutes", dt_eval_minutes)),
                    cmaes_k=int(run.get("cmaes_k", cmaes_k)),
                    sigma0=float(run.get("sigma0", sigma0)),
                    popsize=int(run.get("popsize", popsize)),
                    maxfevals=int(run.get("maxfevals", maxfevals)),
                    skip_fms=run["skip_fms"],
                    fms_patience=int(run.get("fms_patience", 50)),
                    fms_damping=float(run.get("fms_damping", 0.9)),
                    fms_maxfevals=int(run.get("fms_maxfevals", 5000)),
                    dataload_limit=int(run.get("dataload_limit", dataload_limit)),
                    cmaes_verbose=bool(run.get("cmaes_verbose", cmaes_verbose)),
                    log_memory=log_memory,
                    resume=resume,
                    quiet=quiet,
                )
            return

        _loaded_wind: dict[str, tuple[FieldClosure, datetime]] = {}
        _loaded_wave: dict[str, tuple[FieldClosure, datetime]] = {}
        _loaded_vf: dict[str, FieldClosure] = {}  # corridor -> vectorfield
        _loaded_land: dict[str, object] = {}  # corridor -> Land

        def _get_wind(corridor: str) -> tuple[FieldClosure, datetime]:
            """Return (windfield_closure, dataset_epoch) for corridor."""
            if corridor in _loaded_wind:
                return _loaded_wind[corridor]
            wp = corridor_wind.get(corridor)
            if wp is None:
                raise ValueError(f"No wind path available for corridor '{corridor}'")
            load_paths = _loadable_era5_paths(wp)
            load_target = load_paths if len(load_paths) > 1 else load_paths[0]
            typer.echo(
                f"Loading wind field for {corridor} from "
                f"{', '.join(str(path) for path in load_paths)} …"
            )
            epoch = load_dataset_epoch(load_target)
            try:
                wf = load_era5_windfield(
                    load_target,
                    temporal_stride=temporal_stride,
                )
            except TypeError:
                wf = load_era5_windfield(load_target)
            _loaded_wind[corridor] = (wf, epoch)
            return wf, epoch

        def _get_vectorfield(corridor: str) -> FieldClosure:
            """Return vectorfield closure for corridor.

            Reuses the windfield closure since both load identical ERA5 10-m
            wind data — avoids duplicating ~4 GB of GPU memory per corridor.
            """
            if corridor in _loaded_vf:
                return _loaded_vf[corridor]
            wf, _ = _get_wind(corridor)
            _loaded_vf[corridor] = wf
            return wf

        def _get_wave(corridor: str) -> tuple[FieldClosure, datetime]:
            """Return (wavefield_closure, dataset_epoch) for corridor."""
            if corridor in _loaded_wave:
                return _loaded_wave[corridor]
            wp = corridor_wave.get(corridor)
            if wp is None:
                raise ValueError(f"No wave path available for corridor '{corridor}'")
            load_paths = _loadable_era5_paths(wp)
            load_target = load_paths if len(load_paths) > 1 else load_paths[0]
            typer.echo(
                f"Loading wave field for {corridor} from "
                f"{', '.join(str(path) for path in load_paths)} …"
            )
            epoch = load_dataset_epoch(load_target)
            try:
                wvf = load_era5_wavefield(
                    load_target,
                    temporal_stride=temporal_stride,
                )
            except TypeError:
                wvf = load_era5_wavefield(load_target)
            _loaded_wave[corridor] = (wvf, epoch)
            return wvf, epoch

        def _get_land(corridor: str):
            """Return Land mask for corridor (Natural Earth shapefiles)."""
            if corridor in _loaded_land:
                return _loaded_land[corridor]
            # Determine corridor extent from the ERA5 wave or wind file
            wp = corridor_wave.get(corridor) or corridor_wind.get(corridor)
            if wp is None:
                raise ValueError(
                    f"No wind/wave path available for corridor '{corridor}'"
                )
            wp = _loadable_era5_paths(wp)[0]

            with xr.open_dataset(wp) as ds:
                for cname in ("longitude", "lon"):
                    if cname in ds.coords:
                        lons = ds[cname].values
                        break
                else:
                    raise KeyError(f"No longitude coordinate found in {wp}")
                for cname in ("latitude", "lat"):
                    if cname in ds.coords:
                        lats = ds[cname].values
                        break
                else:
                    raise KeyError(f"No latitude coordinate found in {wp}")
            lon_range = (float(lons.min()), float(lons.max()))
            lat_range = (float(lats.min()), float(lats.max()))
            typer.echo(
                f"Building Natural Earth land mask for {corridor} "
                f"lon={lon_range}, lat={lat_range} …"
            )
            land = load_natural_earth_land_mask(lon_range, lat_range)
            _loaded_land[corridor] = land
            return land

        # ---- Run ----
        prev_corridor: str | None = None
        for cid in case_ids:
            case = SWOPP3_CASES[cid]
            corridor = case["route"]  # "atlantic" or "pacific"

            # Free previous corridor data when switching to a new one so that
            # both corridors' arrays don't coexist on the GPU.
            if prev_corridor is not None and corridor != prev_corridor:
                _loaded_wind.pop(prev_corridor, None)
                _loaded_wave.pop(prev_corridor, None)
                _loaded_vf.pop(prev_corridor, None)
                _loaded_land.pop(prev_corridor, None)
                import gc

                gc.collect()
                import jax

                from routetools.fms import clear_fms_caches

                clear_fms_caches()
                jax.clear_caches()
                typer.echo(
                    f"[info] Freed {prev_corridor} corridor data before"
                    f"loading {corridor}"
                )
            prev_corridor = corridor

            typer.echo(f"\n{'=' * 60}")
            typer.echo(f"Case {cid}: {case['label']}")
            typer.echo(
                f"  strategy={case['strategy']}  wps={case['wps']}  route={corridor}"
            )
            typer.echo(f"{'=' * 60}")

            windfield, wind_epoch = _get_wind(corridor)
            wavefield, wave_epoch = _get_wave(corridor)
            vectorfield = _get_vectorfield(corridor)
            land = _get_land(corridor)

            # Use the wind field epoch as canonical dataset epoch (both fields
            # share the same 2024-01-01 epoch from the ERA5 download).
            dataset_epoch = wind_epoch

            # Build extra CMA-ES keyword arguments from CLI flags.
            cmaes_extra: dict[str, object] = {}
            if weather_penalty_type is not None:
                cmaes_extra["weather_penalty_type"] = weather_penalty_type
            if weather_penalty_weight is not None:
                cmaes_extra["weather_penalty_weight"] = weather_penalty_weight
            cmaes_extra.update(
                {
                    "wind_penalty_weight": wind_penalty_weight,
                    "wave_penalty_weight": wave_penalty_weight,
                    "distance_penalty_weight": distance_penalty_weight,
                    "land_distance_weight": land_distance_weight,
                    "land_distance_epsilon": land_distance_epsilon,
                    "land_clearance_cells": land_clearance_cells,
                    "land_endpoint_margin": land_endpoint_margin,
                    "penalty": land_crossing_penalty,
                    "dt_eval_minutes": dt_eval_minutes,
                    "K": control_points if control_points is not None else cmaes_k,
                    "sigma0": sigma0,
                    "popsize": popsize,
                    "maxfevals": maxfevals,
                }
            )

            run_case(
                cid,
                departures,
                vectorfield=vectorfield,
                windfield=windfield,
                wavefield=wavefield,
                land=land,
                output_dir=output_dir,
                cmaes_output_dir=cmaes_output_dir,
                submission=submission,
                n_points=n_points,
                verbose=None,
                dataset_epoch=dataset_epoch,
                verbosity=resolved_verbosity,
                log_memory=log_memory,
                resume=resume,
                skip_fms=skip_fms,
                **cmaes_extra,
            )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


if __name__ == "__main__":
    app()
