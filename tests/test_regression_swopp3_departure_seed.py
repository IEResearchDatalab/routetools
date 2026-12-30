"""An optimised SWOPP3 departure must give the same route every time it runs.

``run_optimised_departure`` passed no seed to CMA-ES, and ``cmaes.optimize``
then drew from numpy's global random state. Two identical calls in one
process gave different routes, and a departure's route depended on which
departures ran before it, so ``--resume`` and ``--max-departures`` changed
the results. The runner now derives a seed per departure from a run-level
``base_seed`` (``--base-seed`` on the CLI, recorded in the experiment
manifest) and records it in the result.
"""

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from typer.testing import CliRunner

import routetools.fms
from routetools.swopp3_runner import departure_seed, run_case, run_optimised_departure

DEPARTURE = datetime(2024, 3, 1, 12, tzinfo=UTC)


def _wind(lon, lat, t):
    """A smooth, time-varying toy wind field in m/s."""
    u = 8.0 * jnp.sin(jnp.radians(lat * 3.0) + 0.01 * t)
    return u, 5.0 * jnp.cos(jnp.radians(lon * 2.0))


@pytest.fixture(autouse=True)
def _skip_fms_and_restore_numpy_state(monkeypatch):
    def no_fms(vectorfield, curve=None, **kwargs):
        return curve[None], {}

    monkeypatch.setattr(routetools.fms, "optimize_fms", no_fms)
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _run(departure=DEPARTURE, **kwargs):
    return run_optimised_departure(
        "AO_WPS",
        departure,
        vectorfield=_wind,
        windfield=_wind,
        n_points=20,
        verbosity=0,
        K=5,
        popsize=8,
        maxfevals=80,
        **kwargs,
    )


def test_same_departure_gives_the_same_route():
    runs = [_run() for _ in range(2)]
    assert float(jnp.abs(runs[0].curve - runs[1].curve).max()) == 0.0


def test_route_does_not_depend_on_earlier_departures():
    alone = _run()
    _run(departure=datetime(2024, 3, 2, 12, tzinfo=UTC))
    np.random.rand(17)  # the caller's own draws do not matter either
    after = _run()
    assert float(jnp.abs(after.curve - alone.curve).max()) == 0.0


def test_result_records_the_departure_seed():
    result = _run(base_seed=3)
    expected = departure_seed("AO_WPS", DEPARTURE, base_seed=3)
    assert result.seed == expected
    assert result.cmaes_result is not None
    assert result.cmaes_result.seed == expected


def test_explicit_cmaes_seed_is_kept():
    assert _run(seed=7).seed == 7


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, departure_seed("AO_WPS", DEPARTURE)),
        ({"base_seed": 3}, departure_seed("AO_WPS", DEPARTURE, base_seed=3)),
        ({"seed": 7}, 7),
    ],
    ids=["default", "base_seed=3", "seed=7"],
)
def test_cmaes_runs_with_the_seed_it_records(monkeypatch, kwargs, expected):
    import routetools.cmaes

    seeds = []
    original = routetools.cmaes.optimize

    def spy(*args, **kw):
        seeds.append(kw.get("seed"))
        return original(*args, **kw)

    monkeypatch.setattr(routetools.cmaes, "optimize", spy)
    result = _run(**kwargs)
    assert seeds == [expected]
    assert result.seed == expected


def test_base_seed_is_keyword_only():
    """``n_points`` stays the eighth positional parameter, as on main."""
    import inspect

    params = inspect.signature(run_optimised_departure).parameters
    assert list(params)[7] == "n_points"
    assert params["base_seed"].kind is inspect.Parameter.KEYWORD_ONLY


def test_departure_seed_is_a_fixed_function_of_its_inputs():
    # Pinned: changing the derivation would silently change every route.
    assert departure_seed("AO_WPS", DEPARTURE) == 2077667347
    naive = DEPARTURE.replace(tzinfo=None)
    assert departure_seed("AO_WPS", naive) == departure_seed("AO_WPS", DEPARTURE)
    others = {
        departure_seed("AO_WPS", DEPARTURE, base_seed=1),
        departure_seed("AGC_WPS", DEPARTURE),
        departure_seed("AO_WPS", datetime(2024, 3, 2, 12, tzinfo=UTC)),
    }
    assert departure_seed("AO_WPS", DEPARTURE) not in others
    assert all(1 <= seed < 2**32 for seed in others)


def test_aware_departures_are_keyed_by_their_utc_instant():
    plus_one = timezone(timedelta(hours=1))
    same_instant = datetime(2024, 3, 1, 13, tzinfo=plus_one)
    assert departure_seed("AO_WPS", same_instant) == departure_seed("AO_WPS", DEPARTURE)


@pytest.mark.parametrize("base_seed", [True, 1.0, "1"], ids=repr)
def test_base_seed_must_be_an_integer(base_seed):
    with pytest.raises(TypeError, match="base_seed must be an integer"):
        departure_seed("AO_WPS", DEPARTURE, base_seed=base_seed)


def test_negative_base_seed_is_refused():
    with pytest.raises(ValueError, match="base_seed must be an integer >= 0"):
        departure_seed("AO_WPS", DEPARTURE, base_seed=-1)


def _run_case(departures, **kwargs):
    return run_case(
        "AO_WPS",
        departures,
        vectorfield=_wind,
        windfield=_wind,
        n_points=20,
        verbosity=0,
        K=5,
        popsize=8,
        maxfevals=80,
        **kwargs,
    )


def test_run_case_routes_do_not_depend_on_the_departures_before_them():
    """A shorter or resumed run repeats the routes of a full run."""
    departures = [datetime(2024, 3, day, 12, tzinfo=UTC) for day in (1, 2, 3)]
    full = _run_case(departures)
    tail = _run_case(departures[1:])
    for whole, part in zip(full[1:], tail, strict=True):
        assert part.seed == whole.seed
        assert float(jnp.abs(part.curve - whole.curve).max()) == 0.0

    other = _run_case(departures[1:2], base_seed=1)
    assert other[0].seed == departure_seed("AO_WPS", departures[1], base_seed=1)
    assert other[0].seed != tail[0].seed


@pytest.mark.parametrize("base_seed", [1.5, -1], ids=repr)
def test_run_case_checks_base_seed_before_touching_outputs(
    monkeypatch, tmp_path, base_seed
):
    prepared = []
    monkeypatch.setattr(
        "routetools.swopp3_runner._prepare_case_output",
        lambda *args, **kwargs: prepared.append(args) or set(),
    )
    with pytest.raises((TypeError, ValueError), match="base_seed"):
        _run_case([DEPARTURE], output_dir=tmp_path / "out", base_seed=base_seed)
    assert prepared == []


_ROOT = Path(__file__).resolve().parents[1]
_EPOCH = datetime(2024, 1, 1)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """The SWOPP3 CLI with data loading and ``run_case`` stubbed."""
    path = _ROOT / "scripts" / "swopp3" / "swopp3_run.py"
    spec = importlib.util.spec_from_file_location("_swopp3_run_seed", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    calls: list[dict[str, Any]] = []

    def fake_run_case(case_id, departures, **kwargs):
        calls.append({"case_id": case_id, **kwargs})
        return [SimpleNamespace(energy_mwh=1.0, comp_time_s=1.0)]

    monkeypatch.setattr("routetools.swopp3_runner.run_case", fake_run_case)
    for name in ("load_era5_windfield", "load_era5_wavefield"):
        monkeypatch.setattr(f"routetools.era5.loader.{name}", lambda *a, **k: _wind)
    monkeypatch.setattr(
        "routetools.era5.loader.load_dataset_epoch", lambda *a, **k: _EPOCH
    )
    monkeypatch.setattr(
        "routetools.era5.loader.load_natural_earth_land_mask", lambda *a, **k: None
    )
    monkeypatch.setattr(
        xr,
        "open_dataset",
        lambda *a, **k: xr.Dataset(
            coords={"longitude": [-80.0, 0.0], "latitude": [30.0, 50.0]}
        ),
    )
    wind = tmp_path / "era5_wind_atlantic_2024.nc"
    wave = tmp_path / "era5_waves_atlantic_2024.nc"
    wind.touch()
    wave.touch()
    return SimpleNamespace(module=module, calls=calls, wind=wind, wave=wave)


def test_cli_passes_base_seed_to_run_case(cli, tmp_path):
    result = CliRunner().invoke(
        cli.module.app,
        [
            "--cases",
            "AO_WPS",
            "--wind-path-atlantic",
            str(cli.wind),
            "--wave-path-atlantic",
            str(cli.wave),
            "--output-dir",
            str(tmp_path / "out"),
            "--max-departures",
            "1",
            "--base-seed",
            "5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert [call["base_seed"] for call in cli.calls] == [5]


@pytest.mark.parametrize(
    ("case", "shown"),
    [("AO_WPS", True), ("AGC_WPS", False)],
    ids=["optimised", "great_circle"],
)
def test_cli_banner_shows_the_base_seed_of_optimised_cases(cli, tmp_path, case, shown):
    result = CliRunner().invoke(
        cli.module.app,
        [
            "--cases",
            case,
            "--wind-path-atlantic",
            str(cli.wind),
            "--wave-path-atlantic",
            str(cli.wave),
            "--output-dir",
            str(tmp_path / "out"),
            "--max-departures",
            "1",
            "--base-seed",
            "5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert ("  base_seed=5" in result.output) is shown


def test_profile_runs_use_and_record_their_base_seed(cli, tmp_path):
    config = tmp_path / "config.toml"
    run = (
        'cases = ["AO_WPS"]\n'
        f'wind_path_atlantic = "{cli.wind}"\n'
        f'wave_path_atlantic = "{cli.wave}"\n'
        "max_departures = 1\n"
        # Without it the profile path calls float(None) on the CLI default.
        "weather_penalty_weight = 100.0\n"
    )
    config.write_text(
        "[swopp3.experiments.seeded]\n"
        f'output_dir = "{tmp_path / "profile_out"}"\n'
        "[[swopp3.experiments.seeded.runs]]\n"
        'name = "own"\n' + run + "base_seed = 7\n"
        "[[swopp3.experiments.seeded.runs]]\n"
        'name = "cli"\n' + run
    )
    result = CliRunner().invoke(
        cli.module.app,
        ["seeded", "--config-path", str(config), "--base-seed", "3"],
    )
    assert result.exit_code == 0, result.output
    assert [call["base_seed"] for call in cli.calls] == [7, 3]
    manifest = json.loads(
        (tmp_path / "profile_out" / "experiment_manifest.json").read_text()
    )
    assert [run["base_seed"] for run in manifest["runs"]] == [7, 3]


@pytest.mark.parametrize("value", ["1.5", "-1", "true", '"7"'])
def test_profile_base_seed_must_be_an_integer_of_at_least_zero(cli, tmp_path, value):
    config = tmp_path / "config.toml"
    config.write_text(
        "[swopp3.experiments.bad]\n"
        f'output_dir = "{tmp_path / "profile_out"}"\n'
        "[[swopp3.experiments.bad.runs]]\n"
        'name = "run"\n'
        'cases = ["AO_WPS"]\n'
        f'wind_path_atlantic = "{cli.wind}"\n'
        f'wave_path_atlantic = "{cli.wave}"\n'
        "weather_penalty_weight = 100.0\n"
        f"base_seed = {value}\n"
    )
    result = CliRunner().invoke(cli.module.app, ["bad", "--config-path", str(config)])
    assert result.exit_code == 1
    assert "base_seed must be an integer >= 0" in result.output
    assert cli.calls == []
    assert not (tmp_path / "profile_out" / "experiment_manifest.json").exists()
