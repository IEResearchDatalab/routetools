"""Regression tests: the documented real-ocean pipeline applies FMS once.

``docs/REPRODUCING_BERS_PAPER.md`` runs two paper-pinned launchers and then
the published FMS stage (``run_fms_sweep_combined_strict.sh``) on their
output. ``run_optimised_departure`` runs FMS after CMA-ES and keeps the FMS
route, and the launchers had no way to stop after CMA-ES, so following the
guide applied FMS twice. The same held for ``swopp3_0526_slurm.sh``, which
runs the runner and then ``swopp3_apply_fms.py`` in one job.
"""

from __future__ import annotations

import importlib.util
import re
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import pytest
import xarray as xr
from typer.testing import CliRunner

from routetools.swopp3 import great_circle_route
from routetools.swopp3_runner import DepartureResult, run_optimised_departure

_ROOT = Path(__file__).resolve().parents[1]
_GUIDE = _ROOT / "docs" / "REPRODUCING_BERS_PAPER.md"
_DEP = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
_EPOCH = datetime(2024, 1, 1, 0, 0, 0)


def _zero_windfield(lon, lat, t):
    """Return a calm wind field."""
    return jnp.zeros_like(lon), jnp.zeros_like(lat)


def _stub_cmaes_and_fms(monkeypatch) -> dict[str, Any]:
    """Replace CMA-ES, FMS and energy evaluation with fast fakes."""
    captured: dict[str, Any] = {"calls": []}

    def fake_optimize(*, vectorfield, src, dst, land=None, **kwargs):
        captured["calls"].append("cmaes")
        curve = great_circle_route(src, dst, n_points=kwargs["L"])
        captured["cmaes_curve"] = curve
        return curve, {"cost": 0.0}

    def fake_optimize_fms(*, curve, **kwargs):
        captured["calls"].append("fms")
        return (curve + jnp.array([0.1, 0.0]))[None, ...], {"cost": [0.0]}

    def fake_evaluate_energy(curve, departure, passage_hours, wps, **kwargs):
        return 12.0, 3.0, 4.0

    monkeypatch.setattr("routetools.cmaes.optimize", fake_optimize)
    monkeypatch.setattr("routetools.fms.optimize_fms", fake_optimize_fms)
    monkeypatch.setattr(
        "routetools.swopp3_runner.evaluate_energy",
        fake_evaluate_energy,
    )
    return captured


@pytest.mark.xfail(
    reason="run_optimised_departure always runs FMS after CMA-ES",
    strict=True,
)
def test_runner_stops_after_cmaes_when_asked(monkeypatch):
    """With ``skip_fms=True`` the runner returns the CMA-ES route."""
    captured = _stub_cmaes_and_fms(monkeypatch)

    result = run_optimised_departure(
        "AO_WPS",
        _DEP,
        vectorfield=_zero_windfield,
        windfield=_zero_windfield,
        n_points=20,
        verbosity=0,
        skip_fms=True,
    )

    assert captured["calls"] == ["cmaes"]
    assert isinstance(result, DepartureResult)
    assert jnp.array_equal(result.curve, captured["cmaes_curve"])
    assert result.energy_mwh == pytest.approx(12.0)
    # No separate pre-FMS stage: the CMA-ES route is the result.
    assert result.cmaes_result is None


def _load_cli_module():
    """Import ``scripts/swopp3/swopp3_run.py`` as a module."""
    path = _ROOT / "scripts" / "swopp3" / "swopp3_run.py"
    spec = importlib.util.spec_from_file_location("_swopp3_run_cli", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """Return the CLI module with data loading and ``run_case`` stubbed."""
    module = _load_cli_module()
    calls: list[dict[str, Any]] = []

    def fake_run_case(case_id, departures, **kwargs):
        calls.append({"case_id": case_id, **kwargs})
        return [SimpleNamespace(energy_mwh=1.0, comp_time_s=1.0)]

    def fake_open_dataset(path, *args, **kwargs):
        return xr.Dataset(
            coords={"longitude": [-80.0, 0.0], "latitude": [30.0, 50.0]},
        )

    monkeypatch.setattr("routetools.swopp3_runner.run_case", fake_run_case)
    monkeypatch.setattr(
        "routetools.era5.loader.load_dataset_epoch",
        lambda *args, **kwargs: _EPOCH,
    )
    monkeypatch.setattr(
        "routetools.era5.loader.load_era5_windfield",
        lambda *args, **kwargs: _zero_windfield,
    )
    monkeypatch.setattr(
        "routetools.era5.loader.load_era5_wavefield",
        lambda *args, **kwargs: _zero_windfield,
    )
    monkeypatch.setattr(
        "routetools.era5.loader.load_natural_earth_land_mask",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(xr, "open_dataset", fake_open_dataset)

    wind = tmp_path / "era5_wind_atlantic_2024.nc"
    wave = tmp_path / "era5_waves_atlantic_2024.nc"
    wind.touch()
    wave.touch()
    return SimpleNamespace(
        module=module,
        calls=calls,
        wind=wind,
        wave=wave,
        tmp_path=tmp_path,
    )


@pytest.mark.xfail(reason="swopp3_run.py has no --skip-fms option", strict=True)
def test_cli_forwards_skip_fms(cli):
    """``--skip-fms`` reaches ``run_case`` on the direct CLI path."""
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
            str(cli.tmp_path / "out"),
            "--max-departures",
            "1",
            "--skip-fms",
        ],
    )

    assert result.exit_code == 0, result.output
    assert [call["case_id"] for call in cli.calls] == ["AO_WPS"]
    assert cli.calls[0]["skip_fms"] is True


@pytest.mark.xfail(
    reason="experiment profiles cannot stop the runner after CMA-ES",
    strict=True,
)
def test_profile_run_forwards_skip_fms(cli):
    """``skip_fms = true`` in a profile run reaches ``run_case``."""
    config = cli.tmp_path / "config.toml"
    config.write_text(
        "[swopp3.experiments.cmaes_only]\n"
        f'output_dir = "{cli.tmp_path / "profile_out"}"\n'
        "[[swopp3.experiments.cmaes_only.runs]]\n"
        'name = "atlantic"\n'
        'cases = ["AO_WPS"]\n'
        f'wind_path_atlantic = "{cli.wind}"\n'
        f'wave_path_atlantic = "{cli.wave}"\n'
        "max_departures = 1\n"
        # Without it the profile path calls float(None) on the CLI default.
        "weather_penalty_weight = 100.0\n"
        "skip_fms = true\n"
    )

    result = CliRunner().invoke(
        cli.module.app,
        ["cmaes_only", "--config-path", str(config)],
    )

    assert result.exit_code == 0, result.output
    assert [call["case_id"] for call in cli.calls] == ["AO_WPS"]
    assert cli.calls[0]["skip_fms"] is True


def _runner_commands(script: Path) -> list[list[str]]:
    """Return the argument lists of every ``swopp3_run.py`` call in a script."""
    text = re.sub(r"\\\n", " ", script.read_text())
    commands = []
    for line in text.splitlines():
        if "swopp3_run.py" in line and not line.lstrip().startswith("#"):
            commands.append(shlex.split(line))
    return commands


def _guide_launchers() -> list[Path]:
    """Return the launchers the guide runs before the published FMS stage."""
    text = _GUIDE.read_text()
    section = text.split("### Real-ocean corridors", 1)[1]
    section = section.split("run_fms_sweep_combined_strict.sh", 1)[0]
    return [_ROOT / name for name in re.findall(r"sbatch (\S+\.sh)", section)]


def _two_stage_scripts() -> list[Path]:
    """Return scripts that run the runner and then a separate FMS stage."""
    scripts = []
    for script in sorted((_ROOT / "scripts").rglob("*.sh")):
        text = script.read_text()
        if "swopp3_run.py" in text and "swopp3_apply_fms.py" in text:
            scripts.append(script)
    return scripts


def test_the_guide_names_the_two_launchers():
    """The launcher list the next test checks is the guide's own."""
    assert [path.name for path in _guide_launchers()] == [
        "swopp3_slurm_atlantic_k10.sh",
        "swopp3_slurm_pacific_k15_p400.sh",
    ]
    assert [path.name for path in _two_stage_scripts()] == ["swopp3_0526_slurm.sh"]


@pytest.mark.xfail(
    reason="the guide's launchers run FMS before the published FMS stage",
    strict=True,
)
@pytest.mark.parametrize(
    "script",
    [*_guide_launchers(), *_two_stage_scripts()],
    ids=lambda path: path.name,
)
def test_runner_skips_fms_before_a_separate_fms_stage(script):
    """Every runner call that a later FMS stage refines stops after CMA-ES."""
    commands = _runner_commands(script)
    assert commands, f"no swopp3_run.py call found in {script}"
    for command in commands:
        assert "--skip-fms" in command, " ".join(command)
