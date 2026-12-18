"""Regression tests: the documented real-ocean pipeline applies FMS once.

``docs/REPRODUCING_BERS_PAPER.md`` runs two paper-pinned launchers and then
the published FMS stage (``run_fms_sweep_combined_strict.sh``) on their
output. ``run_optimised_departure`` runs FMS after CMA-ES and keeps the FMS
route, and the launchers had no way to stop after CMA-ES, so following the
guide applied FMS twice. The same held for ``swopp3_0526_slurm.sh``, which
runs the runner and then ``swopp3_apply_fms.py`` in one job. The runner now
takes ``skip_fms`` (``--skip-fms`` on the CLI, ``skip_fms`` in a profile run),
and those scripts pass it. Each output root records in ``route_stage.json``
whether FMS refined its routes, and ``swopp3_apply_fms.py`` refuses routes
that FMS already refined.
"""

from __future__ import annotations

import errno
import importlib.util
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import pytest
import xarray as xr
from typer.testing import CliRunner

from routetools.swopp3 import departures_2024, great_circle_route
from routetools.swopp3_output import (
    RouteStageError,
    file_a_name,
    file_a_row,
    file_b_name,
    read_route_stage,
    waypoint_times,
    write_file_a,
    write_file_b,
    write_route_stage,
)
from routetools.swopp3_runner import (
    DepartureResult,
    run_case,
    run_optimised_departure,
)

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


def test_skip_fms_is_keyword_only():
    """Adding ``skip_fms`` shifts no positional argument."""
    params = inspect.signature(run_optimised_departure).parameters
    assert list(params)[7:9] == ["n_points", "verbosity"]
    assert params["skip_fms"].kind is inspect.Parameter.KEYWORD_ONLY


def test_skipped_fms_reports_the_time_of_the_whole_departure(monkeypatch):
    """``comp_time_s`` covers the departure, as with FMS, not CMA-ES alone."""
    _stub_cmaes_and_fms(monkeypatch)
    ticks: list[float] = []

    def fake_time() -> float:
        ticks.append(float(len(ticks)))
        return ticks[-1]

    monkeypatch.setattr(
        "routetools.swopp3_runner._time", SimpleNamespace(time=fake_time)
    )
    result = run_optimised_departure(
        "AO_WPS",
        _DEP,
        vectorfield=_zero_windfield,
        windfield=_zero_windfield,
        n_points=20,
        verbosity=0,
        skip_fms=True,
    )
    assert len(ticks) > 3
    assert result.comp_time_s == ticks[-1] - ticks[0]


def _run_case(tmp_path, **kwargs):
    return run_case(
        "AO_WPS",
        [_DEP],
        vectorfield=_zero_windfield,
        windfield=_zero_windfield,
        n_points=20,
        verbosity=0,
        **kwargs,
    )


def test_run_case_passes_skip_fms_to_the_runner(monkeypatch, tmp_path):
    """``run_case(skip_fms=True)`` writes CMA-ES routes and never runs FMS."""
    captured = _stub_cmaes_and_fms(monkeypatch)

    results = _run_case(tmp_path, output_dir=tmp_path / "out", skip_fms=True)

    assert captured["calls"] == ["cmaes"]
    assert len(results) == 1
    assert jnp.array_equal(results[0].curve, captured["cmaes_curve"])
    assert list((tmp_path / "out").rglob("*.csv"))
    assert read_route_stage(tmp_path / "out") is False


def test_run_case_records_the_route_stage_of_each_root(monkeypatch, tmp_path):
    _stub_cmaes_and_fms(monkeypatch)
    _run_case(tmp_path, output_dir=tmp_path / "bers", cmaes_output_dir=tmp_path / "cma")
    assert read_route_stage(tmp_path / "bers") is True
    assert read_route_stage(tmp_path / "cma") is False


def test_run_case_refuses_a_root_of_the_other_stage(monkeypatch, tmp_path):
    """Refined and unrefined routes never share a root; nothing is touched."""
    captured = _stub_cmaes_and_fms(monkeypatch)
    write_route_stage(tmp_path / "out", fms_applied=True)
    (tmp_path / "out" / "keep.csv").write_text("x\n")

    with pytest.raises(ValueError, match="fms_applied=True"):
        _run_case(tmp_path, output_dir=tmp_path / "out", skip_fms=True)
    assert captured["calls"] == []
    assert (tmp_path / "out" / "keep.csv").read_text() == "x\n"


def test_run_case_refuses_a_cmaes_root_with_skip_fms(monkeypatch, tmp_path):
    _stub_cmaes_and_fms(monkeypatch)
    with pytest.raises(ValueError, match="redundant with skip_fms"):
        _run_case(
            tmp_path,
            output_dir=tmp_path / "out",
            cmaes_output_dir=tmp_path / "cma",
            skip_fms=True,
        )


def test_run_case_refuses_optimised_routes_of_an_unknown_stage(monkeypatch, tmp_path):
    """Routes written before the marker existed may be refined: never guess."""
    captured = _stub_cmaes_and_fms(monkeypatch)
    old = tmp_path / "old"
    _run_case(tmp_path, output_dir=old)  # FMS-refined routes
    (old / "route_stage.json").unlink()  # as a run before this fix left them
    before = {path: path.read_bytes() for path in old.rglob("*.csv")}
    captured["calls"].clear()

    for resume in (True, False):
        with pytest.raises(ValueError, match="did not record whether FMS refined"):
            _run_case(tmp_path, output_dir=old, skip_fms=True, resume=resume)
    assert captured["calls"] == []
    assert read_route_stage(old) is None
    assert {path: path.read_bytes() for path in old.rglob("*.csv")} == before


def test_default_run_marks_unknown_routes_as_refined(monkeypatch, tmp_path):
    """Labelling unknown routes refined is safe: the FMS stage refuses them."""
    _stub_cmaes_and_fms(monkeypatch)
    old = tmp_path / "old"
    _run_case(tmp_path, output_dir=old)
    (old / "route_stage.json").unlink()
    _run_case(tmp_path, output_dir=old)  # the default command, as on main
    assert read_route_stage(old) is True


def test_refused_cmaes_root_leaves_no_marker_in_the_other(monkeypatch, tmp_path):
    """Both roots are checked before either is marked."""
    captured = _stub_cmaes_and_fms(monkeypatch)
    old = tmp_path / "old"
    _run_case(tmp_path, output_dir=old)
    (old / "route_stage.json").unlink()
    captured["calls"].clear()

    with pytest.raises(ValueError, match="did not record whether FMS refined"):
        _run_case(tmp_path, output_dir=tmp_path / "new", cmaes_output_dir=old)
    assert captured["calls"] == []
    assert read_route_stage(tmp_path / "new") is None
    assert read_route_stage(old) is None


def test_a_cmaes_root_of_the_other_stage_leaves_no_marker(monkeypatch, tmp_path):
    """The other-stage check, too, runs on both roots before either is marked."""
    captured = _stub_cmaes_and_fms(monkeypatch)
    write_route_stage(tmp_path / "cma", fms_applied=True)

    with pytest.raises(RouteStageError, match="fms_applied=True"):
        _run_case(
            tmp_path, output_dir=tmp_path / "new", cmaes_output_dir=tmp_path / "cma"
        )
    assert captured["calls"] == []
    assert read_route_stage(tmp_path / "new") is None


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_a_run_started_before_the_marker_resumes_once_marked(monkeypatch, tmp_path):
    """The refusal prints the command that records a CMA-ES root's stage.

    A run started before this fix with a ``cmaes_output_dir`` has no
    ``route_stage.json`` in either root, so ``--resume`` refuses it.
    """
    captured = _stub_cmaes_and_fms(monkeypatch)
    bers, cma = tmp_path / "bers", tmp_path / "pre-FMS 'cma' routes"
    _run_case(tmp_path, output_dir=bers, cmaes_output_dir=cma)
    for root in (bers, cma):
        (root / "route_stage.json").unlink()
    with pytest.raises(RouteStageError) as refusal:
        _run_case(tmp_path, output_dir=bers, cmaes_output_dir=cma, resume=True)

    command = str(refusal.value).splitlines()[-1].strip()
    assert command.startswith("printf ")
    subprocess.run(["bash", "-c", command], check=True)
    captured["calls"].clear()
    _run_case(tmp_path, output_dir=bers, cmaes_output_dir=cma, resume=True)
    assert captured["calls"] == []  # every departure was already complete
    assert read_route_stage(bers) is True
    assert read_route_stage(cma) is False


@pytest.mark.parametrize(
    "text",
    [
        '{"fms_applied": 1}',
        '{"fms_applied": "false"}',
        '{"fms_applied": null}',
        "{}",
        "[]",
        '{"fms_ap',
    ],
)
def test_an_invalid_route_stage_record_is_refused(tmp_path, text):
    """Only a JSON true or false counts, so every reader agrees on it."""
    (tmp_path / "route_stage.json").write_text(text)
    with pytest.raises(RouteStageError, match="route_stage.json"):
        read_route_stage(tmp_path)
    with pytest.raises(RouteStageError, match="route_stage.json"):
        write_route_stage(tmp_path, fms_applied=False)


def test_a_route_stage_record_is_never_relabelled(tmp_path):
    write_route_stage(tmp_path, fms_applied=False)
    with pytest.raises(RouteStageError, match="fms_applied=False"):
        write_route_stage(tmp_path, fms_applied=True)
    with pytest.raises(TypeError):
        write_route_stage(tmp_path, fms_applied=0)  # type: ignore[arg-type]
    assert read_route_stage(tmp_path) is False
    assert [path.name for path in tmp_path.iterdir()] == ["route_stage.json"]


def test_a_route_stage_record_is_written_whole_or_not_at_all(monkeypatch, tmp_path):
    def no_hard_links(src, dst):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    def fail(src, dst):
        raise OSError("disk full")

    # The link fails as on a file system without hard links, then the replace
    monkeypatch.setattr("routetools.swopp3_output.os.link", no_hard_links)
    monkeypatch.setattr("routetools.swopp3_output.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_route_stage(tmp_path, fms_applied=False)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "code",
    [errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS],
    ids=["EPERM", "ENOTSUP", "EOPNOTSUPP", "ENOSYS"],
)
def test_a_file_system_without_hard_links_still_gets_a_record(
    monkeypatch, tmp_path, code
):
    def fail(src, dst):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr("routetools.swopp3_output.os.link", fail)
    write_route_stage(tmp_path, fms_applied=False)
    assert read_route_stage(tmp_path) is False
    assert [path.name for path in tmp_path.iterdir()] == ["route_stage.json"]


def test_another_link_error_is_not_taken_for_a_lack_of_hard_links(
    monkeypatch, tmp_path
):
    """A replace after a failed link could overwrite another writer's record."""

    def fail(src, dst):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr("routetools.swopp3_output.os.link", fail)
    monkeypatch.setattr(
        "routetools.swopp3_output.os.replace",
        lambda *args: pytest.fail("replaced after an I/O error"),
    )
    with pytest.raises(OSError) as raised:
        write_route_stage(tmp_path, fms_applied=False)
    assert raised.value.errno == errno.EIO
    assert list(tmp_path.iterdir()) == []


def test_a_recorded_route_stage_is_not_written_again(monkeypatch, tmp_path):
    """Runs that share a folder find its stage recorded and leave it."""
    write_route_stage(tmp_path, fms_applied=True)
    for name in ("link", "replace"):
        monkeypatch.setattr(
            f"routetools.swopp3_output.os.{name}",
            lambda *args: pytest.fail("route_stage.json written again"),
        )
    write_route_stage(tmp_path, fms_applied=True)
    assert read_route_stage(tmp_path) is True


def test_a_writer_that_loses_the_race_to_the_other_stage_is_refused(
    monkeypatch, tmp_path
):
    """Another writer records the other stage after this one found none."""
    link = os.link

    def other_writer_first(src, dst):
        Path(dst).write_text('{"fms_applied": true}\n')
        link(src, dst)

    monkeypatch.setattr("routetools.swopp3_output.os.link", other_writer_first)
    with pytest.raises(RouteStageError, match="fms_applied=True"):
        write_route_stage(tmp_path, fms_applied=False)
    assert read_route_stage(tmp_path) is True
    assert [path.name for path in tmp_path.iterdir()] == ["route_stage.json"]


def test_writers_sharing_a_folder_never_collide(tmp_path):
    """Each write goes through a temporary file of its own."""
    roots = [tmp_path / str(index) for index in range(50)]

    def write_and_read(root):
        write_route_stage(root, fms_applied=False)
        return read_route_stage(root)

    with ThreadPoolExecutor(max_workers=8) as pool:
        stages = list(pool.map(write_and_read, [r for r in roots for _ in range(8)]))
    assert stages == [False] * len(stages)
    names = [path.name for root in roots for path in root.iterdir()]
    assert names == ["route_stage.json"] * len(roots)


def test_writers_with_different_stages_never_both_succeed(tmp_path):
    """Of two writers racing on a new folder, the record keeps the winner's."""
    roots = [tmp_path / str(index) for index in range(200)]

    def write(job):
        root, fms_applied = job
        try:
            write_route_stage(root, fms_applied=fms_applied)
        except RouteStageError:
            return None
        return fms_applied

    jobs = [(root, stage) for root in roots for stage in (True, False)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, jobs))
    for index, root in enumerate(roots):
        winners = [
            stage for stage in results[2 * index : 2 * index + 2] if stage is not None
        ]
        assert winners == [read_route_stage(root)]


def test_great_circle_routes_do_not_block_the_marker(monkeypatch, tmp_path):
    """GC routes have no FMS stage, so an unmarked root holding them is fine."""
    _stub_cmaes_and_fms(monkeypatch)
    write_file_a([], tmp_path / "out" / file_a_name(1, "AGC_WPS"))
    _run_case(tmp_path, output_dir=tmp_path / "out", skip_fms=True)
    assert read_route_stage(tmp_path / "out") is False


def _load_apply_fms_module():
    """Import ``scripts/swopp3/swopp3_apply_fms.py`` as a module."""
    path = _ROOT / "scripts" / "swopp3" / "swopp3_apply_fms.py"
    spec = importlib.util.spec_from_file_location("_swopp3_apply_fms", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_fms_stage_refuses_routes_that_fms_refined(tmp_path):
    apply_fms = _load_apply_fms_module()
    write_route_stage(tmp_path / "bers", fms_applied=True)
    with pytest.raises(ValueError, match="applies FMS twice"):
        apply_fms.apply_fms_to_outputs(tmp_path / "bers", quiet=True)
    assert not (tmp_path / "bers_fms").exists()

    # The override gets past the check (and then finds no case files here).
    with pytest.raises(FileNotFoundError, match="No SWOPP3 summary CSV"):
        apply_fms.apply_fms_to_outputs(
            tmp_path / "bers", allow_refined_input=True, quiet=True
        )


def test_fms_stage_accepts_cmaes_routes_and_notes_unknown_ones(tmp_path, capsys):
    apply_fms = _load_apply_fms_module()
    write_route_stage(tmp_path / "cma", fms_applied=False)
    with pytest.raises(FileNotFoundError, match="No SWOPP3 summary CSV"):
        apply_fms.apply_fms_to_outputs(tmp_path / "cma")
    assert "route_stage.json" not in capsys.readouterr().out

    (tmp_path / "legacy").mkdir()
    with pytest.raises(FileNotFoundError, match="No SWOPP3 summary CSV"):
        apply_fms.apply_fms_to_outputs(tmp_path / "legacy")
    assert "has no route_stage.json" in capsys.readouterr().out


def test_fms_stage_marks_its_output_as_refined(tmp_path):
    apply_fms = _load_apply_fms_module()
    write_route_stage(tmp_path / "cma", fms_applied=False)
    write_file_a([], tmp_path / "cma" / file_a_name(1, "AGC_WPS"))
    apply_fms.apply_fms_to_outputs(
        tmp_path / "cma", output_dir=tmp_path / "fms", quiet=True
    )
    assert (tmp_path / "fms" / file_a_name(1, "AGC_WPS")).exists()
    assert read_route_stage(tmp_path / "fms") is True


def test_fms_stage_refuses_an_output_folder_of_cmaes_routes(tmp_path):
    apply_fms = _load_apply_fms_module()
    write_route_stage(tmp_path / "cma", fms_applied=False)
    write_file_a([], tmp_path / "cma" / file_a_name(1, "AGC_WPS"))
    write_route_stage(tmp_path / "out", fms_applied=False)
    with pytest.raises(RouteStageError, match="fms_applied=False"):
        apply_fms.apply_fms_to_outputs(
            tmp_path / "cma", output_dir=tmp_path / "out", quiet=True
        )
    assert not (tmp_path / "out" / file_a_name(1, "AGC_WPS")).exists()


def test_fms_stage_exits_with_code_3_on_a_refusal(tmp_path):
    apply_fms = _load_apply_fms_module()
    write_route_stage(tmp_path / "bers", fms_applied=True)
    result = CliRunner().invoke(apply_fms.app, [str(tmp_path / "bers")])
    assert result.exit_code == apply_fms.ROUTE_STAGE_EXIT_CODE == 3, result.output
    assert "applies FMS twice" in result.output


def _bash_major() -> int:
    """Return the major version of the ``bash`` on PATH, 0 if there is none."""
    if shutil.which("bash") is None:
        return 0
    version = subprocess.run(
        ["bash", "-c", "echo ${BASH_VERSINFO[0]}"], capture_output=True, text=True
    ).stdout.strip()
    return int(version) if version.isdigit() else 0


# The sweep scripts read $BASHPID, which bash 3 (macOS's /bin/bash) lacks.
@pytest.mark.skipif(_bash_major() < 4, reason="needs bash 4 or later")
@pytest.mark.parametrize(
    "name", ["run_fms_sweep_combined.sh", "run_fms_sweep_combined_strict.sh"]
)
def test_fms_sweep_stops_on_a_route_stage_refusal(tmp_path, name):
    """A refusal (exit code 3) is final: the sweep does not retry it."""
    script = tmp_path / "scripts" / "swopp3" / name
    script.parent.mkdir(parents=True)
    shutil.copy(_ROOT / "scripts" / "swopp3" / name, script)
    era5 = tmp_path / "data" / "era5"
    era5.mkdir(parents=True)
    for kind in ("wind", "waves"):
        for corridor in ("atlantic", "pacific"):
            (era5 / f"era5_{kind}_{corridor}_2024.nc").touch()
            (era5 / f"era5_{kind}_{corridor}_2025_01.nc").touch()
    (tmp_path / "output").mkdir()
    calls = tmp_path / "uv_calls"
    fake_uv = tmp_path / "bin" / "uv"
    fake_uv.parent.mkdir()
    fake_uv.write_text(f'#!/bin/sh\necho "$@" >> "{calls}"\nexit 3\n')
    fake_uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake_uv.parent}{os.pathsep}{os.environ['PATH']}"}

    result = subprocess.run(
        ["bash", str(script)], env=env, capture_output=True, text=True, timeout=30
    )

    assert result.returncode == 3, result.stdout + result.stderr
    assert len(calls.read_text().splitlines()) == 1
    assert not list((tmp_path / "output").glob("*.pid"))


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
    manifest = json.loads(
        (cli.tmp_path / "profile_out" / "experiment_manifest.json").read_text()
    )
    assert [run["skip_fms"] for run in manifest["runs"]] == [True]


def _no_data_loading(monkeypatch) -> None:
    for name in (
        "load_dataset_epoch",
        "load_era5_windfield",
        "load_era5_wavefield",
        "load_natural_earth_land_mask",
    ):
        monkeypatch.setattr(
            f"routetools.era5.loader.{name}",
            lambda *args, **kwargs: pytest.fail("weather loaded"),
        )


def test_cli_refuses_skip_fms_with_a_cmaes_dir_before_loading(cli, monkeypatch):
    _no_data_loading(monkeypatch)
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
            "--cmaes-output-dir",
            str(cli.tmp_path / "cma"),
            "--max-departures",
            "1",
            "--skip-fms",
        ],
    )
    assert result.exit_code == 1
    assert "redundant with skip_fms" in result.output
    assert cli.calls == []


def test_profile_resume_checks_the_stage_of_complete_folders(cli, monkeypatch):
    """``--resume`` with every departure done still refuses unknown routes."""
    _no_data_loading(monkeypatch)
    departure = departures_2024()[0]
    old = cli.tmp_path / "old"  # complete, written before the marker existed
    curve = great_circle_route(
        jnp.array([-3.8, 43.5]), jnp.array([-74.0, 40.5]), n_points=10
    )
    track = file_b_name(1, "AO_WPS", departure)
    write_file_b(curve, waypoint_times(curve, departure, 354), old / "tracks" / track)
    row = file_a_row(
        departure=departure,
        passage_hours=354,
        energy_mwh=1.0,
        max_wind_mps=1.0,
        max_hs_m=1.0,
        distance_nm=1.0,
        details_filename=track,
    )
    write_file_a([row], old / file_a_name(1, "AO_WPS"))
    config = cli.tmp_path / "config.toml"
    config.write_text(
        "[swopp3.experiments.cmaes_only]\n"
        f'output_dir = "{old}"\n'
        "[[swopp3.experiments.cmaes_only.runs]]\n"
        'name = "atlantic"\n'
        'cases = ["AO_WPS"]\n'
        f'wind_path_atlantic = "{cli.wind}"\n'
        f'wave_path_atlantic = "{cli.wave}"\n'
        "max_departures = 1\n"
        "weather_penalty_weight = 100.0\n"
        "skip_fms = true\n"
    )

    result = CliRunner().invoke(
        cli.module.app, ["cmaes_only", "--config-path", str(config), "--resume"]
    )

    assert result.exit_code == 1, result.output
    assert "did not record whether FMS refined" in result.output
    assert "already complete" not in result.output
    assert read_route_stage(old) is None
    assert not (old / "experiment_manifest.json").exists()


def test_profile_checks_every_run_before_the_first(cli, monkeypatch):
    """Runs that would mix route stages in one folder are refused up front."""
    _no_data_loading(monkeypatch)
    out = cli.tmp_path / "profile_out"
    runs = "".join(
        "[[swopp3.experiments.mixed.runs]]\n"
        f'name = "{name}"\n'
        'cases = ["AO_WPS"]\n'
        f'wind_path_atlantic = "{cli.wind}"\n'
        f'wave_path_atlantic = "{cli.wave}"\n'
        "max_departures = 1\n"
        "weather_penalty_weight = 100.0\n"
        f"skip_fms = {skip_fms}\n"
        for name, skip_fms in (("refined", "false"), ("cmaes", "true"))
    )
    config = cli.tmp_path / "config.toml"
    config.write_text(f'[swopp3.experiments.mixed]\noutput_dir = "{out}"\n' + runs)

    result = CliRunner().invoke(cli.module.app, ["mixed", "--config-path", str(config)])

    assert result.exit_code == 1, result.output
    assert "runs 'refined' and 'cmaes' of this profile" in result.output
    assert cli.calls == []
    assert not (out / "experiment_manifest.json").exists()
    assert read_route_stage(out) is None


@pytest.mark.parametrize(
    ("second", "message"),
    [
        (
            'cases = ["AO_WPS", "AGC_WPS"]\nskip_fms = true\n',
            "runs 'first' and 'second' of this profile",
        ),
        (
            'cases = ["AO_WPS"]\nskip_fms = true\ncmaes_output_dir = "{cma}"\n',
            "redundant with skip_fms",
        ),
        (
            'cases = ["AO_WPS"]\ncmaes_output_dir = "{cma}"\n',
            "holds routes with fms_applied=True",
        ),
    ],
    ids=[
        "great circle and optimised",
        "skip_fms with cmaes folder",
        "refined cmaes folder",
    ],
)
def test_profile_checks_a_later_run_before_the_first(cli, monkeypatch, second, message):
    """A later run's folders are checked before the first run starts."""
    _no_data_loading(monkeypatch)
    out = cli.tmp_path / "profile_out"
    cma = cli.tmp_path / "cma"
    write_route_stage(cma, fms_applied=True)
    common = (
        f'wind_path_atlantic = "{cli.wind}"\n'
        f'wave_path_atlantic = "{cli.wave}"\n'
        "max_departures = 1\n"
        "weather_penalty_weight = 100.0\n"
    )
    config = cli.tmp_path / "config.toml"
    config.write_text(
        f'[swopp3.experiments.later]\noutput_dir = "{out}"\n'
        "[[swopp3.experiments.later.runs]]\n"
        'name = "first"\ncases = ["AO_WPS"]\n'
        + common
        + "[[swopp3.experiments.later.runs]]\n"
        + 'name = "second"\n'
        + second.format(cma=cma)
        + common
    )

    result = CliRunner().invoke(cli.module.app, ["later", "--config-path", str(config)])

    assert result.exit_code == 1, result.output
    assert message in result.output
    assert cli.calls == []
    assert not (out / "experiment_manifest.json").exists()


def _invocations(script: Path, name: str) -> list[list[str]]:
    """Return the argument lists of every call of the Python script *name*."""
    text = re.sub(r"\\\n", " ", script.read_text())
    call = re.compile(rf"^\s*(?:uv run|python)\b.*\b{re.escape(name)}\b")
    return [shlex.split(line) for line in text.splitlines() if call.match(line)]


def _runner_commands(script: Path) -> list[list[str]]:
    """Return the argument lists of every ``swopp3_run.py`` call in a script."""
    return _invocations(script, "swopp3_run.py")


def _guide_launchers() -> list[Path]:
    """Return the launchers the guide runs before the published FMS stage.

    An empty list if the guide's section moved: the next test then fails,
    instead of the whole module failing to collect.
    """
    text = _GUIDE.read_text()
    if "### Real-ocean corridors" not in text:
        return []
    section = text.split("### Real-ocean corridors", 1)[1]
    section = section.split("run_fms_sweep_combined_strict.sh", 1)[0]
    return [_ROOT / name for name in re.findall(r"sbatch (\S+\.sh)", section)]


def _two_stage_scripts() -> list[Path]:
    """Return scripts that run the runner and then a separate FMS stage."""
    scripts = []
    for script in sorted((_ROOT / "scripts").rglob("*.sh")):
        if _runner_commands(script) and _invocations(script, "swopp3_apply_fms.py"):
            scripts.append(script)
    return scripts


def test_the_guide_names_the_two_launchers():
    """The launcher list the next test checks is the guide's own."""
    assert [path.name for path in _guide_launchers()] == [
        "swopp3_slurm_atlantic_k10.sh",
        "swopp3_slurm_pacific_k15_p400.sh",
    ]
    assert [path.name for path in _two_stage_scripts()] == ["swopp3_0526_slurm.sh"]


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
