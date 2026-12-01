"""The synthetic aggregation must record failed runs and check the land first.

``scripts/paper/synthetic/results.py`` stores ``cost_cmaes = NaN`` when the
CMA-ES route crosses land and ``cost_fms = NaN`` when FMS ends above CMA-ES,
and writes no costs at all when the source or destination is on land.
``build_dataframe`` drops every such run with ``dropna`` before anything
else: the results CSV keeps no trace of them, and the "land generation is
not consistent" check, which runs after the ``dropna``, can never fire.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/paper/synthetic/results.py"
NAN = float("nan")


def _load_results_script():
    spec = importlib.util.spec_from_file_location("synthetic_results", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(random_seed=0, cost_cmaes=None, cost_fms=None, water_level=0.9):
    """A JSON record with the keys results.py writes on each branch."""
    record = {
        "vectorfield": "fourvortices",
        "water_level": water_level,
        "resolution": 3,
        "random_seed": random_seed,
        "popsize": 500,
        "travel_stw": 1,
    }
    if water_level >= 1.0:  # list_config_combinations drops these keys
        del record["resolution"], record["random_seed"]
    if cost_cmaes is not None:  # CMA-ES ran
        record.update(cost_cmaes=cost_cmaes, comp_time_cmaes=1, niter_cmaes=40)
    if cost_fms is not None:  # FMS ran
        record.update(cost_fms=cost_fms, comp_time_fms=1, niter_fms=30)
    return record


def _write(path: Path, records: list[dict]) -> str:
    path.mkdir()
    for idx, record in enumerate(records):
        (path / f"{idx:06d}.json").write_text(json.dumps(record))
    return str(path)


RECORDS = [
    _record(0, 10.0, 9.0),
    _record(0, 10.2, 9.1),
    _record(0, 10.1, 9.05),
    _record(0, NAN),  # the CMA-ES route crossed land
    _record(0, 10.0, NAN),  # FMS ended above CMA-ES
    _record(1),  # source or destination on land: nothing ran
    _record(1),
    _record(0, 1e10 + 3),  # a land penalty: the CMA-ES route crossed land
    _record(0, -1.0),  # a negative cost is invalid
    _record(0, 10.0, 2e4),  # so is an FMS cost of 1e4 or more
]
EXPECTED_STATUSES = [
    "ok",
    "ok",
    "ok",
    "cmaes_on_land",
    "fms_worse",
    "src_dst_on_land",
    "src_dst_on_land",
    "cmaes_on_land",
    "cmaes_on_land",
    "fms_worse",
]


@pytest.mark.xfail(strict=True, reason="bug: failed runs leave no trace")
def test_every_run_is_recorded_with_its_status(tmp_path, capsys):
    results = _load_results_script()
    path_jsons = _write(tmp_path / "land", RECORDS)
    results.build_dataframe(path_jsons, path_results=str(tmp_path), experiment="land")

    runs = pd.read_csv(tmp_path / "runs_land.csv")
    assert runs["json"].tolist() == list(range(len(RECORDS)))
    assert runs["status"].tolist() == EXPECTED_STATUSES
    printed = capsys.readouterr().out.splitlines()
    summary = "10 runs; ok 3, src_dst_on_land 2, cmaes_on_land 3, fms_worse 2"
    assert f"land: {summary}" in printed
    # The results CSV holds exactly the runs that the runs CSV calls ok.
    written = pd.read_csv(tmp_path / "results_land.csv")
    ok = runs.loc[runs["status"] == "ok", "json"]
    assert sorted(written["json"]) == ok.tolist()


def test_results_frame_keeps_only_successful_runs(tmp_path):
    """The tables' frame and CSV are unchanged: successful runs only."""
    results = _load_results_script()
    path_jsons = _write(tmp_path / "land", RECORDS)
    df = results.build_dataframe(
        path_jsons, path_results=str(tmp_path), experiment="land"
    )
    assert len(df) == 3
    assert set(df["json"]) == {0, 1, 2}
    written = pd.read_csv(tmp_path / "results_land.csv")
    assert set(written["json"]) == {0, 1, 2}
    assert "status" not in df.columns
    assert "status" not in written.columns


@pytest.mark.xfail(strict=True, reason="bug: the land check runs after dropna")
def test_inconsistent_land_generation_is_refused(tmp_path):
    results = _load_results_script()
    records = [_record(1), _record(1, 11.0, 10.0)]  # same land, src on land once
    with pytest.raises(ValueError, match="Land generation is not consistent"):
        results.build_dataframe(
            _write(tmp_path / "land", records),
            path_results=str(tmp_path),
            experiment="land",
        )
    # The runs are recorded before the check stops the aggregation.
    assert len(pd.read_csv(tmp_path / "runs_land.csv")) == 2


@pytest.mark.xfail(strict=True, reason="bug: the land check skips NaN keys")
def test_land_check_covers_runs_without_land_in_a_land_experiment(tmp_path):
    """Runs without land have NaN land keys; the check must not skip them."""
    results = _load_results_script()
    consistent = [
        _record(1, 11.0, 10.0),
        _record(cost_cmaes=10.0, cost_fms=9.0, water_level=1.0),
        _record(cost_cmaes=10.5, cost_fms=9.5, water_level=1.0),
    ]
    df = results.build_dataframe(_write(tmp_path / "consistent", consistent))
    assert len(df) == 3

    # Two runs on the same (empty) land disagree on the source being on land.
    inconsistent = [*consistent[:2], _record(water_level=1.0)]
    with pytest.raises(ValueError, match="water_level': 1.0"):
        results.build_dataframe(_write(tmp_path / "inconsistent", inconsistent))


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([_record(1), _record(1)], r"no successful runs in .* ok 0, src_dst_on_land 2"),
        ([_record(0, NAN)], r"no successful runs in .* ok 0, .*cmaes_on_land 1"),
        ([], "no successful runs: no records in"),
    ],
    ids=["src_dst_on_land", "cmaes_on_land", "no_records"],
)
@pytest.mark.xfail(strict=True, reason="bug: a bare KeyError, no counts")
def test_an_experiment_without_successful_runs_stops_clearly(
    tmp_path, records, message
):
    results = _load_results_script()
    with pytest.raises(ValueError, match=message):
        results.build_dataframe(
            _write(tmp_path / "land", records),
            path_results=str(tmp_path),
            experiment="land",
        )
    # The failed runs are recorded before the aggregation stops.
    if records:
        assert len(pd.read_csv(tmp_path / "runs_land.csv")) == len(records)


def test_runs_without_land_pass_the_land_check(tmp_path):
    results = _load_results_script()
    records = [_record(cost_cmaes=10.0, cost_fms=9.0, water_level=1.0)] * 2
    df = results.build_dataframe(_write(tmp_path / "noland", records))
    assert len(df) == 2
