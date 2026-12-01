"""CDS and GCS must name the same download the same way.

``scripts/data/download_era5.py`` parses ``--months`` as integers, but the
CDS ``_output_filename`` expected zero-padded strings. Twelve months then gave
``..._2024_1-12.nc`` instead of the canonical ``..._2024.nc``, and one month
gave ``..._2025_1.nc`` where GCS writes ``..._2025_01.nc``, so a directory
filled by both backends held the same month twice.
"""

import numpy as np
import pytest

from routetools.era5 import download_cds, download_gcs


def test_twelve_integer_months_give_the_canonical_name(tmp_path):
    path = download_cds._output_filename(
        tmp_path, "wind", "atlantic", "2024", list(range(1, 13))
    )
    assert path.name == "era5_wind_atlantic_2024.nc"


def test_cds_and_gcs_agree_on_a_single_month(tmp_path):
    cds = download_cds._output_filename(tmp_path, "wind", "atlantic", "2025", [1])
    gcs = download_gcs._output_filename(tmp_path, "wind", "atlantic", "2025", [1])
    assert cds.name == gcs.name


@pytest.mark.parametrize(
    "months", [[2], [1, 2], [2, 1], [3, 5, 4], [12], list(range(1, 13))]
)
def test_cds_and_gcs_agree_on_integer_months(tmp_path, months):
    cds = download_cds._output_filename(tmp_path, "waves", "pacific", "2024", months)
    gcs = download_gcs._output_filename(tmp_path, "waves", "pacific", "2024", months)
    assert cds.name == gcs.name


@pytest.mark.parametrize(
    "months, expected",
    [
        (None, [f"{m:02d}" for m in range(1, 13)]),
        ([], [f"{m:02d}" for m in range(1, 13)]),
        (["1"], ["01"]),
        ([1, "02"], ["01", "02"]),
        ([12], ["12"]),
    ],
)
def test_months_are_normalized(months, expected):
    assert download_cds._normalize_months(months) == expected


@pytest.mark.parametrize("months", ["12", 3, 0, ""])
def test_a_single_month_must_be_a_list(months):
    with pytest.raises(TypeError, match="list of months"):
        download_cds._normalize_months(months)


@pytest.mark.parametrize("months", [[1.5], [True], [None]])
def test_months_must_be_integers_or_strings(months):
    with pytest.raises(TypeError, match="integers or strings"):
        download_cds._normalize_months(months)


def test_numpy_months():
    assert download_cds._normalize_months(np.array([1, 2])) == ["01", "02"]
    with pytest.raises(ValueError, match="between 1 and 12"):
        download_cds._normalize_months(np.array([0]))


def test_bad_months_are_refused_before_anything_is_created(tmp_path, monkeypatch):
    monkeypatch.setattr(
        download_cds, "_ensure_cdsapi", lambda: pytest.fail("client created")
    )
    with pytest.raises(ValueError, match="between 1 and 12"):
        download_cds.download_era5_wind(tmp_path / "out", months=[13])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("months", [[0], [1, 13]])
def test_months_outside_the_year_are_rejected(months):
    with pytest.raises(ValueError, match="between 1 and 12"):
        download_cds._normalize_months(months)


@pytest.mark.parametrize(
    "months, name",
    [
        (["01"], "era5_wind_atlantic_2025_01.nc"),
        (["01", "02"], "era5_wind_atlantic_2025_01-02.nc"),
        ([f"{m:02d}" for m in range(1, 13)], "era5_wind_atlantic_2025.nc"),
    ],
)
def test_zero_padded_months_keep_their_names(tmp_path, months, name):
    path = download_cds._output_filename(tmp_path, "wind", "atlantic", "2025", months)
    assert path.name == name


@pytest.fixture
def cds_requests(monkeypatch):
    requests = []

    class _Client:
        def retrieve(self, name, request, target):
            requests.append(request)
            with open(target, "wb") as handle:
                handle.write(b"data")

    monkeypatch.setattr(download_cds, "_ensure_cdsapi", lambda: _Client())
    return requests


def test_cds_request_and_name_for_integer_months(tmp_path, cds_requests):
    path = download_cds.download_era5_waves(
        tmp_path, corridor="atlantic", year="2025", months=[1, 2]
    )
    assert path.name == "era5_waves_atlantic_2025_01-02.nc"
    assert cds_requests[0]["month"] == ["01", "02"]


def test_cds_wind_request_and_name_for_integer_months(tmp_path, cds_requests):
    path = download_cds.download_era5_wind(
        tmp_path, corridor="pacific", year="2025", months=[1]
    )
    assert path.name == "era5_wind_pacific_2025_01.nc"
    assert cds_requests[0]["month"] == ["01"]


def test_download_all_with_integer_months(tmp_path, cds_requests):
    paths = download_cds.download_all(tmp_path, year="2025", months=[1])
    assert sorted(p.name for p in paths) == [
        "era5_waves_atlantic_2025_01.nc",
        "era5_waves_pacific_2025_01.nc",
        "era5_wind_atlantic_2025_01.nc",
        "era5_wind_pacific_2025_01.nc",
    ]
    assert all(request["month"] == ["01"] for request in cds_requests)
