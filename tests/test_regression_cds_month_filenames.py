"""CDS and GCS must name the same download the same way.

``scripts/data/download_era5.py`` parses ``--months`` as integers, but the
CDS ``_output_filename`` expects zero-padded strings. Twelve months then give
``..._2024_1-12.nc`` instead of the canonical ``..._2024.nc``, and one month
gives ``..._2025_1.nc`` where GCS writes ``..._2025_01.nc``, so a directory
filled by both backends holds the same month twice.
"""

import pytest

from routetools.era5 import download_cds, download_gcs


@pytest.mark.xfail(strict=True, reason="bug: integer months break CDS file names")
def test_twelve_integer_months_give_the_canonical_name(tmp_path):
    path = download_cds._output_filename(
        tmp_path, "wind", "atlantic", "2024", list(range(1, 13))
    )
    assert path.name == "era5_wind_atlantic_2024.nc"


@pytest.mark.xfail(strict=True, reason="bug: CDS and GCS name one month differently")
def test_cds_and_gcs_agree_on_a_single_month(tmp_path):
    cds = download_cds._output_filename(tmp_path, "wind", "atlantic", "2025", [1])
    gcs = download_gcs._output_filename(tmp_path, "wind", "atlantic", "2025", [1])
    assert cds.name == gcs.name
