"""A failed GCS download must not leave a partial file that later runs trust.

``_download_by_month`` writes one temporary NetCDF per month. When a month
fails part-way, the cleanup deletes the months that completed, keeps the
half-written one, and ``rmdir`` then raises ``OSError`` over the real error.
The next run merges the half-written month as if complete, so the final file
holds NaN where no data arrived, and the wave loader reads it as a calm sea.

The ARCO-ERA5 store is replaced by a synthetic dask-backed dataset whose
February chunks fail on the first attempt; nothing is downloaded.
"""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

import routetools.era5.download_gcs as gcs

TIMES = np.datetime64("2024-01-01T00", "h") + np.arange(24 * 60) * np.timedelta64(
    1, "h"
)
LATS = np.array([40.25, 40.0])
LONS = np.array([0.0, 300.0, 359.75])

# netCDF4 warns about the numpy ABI on first import; the warning is harmless.
pytestmark = pytest.mark.filterwarnings("ignore:numpy.ndarray size changed")


@pytest.fixture
def flaky_store(monkeypatch):
    state = {"fail": True}

    def fail_in_february(block, block_info=None):
        start = block_info[0]["array-location"][0][0]
        if state["fail"] and TIMES[start] >= np.datetime64("2024-02-10T00", "h"):
            raise ConnectionError("simulated GCS read timeout")
        return block

    def fake_open(variables):
        shape = (len(TIMES), len(LATS), len(LONS))
        data = {
            name: (
                ("time", "latitude", "longitude"),
                da.full(shape, 2.0, dtype=np.float32, chunks=(120, 2, 3)).map_blocks(
                    fail_in_february, dtype=np.float32
                ),
            )
            for name in variables
        }
        coords = {"time": TIMES, "latitude": LATS, "longitude": LONS}
        return xr.Dataset(data, coords=coords)

    monkeypatch.setattr(gcs, "_open_era5_zarr", fake_open)
    monkeypatch.setattr(gcs, "_ensure_deps", lambda: None)
    return state


def _download(out_dir):
    return gcs.download_era5_waves_gcs(
        out_dir, corridor="atlantic", year="2024", months=[1, 2]
    )


@pytest.mark.xfail(strict=True, reason="bug: cleanup OSError masks the download error")
def test_download_error_is_not_masked(tmp_path, flaky_store):
    with pytest.raises(ConnectionError):
        _download(tmp_path)


@pytest.mark.xfail(strict=True, reason="bug: a half-written month is merged as NaN")
def test_retry_after_failure_has_no_missing_data(tmp_path, flaky_store):
    with pytest.raises(Exception):  # noqa: B017 - any failure of the first run
        _download(tmp_path)
    flaky_store["fail"] = False
    final = _download(tmp_path)
    with xr.open_dataset(final) as ds:
        assert not np.isnan(ds[gcs.WAVE_HS_VAR].values).any()


@pytest.mark.xfail(strict=True, reason="bug: a failed single month is kept as final")
def test_failed_single_month_leaves_no_file(tmp_path, flaky_store):
    with pytest.raises(ConnectionError):
        gcs.download_era5_waves_gcs(
            tmp_path, corridor="atlantic", year="2024", months=[2]
        )
    assert list(tmp_path.iterdir()) == []
    flaky_store["fail"] = False
    final = gcs.download_era5_waves_gcs(
        tmp_path, corridor="atlantic", year="2024", months=[2]
    )
    with xr.open_dataset(final) as ds:
        assert ds.sizes["valid_time"] == 29 * 24
        assert not np.isnan(ds[gcs.WAVE_HS_VAR].values).any()


def test_successful_download_leaves_only_the_final_file(tmp_path, flaky_store):
    flaky_store["fail"] = False
    final = _download(tmp_path)
    assert list(tmp_path.iterdir()) == [final]
    with xr.open_dataset(final) as ds:
        assert ds.sizes["valid_time"] == 60 * 24
