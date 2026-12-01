"""A failed GCS download must not leave a partial file that later runs trust.

``_download_by_month`` writes one temporary NetCDF per month. When a month
failed part-way, the cleanup deleted the months that had completed, kept the
half-written one, and ``rmdir`` then raised ``OSError`` over the real error.
The next run merged the half-written month as if complete, so the final file
held NaN where no data arrived, and the wave loader read it as a calm sea.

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
    state = {"fail": True, "opens": 0}

    def fail_in_february(block, block_info=None):
        start = block_info[0]["array-location"][0][0]
        if state["fail"] and TIMES[start] >= np.datetime64("2024-02-10T00", "h"):
            raise ConnectionError("simulated GCS read timeout")
        return block

    def fake_open(variables):
        state["opens"] += 1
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


def _download(out_dir, time_step=1):
    return gcs.download_era5_waves_gcs(
        out_dir, corridor="atlantic", year="2024", months=[1, 2], time_step=time_step
    )


def _tmp_dir(out_dir, time_step=1):
    return out_dir / f"_tmp_era5_waves_atlantic_2024_01-02_{time_step}h"


def test_download_error_is_not_masked(tmp_path, flaky_store):
    with pytest.raises(ConnectionError):
        _download(tmp_path)


def test_retry_after_failure_has_no_missing_data(tmp_path, flaky_store):
    with pytest.raises(ConnectionError):
        _download(tmp_path)
    # January finished and is kept; February left no file behind.
    assert sorted(p.name for p in _tmp_dir(tmp_path).iterdir()) == ["m01.nc"]
    flaky_store["fail"] = False
    flaky_store["opens"] = 0
    final = _download(tmp_path)
    assert flaky_store["opens"] == 1  # only February is downloaded again
    with xr.open_dataset(final) as ds:
        assert ds.sizes["valid_time"] == 60 * 24
        assert not np.isnan(ds[gcs.WAVE_HS_VAR].values).any()
    assert list(tmp_path.iterdir()) == [final]


def test_failed_merge_keeps_the_months(tmp_path, flaky_store, monkeypatch):
    flaky_store["fail"] = False

    def disk_full(ds, path):
        path.write_bytes(b"half a file")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(gcs, "_save_synchronously", disk_full)
    with pytest.raises(OSError, match="No space left"):
        _download(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [_tmp_dir(tmp_path).name]
    assert sorted(p.name for p in _tmp_dir(tmp_path).iterdir()) == [
        "m01.nc",
        "m02.nc",
    ]

    monkeypatch.undo()
    monkeypatch.setattr(gcs, "_ensure_deps", lambda: None)
    opens = flaky_store["opens"]
    monkeypatch.setattr(
        gcs, "_open_era5_zarr", lambda variables: pytest.fail("store reopened")
    )
    final = _download(tmp_path)
    assert flaky_store["opens"] == opens
    with xr.open_dataset(final) as ds:
        assert ds.sizes["valid_time"] == 60 * 24
        assert not np.isnan(ds[gcs.WAVE_HS_VAR].values).any()
    assert list(tmp_path.iterdir()) == [final]


def test_months_of_another_time_step_are_not_reused(tmp_path, flaky_store):
    with pytest.raises(ConnectionError):
        _download(tmp_path, time_step=1)
    flaky_store["fail"] = False
    flaky_store["opens"] = 0
    final = _download(tmp_path, time_step=3)
    assert flaky_store["opens"] == 2
    with xr.open_dataset(final) as ds:
        assert ds.sizes["valid_time"] == 60 * 24 // 3
    # The hourly months of the failed run stay in their own folder.
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [final.name, _tmp_dir(tmp_path, 1).name]
    )


def test_first_month_failure_leaves_nothing(tmp_path, flaky_store):
    with pytest.raises(ConnectionError):
        gcs.download_era5_waves_gcs(
            tmp_path, corridor="atlantic", year="2024", months=[2, 3]
        )
    assert list(tmp_path.iterdir()) == []


def test_stale_part_files_are_replaced(tmp_path, flaky_store):
    flaky_store["fail"] = False
    tmp_dir = _tmp_dir(tmp_path)
    tmp_dir.mkdir()
    (tmp_dir / "m01.nc.part").write_bytes(b"left by a killed run")
    (tmp_path / "era5_waves_atlantic_2024_01-02.nc.part").write_bytes(b"stale")
    final = _download(tmp_path)
    assert list(tmp_path.iterdir()) == [final]
    with xr.open_dataset(final) as ds:
        assert ds.sizes["valid_time"] == 60 * 24
        assert not np.isnan(ds[gcs.WAVE_HS_VAR].values).any()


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
