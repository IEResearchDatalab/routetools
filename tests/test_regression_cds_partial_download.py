"""A failed CDS download must not leave a partial file that later runs trust.

``download_era5_wind`` and ``download_era5_waves`` ask ``cdsapi`` to write
straight to the final file name and skip the download when that file exists.
An interrupted transfer therefore leaves a truncated file that every later
run reuses. The CDS client is replaced by a fake; nothing is downloaded.
"""

import pytest

import routetools.era5.download_cds as cds


class _FakeClient:
    def __init__(self, fail: bool) -> None:
        self.fail = fail
        self.calls = 0

    def retrieve(self, name, request, target) -> None:
        self.calls += 1
        with open(target, "wb") as handle:
            handle.write(b"partial")
            if self.fail:
                raise ConnectionError("simulated CDS transfer error")
            handle.write(b" and complete")


@pytest.mark.parametrize("download", [cds.download_era5_wind, cds.download_era5_waves])
@pytest.mark.xfail(strict=True, reason="bug: an interrupted CDS file is kept")
def test_interrupted_download_is_not_reused(tmp_path, monkeypatch, download):
    client = _FakeClient(fail=True)
    monkeypatch.setattr(cds, "_ensure_cdsapi", lambda: client)
    with pytest.raises(ConnectionError):
        download(tmp_path, corridor="atlantic", year="2024", months=["01"])
    assert list(tmp_path.iterdir()) == []

    client.fail = False
    path = download(tmp_path, corridor="atlantic", year="2024", months=["01"])
    assert client.calls == 2
    assert path.read_bytes() == b"partial and complete"
    assert list(tmp_path.iterdir()) == [path]
