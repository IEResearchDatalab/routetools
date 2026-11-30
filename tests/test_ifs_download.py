"""Tests for the IFS ensemble forecast downloader."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from routetools.ifs.download import (
    STREAMS,
    _download_run,
    download_ifs_forecasts,
)


class FakeOpenDataClient:
    """Write small stand-in files in place of remote GRIB downloads."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.fail_once = True

    def retrieve(self, **request: object) -> None:
        self.calls.append(request)
        if request["param"] == "10u" and self.fail_once:
            self.fail_once = False
            raise RuntimeError("temporary network failure")
        Path(str(request["target"])).write_bytes(b"GRIB")


def test_download_is_resumable_and_retries_failed_parameter(tmp_path: Path) -> None:
    """Successful parameters survive a retry and completed runs are skipped."""
    client = FakeOpenDataClient()
    options = {
        "client_factory": lambda: client,
        "run_date": date(2025, 1, 19),
        "hour": 0,
        "stream": "enfo",
        "output_dir": tmp_path,
        "steps": (0, 3, 6),
        "max_retries": 2,
        "retry_delay": 0,
    }

    paths = _download_run(**options)

    assert len(paths) == len(STREAMS["enfo"])
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
    assert sum(call["param"] == "10u" for call in client.calls) == 2
    assert sum(call["param"] == "10v" for call in client.calls) == 1
    assert all(call["stream"] == "enfo" for call in client.calls)
    assert all(call["type"] == "pf" for call in client.calls)
    assert not list(tmp_path.rglob("*.part"))

    _download_run(**options)
    assert len(client.calls) == 3


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"end_date": date(2025, 1, 18)}, "end_date"),
        ({"hour": 6}, "hour"),
        ({"streams": ("enfo", "unknown")}, "unknown streams"),
        ({"streams": ("enfo", "enfo")}, "duplicates"),
        ({"steps": (3, 0)}, "ascending"),
        ({"steps": (0, 0)}, "ascending"),
        ({"steps": (-1, 0)}, "non-negative"),
        ({"max_retries": 0}, "max_retries"),
        ({"retry_delay": -1}, "retry_delay"),
    ],
)
def test_download_rejects_invalid_request(
    tmp_path: Path, overrides: dict[str, object], message: str
) -> None:
    """Invalid options fail before any client or network request is used."""
    arguments: dict[str, object] = {
        "client_factory": lambda: pytest.fail("client must not be created"),
        "start_date": date(2025, 1, 19),
        "end_date": date(2025, 1, 19),
        "output_dir": tmp_path,
        "streams": ("enfo",),
        "steps": (0, 3),
    }
    arguments.update(overrides)

    with pytest.raises(ValueError, match=message):
        download_ifs_forecasts(**arguments)
