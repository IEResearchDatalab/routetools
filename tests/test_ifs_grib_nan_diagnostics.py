"""Tests for IFS GRIB missing-value diagnostics."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

_SCRIPT_PATH = (
    Path(__file__).parents[1] / "scripts" / "demos" / "count_ifs_grib_nans.py"
)
_SPEC = importlib.util.spec_from_file_location("count_ifs_grib_nans", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
iter_nan_counts = _MODULE.iter_nan_counts


def test_iter_nan_counts_reports_each_member_and_selected_lead() -> None:
    """NaN counts are reported independently for each member and lead."""
    values = np.array(
        [
            [[[1.0, np.nan], [3.0, 4.0]], [[np.nan, 2.0], [3.0, 4.0]]],
            [[[np.nan, np.nan], [np.nan, np.nan]], [[1.0, 2.0], [3.0, np.nan]]],
        ]
    )
    dataset = xr.Dataset(
        {"u10": (("number", "step", "latitude", "longitude"), values)},
        coords={
            "number": [1, 3],
            "step": np.array([3, 6]).astype("timedelta64[h]"),
            "latitude": [50.0, 40.0],
            "longitude": [0.0, 10.0],
        },
    )

    counts = list(iter_nan_counts(dataset, "u10", 3.0, 6.0))

    assert [count[:4] for count in counts] == [
        (1, 3.0, 1, 4),
        (1, 6.0, 1, 4),
        (3, 3.0, 4, 4),
        (3, 6.0, 1, 4),
    ]
    np.testing.assert_array_equal(
        counts[0][4],
        [[False, True], [False, False]],
    )


def test_iter_nan_counts_rejects_empty_time_range() -> None:
    """An empty requested interval reports a clear error."""
    dataset = xr.Dataset(
        {"u10": (("number", "step", "latitude", "longitude"), np.ones((1, 1, 1, 1)))},
        coords={
            "number": [1],
            "step": np.array([0]).astype("timedelta64[h]"),
            "latitude": [50.0],
            "longitude": [0.0],
        },
    )

    with pytest.raises(ValueError, match="No forecast lead times"):
        list(iter_nan_counts(dataset, "u10", 3.0, 6.0))
