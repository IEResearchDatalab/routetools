"""Tests for the Natural Earth land-mask rasterisation option."""

import numpy as np
import pytest

pytest.importorskip("cartopy")
pytest.importorskip("rasterio")


def test_all_touched_false_marks_fewer_cells_and_keeps_interior():
    from routetools.era5.loader import load_natural_earth_land_mask

    box = ((-54.0, -52.5), (46.5, 47.8))  # Avalon Peninsula, Newfoundland
    try:
        touched = load_natural_earth_land_mask(*box)
        centres = load_natural_earth_land_mask(*box, all_touched=False)
    except Exception as exc:  # Natural Earth data not downloadable offline
        pytest.skip(f"Natural Earth data unavailable: {exc}")
    a = np.asarray(touched.array).astype(bool)
    b = np.asarray(centres.array).astype(bool)
    assert a.shape == b.shape
    assert b.sum() < a.sum()  # coast cells dropped
    assert np.all(a[b])  # every centre-inside cell is also a touched cell
