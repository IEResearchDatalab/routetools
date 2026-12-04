"""Regression test: the optional ``h3`` extra is imported only where it is used.

``h3`` comes with the optional ``h3`` extra, but ``routetools.wrr_bench.polygons``
and ``routetools.circumnavigate`` imported it at module level. Through them,
importing ``routetools.benchmark`` or anything in the ``routetools.wrr_bench``
package failed without the extra, and so did collecting the tests that do.
"""

import json
import subprocess
import sys
import textwrap

import pytest
from shapely.geometry import LineString, Polygon, box

# Runs in a fresh interpreter, so that h3 can be hidden from every import.
WITHOUT_H3 = textwrap.dedent(
    """
    import sys
    import warnings

    # Make h3 look uninstalled, whether or not the extra is present.
    sys.modules["h3"] = None
    warnings.simplefilter("ignore", DeprecationWarning)

    import routetools.benchmark
    import routetools.circumnavigate
    import routetools.wrr_bench
    import routetools.wrr_bench.ocean
    import routetools.wrr_bench.polygons as polygons
    from shapely.geometry import Polygon

    try:
        polygons.get_h3_cells([Polygon([(0, 0), (1, 0), (1, 1)])])
    except ModuleNotFoundError as e:
        assert str(e).startswith("h3 is not installed"), str(e)
        assert "'h3' extra" in str(e), str(e)
    else:
        raise AssertionError("get_h3_cells ran without h3")
    """
)


def test_modules_import_without_h3_extra():
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_H3], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_h3_functions_work_with_h3_extra():
    """Control: with the extra installed, the h3 code paths still run."""
    pytest.importorskip("h3", reason="optional 'h3' extra is not installed")
    from routetools.wrr_bench.polygons import get_h3_cells, remove_border_cells

    square = Polygon([(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)])
    cells = get_h3_cells([square], res=4)
    assert cells
    assert all(isinstance(cell, int) for cell in cells)

    inner = remove_border_cells(cells, num_cells=1)
    assert inner
    assert inner < cells


@pytest.mark.parametrize(
    ("start", "end"),
    [((5.0, 1.0), (5.0, 9.0)), ((1.0, 1.0), (9.0, 9.0))],
    ids=["across", "diagonal"],
)
def test_circumnavigate_with_h3_extra(tmp_path, start, end):
    """Control: with the extra installed, the A* route goes around an island."""
    pytest.importorskip("h3", reason="optional 'h3' extra is not installed")
    from routetools.circumnavigate import circumnavigate
    from routetools.wrr_bench import Ocean

    # Open sea from -1 to 11 in longitude and latitude, with an island (the
    # hole) at longitude 4 to 6 and latitude 2 to 8.
    sea = {
        "type": "GeometryCollection",
        "geometries": [
            {
                "type": "Polygon",
                "coordinates": [
                    [[-1, -1], [11, -1], [11, 11], [-1, 11], [-1, -1]],
                    [[4, 2], [6, 2], [6, 8], [4, 8], [4, 2]],
                ],
            }
        ],
    }
    land_file = tmp_path / "sea.geo.json"
    land_file.write_text(json.dumps(sea))
    ocean = Ocean(bounding_box=(0, 0, 10, 10), land_file=str(land_file))
    island = box(4, 2, 6, 8)
    # The straight route crosses the island
    assert LineString([start[::-1], end[::-1]]).intersects(island)

    lats, lons = circumnavigate(*start, *end, data=ocean, grid_resolution=4)

    assert (lats[0], lons[0]) == pytest.approx(start)
    assert (lats[-1], lons[-1]) == pytest.approx(end)
    assert not LineString(zip(lons, lats, strict=True)).intersects(island)
