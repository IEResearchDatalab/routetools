"""Regression test: the optional ``h3`` extra is imported only where it is used.

``h3`` comes with the optional ``h3`` extra, but ``routetools.wrr_bench.polygons``
and ``routetools.circumnavigate`` imported it at module level, and
``routetools.benchmark`` imports ``circumnavigate``. Without the extra, importing
any of them (and collecting the tests that do) failed with
``ModuleNotFoundError``.
"""

import subprocess
import sys
import textwrap

import pytest
from shapely.geometry import Polygon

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
    import routetools.wrr_bench.polygons as polygons
    from shapely.geometry import Polygon

    try:
        polygons.get_h3_cells([Polygon([(0, 0), (1, 0), (1, 1)])])
    except ModuleNotFoundError as e:
        assert "'h3' extra" in str(e), str(e)
    else:
        raise AssertionError("get_h3_cells ran without h3")
    """
)


@pytest.mark.xfail(
    strict=True, reason="bug: h3 imported at module level, imports fail without it"
)
def test_modules_import_without_h3_extra():
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_H3], capture_output=True, text=True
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
