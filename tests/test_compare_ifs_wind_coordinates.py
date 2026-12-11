"""Tests for the IFS wind-coordinate comparison demo."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_DEMO_PATH = (
    Path(__file__).parents[1]
    / "scripts"
    / "demos"
    / "compare_ifs_wind_coordinates.py"
)
_DEMO_SPEC = importlib.util.spec_from_file_location(
    "compare_ifs_wind_coordinates",
    _DEMO_PATH,
)
if _DEMO_SPEC is None or _DEMO_SPEC.loader is None:
    raise ImportError(f"Unable to load demo module from {_DEMO_PATH}")
_DEMO = importlib.util.module_from_spec(_DEMO_SPEC)
_DEMO_SPEC.loader.exec_module(_DEMO)
_calculate_discrepancies = _DEMO._calculate_discrepancies
_plot_discrepancies = _DEMO._plot_discrepancies


def test_discrepancies_are_paired_and_signed_cartesian_minus_polar() -> None:
    """Each point compares both methods against the same 3-hour reference."""
    reference_u = np.zeros((2, 1, 2))
    reference_v = np.zeros_like(reference_u)
    cartesian_u = np.array([[[2.0, 1.0]], [[2.0, 1.0]]])
    cartesian_v = np.zeros_like(cartesian_u)
    polar_u = np.array([[[1.0, 2.0]], [[1.0, 2.0]]])
    polar_v = np.zeros_like(polar_u)

    cart_error, polar_error, difference, valid = _calculate_discrepancies(
        reference_u,
        reference_v,
        cartesian_u,
        cartesian_v,
        polar_u,
        polar_v,
    )

    assert valid.all()
    np.testing.assert_allclose(cart_error, [[[2.0, 1.0]], [[2.0, 1.0]]])
    np.testing.assert_allclose(polar_error, [[[1.0, 2.0]], [[1.0, 2.0]]])
    np.testing.assert_allclose(difference, [[[1.0, -1.0]], [[1.0, -1.0]]])


def test_discrepancies_exclude_grid_cells_with_missing_forecast_values() -> None:
    """A missing value excludes that location from every paired sample."""
    reference_u = np.zeros((2, 1, 2))
    reference_u[1, 0, 1] = np.nan
    reference_v = np.zeros_like(reference_u)
    estimates = [np.ones_like(reference_u) for _ in range(4)]

    cart_error, polar_error, difference, valid = _calculate_discrepancies(
        reference_u,
        reference_v,
        *estimates,
    )

    np.testing.assert_array_equal(valid[:, 0, :], [[True, False], [True, False]])
    assert np.all(np.isnan(cart_error[:, 0, 1]))
    assert np.all(np.isnan(polar_error[:, 0, 1]))
    assert np.all(np.isnan(difference[:, 0, 1]))


def test_discrepancies_reject_empty_common_valid_grid() -> None:
    """The comparison fails clearly when there are no paired valid samples."""
    missing = np.full((2, 1, 1), np.nan)

    with pytest.raises(ValueError, match="No grid cells"):
        _calculate_discrepancies(*(missing for _ in range(6)))


def test_log_scale_plot_handles_zero_error_samples(tmp_path: Path) -> None:
    """Logarithmic error axes still render when every vector error is zero."""
    zero_errors = np.zeros((2, 1, 1))
    output_path = tmp_path / "zero-error-comparison.png"

    _plot_discrepancies(
        zero_errors,
        zero_errors,
        zero_errors,
        date="20250101",
        cycle="00",
        method="cubic",
        output_path=output_path,
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0
