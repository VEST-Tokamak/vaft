"""Verification of reusable 3-D current-path geometry."""
import numpy as np
import pytest

from vaft.process.coils_non_axisymmetric import biot_savart_filaments
from vaft.process.current_paths import assemble_current_loop, toroidal_winding_number


def test_explicit_return_path_matches_closed_loop_field():
    phi = np.linspace(0, 2 * np.pi, 401)
    circle = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
    circle[-1] = circle[0]
    loop = assemble_current_loop(circle[:201], circle[200:])
    np.testing.assert_array_equal(loop, circle)
    field = biot_savart_filaments([loop], [1000.0], [[0, 0, 0]])
    assert field[0, 2] == pytest.approx(2e-4 * np.pi, rel=1e-4)
    np.testing.assert_allclose(field[0, :2], 0, atol=1e-12)


def test_return_path_must_match_orientation_and_both_endpoints():
    plasma = [[1, 0, 0], [1, 0, 1]]
    with pytest.raises(ValueError, match="connect"):
        assemble_current_loop(plasma, plasma)
    with pytest.raises(ValueError, match="connect"):
        assemble_current_loop(plasma, [[1, 0, 1], [2, 0, 0]])


def test_endpoint_snap_uses_absolute_tolerance():
    plasma = [[1, 0, 0], [1, 0, 1]]
    back = [[1, 0, 1 + 1e-10], [2, 0, 0], [1, 0, 0]]
    loop = assemble_current_loop(plasma, back)
    np.testing.assert_array_equal(loop[0], loop[-1])
    with pytest.raises(ValueError, match="connect"):
        assemble_current_loop(plasma, back, atol_m=0)


def test_signed_fractional_helical_winding():
    phi = np.linspace(0.3, 0.3 + 4.7 * 2 * np.pi, 1000)
    path = np.column_stack((np.cos(phi), np.sin(phi), np.linspace(0, 1, len(phi))))
    assert toroidal_winding_number(path) == pytest.approx(4.7)
    assert toroidal_winding_number(path[::-1]) == pytest.approx(-4.7)


def test_axial_path_has_no_winding_and_axis_crossing_is_rejected():
    assert toroidal_winding_number([[1, 0, 0], [1, 0, 1]]) == 0
    with pytest.raises(ValueError, match="axis"):
        toroidal_winding_number([[1, 0, 0], [-1, 0, 1]])


@pytest.mark.parametrize("path", [[[0, 0, 0]], [[1, 0, 0], [1, 0, 0]],
                                  [[1, 0, 0], [np.nan, 0, 1]]])
def test_invalid_paths_are_rejected(path):
    with pytest.raises(ValueError):
        toroidal_winding_number(path)
