"""The grid used for OFT normalization must match the returned tables."""

import numpy as np
import pytest

from vaft.code.tokamaker import TokaMakerConfig, equilibrium_to_tokamaker_profiles
from vaft.code.tokamaker.profiles import profile_targets, profiles_for_config
from vaft.data.equilibrium import EquilibriumConvention, EquilibriumData


def _explicit(x, pp, ffp, pax=100.0):
    return profiles_for_config(TokaMakerConfig(profile_mode="explicit", profile_tables={
        "psi_n": x, "pprime": pp, "ffprime": ffp, "axis_pressure_Pa": pax,
    }))


def _equilibrium(x, pp, ffp, pressure=None):
    return EquilibriumData(
        convention=EquilibriumConvention(cocos=11), ip=1e5,
        psi_axis=0.0, psi_boundary=2.0, psi_1d=2 * np.asarray(x),
        pprime=pp, ffprime=ffp, pressure=pressure,
    )


@pytest.mark.parametrize("x", [
    [-5e-11, 0, 1], [-5e-11, -1e-11, 1],
    [0, 1, 1 + 5e-11], [0, 1 + 1e-11, 1 + 5e-11],
    # Snapping first would hide these raw duplicates.
    [5e-11, 5e-11, 1], [0, 1 - 5e-11, 1 - 5e-11],
    [-2e-10, 0.5, 1], [0, 0.5, 1 + 2e-10],
    [np.nan, 0.5, 1], [0, 0.5, np.inf], [], [0],
])
@pytest.mark.parametrize("mode", ["explicit", "equilibrium"])
def test_reject_invalid_grid_before_and_after_snapping(x, mode):
    x = np.asarray(x, dtype=float)
    original = x.copy()
    pp, ffp = -np.ones_like(x), np.ones_like(x)
    with pytest.raises(ValueError, match="axis-to-edge psi_n"):
        if mode == "explicit":
            _explicit(x, pp, ffp)
        else:
            equilibrium_to_tokamaker_profiles(_equilibrium(x, pp, ffp))
    np.testing.assert_array_equal(x, original)


def test_explicit_rejects_raw_reversal_and_malformed_tables():
    with pytest.raises(ValueError):
        _explicit([5e-11, 1e-11, 1], [1, 1, 1], [0, 0, 0])
    with pytest.raises(ValueError):
        _explicit([[0, 1]], [[1, 1]], [[0, 0]])
    with pytest.raises(ValueError):
        _explicit([0, 1], [1], [0, 0])
    with pytest.raises(ValueError):
        _explicit([0, 1], [1, 1], [0, 0], pax=np.nan)


def test_equilibrium_rejects_mismatched_sources_and_pressure():
    with pytest.raises(ValueError, match="lengths"):
        equilibrium_to_tokamaker_profiles(_equilibrium([0, 1], [-1, -1], [1]))
    with pytest.raises(ValueError, match="stored pressure"):
        equilibrium_to_tokamaker_profiles(_equilibrium([0, 1], [-1, -1], [1, 1], [3]))


@pytest.mark.parametrize("mode", ["explicit", "equilibrium"])
def test_pressure_shape_cancels_only_on_final_grid(mode):
    x = [-5e-11, 0.5, 1]
    pp, ffp = np.array([1., 0., -1.]), np.ones(3)
    with pytest.raises(ValueError, match="nonzero integrated shape"):
        if mode == "explicit":
            _explicit(x, pp, ffp)
        else:
            # Negative dp/dpsi at the axis gives positive pressure on the raw grid.
            equilibrium_to_tokamaker_profiles(_equilibrium(x, -pp, ffp))


def test_explicit_keeps_declared_pressure_and_copies_tables():
    x = np.array([-5e-11, 0.25, 1 + 5e-11])
    pp, ffp = np.array([4., 2., 1.]), np.array([1., 2., 3.])
    profiles = _explicit(x, pp, ffp, pax=123.0)
    np.testing.assert_array_equal(profiles.psi_n, [0, 0.25, 1])
    tables = profiles.solver_tables()
    np.testing.assert_array_equal(tables["pp_prof"]["x"], [0, 0.25, 1])
    np.testing.assert_array_equal(tables["ffp_prof"]["x"], [0, 0.25, 1])
    assert profiles.axis_pressure_Pa == 123.0
    np.testing.assert_array_equal(x, [-5e-11, 0.25, 1 + 5e-11])
    np.testing.assert_array_equal(pp, [4, 2, 1])
    np.testing.assert_array_equal(ffp, [1, 2, 3])
    for source, result in ((x, profiles.psi_n), (pp, profiles.pprime), (ffp, profiles.ffprime)):
        assert not np.shares_memory(source, result)


def test_equilibrium_integrates_sorted_final_grid_and_keeps_edge_offset_separate():
    eq = _equilibrium([1 + 5e-11, -5e-11, 0.25], [-1, -4, -2], [3, 1, 2], [7, 99, 12])
    inputs = (eq.psi_1d, eq.pprime, eq.ffprime, eq.pressure)
    originals = [a.copy() for a in inputs]
    profiles = equilibrium_to_tokamaker_profiles(eq)
    np.testing.assert_array_equal(profiles.psi_n, [0, 0.25, 1])
    tables = profiles.solver_tables()
    np.testing.assert_array_equal(tables["pp_prof"]["x"], [0, 0.25, 1])
    np.testing.assert_array_equal(tables["ffp_prof"]["x"], [0, 0.25, 1])
    np.testing.assert_allclose(profiles.pprime, 2 * np.pi * np.array([4, 2, 1]))
    np.testing.assert_allclose(profiles.ffprime, -2 * np.pi * np.array([1, 2, 3]))
    # Flux span 2 Wb, with interval means -3 and -1.5 on the snapped grid.
    assert profiles.axis_pressure_Pa == 2 * (0.25 * 3 + 0.75 * 1.5)
    assert profiles.edge_pressure_Pa == 7
    for source, original in zip(inputs, originals):
        np.testing.assert_array_equal(source, original)


def test_ffprime_only_table_has_no_pressure_target():
    x = [-5e-11, 0.5, 1]
    pp, ffp = [0, 0, 0], [1, 2, 3]
    for profiles in (_explicit(x, pp, ffp, pax=0),
                     equilibrium_to_tokamaker_profiles(_equilibrium(x, pp, ffp))):
        np.testing.assert_array_equal(profiles.psi_n, [0, 0.5, 1])
        assert profiles.axis_pressure_Pa == 0
        assert profile_targets(profiles, {"Ip": 1e5}) == {"Ip": 1e5}
    with pytest.raises(ValueError, match="zero relative axis pressure"):
        _explicit(x, pp, ffp, pax=1)
    with pytest.raises(ValueError, match="both Grad-Shafranov sources"):
        _explicit(x, pp, pp, pax=0)
