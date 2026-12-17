"""Unit scale factors of vaft.formula.units: exact, explicit, never guessed."""
from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from vaft.formula.constants import AMU
from vaft.formula.units import (
    IncompatibleUnitsError,
    UnknownUnitError,
    _snapshot_unit,
    convert_unit,
    parse_unit,
    unit_conversion_factor,
)


@pytest.mark.parametrize("source, target, factor", [
    ("A", "MA", 1e-6),
    ("MA", "kA", 1e3),
    ("W", "MW", 1e-6),
    ("MW", "W", 1e6),
    ("T", "G", 1e4),
    ("keV", "J", 1e3 * 1.602176634e-19),
    ("eV", "keV", 1e-3),
    ("m^-3", "1e19 m^-3", 1e-19),
    ("1e20 m^-3", "1e19 m^-3", 10.0),
    ("%", "-", 1e-2),
    ("ms", "s", 1e-3),
    ("deg", "rad", math.pi / 180),
    ("% m T/MA", "m T/A", 1e-8),
    ("Hz", "1/s", 1.0),
    ("N", "kg m s^-2", 1.0),
    ("S m^-1", "1/Ohm m", 1.0),
    ("u", "kg", 1.66053906660e-27),
])
def test_engineering_unit_factors(source, target, factor):
    assert unit_conversion_factor(source, target) == pytest.approx(factor, rel=1e-15)
    assert unit_conversion_factor(target, source) == pytest.approx(1 / factor, rel=1e-15)


def test_a_compound_tag_keeps_its_dimension():
    spec = parse_unit("% m T/MA")
    assert spec.scale == pytest.approx(1e-8)
    assert spec.dimensions == parse_unit("T m/A").dimensions


@pytest.mark.parametrize("tag", [None, "", "varies", "any", "a.u.", "Wb or Wb/rad", "kg or u", "N/time"])
def test_unresolved_snapshot_tags_have_no_spec(tag):
    assert _snapshot_unit(tag) is None


def test_component_tags_override_an_apparently_uniform_tuple_type():
    pair = "tuple of (float, float)"
    assert _snapshot_unit("s", description="Distance [m] and time.", return_type=pair) is None
    angles = _snapshot_unit("rad", description="Two angles in [0, pi].", return_type=pair)
    assert angles["si"] == "1 rad"


def test_snapshot_keeps_the_angle_and_round_trips_the_scale():
    flux = _snapshot_unit("Wb/rad")
    assert flux["angle"] == -1
    assert flux["si"] == "1 m^2 kg s^-2 A^-1 rad^-1"
    assert _snapshot_unit("u")["scale"] == AMU
    for tag in ("u", "eV", "keV", "deg", "%"):
        spec = _snapshot_unit(tag)
        assert float(spec["si"].split()[0]) == spec["scale"] == parse_unit(tag).scale


@pytest.mark.parametrize("source, target", [("A", "T"), ("m^-3", "m^-2"), ("MW", "MJ"), ("-", "m")])
def test_different_dimensions_never_convert(source, target):
    with pytest.raises(IncompatibleUnitsError, match="dimension"):
        unit_conversion_factor(source, target)


def test_flux_per_radian_is_a_cocos_question_not_a_scale():
    with pytest.raises(IncompatibleUnitsError, match="convert_cocos"):
        unit_conversion_factor("Wb/rad", "Wb")


def test_an_angle_is_not_silently_dimensionless():
    with pytest.raises(IncompatibleUnitsError, match="angle"):
        unit_conversion_factor("rad", "-")


@pytest.mark.parametrize("tag", ["", "varies", "any", "Mm", "1e19", "m^x", "A / / s", "furlong",
                                 ".", "1.2.3 m", "m /", "MA/", "0 m", "m^1/2"])
def test_unknown_or_malformed_tags_raise_instead_of_guessing(tag):
    with pytest.raises(UnknownUnitError):
        parse_unit(tag)


def test_convert_unit_returns_a_new_value():
    held = np.array([1.0e5, 2.0e5])
    converted = convert_unit(held, "A", "MA")
    np.testing.assert_allclose(converted, [0.1, 0.2])
    np.testing.assert_array_equal(held, [1.0e5, 2.0e5])
    assert convert_unit(5.0, "%", "-") == pytest.approx(0.05)


def test_the_greenwald_kernel_is_unchanged_by_the_unit_layer():
    from vaft.formula.stability import greenwald_density

    ip_amperes = 1.0e5
    in_ma = convert_unit(ip_amperes, "A", "MA")
    # greenwald_density still takes MA and returns 1e19 m^-3, exactly as before.
    assert greenwald_density(in_ma, 0.3) == pytest.approx(10 * 0.1 / (math.pi * 0.3**2))


def test_the_unit_module_stays_out_of_the_star_namespace_and_is_light():
    code = (
        "import sys\n"
        "from vaft.formula import *\n"
        "assert 'vaft.formula.units' not in sys.modules\n"
        "import vaft.formula.units\n"
        "assert 'pint' not in sys.modules\n"
    )
    # -P: the interpreter must import this checkout, not whatever the current directory holds.
    subprocess.run([sys.executable, "-P", "-c", code], check=True)
