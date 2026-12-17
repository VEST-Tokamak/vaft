from types import SimpleNamespace
from unittest.mock import Mock

import imas
import numpy as np
import pytest

from vaft.imas import omas_imas

IP = "equilibrium.time_slice.0.global_quantities.ip"
PSI = "equilibrium.time_slice.0.profiles_2d.0.psi"


@pytest.fixture
def native():
    eq = imas.IDSFactory("3.41.0").new("equilibrium")
    eq.ids_properties.homogeneous_time = 1
    eq.time = np.array([0.1, 0.2])
    eq.time_slice.resize(2)
    for i, time in enumerate(eq.time.value):
        ts = eq.time_slice[i]
        ts.time = time
        g = ts.global_quantities
        g.ip = 42000.0
        g.ip_error_upper = 50.0 + i
        g.ip_error_lower = 30.0 + i
        g.ip_error_index = 2 + i
    first = eq.time_slice[0]
    first.profiles_2d.resize(1)
    profile = first.profiles_2d[0]
    profile.psi = np.arange(6.0).reshape(2, 3)
    profile.psi_error_upper = np.full((2, 3), 0.5)
    profile.psi_error_lower = np.full((2, 3), 0.2)
    profile.psi_error_index = 4
    return eq


def _load(native, paths, *, skip=False):
    entry = Mock()
    entry.get.return_value = native
    ods = omas_imas._load_al5_ods(
        SimpleNamespace(DBentry=entry),
        occurrence={},
        paths=paths,
        time=None,
        imas_version="3.41.0",
        skip_uncertainties=skip,
        consistency_check=True,
        verbose=False,
        available_ids=["equilibrium"],
    )
    entry.get.assert_called_once_with("equilibrium", 0)
    return ods


@pytest.mark.parametrize("paths", [None, ["equilibrium.time_slice.0"], [IP, PSI]])
def test_projection_preserves_asymmetric_leaves_and_owns_arrays(native, paths):
    ods = _load(native, paths)
    assert ods[IP] == 42000.0
    assert ods[IP + "_error_upper"] == 50.0
    assert ods[IP + "_error_lower"] == 30.0
    assert ods[IP + "_error_index"] == 2
    assert ods[PSI + "_error_index"] == 4
    profile = native.time_slice[0].profiles_2d[0]
    for suffix in ("", "_error_upper", "_error_lower"):
        source = getattr(profile, "psi" + suffix).value
        projected = ods[PSI + suffix]
        np.testing.assert_array_equal(projected, source)
        projected[0, 0] = -10.0
        assert source[0, 0] != -10.0


@pytest.mark.parametrize(
    "suffix, value", [("_error_upper", 50), ("_error_lower", 30), ("_error_index", 2)]
)
def test_error_selection_is_exact_across_time_slices(native, suffix, value):
    path = "equilibrium.time_slice.:.global_quantities.ip" + suffix
    ods = _load(native, [path])
    assert ods.flat() == {path.replace(":", str(i)): value + i for i in range(2)}


def test_exact_array_error_selection(native):
    path = PSI + "_error_lower"
    ods = _load(native, [path])
    assert set(ods.flat()) == {path}
    np.testing.assert_array_equal(ods[path], np.full((2, 3), 0.2))


def test_lower_only_and_standalone_leaves(native):
    first = native.time_slice[0]
    first.profiles_1d.q = np.array([1.0, 2.0])
    first.profiles_1d.q_error_lower = np.array([0.2, 0.3])
    first.global_quantities.beta_pol_error_upper = 0.7
    first.global_quantities.li_3_error_index = 5
    native.time_slice[1].global_quantities.beta_pol_error_lower = 0.4
    root = "equilibrium.time_slice.0."
    q = root + "profiles_1d.q"
    beta = root + "global_quantities.beta_pol"
    li = root + "global_quantities.li_3"
    beta1 = "equilibrium.time_slice.1.global_quantities.beta_pol"
    ods = _load(native, [q, beta, li, beta1])
    assert set(ods.flat()) == {
        q,
        q + "_error_lower",
        beta + "_error_upper",
        li + "_error_index",
        beta1 + "_error_lower",
    }
    np.testing.assert_array_equal(ods[q + "_error_lower"], [0.2, 0.3])
    assert ods[beta + "_error_upper"] == 0.7
    assert ods[li + "_error_index"] == 5
    assert ods[beta1 + "_error_lower"] == 0.4


def test_skip_excludes_all_errors_even_when_explicit(native):
    ods = _load(native, [IP, PSI, IP + "_error_lower"], skip=True)
    assert set(ods.flat()) == {IP, PSI}
    ods[PSI][0, 0] = -1.0
    assert native.time_slice[0].profiles_2d[0].psi.value[0, 0] == 0.0
    assert not _load(native, [PSI + "_error_upper"], skip=True).paths()


def test_symmetric_uncertainio(native):
    g = native.time_slice[0].global_quantities
    g.beta_pol = 1.2
    g.beta_pol_error_upper = 0.1
    ods = omas_imas.ods_from_toplevels({"equilibrium": native}, imas_version="3.41.0")
    with omas_imas.omas_environment(ods, uncertainio=True):
        beta = ods["equilibrium.time_slice.0.global_quantities.beta_pol"]
        assert beta.nominal_value == 1.2
        assert beta.std_dev == 0.1
