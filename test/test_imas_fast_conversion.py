from __future__ import annotations

from types import SimpleNamespace

import imas
import numpy as np

from vaft.imas import omas_imas


def _equilibrium_fixture():
    equilibrium = imas.IDSFactory("3.41.0").new("equilibrium")
    equilibrium.ids_properties.homogeneous_time = 1
    equilibrium.time = np.asarray([0.1])
    equilibrium.time_slice.resize(1)
    equilibrium.time_slice[0].time = 0.1
    equilibrium.time_slice[0].global_quantities.ip = 42.0
    equilibrium.time_slice[0].global_quantities.ip_error_upper = 0.5
    equilibrium.time_slice[0].profiles_2d.resize(1)
    equilibrium.time_slice[0].profiles_2d[0].psi = np.arange(12.0).reshape(3, 4)
    return equilibrium


def test_al5_fast_converter_gets_once_and_preserves_nested_array():
    native = _equilibrium_fixture()

    class Entry:
        def __init__(self):
            self.calls = []

        def get(self, name, occurrence):
            self.calls.append((name, occurrence))
            return native

    entry = Entry()
    wrapper = SimpleNamespace(DBentry=entry)
    ods = omas_imas._load_al5_ods(
        wrapper,
        occurrence={"equilibrium": 2},
        paths=["equilibrium"],
        time=None,
        imas_version="3.41.0",
        skip_uncertainties=False,
        consistency_check=False,
        verbose=False,
    )

    assert entry.calls == [("equilibrium", 2)]
    np.testing.assert_array_equal(
        ods["equilibrium.time_slice.0.profiles_2d.0.psi"],
        native.time_slice[0].profiles_2d[0].psi.value,
    )
    assert ods["equilibrium.ids_properties.occurrence"] == 2


def test_al5_fast_converter_honors_leaf_selection():
    native = _equilibrium_fixture()
    entry = SimpleNamespace(get=lambda _name, _occurrence: native)
    ods = omas_imas._load_al5_ods(
        SimpleNamespace(DBentry=entry),
        occurrence={},
        paths=["equilibrium.time_slice.0.profiles_2d.0.psi"],
        time=None,
        imas_version="3.41.0",
        skip_uncertainties=False,
        consistency_check=False,
        verbose=False,
    )

    assert "equilibrium.time" not in ods
    assert ods["equilibrium.time_slice.0.profiles_2d.0.psi"].shape == (3, 4)


def test_al5_fast_converter_includes_selected_uncertainty_companion():
    native = _equilibrium_fixture()
    entry = SimpleNamespace(get=lambda _name, _occurrence: native)
    ods = omas_imas._load_al5_ods(
        SimpleNamespace(DBentry=entry),
        occurrence={},
        paths=["equilibrium.time_slice.0.global_quantities.ip"],
        time=None,
        imas_version="3.41.0",
        skip_uncertainties=False,
        consistency_check=False,
        verbose=False,
    )

    assert ods["equilibrium.time_slice.0.global_quantities.ip"] == 42.0
    assert ods["equilibrium.time_slice.0.global_quantities.ip_error_upper"] == 0.5


def test_al5_writer_preserves_explicitly_empty_struct_array():
    from omas import ODS
    native = imas.IDSFactory("3.41.0").new("core_profiles")
    native.profiles_1d.resize(1)
    native.profiles_1d[0].ion.resize(1)
    holder = SimpleNamespace(core_profiles=native)
    path=["core_profiles", "profiles_1d", 0, "ion"]
    omas_imas.imas_set(holder, path, ODS(), allocate=True)
    omas_imas.imas_set(holder, path, ODS())
    assert len(native.profiles_1d[0].ion)==0


def test_al5_writer_does_not_confuse_empty_primitives_with_struct_arrays():
    native=imas.IDSFactory("3.41.0").new("dataset_description")
    holder=SimpleNamespace(dataset_description=native)
    omas_imas.imas_set(holder,["dataset_description","pulse_time_begin"],"")
    assert native.pulse_time_begin.value==""


def test_electron_only_stage_json_roundtrip_remains_publishable(tmp_path):
    from omas import ODS
    import omas
    from vaft.omas import save, load
    from vaft.omas.vest_upstream import _prepare_core_profiles_export
    ods=ODS(consistency_check=False)
    base='core_profiles.profiles_1d.0'
    ods[f'{base}.grid.rho_tor_norm']=np.array([0.,1.])
    ods[f'{base}.electrons.density_thermal']=np.array([1e18,2e18])
    ods[f'{base}.electrons.temperature']=np.array([20.,10.])
    omas.omas_physics.core_profiles_pressures(ods,update=True)
    expected=ods[f'{base}.electrons.pressure'].copy()
    _prepare_core_profiles_export(ods)
    save(ods,tmp_path/'stage.json.gz');restored=load(tmp_path/'stage.json.gz')
    assert f'{base}.ion' not in restored
    assert f'{base}.pressure_electron_total' not in restored
    np.testing.assert_array_equal(restored[f'{base}.electrons.pressure'],expected)
    native=imas.IDSFactory('3.41.0').new('core_profiles')
    native.profiles_1d.resize(1)
    holder=SimpleNamespace(core_profiles=native)
    for path,value in restored.flat().items():
        omas_imas.imas_set(holder,path,value)
    np.testing.assert_array_equal(native.profiles_1d[0].electrons.pressure.value,expected)
    assert len(native.profiles_1d[0].ion)==0
