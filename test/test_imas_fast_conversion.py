from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import imas
import numpy as np
import pytest

from vaft.imas import access, omas_imas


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


@pytest.mark.parametrize("convert", [access.IDSEntry, omas_imas.ods_from_toplevels])
def test_mapping_rejects_wrong_native_root(convert):
    native = _equilibrium_fixture()
    native.ids_properties.name = "magnetics"
    with pytest.raises(ValueError, match="magnetics.*equilibrium"):
        convert({"magnetics": native})


def test_handle_retries_wrong_root_and_preserves_semantic_name():
    selected = imas.IDSFactory("3.41.0").new("magnetics")
    selected.ids_properties.name = "0007"
    selected.time = np.asarray([0.2])
    results = iter([_equilibrium_fixture(), selected])

    def get(name, occurrence):
        assert (name, occurrence) == ("magnetics", 2)
        return next(results)

    entry = access.IDSEntry(SimpleNamespace(ids=("magnetics",), get=get), occurrence=2)
    with pytest.raises(ValueError, match="magnetics.*equilibrium"):
        access.IDS_ACCESSOR.get(entry, "magnetics.time")
    assert entry.toplevel("magnetics") is selected
    ods = entry.as_ods_for(["magnetics"])
    assert ods["magnetics.ids_properties.name"] == "0007"
    assert ods["magnetics.ids_properties.occurrence"] == 2
    np.testing.assert_array_equal(ods["magnetics.time"], selected.time.value)


def test_dbentry_retries_wrong_eager_root_after_lazy_read(monkeypatch):
    selected = _equilibrium_fixture()
    eager = iter([imas.IDSFactory("3.41.0").new("magnetics"), selected])
    calls = []

    def get(name, occurrence, *, lazy):
        calls.append((name, occurrence, lazy))
        return SimpleNamespace(_lazy=True) if lazy else next(eager)

    source = SimpleNamespace(get=get)
    monkeypatch.setattr(access, "is_native_entry", lambda obj: obj is source)
    entry = access.IDSEntry(source, occurrence=2)
    with pytest.raises(ValueError, match="equilibrium.*magnetics"):
        entry.as_ods_for(["equilibrium"])
    ods = entry.as_ods_for(["equilibrium"])
    np.testing.assert_array_equal(ods["equilibrium.time"], selected.time.value)
    assert calls == [("equilibrium", 2, True), ("equilibrium", 2, False), ("equilibrium", 2, False)]


def test_handle_projection_preserves_unnamed_occurrence_and_isolates_payload():
    default = _equilibrium_fixture()
    selected = _equilibrium_fixture()
    selected.time_slice[0].profiles_2d[0].psi = np.full((3, 4), 22.0)
    calls = []

    def get(name, occurrence):
        calls.append((name, occurrence))
        return {0: default, 2: selected}[occurrence]

    handle = SimpleNamespace(ids=("equilibrium",), get=get)
    entry = access.IDSEntry(handle, occurrence=2)
    ods = entry.as_ods_for(["equilibrium"])
    baseline = access.IDSEntry(handle).as_ods_for(["equilibrium"])
    assert entry.as_ods_for(["equilibrium"]) is ods
    assert calls == [("equilibrium", 2), ("equilibrium", 0)]
    assert ods["equilibrium.ids_properties.occurrence"] == 2
    assert baseline["equilibrium.ids_properties.occurrence"] == 0
    assert set(ods["equilibrium.ids_properties"].keys()) == {"homogeneous_time", "occurrence"}

    path = "equilibrium.time_slice.0.profiles_2d.0.psi"
    np.testing.assert_array_equal(ods[path], np.full((3, 4), 22.0))
    np.testing.assert_array_equal(baseline[path], np.arange(12.0).reshape(3, 4))
    ods[path][0, 0] = -1.0
    assert selected.time_slice[0].profiles_2d[0].psi.value[0, 0] == 22.0


def test_dbentry_projection_uses_same_occurrence_for_lazy_and_full_reads(monkeypatch):
    native = _equilibrium_fixture()
    calls = []

    def get(name, occurrence, *, lazy):
        calls.append((name, occurrence, lazy))
        return SimpleNamespace(_lazy=True) if lazy else native

    source = SimpleNamespace(get=get)
    monkeypatch.setattr(access, "is_native_entry", lambda obj: obj is source)
    entry = access.IDSEntry(source, occurrence=2)
    ods = entry.as_ods_for(["equilibrium"])
    assert entry.as_ods_for(["equilibrium"]) is ods
    assert calls == [("equilibrium", 2, True), ("equilibrium", 2, False)]
    assert ods["equilibrium.ids_properties.occurrence"] == 2
    np.testing.assert_array_equal(ods["equilibrium.time"], native.time.value)


@pytest.fixture(params=["hdf5", "netcdf"])
def native_uri(tmp_path, request):
    if request.param == "hdf5":
        return f"imas:hdf5?path={tmp_path / 'entry'}"
    return str(tmp_path / "entry.nc")


def test_dbentry_closed_before_first_lookup_propagates(native_uri):
    with imas.DBEntry(native_uri, "x", dd_version="3.41.0") as source:
        entry = access.IDSEntry(source)

    with pytest.raises(RuntimeError, match="not open"):
        entry.as_ods_for(["equilibrium"])
    assert not entry._absent
    assert not entry._ods_cache


def test_dbentry_omits_missing_occurrence_and_unknown_ids(native_uri):
    with imas.DBEntry(native_uri, "x", dd_version="3.41.0") as source:
        entry = access.IDSEntry(source, occurrence=2)
        names = ["equilibrium", "unknown_ids"]
        ods = entry.as_ods_for(names)
        assert entry._absent == set(names)
        assert all(name not in ods for name in names)
        assert entry.as_ods_for(reversed(names)) is ods


def test_dbentry_omits_missing_default_in_sparse_netcdf(tmp_path):
    uri = str(tmp_path / "sparse.nc")
    equilibrium = imas.IDSFactory("3.41.0").new("equilibrium")
    equilibrium.ids_properties.homogeneous_time = 1
    equilibrium.time = np.asarray([0.1])
    with imas.DBEntry(uri, "x", dd_version="3.41.0") as source:
        source.put(equilibrium, occurrence=2)
    with imas.DBEntry(uri, "r", dd_version="3.41.0") as source:
        assert source.list_all_occurrences("equilibrium") == [2]
        entry = access.IDSEntry(source)
        assert "equilibrium" not in entry.as_ods_for(["equilibrium"])
        assert entry._absent == {"equilibrium"}


def test_dbentry_caches_absence_on_index_error_for_unlisted_occurrence(monkeypatch):
    source = SimpleNamespace(get=Mock(side_effect=IndexError()), list_all_occurrences=Mock(return_value=[2]))
    monkeypatch.setattr(access, "is_native_entry", lambda obj: obj is source)
    entry = access.IDSEntry(source)
    assert "equilibrium" not in entry.as_ods_for(["equilibrium"])
    assert entry.toplevel("equilibrium") is None
    source.get.assert_called_once_with("equilibrium", 0, lazy=True)
    source.list_all_occurrences.assert_called_once_with("equilibrium")


@pytest.mark.parametrize(
    "failure, listing_failure",
    [
        (OSError("read failed"), None),
        (RuntimeError("read failed"), None),
        (IndexError("listed occurrence"), None),
        (IndexError("lookup failed"), ValueError("listing failed")),
    ],
)
def test_dbentry_retries_failed_first_lookup_without_caching_partial_ods(monkeypatch, failure, listing_failure):
    equilibrium = _equilibrium_fixture()
    magnetics = imas.IDSFactory("3.41.0").new("magnetics")
    magnetics.ids_properties.homogeneous_time = 1
    magnetics.time = np.asarray([0.2])
    calls = []

    def get(name, occurrence, *, lazy):
        calls.append((name, occurrence, lazy))
        if name == "magnetics" and lazy and calls.count(("magnetics", 2, True)) == 1:
            raise failure
        if lazy:
            return SimpleNamespace(_lazy=True)
        return {"equilibrium": equilibrium, "magnetics": magnetics}[name]

    listing = Mock(return_value=[2], side_effect=listing_failure)
    source = SimpleNamespace(get=get, list_all_occurrences=listing)
    monkeypatch.setattr(access, "is_native_entry", lambda obj: obj is source)
    entry = access.IDSEntry(source, occurrence=2)
    names = ["equilibrium", "magnetics"]
    expected = listing_failure or failure
    with pytest.raises(type(expected)) as exc:
        entry.as_ods_for(names)
    assert exc.value is expected
    assert "magnetics" not in entry._absent
    assert not entry._ods_cache

    ods = entry.as_ods_for(names)
    assert entry.as_ods_for(reversed(names)) is ods
    np.testing.assert_array_equal(ods["equilibrium.time"], equilibrium.time.value)
    np.testing.assert_array_equal(ods["magnetics.time"], magnetics.time.value)
    assert ods["magnetics.ids_properties.occurrence"] == 2
    if isinstance(failure, IndexError):
        listing.assert_called_once_with("magnetics")
    else:
        listing.assert_not_called()
    assert calls == [
        ("equilibrium", 2, True),
        ("equilibrium", 2, False),
        ("magnetics", 2, True),
        ("magnetics", 2, True),
        ("magnetics", 2, False),
    ]


@pytest.mark.parametrize("failure", [OSError("eager read failed"), None], ids=["oserror", "none"])
def test_dbentry_retries_failed_eager_read_without_caching_partial_ods(monkeypatch, failure):
    equilibrium = _equilibrium_fixture()
    magnetics = imas.IDSFactory("3.41.0").new("magnetics")
    magnetics.ids_properties.homogeneous_time = 1
    magnetics.time = np.asarray([0.2])
    eager = iter([failure, magnetics])
    calls = []

    def get(name, occurrence, *, lazy):
        calls.append((name, occurrence, lazy))
        if name == "core_profiles":
            return None
        if lazy:
            return SimpleNamespace(_lazy=True)
        if name == "equilibrium":
            return equilibrium
        result = next(eager)
        if isinstance(result, OSError):
            raise result
        return result

    source = SimpleNamespace(get=get)
    monkeypatch.setattr(access, "is_native_entry", lambda obj: obj is source)
    entry = access.IDSEntry(source, occurrence=2)
    previous = entry.as_ods_for(["equilibrium"])
    names = ["equilibrium", "core_profiles", "magnetics"]
    if failure is None:
        with pytest.raises(RuntimeError, match="magnetics.*occurrence 2"):
            entry.as_ods_for(names)
    else:
        with pytest.raises(OSError) as exc:
            entry.as_ods_for(names)
        assert exc.value is failure

    assert entry.as_ods_for(["equilibrium"]) is previous
    ods = entry.as_ods_for(names)
    assert entry.as_ods_for(reversed(names)) is ods
    assert "core_profiles" not in ods
    np.testing.assert_array_equal(ods["equilibrium.time"], equilibrium.time.value)
    np.testing.assert_array_equal(ods["magnetics.time"], magnetics.time.value)
    assert ods["magnetics.ids_properties.occurrence"] == 2
    assert calls == [
        ("equilibrium", 2, True),
        ("equilibrium", 2, False),
        ("core_profiles", 2, True),
        ("magnetics", 2, True),
        ("magnetics", 2, False),
        ("magnetics", 2, False),
    ]


def test_preloaded_toplevels_keep_default_occurrence_without_retrieval():
    native = _equilibrium_fixture()
    mapping = {"equilibrium": native}
    assert omas_imas.ods_from_toplevels(mapping)["equilibrium.ids_properties.occurrence"] == 0
    for source in (native, mapping):
        ods = access.IDSEntry(source, occurrence=2).as_ods_for(["equilibrium", "wall"])
        assert ods["equilibrium.ids_properties.occurrence"] == 0
        assert "wall" not in ods


def test_projection_does_not_create_missing_ids_properties():
    native = imas.IDSFactory("3.41.0").new("equilibrium")
    native.time = np.asarray([0.1])
    handle = SimpleNamespace(ids=("equilibrium",), get=lambda name, occurrence: native)
    ods = access.IDSEntry(handle, occurrence=2).as_ods_for(["equilibrium"])
    assert "equilibrium.time" in ods
    assert "equilibrium.ids_properties" not in ods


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
