"""Offline regressions for explicit occurrences in local ODS saves."""

import imas
import pytest
from omas import ODS

import vaft

DD = "3.41.0"


def _equilibrium(ip):
    ods = ODS()
    ods["equilibrium.time"] = [0.1]
    ods["equilibrium.time_slice.0.global_quantities.ip"] = ip
    return ods


@pytest.mark.parametrize("target_name", ["entry", "entry.nc"])
@pytest.mark.parametrize(
    ("selector", "eq_occ", "description_occ"),
    [
        (2, 2, 2),
        ({"*": 2}, 2, 2),
        ({"*": 2, "equilibrium": 3}, 3, 2),
        ({"*": 2, "dataset_description": 4}, 2, 4),
        ({"equilibrium": 2}, 2, 0),
    ],
)
def test_ods_save_occurrences(tmp_path, target_name, selector, eq_occ, description_occ):
    target = tmp_path / target_name
    if not target.suffix:
        vaft.imas.save(_equilibrium(77.0), target, imas_version=DD)

    before = selector.copy() if isinstance(selector, dict) else selector
    ods = _equilibrium(42.0)
    vaft.imas.save(ods, target, imas_version=DD, occurrence=selector)
    assert selector == before

    uri = str(target) if target.suffix else f"imas:hdf5?path={target}"
    with imas.DBEntry(uri, "r", dd_version=DD) as entry:
        if not target.suffix:
            assert entry.get("equilibrium", 0).time_slice[0].global_quantities.ip == 77.0
        assert entry.get("equilibrium", eq_occ).time_slice[0].global_quantities.ip == 42.0
        description = entry.get("dataset_description", description_occ)
        assert description.data_entry.run == 0


@pytest.mark.parametrize(
    ("selector", "selected"), [(0, 0), (2, 2), ({"*": 2}, 2), ({"equilibrium": 2}, 2)]
)
def test_hdf5_update_preserves_fields_from_selected_occurrence(tmp_path, selector, selected):
    target = tmp_path / "entry"
    for index in (0, 2):
        ods = _equilibrium(77.0)
        ods["equilibrium.ids_properties.comment"] = f"original {index}"
        vaft.imas.save(ods, target, imas_version=DD, occurrence={"equilibrium": index})

    vaft.imas.save(_equilibrium(42.0), target, imas_version=DD, occurrence=selector)

    with imas.DBEntry(f"imas:hdf5?path={target}", "r", dd_version=DD) as entry:
        for index in (0, 2):
            stored = entry.get("equilibrium", index)
            assert stored.time_slice[0].global_quantities.ip == (42.0 if index == selected else 77.0)
            assert stored.ids_properties.comment == f"original {index}"


@pytest.mark.parametrize(
    ("selector", "index", "failed_ids", "failure"),
    [
        (0, 0, "equilibrium", "get"),
        ({"*": 2}, 2, "equilibrium", "get"),
        ({"equilibrium": 2, "magnetics": 2}, 2, "equilibrium", "attribute"),
        (2, 2, "equilibrium", "none"),
        ({"*": 2}, 2, "magnetics", "list"),
        (2, 2, "magnetics", "get"),
    ],
)
def test_hdf5_update_read_failure_prevents_all_puts(
    tmp_path, monkeypatch, selector, index, failed_ids, failure
):
    target = tmp_path / "entry"
    original = _equilibrium(77.0)
    original["equilibrium.ids_properties.comment"] = "keep me"
    original["magnetics.time"] = [1.0]
    vaft.imas.save(original, target, imas_version=DD, occurrence=selector)

    update = _equilibrium(42.0)
    update["magnetics.time"] = [2.0]
    get = imas.DBEntry.get
    put = imas.DBEntry.put
    list_occurrences = imas.DBEntry.list_all_occurrences
    close = imas.DBEntry.close
    injected = AttributeError("read failed") if failure == "attribute" else OSError("read failed")
    closed = []
    puts = []

    def faulty_list(entry, name):
        if name == failed_ids and failure == "list":
            raise injected
        return list_occurrences(entry, name)

    def faulty_get(entry, name, occurrence=0, **kwargs):
        if name == failed_ids and occurrence == index:
            if failure == "none":
                return None
            raise injected
        return get(entry, name, occurrence, **kwargs)

    def record_put(entry, ids, occurrence=0):
        puts.append(ids.metadata.name)
        return put(entry, ids, occurrence)

    def record_close(entry, **kwargs):
        close(entry, **kwargs)
        closed.append(entry)

    with monkeypatch.context() as patch:
        patch.setattr(imas.DBEntry, "list_all_occurrences", faulty_list)
        patch.setattr(imas.DBEntry, "get", faulty_get)
        patch.setattr(imas.DBEntry, "put", record_put)
        patch.setattr(imas.DBEntry, "close", record_close)
        with pytest.raises(OSError if failure == "none" else type(injected)) as error:
            vaft.imas.save(update, target, imas_version=DD, occurrence=selector)
        if failure == "none":
            assert failed_ids in str(error.value)
        else:
            assert error.value is injected
        assert puts == []
        assert len(closed) == 1

    with imas.DBEntry(f"imas:hdf5?path={target}", "r", dd_version=DD) as entry:
        stored = entry.get("equilibrium", index)
        assert stored.time_slice[0].global_quantities.ip == 77.0
        assert stored.ids_properties.comment == "keep me"
        assert list(entry.get("magnetics", index).time) == [1.0]


def test_native_hdf5_explicit_occurrence_preserves_other_data(tmp_path):
    target = tmp_path / "entry"
    target.mkdir()
    uri = f"imas:hdf5?path={target}"
    factory = imas.IDSFactory(DD)
    equilibrium = factory.equilibrium()
    equilibrium.ids_properties.homogeneous_time = 1
    equilibrium.time = [1.0]
    magnetics = factory.magnetics()
    magnetics.ids_properties.homogeneous_time = 1
    magnetics.time = [9.0]
    with imas.DBEntry(uri, "x", dd_version=DD) as entry:
        entry.put(equilibrium, 0)
        entry.put(magnetics, 0)

    expected = {0: 1.0}
    for selector, index, time in [
        (2, 2, 2.0),
        (0, 0, 3.0),
        ({"*": 0, "equilibrium": 2}, 2, 4.0),
        ({}, 0, 5.0),
    ]:
        equilibrium.time = [time]
        vaft.imas.save(equilibrium, target, imas_version=DD, occurrence=selector)
        expected[index] = time
        with imas.DBEntry(uri, "r", dd_version=DD) as entry:
            for occurrence, value in expected.items():
                assert list(entry.get("equilibrium", occurrence).time) == [value]
            assert list(entry.get("magnetics", 0).time) == [9.0]
