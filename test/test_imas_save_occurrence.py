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


def test_hdf5_update_preserves_fields_from_selected_occurrence(tmp_path):
    target = tmp_path / "entry"
    for index in (0, 2):
        ods = _equilibrium(77.0)
        ods["equilibrium.ids_properties.comment"] = f"original {index}"
        vaft.imas.save(ods, target, imas_version=DD, occurrence={"equilibrium": index})

    vaft.imas.save(_equilibrium(42.0), target, imas_version=DD, occurrence={"*": 2})

    with imas.DBEntry(f"imas:hdf5?path={target}", "r", dd_version=DD) as entry:
        updated = entry.get("equilibrium", 2)
        assert updated.time_slice[0].global_quantities.ip == 42.0
        assert updated.ids_properties.comment == "original 2"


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
