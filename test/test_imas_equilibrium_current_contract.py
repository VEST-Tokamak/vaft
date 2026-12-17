"""Offline selected-equilibrium contract for the native and legacy plot adapters."""

from copy import deepcopy

import imas
import numpy as np
import omas
import pytest

import vaft.imas
import vaft.omas
from vaft.plot.backend.recipes import build_model, missing_required_path

DD_VERSION = "3.41.0"
PLOT = "equilibrium_time_plasma_current"
IP_PATH = "equilibrium.time_slice.{i}.global_quantities.ip"
TIME_S = (0.1, 0.2, 0.3)
CURRENT_A = {0: (-12000, 3000, -500), 2: (12000, -3000, 500), 5: None}


@pytest.fixture(scope="module")
def equilibria(tmp_path_factory):
    """Build both representations from literals, without converting either one."""
    uri = f"imas:hdf5?path={tmp_path_factory.mktemp('equilibria')}"
    factory = imas.IDSFactory(DD_VERSION)
    legacy = {}
    with imas.DBEntry(uri, "x", dd_version=DD_VERSION) as db:
        for occurrence, current in CURRENT_A.items():
            eq = factory.new("equilibrium")
            eq.ids_properties.homogeneous_time = 1
            eq.time = np.array(TIME_S)
            eq.time_slice.resize(len(TIME_S))

            ods = omas.ODS(imas_version=DD_VERSION)
            ods["equilibrium.ids_properties.occurrence"] = occurrence
            ods["equilibrium.ids_properties.homogeneous_time"] = 1
            ods["equilibrium.time"] = np.array(TIME_S)
            if occurrence == 2:
                eq.ids_properties.name = "efit"
                ods["equilibrium.ids_properties.name"] = "efit"
            for i, time in enumerate(TIME_S):
                eq.time_slice[i].time = time
                ods[f"equilibrium.time_slice.{i}.time"] = time
                if current is not None:
                    eq.time_slice[i].global_quantities.ip = current[i]
                    ods[IP_PATH.format(i=i)] = current[i]
            db.put(eq, occurrence)
            legacy[occurrence] = ods

    with imas.DBEntry(uri, "r", dd_version=DD_VERSION) as db:
        yield db, legacy


@pytest.mark.parametrize(
    "occurrence, name, expected_ka",
    [(2, "efit", [12, -3, 0.5]), (0, "", [-12, 3, -0.5]), (5, "", None)],
)
def test_selected_equilibrium_current(equilibria, occurrence, name, expected_ka):
    db, legacy = equilibria
    # Keep the address at the selection boundary. A bare IDS carries no number.
    native = db.get("equilibrium", occurrence)
    ods = legacy[occurrence]
    assert ods["equilibrium.ids_properties.occurrence"] == occurrence
    assert native.ids_properties.name.value == name
    assert ods.get("equilibrium.ids_properties.name", "") == name
    np.testing.assert_array_equal(native.time.value, TIME_S)
    np.testing.assert_array_equal(ods["equilibrium.time"], TIME_S)
    for i in range(len(TIME_S)):
        ip = native.time_slice[i].global_quantities.ip
        path = IP_PATH.format(i=i)
        if expected_ka is None:
            assert not ip.has_value and path not in ods
        else:
            assert ip.value == ods[path] == CURRENT_A[occurrence][i]

    native_before = imas.util.calc_hash(native)
    ods_before = deepcopy(ods.flat())

    for adapter, source in ((vaft.imas, native), (vaft.omas, ods)):
        entries = adapter.normalize_entries(source, label=["fit"])
        ((label, entry),) = entries
        assert label == "fit"
        missing = missing_required_path(entry, PLOT)
        if expected_ka is None:
            assert missing == IP_PATH
            continue
        assert missing is None
        model = build_model(
            PLOT, entries, orientation="canonical", xunit="s", yunit="kA"
        )
        assert (model.x_unit, model.y_unit) == ("s", "kA")
        (trace,) = model.series
        assert trace.label == trace.entry == "fit"
        np.testing.assert_allclose(trace.x, TIME_S)
        np.testing.assert_allclose(trace.y, expected_ka)

    assert imas.util.calc_hash(native) == native_before
    np.testing.assert_equal(ods.flat(), ods_before)
