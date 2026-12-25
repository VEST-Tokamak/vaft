"""Regression tests for projecting an open native NetCDF entry (#1132)."""

from unittest.mock import Mock

import imas
import pytest
from omas.omas_core import CodeParameters

import vaft.imas

IP = "equilibrium.time_slice.0.global_quantities.ip"


@pytest.fixture
def netcdf_handle(tmp_path, monkeypatch):
    path = tmp_path / "synthetic.nc"
    with imas.DBEntry(str(path), "w", dd_version="3.41.0") as writer:
        eq = writer.factory.new("equilibrium")
        eq.ids_properties.homogeneous_time = 1
        eq.time = [0.25]
        eq.time_slice.resize(1)
        eq.time_slice[0].time = 0.25
        eq.time_slice[0].global_quantities.ip = 42000.0
        eq.code.parameters = "<parameters><solver>test</solver></parameters>"
        writer.put(eq)

        # Present in the file, but absent at the default occurrence.
        magnetics = writer.factory.new("magnetics")
        magnetics.ids_properties.homogeneous_time = 1
        magnetics.time = [0.5]
        writer.put(magnetics, 2)

    def reject_reopen(*args, **kwargs):
        pytest.fail("to_omas() attempted to open a second DBEntry")

    with vaft.imas.load(path) as handle:
        # Block nested native opens even when testing the original crash path.
        monkeypatch.setattr(imas.DBEntry, "__init__", reject_reopen)
        assert handle.info.format == "imas_netcdf"
        entry = handle._entry
        close = Mock(wraps=entry.close)
        monkeypatch.setattr(entry, "close", close)
        yield handle
        assert handle._entry is entry
        close.assert_not_called()
    close.assert_called_once_with()


def test_repeated_projection_returns_independent_snapshots(netcdf_handle):
    handle = netcdf_handle
    first = handle.to_omas()
    assert first[IP] == 42000.0
    first[IP] = -1.0
    first["equilibrium.time"][0] = 9.0
    second = handle.to_omas()

    assert second is not first
    assert second[IP] == 42000.0
    assert second["equilibrium.time"][0] == 0.25
    assert first[IP] == -1.0
    assert handle.get("equilibrium").time_slice[0].global_quantities.ip == 42000.0


def test_projection_preserves_default_occurrence_and_xml(netcdf_handle):
    ods = netcdf_handle.to_omas()
    assert ods.consistency_check
    assert ods["equilibrium.ids_properties.occurrence"] == 0
    assert "magnetics" not in ods
    assert netcdf_handle.get("magnetics", occurrence=2).time[0] == 0.5
    parameters = ods["equilibrium.code.parameters"]
    assert isinstance(parameters, CodeParameters)
    assert parameters["solver"] == "test"
