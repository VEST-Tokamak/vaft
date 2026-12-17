"""Saving a native handle must not silently omit whole source IDS."""

import imas
import pytest

import vaft

DD = "3.41.0"


def _write_entry(path, *images):
    uri = str(path)
    if path.suffix != ".nc":
        path.mkdir()
        uri = "imas:hdf5?path=" + uri
    with imas.DBEntry(uri, "x", dd_version=DD) as entry:
        for name, occurrence in images:
            ids = entry.factory.new(name)
            ids.ids_properties.homogeneous_time = 1
            ids.time = [float(occurrence)]
            entry.put(ids, occurrence)


@pytest.mark.parametrize("source_name", ["entry", "entry.nc"])
def test_empty_projection_preserves_netcdf(tmp_path, source_name):
    source = tmp_path / source_name
    _write_entry(source, ("equilibrium", 2))
    target = tmp_path / "existing.nc"
    _write_entry(target, ("equilibrium", 0))
    before = target.read_bytes()

    with vaft.imas.load(source, imas_version=DD) as handle:
        with pytest.raises(ValueError, match=r"\bequilibrium\b"):
            vaft.imas.save(handle, target)
        assert target.read_bytes() == before
        assert handle.get("equilibrium", 2).time[0] == 2.0


@pytest.mark.parametrize("target_name", ["output", "output.nc"])
def test_partial_projection_reports_all_missing_ids_before_creation(tmp_path, target_name):
    source = tmp_path / "entry"
    _write_entry(source, ("magnetics", 0), ("core_profiles", 1), ("equilibrium", 2))
    target = tmp_path / target_name

    with vaft.imas.load(source, imas_version=DD) as handle:
        with pytest.raises(ValueError, match=r"\bcore_profiles\b.*\bequilibrium\b") as exc:
            vaft.imas.save(handle, target, occurrence={"equilibrium": 2})
        assert "magnetics" not in str(exc.value)
        assert not target.exists()


@pytest.mark.parametrize("source_name", ["entry", "entry.nc"])
def test_occurrence_selects_destination_and_source_stays_at_zero(tmp_path, source_name):
    source = tmp_path / source_name
    _write_entry(source, ("equilibrium", 0), ("equilibrium", 2))
    target = tmp_path / "output.nc"

    with vaft.imas.load(source, imas_version=DD) as handle:
        vaft.imas.save(handle, target, imas_version=DD, occurrence={"equilibrium": 2})
        assert handle.get("equilibrium", 2).time[0] == 2.0
    with vaft.imas.load(target, imas_version=DD) as saved:
        assert saved.get("equilibrium", 2).time[0] == 0.0
