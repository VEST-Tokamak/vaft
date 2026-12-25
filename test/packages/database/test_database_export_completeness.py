"""OMAS export must reject skipped native IDS before writing any artifact."""

import imas
import pytest

import vaft
from vaft.database import staging

SHOT = 123456
DD = "3.41.0"
OMAS_BACKENDS = ("omas-json", "omas-hdf5", "omas-nc")


@pytest.fixture(autouse=True)
def synthetic_shot(monkeypatch):
    def stage(directory, shot, entry, **kwargs):
        factory = imas.IDSFactory(DD)
        equilibrium = factory.equilibrium()
        equilibrium.ids_properties.homogeneous_time = 1
        equilibrium.time = [0.25]
        description = factory.dataset_description()
        description.ids_properties.homogeneous_time = 2
        description.data_entry.pulse = shot
        description.data_entry.run = 7
        with imas.DBEntry(f"imas:hdf5?path={entry}", "x", dd_version=DD) as db:
            db.put(equilibrium)
            db.put(description)

    monkeypatch.setattr(staging, "stage_imas_shot", stage)


def _fail_reads(monkeypatch, *names):
    real_get = imas.DBEntry.get

    def get(self, ids_name, occurrence=0, **kwargs):
        if occurrence == 0 and ids_name in names:
            raise ValueError(f"Cannot read {ids_name}")
        return real_get(self, ids_name, occurrence, **kwargs)

    monkeypatch.setattr(imas.DBEntry, "get", get)


@pytest.mark.parametrize("backend", OMAS_BACKENDS)
@pytest.mark.parametrize("missing", ["equilibrium", "dataset_description"])
@pytest.mark.parametrize("existing", [False, True])
def test_missing_ids_preserves_destination(tmp_path, monkeypatch, backend, missing, existing):
    previous = {}
    if existing:
        target = vaft.database.export(SHOT, "public", backend=backend, output=tmp_path)[backend]
        previous[target] = target.read_bytes()

    _fail_reads(monkeypatch, missing)
    with pytest.raises(ValueError, match=rf"missing.*{missing}"):
        vaft.database.export(SHOT, "public", backend=backend, output=tmp_path, overwrite=existing)

    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == previous


def test_reports_all_missing_ids_before_native_copy(tmp_path, monkeypatch):
    _fail_reads(monkeypatch, "equilibrium", "dataset_description")
    with pytest.raises(ValueError, match="dataset_description, equilibrium"):
        vaft.database.export(SHOT, "public", backend=["imas-hdf5", "omas-json"], output=tmp_path)
    assert not list(tmp_path.iterdir())


def test_healthy_export_keeps_both_ids(tmp_path):
    written = vaft.database.export(SHOT, "public", backend=OMAS_BACKENDS, output=tmp_path)
    for backend in OMAS_BACKENDS:
        ods = vaft.omas.load(written[backend], imas_version=DD)
        assert ods["equilibrium.time"][0] == 0.25
        assert ods["dataset_description.data_entry.run"] == 7
