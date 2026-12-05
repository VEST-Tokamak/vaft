"""Exercise the corrective generator with local MAT uploads and FileDB products."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest
from scipy.io import savemat

from vaft.database import replication
from vaft.database.filedb import FileDB
from vaft.omas import load


SCRIPT = (Path(__file__).resolve().parents[1] / "workflow"
          / "automatic_pipeline_2_corrective_data_update" / "generate_interferometer_ods.py")
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="requires workflow sources")


@pytest.fixture
def stage(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    filedb = FileDB(tmp_path / "filedb")
    shot = 48755
    output = filedb.omas_product("interferometer", shot=shot)
    metadata = filedb.omas_manifest("interferometer", shot=shot)
    generate = runpy.run_path(str(SCRIPT))["generate"]
    return incoming, filedb, shot, output, lambda: generate(shot, str(incoming), filedb.root, output, metadata)


def _mat(path, shot, time, density):
    savemat(path, {"shotNum": shot, "time": time[:, None], "line_den": density})


def test_lid_arrivals_update_one_product_and_keep_both_native_timebases(stage):
    incoming, db, shot, output, generate = stage
    h = incoming / f"{shot}_056789_LID.mat"
    v = incoming / f"{shot}_ALL_LID.mat"
    h_time = np.array([0.24, 0.241, 0.242])
    v_time = np.array([0.29, 0.2901])
    h_density = np.arange(15).reshape(3, 5) * -1e17
    v_density = np.array([[1e18], [2e18]])
    _mat(h, shot, h_time, h_density)

    first = generate()
    assert first["status"] == "success" and first["systems"] == ["94ghz"]
    np.testing.assert_array_equal(load(output, imas_version="3.41.0")["interferometer.time"], h_time)
    assert generate()["output"] == first["output"]
    h.unlink()  # leave the archived horizontal input as the source for the next run
    _mat(v, shot, v_time, v_density)
    both = generate()
    assert both["status"] == "success"
    node = load(output, imas_version="3.41.0")["interferometer"]
    assert node["ids_properties.homogeneous_time"] == 0
    for index in range(5):
        np.testing.assert_array_equal(node["channel"][index]["n_e_line.time"], h_time)
        np.testing.assert_array_equal(node["channel"][index]["n_e_line.data"], h_density[:, index])
    np.testing.assert_array_equal(node["channel"][5]["n_e_line.time"], v_time)
    np.testing.assert_array_equal(node["channel"][5]["n_e_line.data"], v_density[:, 0])
    legacy = db.legacy("interferometer", shot)
    assert len(list(legacy.rglob("*.mat"))) == 2
    assert generate()["output"] == both["output"]


def test_absent_or_invalid_input_and_recovery_keep_existing_product(stage, monkeypatch):
    incoming, db, shot, output, generate = stage
    assert generate()["status"] == "unavailable"
    v = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    legacy = db.legacy("interferometer", shot)
    legacy.mkdir(parents=True)
    canonical = legacy / v.name
    _mat(canonical, shot, time, values)
    first = generate()
    assert first["status"] == "success"
    original = canonical.read_bytes()
    _mat(v, shot, time, np.full((2, 1), np.nan))
    failed = generate()
    assert failed["status"] == "failed" and "non-finite" in failed["error"]
    assert failed["output"] == first["output"]
    assert canonical.read_bytes() == original
    assert list(legacy.rglob("*.mat")) == [canonical]

    _mat(v, shot, time, 2 * values)
    fixed = generate()
    assert fixed["status"] == "success" and fixed["output"] != first["output"]
    assert canonical.read_bytes() == original
    assert len(list(legacy.rglob("*.mat"))) == 2
    sent = []
    monkeypatch.setattr("vaft.database.utils.require_source_exists", lambda source: None)
    monkeypatch.setattr(replication, "_fetch_remote_master", lambda *args: None)
    monkeypatch.setattr(replication, "merge_remote_master", lambda *args: ())
    monkeypatch.setattr("vaft.database.save", lambda ods, shot, **kw: sent.append((ods, shot, kw)))
    replica = replication.replicate_stage("interferometer", shot, filedb=db, validate=False)
    assert replica.replicated and replica.ids == ("interferometer",)
    ods, published_shot, options = sent[0]
    assert set(ods.keys()) == {"dataset_description", "interferometer"}
    assert published_shot == shot and options["source"] == "main"
    np.testing.assert_array_equal(ods["interferometer.channel.0.n_e_line.data"], (2 * values)[:, 0])


def test_pipeline_preserves_the_original_backfill_provenance(stage):
    incoming, db, shot, _, generate = stage
    metadata = db.omas_manifest("interferometer", shot=shot)
    metadata.parent.mkdir(parents=True)
    backfill = {"shot": shot, "products": [{"output_sha256": "prior"}],
                "sources": [{"nas_paths": ["original/48755_ALL_LID.mat"]}]}
    metadata.write_text(json.dumps(backfill), encoding="utf-8")
    v = incoming / f"{shot}_ALL_LID.mat"
    _mat(v, shot, np.array([0.24, 0.26]), np.array([[1e18], [2e18]]))
    assert generate()["backfill"] == backfill
