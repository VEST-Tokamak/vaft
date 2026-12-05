import json
from dataclasses import asdict, replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from omas import ODS, load_omas_json, save_omas_json
import pytest

from vaft.database.filedb import FileDB
from vaft.database.sources import replication_for_stage
from vaft.machine_mapping import LHFWPowerProvenance, write_lh_antenna_power
from vaft.omas import load, save


@pytest.fixture
def power_input():
    return {
        "antenna_name": "Test antenna",
        "antenna_identifier": "test-lh",
        "frequency_hz": 502e6,
        "time_s": np.array([-0.001, 0.0, 0.001]),
        "forward_w": np.array([0.0, 1100.0, 1200.0]),
        "reflected_w": np.array([0.0, 120.0, 320.0]),
        "provenance": LHFWPowerProvenance(
            shot=1,
            source="fixture waveform",
            source_sha256="a" * 64,
            forward_channel="fwd",
            reflected_channel="ref",
            calibration="fixture-feed-v1",
            reference_plane="antenna_feed",
            trigger="fixture VEST trigger",
        ),
    }


def test_writes_distinct_power_at_antenna_feed_and_is_idempotent(power_input):
    ods = ODS(imas_version="3.41.0")
    write_lh_antenna_power(ods, **power_input)
    write_lh_antenna_power(ods, **power_input)

    ids = ods["lh_antennas"]
    assert len(ids["antenna"]) == 1
    antenna = ids["antenna.0"]
    assert antenna["frequency"] == 502e6
    assert "power_launched" not in antenna
    assert "time" not in ids
    assert ids["ids_properties.homogeneous_time"] == 0
    for key, power in (("power_forward", "forward_w"), ("power_reflected", "reflected_w")):
        np.testing.assert_array_equal(antenna[f"{key}.time"], power_input["time_s"])
        np.testing.assert_array_equal(antenna[f"{key}.data"], power_input[power])
    p = json.loads(ids["ids_properties.comment"])["lhfw_power"]
    assert p["reference_plane"] == "antenna_feed"
    assert p["source_sha256"] == "a" * 64
    assert p["trigger"] == "fixture VEST trigger"


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("time_s", [0.0], "time axis"),
        ("time_s", [0.0, 0.1, 0.1], "time axis"),
        ("time_s", [0.0, 0.1, np.nan], "time axis"),
        ("frequency_hz", np.nan, "frequency"),
        ("reflected_w", [0.0, np.nan, 1.0], "power_reflected"),
        ("reflected_w", [0.0, -1.0, 1.0], "power_reflected"),
        ("reflected_w", [0.0, 1.0], "power_reflected"),
        ("reflected_w", [0.0, 2j, 1.0], "power_reflected"),
    ],
)
def test_rejects_unqualified_inputs_without_partial_ids(power_input, key, value, error):
    ods = ODS(imas_version="3.41.0")
    with pytest.raises(ValueError, match=error):
        write_lh_antenna_power(ods, **(power_input | {key: value}))
    assert "lh_antennas" not in ods


def test_rejects_upstream_power_without_antenna_feed_calibration(power_input):
    with pytest.raises(ValueError, match="antenna feed"):
        replace(power_input["provenance"], reference_plane="circulator_output")


def test_conflicting_input_preserves_the_existing_ids(power_input):
    ods = ODS(imas_version="3.41.0")
    write_lh_antenna_power(ods, **power_input)
    different = replace(power_input["provenance"], source_sha256="b" * 64)
    with pytest.raises(ValueError, match="already exists"):
        write_lh_antenna_power(ods, **(power_input | {"provenance": different}))
    p = json.loads(ods["lh_antennas.ids_properties.comment"])["lhfw_power"]
    assert p["source_sha256"] == "a" * 64


def test_schema_checked_round_trip_preserves_power_and_provenance(power_input, tmp_path):
    ods = ODS(imas_version="3.41.0")
    write_lh_antenna_power(ods, **power_input)

    path = tmp_path / "lh_antennas.json"
    save_omas_json(ods, str(path))
    restored = load_omas_json(str(path), imas_version="3.41.0", consistency_check=True)
    # A readback product is accepted as the same measurement.
    write_lh_antenna_power(restored, **power_input)
    np.testing.assert_array_equal(
        restored["lh_antennas.antenna.0.power_reflected.data"], power_input["reflected_w"]
    )


def test_corrective_ingest_is_explicit_and_preserves_diagnostics(power_input, tmp_path):
    script = Path(__file__).resolve().parents[1] / (
        "workflow/automatic_pipeline_2_corrective_data_update/ingest_external_diagnostics.py"
    )
    spec = spec_from_file_location("test_lhfw_ingest", script)
    ingest = module_from_spec(spec)
    spec.loader.exec_module(ingest)
    db = FileDB(tmp_path)
    baseline_path = db.omas_product("diagnostics", shot=1)
    baseline_path.parent.mkdir(parents=True)
    baseline = ODS(consistency_check=True)
    baseline["magnetics.ids_properties.comment"] = "Existing magnetics"
    save(baseline, baseline_path)
    original = baseline_path.read_bytes()

    qualified = tmp_path / "legacy/lh_antennas/1/qualified_power.json"
    qualified.parent.mkdir(parents=True)
    payload = dict(power_input, schema_version=1, provenance=asdict(power_input["provenance"]))
    for field in ("time_s", "forward_w", "reflected_w"):
        payload[field] = payload[field].tolist()
    qualified.write_text(json.dumps(payload), encoding="utf-8")

    product = db.omas_product("lh_antennas", shot=1)
    assert ingest.main(["--root", str(tmp_path)]) == 0
    assert not product.exists()

    assert ingest.main(["--root", str(tmp_path), "--diagnostic", "lh_antennas", "--shot", "1"]) == 0
    first = product.stat()
    restored = load(product, imas_version="3.41.0")
    assert set(restored.keys()) == {"lh_antennas"}
    antenna = restored["lh_antennas.antenna.0"]
    for key, values in (("power_forward", "forward_w"), ("power_reflected", "reflected_w")):
        np.testing.assert_array_equal(antenna[f"{key}.time"], power_input["time_s"])
        np.testing.assert_array_equal(antenna[f"{key}.data"], power_input[values])
    assert ingest.ingest(tmp_path, ["lh_antennas"], shots=[1])["skipped"] == 1
    assert product.stat().st_mtime_ns == first.st_mtime_ns
    assert baseline_path.read_bytes() == original
    publication = replication_for_stage("lh_antennas")
    assert publication.ids == ("lh_antennas",)
    assert publication.source == "main"
    assert "magnetics" in replication_for_stage("diagnostics").ids
