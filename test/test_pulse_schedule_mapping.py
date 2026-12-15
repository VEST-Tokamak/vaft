"""ShotLog records -> pulse_schedule.event, and the shotlog stage product."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

from omas import ODS
import pytest

from _shotlog_fixtures import legacy_workbook, modern_workbook
from vaft.database import sources
from vaft.database.filedb import FileDB, OMASStage
from vaft.machine_mapping.pulse_schedule import (
    PulseScheduleUnavailableError,
    build_shot_records,
    convert_directory,
    map_pulse_schedule,
    pulse_schedule,
    write_extraction,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def filedb(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    modern_workbook(
        source / "ShotLog_2025_09 #46590-46599.xlsx",
        {"250915": [
            {"shot": 46590, "diagnostics": {"IF": "490-510", "SXR1": 485},
             "ech": "100-450", "nbi_t0": 494, "nbi_dt": 3, "gas": ("90V(H2)", "300-302")},
            {"shot": 46591},
        ]},
    )
    legacy_workbook(source / "ShotLog_2014_01.xlsx")
    db = FileDB(tmp_path / "filedb")
    sessions, manifest = convert_directory(source)
    write_extraction(sessions, build_shot_records(sessions), manifest, db)
    return db


def _events(ods):
    return {
        ods[f"pulse_schedule.event.{index}.identifier"]: ods[f"pulse_schedule.event.{index}"]
        for index in range(len(ods["pulse_schedule.event"]))
    }


def test_logged_triggers_become_events_on_the_daq_clock(filedb):
    ods = pulse_schedule(ODS(), 46590, data_root=filedb.root / "legacy/shotlog")
    events = _events(ods)
    interferometer = events["diagnostic:IF"]
    assert interferometer["time_stamp"] == pytest.approx(0.290)
    assert interferometer["duration"] == pytest.approx(0.020)
    assert list(interferometer["listeners"]) == ["interferometer"]
    assert interferometer["type.name"] == "diagnostic_trigger"
    assert interferometer["type.index"] < 0  # private: the DD has no event enumeration
    assert events["ec:ECH (2.45 GHz)"]["time_stamp"] == pytest.approx(-0.100)
    assert events["ec:ECH (2.45 GHz)"]["duration"] == 0.35
    assert events["nbi:NBI T0 (ms)"]["duration"] == pytest.approx(0.003)
    assert events["gas:LFS"]["time_stamp"] == pytest.approx(0.100)
    assert ods["pulse_schedule.ids_properties.homogeneous_time"] == 2
    parameters = json.loads(ods["pulse_schedule.code.parameters"])
    assert parameters["daq_offset_ms"] == -200
    assert parameters["schema_version"] == "modern_v4"


def test_reviewed_legacy_nbi_uses_archived_cells_and_preserves_the_t0(tmp_path):
    record = {
        "shot": 31935,
        "source": {
            "workbook": "ShotLog_2021_03 #31098-31960.xlsx",
            "sha256": "d0703bb271f475157d58bc9a0820ae07a8a39bc42e9037908c28003e9ca93402",
            "sheet": "210331",
        },
        "clock": {"daq_offset_ms": -200},
        "effective_timing": [],
        "source_occurrences": [{"cells": [
            {"cell": "R262", "raw": "-5993"}, {"cell": "T267", "raw": "10"},
        ]}],
    }
    path = tmp_path / "31935/metadata/shotlog.json"
    path.parent.mkdir(parents=True)
    original = json.dumps(record)
    path.write_text(original, encoding="utf-8")
    ods = pulse_schedule(ODS(), 31935, data_root=tmp_path)
    event = _events(ods)["nbi:NBI T0 (ms)"]
    assert event["time_stamp"] == pytest.approx(0.307)
    assert event["duration"] == pytest.approx(0.010)
    conversion, = json.loads(ods["pulse_schedule.code.parameters"])["event_timing_conversions"]
    assert conversion["source"]["raw"] == "-5993"
    assert conversion["source"]["cell"] == "R262"
    assert conversion["daq_offset_ms"] == 6300
    assert conversion["daq_window_ms"] == [307, 317]
    assert conversion["waveform"]["filedb_channel"] == 107
    assert path.read_text(encoding="utf-8") == original

    # A matching number alone, or a disagreement across occurrences, is insufficient.
    for unsupported in (
        {**record, "shot": 31934},
        {**record, "ambiguous": True},
        {**record, "source": {**record["source"], "sha256": "0" * 64}},
        {**record, "source_occurrences": [{"cells": [{"cell": "R262", "raw": "-5993"}]}]},
    ):
        with pytest.raises(PulseScheduleUnavailableError):
            map_pulse_schedule(ODS(), unsupported)


def test_positive_nbi_t0_keeps_the_standard_daq_offset(filedb):
    ods = pulse_schedule(ODS(), 46590, data_root=filedb.root / "legacy/shotlog")
    assert _events(ods)["nbi:NBI T0 (ms)"]["time_stamp"] == pytest.approx(0.294)
    assert "event_timing_conversions" not in json.loads(ods["pulse_schedule.code.parameters"])


@pytest.mark.parametrize(("shot", "sheet", "test_number", "link_cell", "start_s", "width_s"), [
    (38325, "221227", 1079, "AC60", 0.30602, 0.00992),
    (38326, "221228", 1126, "AC244", 0.30601, 0.00163),
])
def test_linked_nb_extraction_uses_paired_waveform_timing(shot, sheet, test_number, link_cell, start_s, width_s):
    record = {
        "shot": shot,
        "clock": {"daq_offset_ms": -200},
        "source": {
            "workbook": "ShotLog_2022_12 #38129-38327.xlsx",
            "sha256": "99c3e7c684200c2ac489e35f6c02a8bbf06e1770c27f175d7dca24dcb854dce4",
            "sheet": sheet,
        },
        "source_occurrences": [{"cells": [{"cell": "A2", "raw": str(shot)}, {"cell": "P3", "raw": "NB &camera"}]}],
        "effective_timing": [],
    }
    ods = ODS(imas_version="3.41.0", consistency_check=True)
    assert map_pulse_schedule(ods, record) == 1
    event = _events(ods)["nbi:Beam extraction"]
    assert event["time_stamp"] == pytest.approx(start_s)
    assert event["duration"] == pytest.approx(width_s)
    assert list(event["listeners"]) == ["nbi"]
    params = json.loads(ods["pulse_schedule.code.parameters"])
    evidence, = params["event_timing_conversions"]
    assert evidence["daq_synchronization"] == "matched_waveform_edges"
    assert evidence["daq"]["timing_proxy_fields"] == [229, 231]
    assert evidence["nbi_test_number"] == test_number
    assert evidence["vest_reference_cell"] == link_cell
    assert evidence["source"]["workbook"] == "NB ShotLog_2022_12 #1039~.xlsx"
    assert evidence["source"]["raw"] == "6.498"
    assert evidence["vest_shotlog"]["workbook"] == record["source"]["workbook"]

    for unmatched in (
        {**record, "shot": 38327},
        {**record, "ambiguous": True},
        {**record, "source_occurrences": []},
        {**record, "source": {**record["source"], "sha256": "0" * 64}},
    ):
        with pytest.raises(PulseScheduleUnavailableError):
            map_pulse_schedule(ODS(), unmatched)


def test_linked_nb_collapse_reconstructs_start_from_scope():
    record = {
        "shot": 41628,
        "clock": {"daq_offset_ms": -200},
        "source": {
            "workbook": "ShotLog_2023_11 #41543-41789.xlsx",
            "sha256": "a866106bedd0b3863e8232961d8c49f8184086312fbabf63fa027f909b0a1494",
            "sheet": "231107",
        },
        "source_occurrences": [{"cells": [{"cell": "A4", "raw": "41627-41629"}]}],
        "effective_timing": [],
    }
    ods = ODS(imas_version="3.41.0", consistency_check=True)
    assert map_pulse_schedule(ods, record) == 1
    event = _events(ods)["nbi:Beam extraction"]
    assert event["time_stamp"] == pytest.approx(0.300)
    assert event["duration"] == pytest.approx(0.001453)
    evidence, = json.loads(ods["pulse_schedule.code.parameters"])["event_timing_conversions"]
    assert evidence["start_reconstructed"] is True
    assert evidence["schedule_window_ms"] == [300.0, 301.453]
    assert evidence["alignment"]["daq_window_ms"] == [300.006, 301.459]
    assert evidence["daq_synchronization"] == "matched_collapse_transient"
    assert evidence["alignment"]["daq_anchor_ms"] == 301.464
    assert evidence["logged_t0"] == {"value": 6.498, "unit": None}
    assert evidence["vest_shotlog"]["t0"] == {"cell": "P4", "raw": None, "unit": "ms"}
    assert evidence["vest_reference_cell"] == "AD36"
    for unrelated in (
        {**record, "shot": 41539},
        {**record, "source_occurrences": []},
        {**record, "source_occurrences": [{"cells": [
            {"cell": "A4", "raw": "41627-41629"}, {"cell": "P4", "raw": "300"},
        ]}]},
    ):
        with pytest.raises(PulseScheduleUnavailableError):
            map_pulse_schedule(ODS(), unrelated)


@pytest.mark.parametrize(("shot", "workbook", "digest", "sheet", "cell", "t0"), [
    (42858, "ShotLog_2024_06 #42472-42941.xlsx",
     "a07ca69a3bb653fce153fa7f24a53a2ba1519a2b633b23bd455f4efedb43c237", "240625", "P75", 325),
    (43873, "ShotLog_2024_09 #43602-43960.xlsx",
     "92f70841d320b346f93cea707d1ffe46e5aa1a2d784d0f4e8c1f6c46e7876ddb", "240926", "P238", 300),
])
def test_reviewed_2024_nbi_uses_nominal_time_only_for_the_source_card(shot, workbook, digest, sheet, cell, t0):
    source = {"workbook": workbook, "sha256": digest, "sheet": sheet}
    nbi = {
        "system": "nbi", "identifier": "NBI T0 (ms)", "window_ms": [t0, t0],
        "cell": cell, "raw": str(t0), "source_shot": shot,
    }
    ts = {"system": "diagnostic", "identifier": "TS", "window_ms": [490, 510], "cell": "H3", "raw": "490-510"}
    record = {"shot": shot, "source": source, "clock": {"daq_offset_ms": -200}, "effective_timing": [ts, nbi]}
    ods = ODS(imas_version="3.41.0", consistency_check=True)
    map_pulse_schedule(ods, record)
    events = _events(ods)
    assert events["nbi:NBI T0 (ms)"]["time_stamp"] == pytest.approx(t0 / 1000)
    assert events["nbi:NBI T0 (ms)"]["duration"] == 0
    assert events["diagnostic:TS"]["time_stamp"] == pytest.approx(0.290)
    assert "timing_conversion" not in nbi
    parameters = json.loads(ods["pulse_schedule.code.parameters"])
    conversion, = parameters["event_timing_conversions"]
    assert conversion["source"] == {**source, "raw": str(t0), "cell": cell}
    assert conversion["nominal_event_ms"] == t0
    assert conversion["daq_synchronization"] == "unverified"
    assert conversion["measured_scope_to_daq_offset_ms"] is None
    assert "daq_offset_ms" not in conversion

    for unmatched in (
        {**record, "shot": shot + 1},
        {**record, "source": {**source, "sha256": "0" * 64}},
        {**record, "effective_timing": [ts, {**nbi, "cell": "P999"}]},
    ):
        ods = ODS()
        map_pulse_schedule(ods, unmatched)
        assert _events(ods)["nbi:NBI T0 (ms)"]["time_stamp"] == pytest.approx((t0 - 200) / 1000)
        assert "event_timing_conversions" not in json.loads(ods["pulse_schedule.code.parameters"])


def test_every_event_names_the_cell_it_came_from(filedb):
    ods = pulse_schedule(ODS(), 46590, data_root=filedb.root / "legacy/shotlog")
    sources_ = [
        ods[f"pulse_schedule.ids_properties.provenance.node.{index}.sources"][0]
        for index in range(len(ods["pulse_schedule.event"]))
    ]
    assert all("sha256=" in text and "cell=" in text for text in sources_)
    gas = next(text for text in sources_ if "valve_voltage_V" in text)
    assert "valve_voltage_V=90" in gas and "species=H2" in gas


def test_a_carried_forward_trigger_is_marked_inherited(filedb):
    ods = pulse_schedule(ODS(), 46591, data_root=filedb.root / "legacy/shotlog")
    assert "diagnostic:IF" in _events(ods)
    text = ods["pulse_schedule.ids_properties.provenance.node.0.sources"][0]
    assert "inherited=true" in text and "source_shot=46590" in text


def test_a_shot_the_shotlog_never_mentions_is_unavailable(filedb):
    with pytest.raises(FileNotFoundError):
        pulse_schedule(ODS(), 1, data_root=filedb.root / "legacy/shotlog")


def test_a_pre_card_shot_has_a_record_but_nothing_to_schedule(filedb):
    with pytest.raises(PulseScheduleUnavailableError):
        pulse_schedule(ODS(), 7344, data_root=filedb.root / "legacy/shotlog")


def test_unreadable_triggers_are_not_scheduled():
    record = {
        "shot": 1, "source": {"workbook": "w", "sha256": "0", "sheet": "s"},
        "effective_timing": [{"system": "gas", "identifier": "LFS", "raw": "300-303.5 490-",
                              "window_ms": None, "cell": "U5"}],
    }
    with pytest.raises(PulseScheduleUnavailableError):
        map_pulse_schedule(ODS(), record)


def test_shotlog_is_an_optional_corrective_stage_owning_pulse_schedule():
    assert OMASStage("shotlog")
    entry = sources.replication_for_stage("shotlog")
    assert entry.ids == ("pulse_schedule",)
    assert entry.optional and entry.produced_by == "corrective"


def _ingest_module():
    script = ROOT / "workflow/automatic_pipeline_2_corrective_data_update/ingest_external_diagnostics.py"
    spec = importlib.util.spec_from_file_location("ingest_external_diagnostics_shotlog", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_corrective_ingest_builds_products_and_records_the_rest(filedb):
    ingest = _ingest_module()
    summary = ingest.ingest(filedb.root, ["shotlog"])
    assert (summary["succeeded"], summary["unavailable"], summary["failed"]) == (2, 1, 0)
    product = filedb.omas_product("shotlog", shot=46590)
    assert product.name == "shotlog.json.gz" and product.exists()
    manifest = json.loads(filedb.omas_manifest("shotlog", shot=46590).read_text())
    assert manifest["measured"]["count"] >= 4
    assert manifest["provenance"]["record"] == "legacy/shotlog/46590/metadata/shotlog.json"
    assert len(manifest["provenance"]["record_sha256"]) == 64
    # A shot with nothing to schedule is not retried on every run...
    assert ingest.ingest(filedb.root, ["shotlog"])["skipped"] == 3
    # ...until its record changes (the card filled in later, a parser fix).
    record_file = filedb.root / "legacy/shotlog/46590/metadata/shotlog.json"
    record = json.loads(record_file.read_text())
    record["effective_timing"] = record["effective_timing"][:1]
    record_file.write_text(json.dumps(record))
    rerun = ingest.ingest(filedb.root, ["shotlog"])
    assert (rerun["succeeded"], rerun["skipped"]) == (1, 2)
