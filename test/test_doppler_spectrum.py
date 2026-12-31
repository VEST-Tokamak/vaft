"""Verify shared IDS/CES discovery and calibrated spectrum layout."""

from dataclasses import replace
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
from omas import ODS, omas_rcparams
import pytest

from vaft.database.filedb import FileDB
from vaft import machine_mapping
from vaft.machine_mapping import charge_exchange
from vaft.machine_mapping.charge_exchange import (
    DopplerCalibration,
    map_doppler_spectrum,
    read_doppler_raw,
)
from vaft.ods_access import path_value, set_path


@pytest.fixture
def archive(tmp_path, monkeypatch):
    db = FileDB(tmp_path)
    content = b"test SIF"
    digest = sha256(content).hexdigest()
    ids = db.legacy("spectroscopy", 36492) / "acquisition" / digest
    ids.mkdir(parents=True)
    (ids / "36492.sif").write_bytes(content)
    (ids / "provenance.json").write_text(
        json.dumps({"shot": 36492, "file": "36492.sif", "sha256": digest}), encoding="utf-8"
    )
    ces = db.legacy("ces", 47514)
    ces.mkdir(parents=True)
    for name in ("47514.sif", "47514_ec.sif"):
        (ces / name).write_bytes(content)

    samples = np.array([[[8, 5, 2], [6, 9, 12]], [[12, 9, 6], [9, 12, 15]]], dtype=np.float32)

    def decode(path):
        return samples.copy(), {
            "DataType": b"Electrons" if path.stem.endswith("_ec") else b"Counts",
            "FrameAxis": b"Pixel number",
            "ExposureTime": 0.002,
            "NumberOfSubImages": 1,
            "timestamp_of_0": 0,
            "timestamp_of_1": 2200,
        }

    monkeypatch.setitem(sys.modules, "sif_parser", SimpleNamespace(np_open=decode))
    return db, ids, samples


def test_machine_mapping_exports_use_charge_exchange():
    assert machine_mapping.read_doppler_raw is read_doppler_raw
    assert machine_mapping.map_doppler_spectrum is map_doppler_spectrum
    assert machine_mapping.DopplerCalibration is DopplerCalibration


def test_legacy_layouts_and_ces_representation(archive):
    db, ids, samples = archive
    ids_raw = read_doppler_raw(36492, diagnostic="ids", filedb=db)
    ces_raw = read_doppler_raw(47514, diagnostic="ces", filedb=db)
    ces_electrons = read_doppler_raw(47514, diagnostic="ces", filedb=db, source="47514_ec.sif")
    assert ids_raw.path == ids / "36492.sif"
    assert ids_raw.sha256 == ids.name
    assert ces_raw.path.name == "47514.sif"
    assert ces_raw.signal_unit == ids_raw.signal_unit == "Counts"
    assert ces_electrons.signal_unit == "Electrons"
    for result in (ids_raw, ces_raw, ces_electrons):
        np.testing.assert_array_equal(result.samples, samples)
        np.testing.assert_array_equal(result.detector_rows, [1, 2])
        np.testing.assert_array_equal(result.pixels, [1, 2, 3])
        np.testing.assert_allclose(result.camera_time_s, [0, 0.0022])
        assert result.exposure_s == 0.002



def test_missing_timestamps_leave_camera_clock_unknown(archive, monkeypatch):
    db, _, samples = archive
    monkeypatch.setitem(
        sys.modules, "sif_parser",
        SimpleNamespace(np_open=lambda _: (samples, {
            "DataType": b"Counts", "ExposureTime": 0.002, "CycleTime": 0.0022,
            "timestamp_of_0": 0,
        })),
    )
    acquisition = read_doppler_raw(47514, diagnostic="ces", filedb=db)
    assert acquisition.camera_time_s is None
    assert acquisition.sif_header["CycleTime"] == 0.0022



def test_asc_preserves_explicit_order_and_unconfirmed_metadata(tmp_path):
    a = tmp_path / "later.asc"
    b = tmp_path / "earlier.asc"
    a.write_text("1 12 13\n2 22 23\n", encoding="ascii")
    b.write_text("1 15 16\n2 25 26\n", encoding="ascii")
    data = read_doppler_raw(diagnostic="ids", files=[a, b])
    np.testing.assert_array_equal(data.samples, [[[12, 22], [13, 23]], [[15, 25], [16, 26]]])
    assert [path for path, _ in data.source_files] == [a, b]
    assert data.camera_time_s is data.signal_unit is data.exposure_s is data.shot is None


def test_one_reader_accepts_direct_sif_and_rejects_mixed_inputs(archive):
    db, ids, samples = archive
    sif = ids / "36492.sif"
    direct = read_doppler_raw(diagnostic="ids", files=sif)
    assert direct.shot is None
    np.testing.assert_array_equal(direct.samples, samples)
    with pytest.raises(ValueError, match="either explicit files or FileDB options"):
        read_doppler_raw(36492, diagnostic="ids", files=sif, filedb=db)
    with pytest.raises(ValueError, match="one SIF or an ordered series"):
        read_doppler_raw(diagnostic="ids", files=[sif, sif.with_suffix(".asc")])


def test_ids_digest_and_ambiguous_acquisitions(archive):
    db, ids, _ = archive
    other = ids.parent / ("0" * 64)
    other.mkdir()
    (other / "provenance.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Multiple IDS acquisitions"):
        read_doppler_raw(36492, diagnostic="ids", filedb=db)
    read_doppler_raw(36492, diagnostic="ids", filedb=db, source=ids.name)
    (ids / "36492.sif").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_doppler_raw(36492, diagnostic="ids", filedb=db, source=ids.name)


@pytest.mark.parametrize(
    ("template", "key"),
    [
        ('{{"shot": 1, "shot": 36492, "file": "36492.sif", "sha256": "{d}"}}', "shot"),
        ('{{"shot": 36492, "file": "other.sif", "file": "36492.sif", "sha256": "{d}"}}', "file"),
        ('{{"shot": 36492, "file": "36492.sif", "sha256": "{z}", "sha256": "{d}"}}', "sha256"),
        ('{{"shot": 36492, "shot": 36492, "file": "36492.sif", "sha256": "{d}"}}', "shot"),
        ('{{"shot": 36492, "\\u0066ile": "x.sif", "file": "36492.sif", "sha256": "{d}"}}', "file"),
        ('{{"shot": 36492, "file": "36492.sif", "sha256": "{d}", "meta": {{"a": 1, "a": 2}}}}', "a"),
        ('{{"shot": 36492, "file": "36492.sif", "sha256": "{d}", "x": [{{"b": [{{"c": 1, "c": 1}}]}}]}}', "c"),
    ],
    ids=["shot", "file", "sha256", "equal", "escaped", "nested", "deep-in-array"],
)
def test_ids_manifest_duplicate_keys_rejected_before_sif_access(archive, monkeypatch, template, key):
    db, ids, _ = archive
    text = template.format(d=ids.name, z="0" * 64)
    (ids / "provenance.json").write_text(text, encoding="utf-8")
    calls = []
    monkeypatch.setattr(charge_exchange, "_read_sif", lambda *a, **k: calls.append(a))
    monkeypatch.setitem(sys.modules, "sif_parser", SimpleNamespace(np_open=lambda p: calls.append(p)))
    with pytest.raises(ValueError, match=f"duplicate.*'{key}'"):
        read_doppler_raw(36492, diagnostic="ids", filedb=db)
    assert calls == []


def test_ids_manifest_same_key_in_separate_objects_and_syntax_error(archive, monkeypatch):
    db, ids, samples = archive
    manifest = ids / "provenance.json"
    manifest.write_text(
        json.dumps({
            "shot": 36492, "file": "36492.sif", "sha256": ids.name,
            "a": {"file": "x", "shot": 1}, "b": [{"file": "y"}, {"file": "z"}],
        }),
        encoding="utf-8",
    )
    raw = read_doppler_raw(36492, diagnostic="ids", filedb=db)
    assert raw.sha256 == ids.name
    np.testing.assert_array_equal(raw.samples, samples)
    manifest.write_text('{"shot": 36492, "file": ', encoding="utf-8")
    calls = []
    monkeypatch.setattr(charge_exchange, "_read_sif", lambda *a, **k: calls.append(a))
    with pytest.raises(json.JSONDecodeError):
        read_doppler_raw(36492, diagnostic="ids", filedb=db)
    assert calls == []


@pytest.mark.parametrize(
    ("read", "relative"),
    [
        (lambda db, ids: read_doppler_raw(36492, diagnostic="ids", filedb=db), "ids"),
        (lambda db, ids: read_doppler_raw(47514, diagnostic="ces", filedb=db), "ces"),
        (lambda db, ids: read_doppler_raw(diagnostic="ids", files=ids / "36492.sif"), "ids"),
    ],
    ids=["ids-filedb", "ces-filedb", "explicit-file"],
)
def test_sif_changed_between_hash_and_decode_is_rejected(archive, monkeypatch, read, relative):
    db, ids, _ = archive
    decode = sys.modules["sif_parser"].np_open
    decoded = []

    def mutate_then_decode(path):
        path.write_bytes(b"replaced SIF")
        decoded.append(path)
        return decode(path)

    monkeypatch.setitem(sys.modules, "sif_parser", SimpleNamespace(np_open=mutate_then_decode))
    with pytest.raises(ValueError, match="(?i)source changed|SHA-256 mismatch"):
        read(db, ids)
    assert len(decoded) == 1
    assert decoded[0].name == ("36492.sif" if relative == "ids" else "47514.sif")


@pytest.fixture
def calibration():
    return DopplerCalibration(
        signal_unit="Counts",
        wavelength_m=np.array([[466, 465, 464], [650, 651, 652]]) * 1e-9,
        discharge_time_s=[0.300, 0.3022],
        bias=[[2], [3]],
        photoelectrons_per_sample_unit=[[0.5], [2.0]],
        calibration_reference="urn:vest:test:spectral-calibration",
        timing_reference="urn:vest:test:trigger-log",
    )


@pytest.mark.parametrize("diagnostic,shot", [("ids", 36492), ("ces", 47514)])
def test_mapping_uses_strict_omas_and_preserves_axis_order(archive, calibration, diagnostic, shot):
    db, _, _ = archive
    raw = read_doppler_raw(shot, diagnostic=diagnostic, filedb=db)
    ods = ODS()
    map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))
    first = "charge_exchange.channel.0.spectrum.0"
    second = "charge_exchange.channel.1.spectrum.0"
    np.testing.assert_allclose(ods[first + ".wavelengths"], np.array([464, 465, 466]) * 1e-9)
    np.testing.assert_allclose(ods[first + ".intensity_spectrum.time"], [0.300, 0.3022])
    np.testing.assert_allclose(ods[first + ".intensity_spectrum.data"], [[0, 1000], [750, 1750], [1500, 2500]])
    np.testing.assert_allclose(ods[second + ".intensity_spectrum.data"], [[3000, 6000], [6000, 9000], [9000, 12000]])
    assert ods[first + ".exposure_time"] == 0.002
    assert ods["charge_exchange.ids_properties.homogeneous_time"] == 0
    provenance = "charge_exchange.ids_properties.provenance.node.0"
    assert ods[provenance + ".path"] == "channel(1)/spectrum(1)"
    assert ods[provenance + ".sources"][0].endswith(raw.sha256)
    with pytest.raises(ValueError, match="already populated"):
        map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))


@pytest.mark.parametrize("diagnostic", ["ids", "ces"])
@pytest.mark.parametrize("container", [ODS, dict])
@pytest.mark.parametrize("shot,pulse", [(36492, 47514), (None, 36492)])
def test_mapping_rejects_conflicting_or_unknown_shot_without_mutation(
    archive, calibration, diagnostic, container, shot, pulse
):
    raw = read_doppler_raw(shot, diagnostic=diagnostic, files=archive[1] / "36492.sif")
    ods = container()
    set_path(ods, "dataset_description.data_entry.pulse", pulse)
    if isinstance(ods, ODS):
        paths = ods.paths(include_structures=True)

    message = "acquisition shot" if shot is None else "36492.*pulse.*47514"
    with pytest.raises(ValueError, match=message):
        map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))

    if isinstance(ods, ODS):
        assert ods.paths(include_structures=True) == paths
        assert ods["dataset_description.data_entry.pulse"] == pulse
    else:
        assert ods == {"dataset_description": {"data_entry": {"pulse": pulse}}}


@pytest.mark.parametrize("diagnostic", ["ids", "ces"])
@pytest.mark.parametrize("container", [ODS, dict])
@pytest.mark.parametrize("pulse", [36492, None])
def test_mapping_preserves_matching_or_absent_pulse(archive, calibration, diagnostic, container, pulse):
    raw = read_doppler_raw(36492, diagnostic=diagnostic, files=archive[1] / "36492.sif")
    ods = container()
    if pulse is not None:
        set_path(ods, "dataset_description.data_entry.pulse", pulse)

    map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))

    assert path_value(ods, "charge_exchange.channel.0.spectrum.0.exposure_time") == raw.exposure_s
    if pulse is None:
        assert "dataset_description" not in ods
    else:
        assert path_value(ods, "dataset_description.data_entry.pulse") == pulse


@pytest.mark.parametrize("creation", [True, False])
@pytest.mark.parametrize("channels,index", [((0, 2), 0), ((1, 0), 0), ((0, 1), 2)])
def test_mapping_index_failure_leaves_empty_ods_retryable(
    archive, calibration, channels, index, creation, monkeypatch
):
    monkeypatch.setitem(omas_rcparams, "dynamic_path_creation", creation)
    raw = read_doppler_raw(36492, diagnostic="ids", filedb=archive[0])
    ods = ODS()
    with pytest.raises(IndexError):
        map_doppler_spectrum(ods, raw, calibration, channels=channels, spectrum_index=index)
    assert len(ods) == 0

    map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))
    assert len(ods["charge_exchange.channel"]) == 2
    assert len(ods["charge_exchange.ids_properties.provenance.node"]) == 2


def test_mapping_allows_gaps_with_dynamic_array_structures(archive, calibration, monkeypatch):
    monkeypatch.setitem(omas_rcparams, "dynamic_path_creation", "dynamic_array_structures")
    raw = read_doppler_raw(36492, diagnostic="ids", filedb=archive[0])
    ods = ODS()
    map_doppler_spectrum(ods, raw, calibration, channels=(0, 2), spectrum_index=2)
    for channel in (0, 2):
        assert ods[f"charge_exchange.channel.{channel}.spectrum.2.exposure_time"] == raw.exposure_s


@pytest.mark.parametrize("later_channel", [2, 4])
def test_mapping_preserves_existing_ods_and_retries_in_row_order(archive, calibration, later_channel):
    raw = read_doppler_raw(36492, diagnostic="ids", filedb=archive[0])
    ods = ODS()
    ods["charge_exchange.ids_properties.homogeneous_time"] = 1
    ods["charge_exchange.time"] = calibration.discharge_time_s
    map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))
    ods["charge_exchange.channel.2.name"] = "no spectra yet"
    paths = ods.paths(include_structures=True)
    before = {key: np.copy(value) for key, value in ods.flat().items()}

    # Channel 0 can append spectrum 1. The next row skips a spectrum or a channel.
    with pytest.raises(IndexError):
        map_doppler_spectrum(ods, raw, calibration, channels=(0, later_channel), spectrum_index=1)
    assert ods.paths(include_structures=True) == paths
    for key, value in before.items():
        np.testing.assert_array_equal(ods[key], value)

    map_doppler_spectrum(ods, raw, calibration, channels=(1, 0), spectrum_index=1)
    for key, value in before.items():
        np.testing.assert_array_equal(ods[key], value)
    for row, channel in enumerate((1, 0)):
        np.testing.assert_array_equal(
            ods[f"charge_exchange.channel.{channel}.spectrum.1.intensity_spectrum.data"],
            ods[f"charge_exchange.channel.{row}.spectrum.0.intensity_spectrum.data"],
        )
        item = f"charge_exchange.ids_properties.provenance.node.{2 + row}"
        assert ods[item + ".path"] == f"channel({channel + 1})/spectrum(2)"


def test_mapping_sparse_dict_owns_times_and_sources_per_row(archive, calibration):
    raw = read_doppler_raw(36492, diagnostic="ids", filedb=archive[0])
    times = np.asarray(calibration.discharge_time_s)
    ods = {}
    map_doppler_spectrum(
        ods, raw, replace(calibration, discharge_time_s=times), channels=(2, 0), spectrum_index=2
    )
    channels = ods["charge_exchange"]["channel"]
    first = channels[2]["spectrum"][2]["intensity_spectrum"]
    second = channels[0]["spectrum"][2]["intensity_spectrum"]
    times[0] = -1
    np.testing.assert_array_equal(first["time"], calibration.discharge_time_s)
    first["time"][1] = -2
    np.testing.assert_array_equal(second["time"], calibration.discharge_time_s)
    nodes = ods["charge_exchange"]["ids_properties"]["provenance"]["node"]
    nodes[0]["sources"].clear()
    assert nodes[1]["sources"][0].endswith(raw.sha256)


def test_mapping_rejects_wrong_signal_units_and_discharge_clock(archive, calibration):
    db, _, _ = archive
    raw = read_doppler_raw(47514, diagnostic="ces", filedb=db, source="47514_ec.sif")
    ods = {}
    with pytest.raises(ValueError, match="saved detector signal unit"):
        map_doppler_spectrum(ods, raw, calibration, channels=(0, 1))
    assert ods == {}

    electron_calibration = replace(
        calibration, signal_unit="Electrons", bias=0.0, photoelectrons_per_sample_unit=1.0
    )
    ods = ODS()
    ods["charge_exchange.ids_properties.homogeneous_time"] = 1
    ods["charge_exchange.time"] = [0.0, 0.0022]
    with pytest.raises(ValueError, match="existing homogeneous"):
        map_doppler_spectrum(ods, raw, electron_calibration, channels=(0, 1))

    ods["charge_exchange.time"] = electron_calibration.discharge_time_s
    map_doppler_spectrum(ods, raw, electron_calibration, channels=(0, 1))
    np.testing.assert_allclose(
        ods["charge_exchange.channel.0.spectrum.0.intensity_spectrum.data"],
        raw.samples[:, 0, ::-1].T / raw.exposure_s,
    )
