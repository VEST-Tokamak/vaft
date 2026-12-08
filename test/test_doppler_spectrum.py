"""Verify shared IDS/CES discovery and calibrated spectrum layout."""

from dataclasses import replace
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
from omas import ODS
import pytest

from vaft.database.filedb import FileDB
from vaft import machine_mapping
from vaft.machine_mapping.charge_exchange import (
    DopplerCalibration,
    map_doppler_spectrum,
    read_doppler_raw,
)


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
