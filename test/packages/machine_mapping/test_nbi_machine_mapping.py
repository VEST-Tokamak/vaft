"""VEST NBI geometry as the `nbi` IDS.

Each test here pins one conversion where the obvious reading is wrong, because
these are the failures that would produce a plausible-looking but incorrect
beam model rather than an error.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os

import numpy as np
import pytest
from omas import ODS

from vaft.machine_mapping.nbi import load_nbi_daq, nbi, nbi_run_conditions

GROUP = "nbi.unit.0.beamlets_group.0"


@pytest.fixture
def ods():
    out = ODS()
    nbi(out)
    return out


# --------------------------------------------------------------------------
# Tangency radius and injection direction
# --------------------------------------------------------------------------


def test_tangency_radius_is_a_magnitude(ods):
    """NUBEAM signs srtcen; IMAS documents tangency_radius as a major radius."""
    assert ods[f"{GROUP}.tangency_radius"] == pytest.approx(0.22129)
    assert ods[f"{GROUP}.tangency_radius"] > 0


def test_the_injection_sense_is_kept_not_discarded(ods):
    """Taking the magnitude is only correct because the sense goes here.

    NUBEAM signs the tangency radius; IMAS stores a positive magnitude, so the
    sign must survive as the direction.  The port independently agrees: 2
    o'clock to 7 o'clock is clockwise from above, which is negative phi.  If
    placing the source at its port ever flips this, one fact has been misread.
    """
    assert ods[f"{GROUP}.direction"] == -1


# --------------------------------------------------------------------------
# Widths: mdescr gives half, IMAS wants full
# --------------------------------------------------------------------------


def test_source_widths_are_doubled_to_full_width(ods):
    # mdescr: half_width 0.06, half_height 0.21
    assert ods[f"{GROUP}.width_horizontal"] == pytest.approx(0.12)
    assert ods[f"{GROUP}.width_vertical"] == pytest.approx(0.42)


def test_aperture_widths_are_doubled_too(ods):
    # mdescr: ap half 0.094646 x 0.2317
    assert ods["nbi.unit.0.aperture.0.x1_width"] == pytest.approx(0.189292)
    assert ods["nbi.unit.0.aperture.0.x2_width"] == pytest.approx(0.4634)


# --------------------------------------------------------------------------
# Divergence: one Gaussian component, both axes
# --------------------------------------------------------------------------


def test_divergence_is_one_component_carrying_both_axes(ods):
    """IMAS components are populations with a particle fraction each. One
    component per axis would assert two populations of 100% of the beam."""
    written = {k for k in ods.flat() if "divergence_component" in k}
    indices = {k.split("divergence_component.")[1].split(".")[0] for k in written}
    assert indices == {"0"}

    assert ods[f"{GROUP}.divergence_component.0.horizontal"] == pytest.approx(
        math.radians(1.0)
    )
    assert ods[f"{GROUP}.divergence_component.0.vertical"] == pytest.approx(
        math.radians(1.0)
    )
    assert ods[f"{GROUP}.divergence_component.0.particles_fraction"] == 1.0


def test_angles_are_radians_not_degrees(ods):
    assert ods[f"{GROUP}.divergence_component.0.horizontal"] < 0.1
    assert ods[f"{GROUP}.position.phi"] < 2 * math.pi


def test_the_position_is_the_source_not_the_port(ods):
    """IMAS ``beamlets_group.position`` is the beamlet-group (source) centre.

    The port, 2MR at 300 deg, is where the beam line crosses the vessel; it was
    written as ``position.phi`` with no ``position.r`` at all (cold review
    machine-mapping F4).  The source lies upstream of it on the same line.
    """
    r = ods[f"{GROUP}.position.r"]
    phi = ods[f"{GROUP}.position.phi"]
    tangency = ods[f"{GROUP}.tangency_radius"]
    assert r == pytest.approx(math.hypot(2.625867, 0.22129))
    # Upstream of a clockwise beam is larger phi: 300 deg + 11.3 deg.
    assert math.degrees(phi) == pytest.approx(311.3, abs=0.1)

    # The line from the source along the injection sense must pass the machine
    # axis at the tangency radius and cross R = 0.8 m at the port.
    source = np.array([r * math.cos(phi), r * math.sin(phi)])
    # unit vector toward the tangency point: clockwise (direction -1) from above
    angle_to_tangency = phi + ods[f"{GROUP}.direction"] * math.atan2(2.625867, tangency)
    foot = tangency * np.array([math.cos(angle_to_tangency), math.sin(angle_to_tangency)])
    along = (foot - source) / np.linalg.norm(foot - source)
    assert np.linalg.norm(foot - source) == pytest.approx(2.625867)
    assert float(np.dot(along, foot)) == pytest.approx(0.0, abs=1e-9)
    crossing = foot - math.sqrt(0.8**2 - tangency**2) * along
    assert np.linalg.norm(crossing) == pytest.approx(0.8)
    assert math.degrees(math.atan2(crossing[1], crossing[0])) % 360.0 == pytest.approx(300.0)


def test_a_source_that_cannot_be_placed_is_reported_not_put_at_the_port(monkeypatch):
    import vaft.machine_mapping.nbi as module

    document = module.load_yaml(module.package_data_path("vest.yaml"))
    del document[0]["nbi"]["unit"][0]["source"]["port_radius"]
    monkeypatch.setattr(module, "load_yaml", lambda _path: document)
    out = ODS()
    report = nbi(out)
    assert not any(key.endswith(("position.phi", "position.r")) for key in out.flat())
    assert "position.r and position.phi" in " ".join(report["absent"])


# --------------------------------------------------------------------------
# What is deliberately absent
# --------------------------------------------------------------------------


def test_an_unfocused_beam_gets_no_focal_length(ods):
    """NUBEAM spells 'unfocused' as 1.2e11 m; writing that would be a
    hundred-million-kilometre focal length."""
    assert not any("focus" in key for key in ods.flat())


def test_the_static_mapping_carries_no_beam_energy_or_power(ods):
    """Those are per-case modelling inputs, not machine description."""
    keys = set(ods.flat())
    assert not any("energy" in k for k in keys)
    assert not any("power_launched" in k for k in keys)


def test_the_absences_are_reported_with_reasons():
    out = ODS()
    report = nbi(out)
    joined = " ".join(report["absent"])
    assert "unfocused" in joined
    assert "modelling inputs" in joined


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_provenance_says_this_is_not_as_built(ods):
    comment = ods["nbi.ids_properties.comment"]
    assert "NUBEAM" in comment
    assert "Not as-built" in comment
    assert "#265" in comment


def test_species_is_hydrogen(ods):
    assert ods["nbi.unit.0.species.label"] == "H"
    assert ods["nbi.unit.0.species.a"] == pytest.approx(1.0)
    assert ods["nbi.unit.0.species.z_n"] == pytest.approx(1.0)


def test_calling_twice_does_not_add_a_second_unit(ods):
    first = set(ods.flat())
    nbi(ods)
    assert set(ods.flat()) == first


# --------------------------------------------------------------------------
# Run conditions, kept separate from the machine description
# --------------------------------------------------------------------------


class _Native:
    runid = "TESTRUN"
    beam_conditions = {"energy_keV": 10.0, "power_W": 200000.0, "power_fractions": [1.0, 0.0, 0.0]}


def test_run_conditions_convert_kev_to_ev(ods):
    nbi_run_conditions(ods, _Native())
    assert ods["nbi.unit.0.energy.data"][0] == pytest.approx(10000.0)
    assert ods["nbi.unit.0.power_launched.data"][0] == pytest.approx(200000.0)


def test_power_fractions_are_full_half_third(ods):
    nbi_run_conditions(ods, _Native())
    fractions = ods["nbi.unit.0.beam_power_fraction.data"]
    assert len(fractions) == 3
    assert fractions[0][0] == pytest.approx(1.0)
    assert fractions[1][0] == pytest.approx(0.0)


def test_a_result_without_conditions_is_refused(ods):
    class Empty:
        beam_conditions = {}

    with pytest.raises(ValueError, match="beam conditions"):
        nbi_run_conditions(ods, Empty())


def test_the_written_ods_survives_a_save_load_round_trip(ods, tmp_path):
    from omas import load_omas_json, save_omas_json

    target = tmp_path / "nbi.json"
    save_omas_json(ods, str(target))
    assert set(load_omas_json(str(target)).flat().keys()) == set(ods.flat().keys())


@pytest.fixture
def scope_archive(tmp_path, monkeypatch):
    import vaft.machine_mapping.nbi as module

    shot = 43857
    source = tmp_path / "legacy" / "nbi" / str(shot) / "input" / "scope" / f"{shot}_ALL.csv"
    source.parent.mkdir(parents=True)
    time = (np.arange(50000) - 15000) * 4e-7
    with source.open("wb") as stream:
        stream.write(b"Model,MSO58\r\n\r\nTIME,CH1,CH2,CH3,CH4,CH5,CH8,,TIME,MATH4\r\n\r\n")
        for index, t in enumerate(time):
            if 0.0 <= t < 0.01:
                ch3 = "-1.#INF00e+00" if index == 16000 else ".3"
                power = "-1.#INF00e+00" if index == 16000 else "136"
                row = f"{t:.11g},.8,.2,{ch3},5,-1.2,.1,,{t:.11g},{power}\r\n"
            else:
                row = f"{t:.11g},0,0,0,0,0,.1,,{t:.11g},0\r\n"
            stream.write(row.encode())
    document = module.load_yaml(module.package_data_path("vest.yaml"))
    metadata = document[0]["nbi"]["scope_archive"]["shots"][shot]
    metadata["sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(module, "load_yaml", lambda _path: document)
    return tmp_path, shot, source


def test_scope_energy_and_nominal_clock_preserve_extraction_provenance(scope_archive, tmp_path):
    from omas import load_omas_json, save_omas_json

    root, shot, _ = scope_archive
    ods = ODS()
    scope = nbi(ods, shot, {"filedb_root": root})["scope"]
    np.testing.assert_allclose(ods["nbi.unit.0.energy.data"], 8000.0)
    assert ods["nbi.unit.0.energy.time"][0] == pytest.approx(0.3)
    assert ods["nbi.ids_properties.homogeneous_time"] == 0
    assert "nbi.unit.0.power_launched.data" not in ods.flat()
    assert np.nanmax(scope["extracted_electrical_power_W"]) == pytest.approx(136000)
    assert scope["beam_current_A"][16000] == pytest.approx(20)
    assert np.isnan(scope["suppression_current_A"][16000])
    provenance = json.loads(ods["nbi.code.parameters"])
    assert provenance["nonfinite_samples"] == {"CH3": 1, "MATH4": 1}
    assert provenance["measured_scope_to_daq_offset_s"] is None
    target = tmp_path / "nbi.json"
    save_omas_json(ods, str(target))
    restored = load_omas_json(str(target))
    assert json.loads(restored["nbi.code.parameters"]) == provenance
    np.testing.assert_array_equal(restored["nbi.unit.0.energy.time"], ods["nbi.unit.0.energy.time"])

    nbi(ods, shot, {"filedb_root": root, "time_reference": "archive"})
    assert ods["nbi.unit.0.energy.time"][0] == pytest.approx(0.0)
    assert len(ods["nbi.unit"]) == 1
    nbi(ods, 99999, {"filedb_root": root})
    assert "nbi.unit.0.energy.data" not in ods.flat()
    assert "nbi.code.parameters" not in ods.flat()


def test_scope_keeps_modeled_energy_separate(scope_archive):
    root, shot, _ = scope_archive
    ods = ODS()
    nbi(ods, shot, {"filedb_root": root})
    nbi_run_conditions(ods, _Native())
    assert "nbi.code.parameters" not in ods.flat()
    assert ods["nbi.unit.0.energy.data"][0] == pytest.approx(10000.0)


def test_scope_checks_original_hash_before_writing_to_ods(scope_archive):
    root, shot, source = scope_archive
    source.write_bytes(source.read_bytes() + b"\r\n")
    ods = ODS()
    with pytest.raises(ValueError, match="audited SHA-256"):
        nbi(ods, shot, {"filedb_root": root})
    assert not ods.flat()


def test_legacy_daq_requires_audited_shot_and_timebase(tmp_path):
    shot = 24560
    archive = tmp_path / "raw" / str(shot) / f"vest_{shot}_daq_raw.json.gz"
    archive.parent.mkdir(parents=True)
    slow = {"type": "slow", "t0": 0.0, "dt": 40e-6}
    beam_entrance = np.full(8000, 0.2)
    beam_entrance[7501:] += 0.3
    fields = {
        "105": {**slow, "data": [0.0, 2.0]},
        "138": {**slow, "data": [1.0, 1.2]},
        "139": {"type": "fast", "t0": 0.26, "dt": 4e-6, "data": [1.0, 1.2]},
        "142": {**slow, "data": beam_entrance.tolist()},
        "144": {**slow, "data": [2.0, 3.0]},
        "145": {**slow, "data": [0.0, 2.0]},
    }
    with gzip.open(archive, "wt", encoding="utf-8") as output:
        json.dump({"shot": shot, "fields": fields}, output)

    report = nbi(ODS(), shot, {"filedb_root": tmp_path})["legacy_daq"]
    assert report["provenance"]["scope_alignment"]["trigger_to_vest_ms"] == 299.96
    assert set(report["channels"]) == {105, 138, 142, 144}
    assert "timebase" in report["unavailable"][139]
    np.testing.assert_allclose(report["channels"][105]["calibrated"]["data"], [0.0, 0.002])
    np.testing.assert_allclose(report["channels"][138]["calibrated"]["data"], [10000, 12000])
    np.testing.assert_allclose(report["channels"][142]["calibrated"]["data"][-1], 30)
    np.testing.assert_allclose(
        report["channels"][144]["calibrated"]["data"], 10.0 ** (1.667 * np.array([2, 3]) - 11.46)
    )
    with pytest.raises(ValueError, match="no audited legacy"):
        load_nbi_daq(24563, filedb_root=tmp_path)
    assert "legacy_daq" not in nbi(ODS(), 24563, {"filedb_root": tmp_path})


@pytest.fixture
def daq_archive(tmp_path):
    path = tmp_path / "raw" / "24444" / "vest_24444_daq_raw.json.gz"
    path.parent.mkdir(parents=True)
    return path


def _write_daq(path, fields, shot=24444):
    payload = json.dumps({"shot": shot, "fields": fields}).encode()
    path.write_bytes(gzip.compress(payload, compresslevel=0))


def test_legacy_daq_refreshes_same_size_and_mtime(tmp_path, daq_archive):
    def write(shot, value):
        _write_daq(daq_archive, {"138": {"type": "slow", "data": [0, value]}}, shot)

    write(24444, 1)
    original = daq_archive.stat()
    first = load_nbi_daq(24444, filedb_root=tmp_path)
    np.testing.assert_array_equal(first["channels"][138]["raw_data"], [0, 1])

    for shot, value in [(24444, 2), (24560, 3), (24444, 4)]:
        write(shot, value)
        os.utime(daq_archive, ns=(original.st_atime_ns, original.st_mtime_ns))
        current = daq_archive.stat()
        assert (current.st_size, current.st_mtime_ns) == (original.st_size, original.st_mtime_ns)
        report = load_nbi_daq(24444, filedb_root=tmp_path)
        if shot == 24560:
            assert not report["channels"]
            assert 138 in report["unavailable"]
        else:
            np.testing.assert_array_equal(report["channels"][138]["raw_data"], [0, value])


def test_legacy_daq_one_snapshot_across_independent_fields(tmp_path, daq_archive, monkeypatch):
    _write_daq(daq_archive, {
        "138": {"type": "slow", "data": [1, 2]},
        "139": {"type": "slow", "data": ["bad", 3]},
        "140": {"t0": 0, "dt": 4e-6, "data": [4, 5]},
        "141": {"t0": 0, "dt": 40e-6, "data": [6, 7, 8]},
    })
    real_load = json.load
    parses = []

    def replace_after_parse(handle, *args, **kwargs):
        payload = real_load(handle, *args, **kwargs)
        if handle.name == str(daq_archive):
            parses.append(handle.name)
            # Close the exhausted stream before replacing the file so the
            # replace succeeds on Windows; the gzip context can close again.
            handle.close()
            replacement = daq_archive.with_suffix(".new")
            _write_daq(replacement, {"141": {"type": "slow", "data": [9, 0]}})
            replacement.replace(daq_archive)
        return payload

    monkeypatch.setattr(json, "load", replace_after_parse)
    report = load_nbi_daq(24444, filedb_root=tmp_path)
    assert len(parses) == 1
    assert set(report["channels"]) == {138, 141}
    np.testing.assert_array_equal(report["channels"][138]["raw_data"], [1, 2])
    np.testing.assert_array_equal(report["channels"][141]["raw_data"], [6, 7, 8])
    assert 139 in report["unavailable"]
    assert "timebase" in report["unavailable"][140]


def test_legacy_daq_broken_json_is_read_once(tmp_path, daq_archive, monkeypatch):
    daq_archive.write_bytes(gzip.compress(b"{"))
    real_open = gzip.open
    reads = []

    def count_reads(path, *args, **kwargs):
        if str(path) == str(daq_archive):
            reads.append(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(gzip, "open", count_reads)
    report = load_nbi_daq(24444, filedb_root=tmp_path)
    assert len(reads) == 1
    assert not report["channels"]
    assert set(report["unavailable"]) == {138, 139, 140, 141, 144}
