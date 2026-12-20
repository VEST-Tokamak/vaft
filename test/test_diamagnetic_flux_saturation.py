"""Diamagnetic-Rogowski acquisition-limit saturation.

The channel is a signed 16-bit ADC spanning +/-5 V, so it rails at exactly
``-5.0`` and at ``5 * 32767 / 32768`` -- two asymmetric limits, both of which
are hit on every packaged reference shot. The raw voltage is integrated three
times before it reaches ``magnetics.diamagnetic_flux``, so the samples must be
detected and reconstructed before the first integration, not after.
"""

import copy
import gzip
import json
from unittest.mock import patch

import numpy as np
import pytest

import vaft
import vaft.machine_mapping.magnetics as magnetics
from vaft.machine_mapping.utils import resolve_vest_diagnostic
from vaft.process.signal_processing import (
    SignalRepairError,
    detect_clipped_samples,
    repair_clipped_interval,
)

NEGATIVE_RAIL = -5.0
POSITIVE_RAIL = 5.0 * 32767 / 32768
RAILS = [NEGATIVE_RAIL, POSITIVE_RAIL]
RAIL_TOLERANCE = 3.0e-4

def _raw(shot):
    """The released raw dump of a packaged shot, resolved through the cache (#2331)."""
    return str(vaft.data.sample_file(shot, f"source/vest_{shot}_daq_raw.json.gz"))

# Measured directly from the packaged raw dumps at the exact rail values.
PACKAGED_SATURATION = {39915: 47, 41524: 108, 41672: 109}


# --------------------------------------------------------------------------
# The shared detection primitive
# --------------------------------------------------------------------------


def test_detection_unions_both_asymmetric_rails():
    values = np.array([0.0, NEGATIVE_RAIL, 1.0, POSITIVE_RAIL, -1.0])
    mask = detect_clipped_samples(values, clip_values=RAILS, tolerance=RAIL_TOLERANCE)
    np.testing.assert_array_equal(mask, [False, True, False, True, False])


def test_detection_is_a_no_op_on_an_unsaturated_trace():
    values = np.linspace(-4.5, 4.5, 101)
    mask = detect_clipped_samples(values, clip_values=RAILS, tolerance=RAIL_TOLERANCE)
    assert not mask.any()


def test_detection_accepts_a_scalar_limit():
    values = np.array([0.0, -5000.0, 10.0])
    mask = detect_clipped_samples(values, clip_values=-5000.0, tolerance=10.0)
    np.testing.assert_array_equal(mask, [False, True, False])


@pytest.mark.parametrize("bad", [[], np.nan])
def test_detection_rejects_unusable_limits(bad):
    with pytest.raises(SignalRepairError):
        detect_clipped_samples(np.zeros(4), clip_values=bad, tolerance=1.0)


def test_detection_rejects_a_non_positive_tolerance():
    with pytest.raises(SignalRepairError):
        detect_clipped_samples(np.zeros(4), clip_values=1.0, tolerance=0.0)


# --------------------------------------------------------------------------
# Repair with two interleaved rails
# --------------------------------------------------------------------------


def _interleaved_rail_waveform():
    """A hard oscillation that clips on both rails within a few samples."""
    time = np.linspace(0.0, 1.0, 401)
    truth = 9.0 * np.sin(2 * np.pi * 5.0 * time)
    clipped = np.clip(truth, NEGATIVE_RAIL, POSITIVE_RAIL)
    return time, truth, clipped


def test_repair_handles_both_rails_in_one_pass():
    time, truth, clipped = _interleaved_rail_waveform()
    repaired, mask = repair_clipped_interval(
        time,
        clipped,
        clip_value=RAILS,
        tolerance=RAIL_TOLERANCE,
        return_mask=True,
    )
    assert mask.sum() > 0
    assert (clipped[mask] > 0).any() and (clipped[mask] < 0).any()
    # Reconstruction must move the railed samples away from the limits, and
    # towards the truth rather than anywhere at all.
    assert np.abs(repaired[mask] - truth[mask]).max() < np.abs(clipped[mask] - truth[mask]).max()


def test_repair_preserves_every_unsaturated_sample_exactly():
    time, _, clipped = _interleaved_rail_waveform()
    repaired, mask = repair_clipped_interval(
        time, clipped, clip_value=RAILS, tolerance=RAIL_TOLERANCE, return_mask=True
    )
    np.testing.assert_array_equal(repaired[~mask], clipped[~mask])


def test_repair_returns_a_bare_array_without_return_mask():
    time, _, clipped = _interleaved_rail_waveform()
    repaired = repair_clipped_interval(
        time, clipped, clip_value=RAILS, tolerance=RAIL_TOLERANCE
    )
    assert isinstance(repaired, np.ndarray)


def test_scalar_clip_value_still_behaves_as_before():
    """The PF6 caller passes a scalar; multi-level support must not change it."""
    time = np.linspace(0.0, 1.0, 101)
    values = np.full(101, -1000.0)
    values[40:45] = -5000.0
    scalar = repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)
    sequence = repair_clipped_interval(time, values, clip_value=[-5000.0], tolerance=10.0)
    np.testing.assert_allclose(scalar, sequence)
    assert np.all(scalar[40:45] > -5000.0)


def test_clean_trace_returns_an_all_false_mask():
    time = np.linspace(0.0, 1.0, 51)
    values = np.zeros(51)
    repaired, mask = repair_clipped_interval(
        time, values, clip_value=RAILS, tolerance=RAIL_TOLERANCE, return_mask=True
    )
    assert not mask.any()
    np.testing.assert_array_equal(repaired, values)


# --------------------------------------------------------------------------
# Shot-era configuration moved into vest.yaml
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shot", "field"),
    [
        (1, None), (37504, None),          # no Rogowski yet; 246 is flux loop #15
        (37505, 4), (38569, 4),            # 257 does not exist before 38570
        (38570, 257), (38870, 257),
        (38871, 4), (38877, 257),          # a 2023 day with 257 not archived
        (40676, 4), (40736, 257), (41813, 4),
        (41814, None), (42668, None),      # 257 pinned: sensor/DAQ fault
        (42669, 257), (41672, 257),
    ],
)
def test_the_diamagnetic_channel_history_follows_the_raw_archive(shot, field):
    """VFIT's `246 / 4 / 257` selector, whose first branch read
    a flux loop, is replaced by the history the raw archive shows."""
    assert magnetics.diamagnetic_field_for_shot(shot) == field


@pytest.mark.parametrize(("shot", "reason"), [(30000, "no TF-circuit Rogowski"), (42000, "pinned at the ADC rail")])
def test_a_shot_without_a_usable_rogowski_says_why(shot, reason):
    with pytest.raises(magnetics.raw_db.RawSignalUnavailableError, match=reason):
        magnetics.vest_diamagnetic_flux_detailed(shot, 0.30, 0.36, raw_source="/nonexistent/raw.json.gz")


def test_yaml_carries_both_asymmetric_acquisition_rails():
    limits = resolve_vest_diagnostic(41672, "diamagnetic_flux")["processing"][
        "saturation_repair"
    ]
    assert sorted(limits["values"]) == pytest.approx([NEGATIVE_RAIL, POSITIVE_RAIL])
    assert limits["tolerance"] == pytest.approx(RAIL_TOLERANCE)


def test_yaml_preserves_the_tf_circuit_constants():
    processing = resolve_vest_diagnostic(41672, "diamagnetic_flux")["processing"]
    assert processing["tf_circuit"] == {
        "turns": 24,
        "inductance": pytest.approx(9.3e-4),
        "resistance": pytest.approx(0.0279),
        "capacitance": pytest.approx(120.0),
    }
    assert processing["rogowski_shunt"] == pytest.approx(8.12e-3)


# --------------------------------------------------------------------------
# Packaged reference shots
# --------------------------------------------------------------------------


def _flux(shot, *, repair: bool):
    """Map the packaged shot with saturation repair enabled or disabled."""
    config = magnetics._diamagnetic_config(shot)
    if not repair:
        config = copy.deepcopy(config)
        # An unreachable limit disables detection without touching the chain.
        config["processing"]["saturation_repair"] = {"values": [1e12], "tolerance": 1e-9}
    with patch.object(magnetics, "_diamagnetic_config", return_value=config):
        ods = {}
        magnetics.diamagnetic_flux_rogowski_coil_from_raw_database(
            ods, shot, raw_source=_raw(shot)
        )
    return np.asarray(ods["magnetics"]["diamagnetic_flux"][0]["data"], dtype=float)


@pytest.mark.parametrize("shot", sorted(PACKAGED_SATURATION))
def test_packaged_shots_saturate_on_both_rails(shot):
    report = magnetics.diamagnetic_saturation_report(shot, raw_source=_raw(shot))
    assert report["field"] == 257
    assert report["n_saturated"] == PACKAGED_SATURATION[shot]
    assert report["n_intervals"] > 1
    assert report["first_time"] < 0.2 < report["last_time"]


@pytest.mark.parametrize("shot", sorted(PACKAGED_SATURATION))
def test_packaged_saturation_falls_outside_the_plasma_window(shot):
    """The plasma window lies inside the shared 0.28-0.36 s range; the rails are
    hit near 0.113 s (TF bank) and after 0.77 s, outside it."""
    report = magnetics.diamagnetic_saturation_report(
        shot, raw_source=_raw(shot), plasma_start=0.28, plasma_end=0.36
    )
    assert report["n_saturated_in_window"] == 0


@pytest.mark.parametrize("shot", sorted(PACKAGED_SATURATION))
def test_repair_does_not_move_the_packaged_waveforms(shot):
    """Regression lock on the saturation repair's quantified effect.

    Because every saturated sample lies outside the plasma window, the
    reference subtraction and the two-point baseline removal cancel the
    clipping-induced offset exactly. Repair is therefore a no-op *here* --
    and a future change that starts moving these waveforms is a real finding,
    not a rounding difference.
    """
    original = _flux(shot, repair=False)
    corrected = _flux(shot, repair=True)
    assert np.abs(original).max() > 1e-4  # the waveform is not trivially zero
    np.testing.assert_allclose(corrected, original, atol=1e-12)


@pytest.mark.parametrize("shot", sorted(PACKAGED_SATURATION))
def test_method_name_records_the_saturation_outcome(shot):
    ods = {}
    magnetics.diamagnetic_flux_rogowski_coil_from_raw_database(
        ods, shot, raw_source=_raw(shot)
    )
    method_name = ods["magnetics"]["diamagnetic_flux"][0]["method_name"]
    assert "field 257" in method_name
    assert magnetics.DIAMAGNETIC_FLUX_SIGN_CONVENTION in method_name  # stored flux positive = paramagnetic
    assert f"{PACKAGED_SATURATION[shot]}/25000" in method_name
    assert "0 inside the plasma window" in method_name
    # The window the reconstruction was anchored to, and its source
    assert "plasma window 0.3" in method_name
    assert "from h_alpha_raw" in method_name
    assert "analysis-range fallback" not in method_name


# --------------------------------------------------------------------------
# Synthetic shots: the cases the packaged data does not exercise
# --------------------------------------------------------------------------


SYNTHETIC_SHOT = 41672
FIELD = 257
HALPHA_FIELD = 101
IP_FIELD = 109
N_SAMPLES = 25000
DT = 4e-5


def _packaged_fields(shot):
    with gzip.open(_raw(shot), "rt", encoding="utf-8") as handle:
        return json.load(handle)["fields"]


def _dump_with_diamagnetic(tmp_path, values):
    """A raw dump reusing a packaged shot, with field 257 replaced."""
    fields = _packaged_fields(SYNTHETIC_SHOT)
    fields[str(FIELD)] = {"data": np.asarray(values, dtype=float).tolist(), "type": "slow"}
    path = tmp_path / f"vest_{SYNTHETIC_SHOT}_daq_raw.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"shot": SYNTHETIC_SHOT, "fields": fields}, handle)
    return str(path)


def test_saturation_inside_the_plasma_window_warns_and_changes_the_flux(tmp_path):
    """Where the packaged shots are silent, the correction must be live."""
    clean = np.asarray(_packaged_fields(SYNTHETIC_SHOT)[str(FIELD)]["data"], dtype=float)
    time = np.arange(clean.size) * DT
    window = (time >= 0.32) & (time <= 0.33)
    railed = clean.copy()
    railed[window] = np.where(clean[window] >= 0.0, POSITIVE_RAIL, NEGATIVE_RAIL)
    source = _dump_with_diamagnetic(tmp_path, railed)

    report = magnetics.diamagnetic_saturation_report(
        SYNTHETIC_SHOT, raw_source=source, plasma_start=0.30, plasma_end=0.36
    )
    assert report["n_saturated_in_window"] > 100

    with pytest.warns(RuntimeWarning, match="inside the plasma window"):
        _, flux, detail = magnetics.vest_diamagnetic_flux_detailed(
            SYNTHETIC_SHOT, 0.30, 0.36, raw_source=source
        )
    assert detail["repaired"] is True
    _, baseline = magnetics.vest_diamagnetic_flux(
        SYNTHETIC_SHOT, 0.30, 0.36, raw_source=_raw(SYNTHETIC_SHOT)
    )
    assert np.abs(flux - baseline).max() > 1e-6


def test_saturation_running_to_the_end_of_the_record_is_not_extrapolated(tmp_path):
    clean = np.asarray(_packaged_fields(SYNTHETIC_SHOT)[str(FIELD)]["data"], dtype=float)
    railed = clean.copy()
    railed[-50:] = NEGATIVE_RAIL
    source = _dump_with_diamagnetic(tmp_path, railed)
    with pytest.raises(SignalRepairError, match="reaches the start or end"):
        magnetics.vest_diamagnetic_flux(SYNTHETIC_SHOT, 0.30, 0.36, raw_source=source)


def test_an_unsaturated_channel_reports_cleanly(tmp_path):
    source = _dump_with_diamagnetic(tmp_path, np.zeros(N_SAMPLES))
    report = magnetics.diamagnetic_saturation_report(SYNTHETIC_SHOT, raw_source=source)
    assert report["n_saturated"] == 0
    assert report["repaired"] is False
    assert report["reason"] == "no sample reached the acquisition limit"
    assert "no acquisition-limit saturation detected" in magnetics._diamagnetic_method_name(report)


# --------------------------------------------------------------------------
# The plasma window the mapper anchors to
# --------------------------------------------------------------------------


from _plasma_timing_fixtures import current, light, pickup_only  # noqa: E402

RAW_TIME = np.arange(N_SAMPLES) * DT


def _dump_with_fields(tmp_path, **fields_by_id):
    """A raw dump under the packaged shot number holding only the given slow fields."""
    fields = {}
    for field_id, values in fields_by_id.items():
        fields[str(field_id)] = {"data": np.asarray(values, dtype=float).tolist(), "type": "slow"}
    path = tmp_path / f"vest_{SYNTHETIC_SHOT}_daq_raw.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"shot": SYNTHETIC_SHOT, "fields": fields}, handle)
    return str(path)


def test_plasma_window_comes_from_the_raw_h_alpha_line(tmp_path):
    """The raw field is negative-going; the mapper negates it before the h_alpha rule."""
    source = _dump_with_fields(tmp_path, **{str(HALPHA_FIELD): -light(RAW_TIME)})
    ip_time, ip = RAW_TIME, current(RAW_TIME)

    choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, ip_time, ip, source)

    assert choice.source == "h_alpha_raw"
    assert not choice.fallback
    assert choice.start == pytest.approx(0.306, abs=3e-4)
    assert choice.end == pytest.approx(0.331, abs=5e-4)
    assert choice.evidence["h_alpha"]["start"] == pytest.approx(choice.start)
    assert 0.28 <= choice.start < choice.end <= 0.36


def test_plasma_window_falls_back_to_the_current_when_the_light_is_dark(tmp_path):
    source = _dump_with_fields(tmp_path, **{str(HALPHA_FIELD): -light(RAW_TIME, amplitude=0.0)})

    choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, RAW_TIME, current(RAW_TIME), source)

    assert choice.source == "ip"
    assert not choice.fallback
    assert choice.start == pytest.approx(0.3068, abs=1e-3)
    assert choice.evidence["h_alpha"] is not None and choice.evidence["ip"] is not None


def test_plasma_window_falls_back_to_the_range_and_says_so(tmp_path):
    source = _dump_with_fields(tmp_path, **{str(HALPHA_FIELD): -light(RAW_TIME, amplitude=0.0)})

    choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, RAW_TIME, pickup_only(RAW_TIME), source)

    assert choice.source == "analysis_range"
    assert choice.fallback
    assert (choice.start, choice.end) == (0.28, 0.36)
    assert choice.evidence["h_alpha"] is not None and choice.evidence["ip"] is not None
    report = magnetics.diamagnetic_saturation_report(SYNTHETIC_SHOT, raw_source=_raw(SYNTHETIC_SHOT))
    assert magnetics._diamagnetic_method_name(report, choice).endswith("; analysis-range fallback")


def test_a_missing_h_alpha_field_is_answered_by_the_current():
    with patch.object(magnetics, "_safe_vest_load", return_value=None):
        choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, RAW_TIME, current(RAW_TIME), None)
    assert choice.source == "ip"
    assert "h_alpha" not in choice.evidence


@pytest.mark.parametrize("shot, expected", [(39915, (0.3065, 0.3308)), (41524, (0.3146, 0.3364)), (41672, (0.3125, 0.3517))])
def test_the_raw_side_window_agrees_with_the_ods_side_timing(shot, expected):
    """detect_plasma_window on the raw dump and plasma_timing on the ODS are two
    readers of one policy; on the packaged shots they must land on the same window."""
    ip_time, ip = magnetics.vfit_plasma_current(shot, raw_source=_raw(shot))
    choice = magnetics.detect_plasma_window(shot, ip_time, ip, _raw(shot))
    assert choice.source == "h_alpha_raw"
    assert choice.start == pytest.approx(expected[0], abs=1e-3)
    assert choice.end == pytest.approx(expected[1], abs=1e-3)


def test_a_railed_raw_h_alpha_channel_is_refused_like_the_ods_side(tmp_path):
    """Review finding: the raw path applied none of the usability floors."""
    railed = -np.clip(light(RAW_TIME, amplitude=8.0), None, 5.0)  # rails at 5.0 on the search stretch
    source = _dump_with_fields(tmp_path, **{str(HALPHA_FIELD): railed})

    choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, RAW_TIME, current(RAW_TIME), source)

    assert choice.evidence["h_alpha_unusable"] == "not_railed"
    assert choice.source == "ip"


def test_a_current_record_outside_the_range_is_an_error_not_a_window():
    t = np.arange(0.10, 0.20, DT)
    with pytest.raises(ValueError, match="does not overlap"):
        magnetics.detect_plasma_window(SYNTHETIC_SHOT, t, current(t, onset=0.12, offset=0.18), None)


def test_the_range_fallback_is_clipped_to_the_current_record():
    t = np.arange(0.20, 0.34, DT)
    with patch.object(magnetics, "_safe_vest_load", return_value=None):
        choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, t, pickup_only(t), None)
    assert choice.fallback
    assert choice.end == pytest.approx(float(t[-1]))


def test_the_package_exports_the_window_detector():
    from vaft.machine_mapping import PlasmaWindowChoice, detect_plasma_window

    assert detect_plasma_window is magnetics.detect_plasma_window
    assert PlasmaWindowChoice is magnetics.PlasmaWindowChoice


def test_a_light_window_past_a_short_current_record_is_kept_and_flagged(tmp_path):
    """Corpus shots 39926/39961: the current record ended at 0.34 s while the light
    started at 0.342 s; clipping the window to the current record inverted it."""
    t_ip = np.arange(0.20, 0.34, DT)
    source = _dump_with_fields(tmp_path, **{str(HALPHA_FIELD): -light(RAW_TIME, onset=0.342, offset=0.352)})
    choice = magnetics.detect_plasma_window(SYNTHETIC_SHOT, t_ip, pickup_only(t_ip), source)

    assert choice.source == "h_alpha_raw" and not choice.fallback
    assert 0.342 <= choice.start < choice.end <= 0.36
    assert "ip_record_short" in choice.flags


def test_a_window_past_the_rogowski_record_is_said_in_the_provenance():
    """The mapper anchors its baseline at the record's end; the method_name says so."""
    from vaft.machine_mapping.magnetics import PlasmaWindowChoice, _diamagnetic_method_name

    report = magnetics.diamagnetic_saturation_report(SYNTHETIC_SHOT, raw_source=_raw(SYNTHETIC_SHOT))
    report = {**report, "window_clipped_to_record": True}
    choice = PlasmaWindowChoice(0.3423, 0.3523, "h_alpha_raw", ("ip_record_short", "ip_before_halpha"), {})
    text = _diamagnetic_method_name(report, choice)
    assert "0.3423-0.3523 s from h_alpha_raw (ip_record_short, ip_before_halpha)" in text
    assert text.endswith("; window clipped to the Rogowski record")
    _, flux, detailed = magnetics.vest_diamagnetic_flux_detailed(
        SYNTHETIC_SHOT, 0.99, 1.05, raw_source=_raw(SYNTHETIC_SHOT)      # the record ends at 1.0 s
    )
    assert detailed["window_clipped_to_record"] is True
    _, _, inside = magnetics.vest_diamagnetic_flux_detailed(SYNTHETIC_SHOT, 0.30, 0.36, raw_source=_raw(SYNTHETIC_SHOT))
    assert inside["window_clipped_to_record"] is False


# --------------------------------------------------------------------------
# A diamagnetic loop that carries nothing costs only itself
# --------------------------------------------------------------------------


def _dump_without_diamagnetic(tmp_path):
    fields = _packaged_fields(SYNTHETIC_SHOT)
    del fields[str(FIELD)]
    path = tmp_path / f"vest_{SYNTHETIC_SHOT}_daq_raw.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"shot": SYNTHETIC_SHOT, "fields": fields}, handle)
    return str(path)


@pytest.mark.parametrize("case", ["pinned", "absent"])
def test_an_unusable_diamagnetic_loop_leaves_the_rest_of_magnetics(tmp_path, case):
    """1,277 production shots lost their probes, flux loops and Ip because the
    diamagnetic channel sat at the rail for the whole record. The loop
    is left out, with the reason; nothing else is."""
    from omas import ODS

    if case == "pinned":
        source = _dump_with_diamagnetic(tmp_path, np.full(N_SAMPLES, NEGATIVE_RAIL))
    else:
        source = _dump_without_diamagnetic(tmp_path)
    ods = ODS(consistency_check=False)
    magnetics.vfit_magnetics_static(ods, SYNTHETIC_SHOT)

    with pytest.warns(RuntimeWarning, match="diamagnetic flux left out"):
        left_out = magnetics.vfit_magnetics_dynamic(
            ods, SYNTHETIC_SHOT, 0.26, 0.36, 4e-5, raw_source=source
        )

    assert set(left_out) == {"diamagnetic_flux"}
    assert ("saturated" if case == "pinned" else "257") in left_out["diamagnetic_flux"]
    assert "magnetics.diamagnetic_flux" not in ods
    assert np.all(np.isfinite(np.asarray(ods["magnetics.ip.0.data"], dtype=float)))
    assert len(ods["magnetics.flux_loop.0.flux.data"]) > 0
    probes_with_data = sum(
        len(ods[f"magnetics.b_field_pol_probe.{i}.field.data"]) > 0
        for i in range(len(ods["magnetics.b_field_pol_probe"]))
    )
    assert probes_with_data > 50  # field 179 is simply not archived on this shot


def test_a_usable_diamagnetic_loop_leaves_nothing_out():
    from omas import ODS

    ods = ODS(consistency_check=False)
    magnetics.vfit_magnetics_static(ods, SYNTHETIC_SHOT)
    left_out = magnetics.vfit_magnetics_dynamic(
        ods, SYNTHETIC_SHOT, 0.26, 0.36, 4e-5, raw_source=_raw(SYNTHETIC_SHOT)
    )
    assert left_out == {}
    assert "magnetics.diamagnetic_flux.0.data" in ods


def test_the_diagnostics_product_marks_magnetics_partial_with_the_reason(tmp_path):
    from vaft.omas.vest_upstream import (
        build_diagnostics_ods,
        build_static_ods,
        machine_era_for_shot,
        write_stage_product,
    )

    source = _dump_with_diamagnetic(tmp_path, np.full(N_SAMPLES, NEGATIVE_RAIL))
    static, static_manifest = build_static_ods(machine_era_for_shot(SYNTHETIC_SHOT).name)
    static_path = tmp_path / "static.json.gz"
    write_stage_product(static, static_manifest, output=static_path, metadata=tmp_path / "static.json")

    ods, manifest = build_diagnostics_ods(
        shot=SYNTHETIC_SHOT, raw_source=source, static_ods=static_path,
        tstart=0.26, tend=0.36, dt=4e-5,
    )

    status = manifest["channel_status"]["magnetics"]
    assert status["status"] == "partial"
    assert "saturated" in status["signals_left_out"]["diamagnetic_flux"]
    assert "magnetics:diamagnetic_flux" in manifest["quality_summary"]["missing"]
    assert "magnetics.ip.0.data" in ods
    assert "magnetics.diamagnetic_flux" not in ods
