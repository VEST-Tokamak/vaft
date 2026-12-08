"""PF-current shot-era gains and PF6 saturation repair."""

import gzip
import json

import numpy as np
import pytest

from vaft.machine_mapping.pf_active import _coil_gain_by_index, vfit_pf
from vaft.process.signal_processing import SignalRepairError, repair_clipped_interval

# `coil_gains` keys are 0-based hardware coil indices: 0 = PF1 ... 9 = PF10.
PF1_INDEX = 0
PF2_INDEX = 1
PF5_INDEX = 4
PF6_INDEX = 5


def _write_raw_dump(path, shot, fields):
    payload = {
        "shot": shot,
        "fields": {
            str(field): {
                "data": values.tolist() if hasattr(values, "tolist") else values,
                "type": "slow",
            }
            for field, values in fields.items()
        },
    }
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)


# --------------------------------------------------------------------------
# Shot-era gain boundaries
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shot", "expected"),
    [
        (45895, -5.0e4),
        (45896, -1.0e4),
        (45964, -1.0e4),
    ],
)
def test_pf1_gain_boundary_45896_is_preserved(shot, expected):
    """PF1's gain changes at 45896, not at the donor's 45965: the field-59
    raw scale moved fivefold across the 2025-06-17 -> 06-23 access while the
    flux loops did not."""
    assert _coil_gain_by_index(shot)[PF1_INDEX] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("shot", "expected"),
    [
        (38109, 1.0e4),
        (38110, -1.0e4),
        (48371, -1.0e4),
        (48372, -5.0e3),
        (48861, -5.0e3),
        (48862, -1.0e4),
        (48866, 1.0e4),
        (48916, 1.0e4),
        (48917, -1.0e4),
        (49076, -1.0e4),
        (49077, -1.0e3),
        (49261, -1.0e3),
    ],
)
def test_pf5_gain_history_including_the_new_48372_boundary(shot, expected):
    assert _coil_gain_by_index(shot)[PF5_INDEX] == pytest.approx(expected)


@pytest.mark.parametrize("shot", [45964, 45965, 48371, 48372, 48862, 48866, 48917, 49077])
def test_unrelated_coil_gains_are_unchanged_across_the_new_boundary(shot):
    gains = _coil_gain_by_index(shot)
    assert gains[PF2_INDEX] == pytest.approx(1.0e3)
    assert gains[PF6_INDEX] == pytest.approx(-1.0e3)


# --------------------------------------------------------------------------
# Generic clipped-interval repair primitive
# --------------------------------------------------------------------------


def _time(n: int) -> np.ndarray:
    return np.arange(n, dtype=float) * 4e-5


def test_unclipped_waveform_is_returned_unchanged():
    time = _time(200)
    values = np.sin(np.linspace(0.0, 6.0, time.size)) * 100.0
    repaired = repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)
    np.testing.assert_array_equal(repaired, values)


def test_interior_clip_is_reconstructed_and_other_samples_preserved():
    time = _time(400)
    truth = -4000.0 + 2000.0 * np.sin(np.linspace(0.0, 3.0, time.size))
    clipped = np.maximum(truth, -5000.0)
    # Force an unambiguous saturated plateau in the interior.
    clipped[150:200] = -5000.0

    repaired = repair_clipped_interval(time, clipped, clip_value=-5000.0, tolerance=10.0)

    untouched = np.ones(time.size, dtype=bool)
    untouched[150:200] = False
    np.testing.assert_array_equal(repaired[untouched], clipped[untouched])
    # The reconstruction must actually leave the clip level, not echo it.
    assert np.all(repaired[150:200] < -5000.0 + 1e-9) or np.any(repaired[150:200] != -5000.0)
    assert not np.allclose(repaired[150:200], -5000.0)


def test_smooth_signal_reconstruction_is_close_to_the_underlying_truth():
    time = _time(500)
    truth = -3000.0 - 2500.0 * np.sin(np.linspace(0.0, np.pi, time.size))
    clipped = np.maximum(truth, -5000.0)
    saturated = np.abs(clipped - (-5000.0)) < 10.0
    assert saturated.any()

    repaired = repair_clipped_interval(time, clipped, clip_value=-5000.0, tolerance=10.0)

    # A cubic spline through a smooth sinusoid's shoulders recovers the
    # clipped arc to within a few percent of its depth.
    assert np.max(np.abs(repaired[saturated] - truth[saturated])) < 0.05 * 2500.0


def test_fully_saturated_waveform_raises_instead_of_fabricating():
    time = _time(100)
    values = np.full(time.size, -5000.0)
    with pytest.raises(SignalRepairError, match="no unsaturated support"):
        repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)


def test_insufficient_support_raises():
    time = _time(100)
    values = np.full(time.size, -5000.0)
    values[10] = -100.0
    values[20] = -120.0
    with pytest.raises(SignalRepairError, match="at least"):
        repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)


@pytest.mark.parametrize("edge", ["start", "end"])
def test_saturation_touching_a_boundary_raises_rather_than_extrapolating(edge):
    time = _time(200)
    values = -1000.0 + np.linspace(0.0, 500.0, time.size)
    if edge == "start":
        values[:30] = -5000.0
    else:
        values[-30:] = -5000.0
    with pytest.raises(SignalRepairError, match="start or end"):
        repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_raises(bad):
    time = _time(200)
    values = -1000.0 + np.linspace(0.0, 500.0, time.size)
    values[100:130] = -5000.0
    values[5] = bad
    with pytest.raises(SignalRepairError, match="non-finite"):
        repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)


def test_tolerance_band_defines_saturation():
    """Samples just outside the +/-10 A band are measurements, not clipping."""
    time = _time(200)
    values = -1000.0 + np.linspace(0.0, 500.0, time.size)
    values[100:130] = -4985.0  # 15 A away from the limit -> not saturated
    repaired = repair_clipped_interval(time, values, clip_value=-5000.0, tolerance=10.0)
    np.testing.assert_array_equal(repaired, values)


# --------------------------------------------------------------------------
# PF6 wiring
# --------------------------------------------------------------------------


def test_every_acquired_coil_keeps_a_measured_waveform(tmp_path):
    """No acquired coil may be zero-filled, and an empty channel is not
    the same defect: a discharge that left a circuit cold is entitled to a
    zero, and the EFIT coilset reads exactly that to weight the coil out.

    This is also different from VFIT's solver-side PF2 residual exclusion,
    which belongs in the inversion layer and must never reach the canonical
    mapping.
    """
    shot = 45965
    source = tmp_path / "raw.json.gz"
    samples = np.sin(np.linspace(0.0, 20.0, 1200)) + np.linspace(0.0, 0.2, 1200)
    _write_raw_dump(source, shot, {field: samples for field in (5, 59, 62, 65)})

    _time_axis, currents = vfit_pf(shot, raw_source=source)

    acquired_indices = (PF1_INDEX, PF5_INDEX, PF6_INDEX, 8, 9)
    for coil_index in acquired_indices:
        assert np.any(currents[coil_index] != 0.0), f"coil {coil_index} was zero-filled"
    # PF2's channel carries nothing in this dump, so PF2 carried nothing.
    assert np.all(currents[PF2_INDEX] == 0.0)


def test_a_discharge_that_energised_pf2_keeps_its_waveform(tmp_path):
    """Regression guard for #708: PF2 was unreadable, and it was not the machine that said so.

    `Coil_info.mat` listed five circuits, so PF2 was zero-filled for every
    shot and the repository recorded that as "an explicitly disabled hardware
    channel". Shot 46742 disproves it: field 4 carries 25000 samples there
    and is empty on 39915. The channel map is now `vest.yaml` configuration
    read per shot, so the same code reaches both answers from the data.
    """
    shot = 46742
    source = tmp_path / "raw.json.gz"
    samples = np.sin(np.linspace(0.0, 20.0, 1200)) + np.linspace(0.0, 0.2, 1200)
    _write_raw_dump(source, shot, {field: samples for field in (4, 5, 59, 62, 65)})

    _time_axis, currents = vfit_pf(shot, raw_source=source)

    assert np.any(currents[PF2_INDEX] != 0.0), "PF2's acquired waveform was dropped"
    # And it is PF2's own gain that was applied, not a neighbour's.
    assert _coil_gain_by_index(shot)[PF2_INDEX] == pytest.approx(1.0e3)


@pytest.mark.parametrize(
    ("shot", "reads_field_4"),
    [(38451, False), (38452, False), (38569, False), (38570, True),
     (40676, False), (40677, True), (41813, False), (46000, True)],
)
def test_pf2_never_reads_the_field_carrying_the_diamagnetic_rogowski(shot, reads_field_4):
    """`VEST_PFwaveform.m` gives PF2 field 4 for every shot from 19284, but the
    diamagnetic TF Rogowski was on field 4 until 38570 and again on some 2023
    days. A raw field is one signal, so PF2 does not read field 4 on a
    shot whose diamagnetic signal is there."""
    from vaft.machine_mapping.magnetics import diamagnetic_field_for_shot
    from vaft.machine_mapping.pf_active import coil_field_code_by_index

    assert (coil_field_code_by_index(shot).get(PF2_INDEX) == 4) is reads_field_4
    assert diamagnetic_field_for_shot(shot) not in coil_field_code_by_index(shot).values()


def test_unclipped_pf6_waveform_is_not_altered_by_the_repair_hook(tmp_path):
    """The saturation-repair config must be a no-op when nothing is clipped."""
    shot = 45965
    source = tmp_path / "raw.json.gz"
    samples = np.sin(np.linspace(0.0, 20.0, 1200)) + np.linspace(0.0, 0.2, 1200)
    _write_raw_dump(source, shot, {field: samples for field in (5, 59, 62, 65)})

    _time_axis, currents = vfit_pf(shot, raw_source=source)

    pf6 = currents[PF6_INDEX]
    assert np.all(np.isfinite(pf6))
    assert np.min(np.abs(pf6 - (-5000.0))) > 10.0  # nothing near the clip level


def test_clipped_pf6_waveform_is_repaired_end_to_end(tmp_path):
    """A PF6 acquisition that plateaus at the -5000 A limit is reconstructed
    by the mapper via the generic primitive."""
    shot = 45965
    n = 1200
    # PF6 gain is -1.0e3, and the baseline is the mean of the record, so a
    # raw interior plateau of amplitude A centred to A*(1-f) maps to
    # -1000*A*(1-f); choose A so the plateau lands on the -5000 A limit.
    plateau = np.zeros(n, dtype=float)
    plateau[400:700] = 1.0
    fraction = plateau.mean()
    amplitude = 5.0 / (1.0 - fraction)
    pf6_raw = amplitude * plateau
    other = np.sin(np.linspace(0.0, 20.0, n)) + np.linspace(0.0, 0.2, n)

    source = tmp_path / "raw.json.gz"
    _write_raw_dump(
        source, shot, {5: other, 59: other, 62: pf6_raw, 65: other}
    )

    _time_axis, currents = vfit_pf(shot, raw_source=source)
    pf6 = currents[PF6_INDEX]

    # The plateau interior was at the clip level before repair and must no
    # longer sit on it afterwards.
    interior = slice(450, 650)
    assert np.min(np.abs(pf6[interior] - (-5000.0))) > 10.0
    assert np.all(np.isfinite(pf6))


@pytest.mark.parametrize(
    ("shot", "repair_enabled"),
    [
        (19000, False),
        (20259, False),
        (38109, False),
        (38110, True),
        (38361, True),
        (45965, True),
        (48372, True),
    ],
)
def test_pf6_saturation_repair_is_scoped_to_the_negative_gain_eras(shot, repair_enabled):
    """The donor (`vest_pf.m`) repairs PF6 unconditionally, but PF6's gain
    flips sign at shot 38110 (+1e3 -> -1e3). Before that the acquisition rail
    appears at *+5000* A, so a -5000 A sample is ordinary measured data and
    "repairing" it would corrupt real signal."""
    from vaft.machine_mapping.utils import resolve_vest_diagnostic as _resolve

    processing = _resolve(shot, "pf_active")["processing"]
    repair = processing.get("saturation_repair")
    gain = float(processing["coil_gains"][5])

    assert bool(repair) is repair_enabled
    # The policy is enabled exactly where the rail is reachable at -5000 A.
    assert (gain < 0) is repair_enabled
    if repair_enabled:
        assert float(repair[5]["value"]) == pytest.approx(-5000.0)


def test_old_shot_pf6_current_near_minus_5000_is_left_alone(tmp_path):
    """A pre-38110 shot whose PF6 legitimately passes -5000 A must not be
    silently rewritten by the repair."""
    shot = 20259  # positive PF6 gain era
    n = 1200
    plateau = np.zeros(n, dtype=float)
    plateau[400:700] = 1.0
    amplitude = -5.0 / (1.0 - plateau.mean())
    pf6_raw = amplitude * plateau
    other = np.sin(np.linspace(0.0, 20.0, n)) + np.linspace(0.0, 0.2, n)

    source = tmp_path / "raw.json.gz"
    _write_raw_dump(source, shot, {5: other, 59: other, 62: pf6_raw, 65: other})

    _time_axis, currents = vfit_pf(shot, raw_source=source)
    pf6 = currents[PF6_INDEX]

    # It really does reach the rail value, and it is preserved as measured.
    assert np.min(np.abs(pf6 - (-5000.0))) < 10.0


# --------------------------------------------------------------------------
# A required circuit whose channel is empty
# --------------------------------------------------------------------------
_GAP_SHOT = 48700  # PF5's field 5 was not recorded on 48644-48760


@pytest.fixture
def no_wiring(monkeypatch):
    """The generic channel machinery, with the ShotLog wiring switched off.

    48644-48760 are covered by ``pf_active.wiring`` since #2644 (PF5 was
    connected to nothing there, so its empty channel is no longer a gap); the
    tests below use the shot only as a record with one empty required channel.
    """
    from vaft.machine_mapping import pf_active

    monkeypatch.setattr(pf_active, "connected_pf_coil_indices", lambda shot: None)


def _gap_dump(tmp_path, fields=(4, 59, 62, 65)):
    source = tmp_path / "raw.json.gz"
    samples = np.sin(np.linspace(0.0, 20.0, 1200)) + np.linspace(0.0, 0.2, 1200)
    _write_raw_dump(source, _GAP_SHOT, {field: samples for field in fields})
    return source


@pytest.mark.usefixtures("no_wiring")
def test_the_strict_reader_still_refuses_an_unrecorded_required_circuit(tmp_path):
    from vaft.database.raw import RawSignalUnavailableError

    with pytest.raises(RawSignalUnavailableError, match="field 5"):
        vfit_pf(_GAP_SHOT, raw_source=_gap_dump(tmp_path))


@pytest.mark.usefixtures("no_wiring")
def test_the_acquired_circuits_survive_one_unrecorded_channel(tmp_path):
    """48644-48760 lost PF1, PF2, PF6 and PF9/10 with PF5's one empty channel."""
    from vaft.machine_mapping.pf_active import vfit_pf_acquired

    _time, currents, unacquired = vfit_pf_acquired(_GAP_SHOT, raw_source=_gap_dump(tmp_path))

    assert set(unacquired) == {PF5_INDEX}
    assert np.all(np.isnan(currents[PF5_INDEX])), "an unrecorded coil must not read as 0 A"
    for coil_index in (PF1_INDEX, PF2_INDEX, PF6_INDEX, 8, 9):
        assert np.all(np.isfinite(currents[coil_index])) and np.any(currents[coil_index] != 0.0)


@pytest.mark.usefixtures("no_wiring")
def test_no_acquired_circuit_at_all_still_raises(tmp_path):
    from vaft.database.raw import RawSignalUnavailableError
    from vaft.machine_mapping.pf_active import vfit_pf_acquired

    with pytest.raises(RawSignalUnavailableError):
        vfit_pf_acquired(_GAP_SHOT, raw_source=_gap_dump(tmp_path, fields=(25,)))


def _gap_pf_ods(tmp_path):
    from omas import ODS

    from vaft.machine_mapping.pf_active import vfit_pf_active_dynamic

    ods = ODS(consistency_check=False)
    for index in range(10):
        ods[f"pf_active.coil.{index}.name"] = f"PF{index + 1}"
    vfit_pf_active_dynamic(ods, _GAP_SHOT, 0.26, 0.36, 4.0e-5, raw_source=_gap_dump(tmp_path))
    return ods


@pytest.mark.usefixtures("no_wiring")
def test_the_published_ids_marks_the_unrecorded_coil_as_nan(tmp_path):
    from vaft.machine_mapping.pf_active import unacquired_pf_coils

    ods = _gap_pf_ods(tmp_path)

    assert unacquired_pf_coils(ods) == ["PF5"]
    assert np.all(np.isnan(ods[f"pf_active.coil.{PF5_INDEX}.current.data"]))
    assert np.all(np.isfinite(ods[f"pf_active.coil.{PF1_INDEX}.current.data"]))
    # No non-DD node: `pf_active.coil.current` has no `validity` in IMAS 3.41.
    assert f"pf_active.coil.{PF5_INDEX}.current.validity" not in ods


@pytest.mark.usefixtures("no_wiring")
def test_the_marker_survives_the_imas_round_trip_to_hsds(tmp_path):
    """Cold review: a validity flag was dropped by the IMAS writer, the NaN kept."""
    pytest.importorskip("imas")
    from vaft.database.ods import load_ods, save_ods
    from vaft.machine_mapping.pf_active import unacquired_pf_coils

    ods = _gap_pf_ods(tmp_path)
    ods["pf_active.ids_properties.homogeneous_time"] = 1
    ods["dataset_description.data_entry.pulse"] = _GAP_SHOT
    entry = tmp_path / "imasdb"
    save_ods(ods, _GAP_SHOT, env="local", path=entry, run=1)
    loaded = load_ods(_GAP_SHOT, path=entry, consistency_check=False)

    assert unacquired_pf_coils(loaded) == ["PF5"]


@pytest.mark.usefixtures("no_wiring")
def test_every_consumer_of_the_currents_refuses_an_unrecorded_coil(tmp_path):
    from omas import ODS

    from vaft.code.efit.kfile import build_efit_coil_currents
    from vaft.database.raw import RawSignalUnavailableError
    from vaft.machine_mapping.pf_active import require_acquired_pf_currents

    ods = _gap_pf_ods(tmp_path)
    with pytest.raises(RawSignalUnavailableError, match="PF5 current was not acquired"):
        require_acquired_pf_currents(ods, _GAP_SHOT, "the eddy-current solve")
    with pytest.raises(ValueError, match="PF5 current was not acquired"):
        require_acquired_pf_currents(ods, None, "a code adapter")
    with pytest.raises(ValueError, match="were not acquired: PF5"):
        build_efit_coil_currents(ODS(consistency_check=False)["pf_active"], ods["pf_active"])


@pytest.mark.usefixtures("no_wiring")
def test_a_complete_pf_active_passes_every_guard(tmp_path):
    from omas import ODS

    from vaft.machine_mapping.pf_active import (
        require_acquired_pf_currents,
        unacquired_pf_coils,
        vfit_pf_active_dynamic,
    )

    ods = ODS(consistency_check=False)
    for index in range(10):
        ods[f"pf_active.coil.{index}.name"] = f"PF{index + 1}"
    vfit_pf_active_dynamic(ods, _GAP_SHOT, 0.26, 0.36, 4.0e-5,
                           raw_source=_gap_dump(tmp_path, fields=(4, 5, 59, 62, 65)))
    assert unacquired_pf_coils(ods) == []
    require_acquired_pf_currents(ods, _GAP_SHOT, "the eddy-current solve")


@pytest.mark.usefixtures("no_wiring")
def test_the_strict_reader_reports_the_lowest_empty_field_first(tmp_path):
    """Unchanged order: with PF5 (field 5) and PF1 (field 59) both empty, field 5."""
    from vaft.database.raw import RawSignalUnavailableError

    with pytest.raises(RawSignalUnavailableError, match="field 5"):
        vfit_pf(_GAP_SHOT, raw_source=_gap_dump(tmp_path, fields=(4, 62, 65)))




# --------------------------------------------------------------------------
# ShotLog wiring (#2644)
# --------------------------------------------------------------------------


def _hum_dump(tmp_path, shot, fields):
    """Every listed field carries a waveform; field 5 is 60 Hz pickup."""
    source = tmp_path / f"raw_{shot}.json.gz"
    t = np.linspace(0.0, 1.0, 25000)
    samples = {field: np.sin(np.linspace(0.0, 20.0, t.size)) for field in fields}
    if 5 in samples:
        samples[5] = 0.9 * np.sin(2 * np.pi * 60.0 * t)
    _write_raw_dump(source, shot, samples)
    return source


def test_a_coil_no_supply_is_connected_to_carries_no_current(tmp_path):
    """48355-48371: D1 drives PF2, so field 5 holds 60 Hz mains pickup.

    vaft read it as PF5 and published +-9 kA; the vacuum magnetics residual on
    48366 is 1.97 with PF5 = 0 and 17.7 with that current.
    """
    from vaft.machine_mapping.pf_active import connected_pf_coil_indices

    shot = 48366
    assert connected_pf_coil_indices(shot) == frozenset({0, 1, 5, 8, 9})
    # Strict: field 5 is not required, not even read.
    _time, currents = vfit_pf(shot, raw_source=_hum_dump(tmp_path, shot, (4, 59, 62, 65)))
    assert np.all(currents[PF5_INDEX] == 0.0)
    _time, currents = vfit_pf(shot, raw_source=_hum_dump(tmp_path, shot, (4, 5, 59, 62, 65)))
    assert np.all(currents[PF5_INDEX] == 0.0)
    assert np.any(currents[PF2_INDEX] != 0.0)


def test_a_connected_coil_without_a_channel_is_unmeasured_not_idle(tmp_path):
    """48644-48761: D1 drives PF3+PF4, E1 drives PF7, neither has a channel."""
    from vaft.machine_mapping.pf_active import UnmeasuredPFCircuitError, vfit_pf_acquired

    shot = 48700
    source = _hum_dump(tmp_path, shot, (4, 59, 62, 65))
    with pytest.raises(UnmeasuredPFCircuitError, match="PF3 was connected"):
        vfit_pf(shot, raw_source=source)
    _time, currents, unmeasured = vfit_pf_acquired(shot, raw_source=source)
    assert set(unmeasured) == {2, 3, 6}
    for index in (2, 3, 6):
        assert np.all(np.isnan(currents[index]))
    # PF5 was connected to nothing: a real zero, no longer a gap.
    assert np.all(currents[PF5_INDEX] == 0.0)
    # PF2 likewise (F1 had no coil), whatever field 4 picked up.
    assert np.all(currents[PF2_INDEX] == 0.0)


def test_a_correction_restores_a_coil_a_stale_card_left_off():
    """48762's card is the previous day's (D1 > 34S), but field 5 holds a
    clean PF5 pulse whose vacuum-fitted gain matches the era's -5e3."""
    from vaft.machine_mapping.pf_active import connected_pf_coil_indices

    assert PF5_INDEX in connected_pf_coil_indices(48762)
    assert PF5_INDEX not in connected_pf_coil_indices(48761)


def test_shots_outside_the_wiring_table_keep_the_channel_map():
    from vaft.machine_mapping.pf_active import connected_pf_coil_indices

    assert connected_pf_coil_indices(46742) is None


# --------------------------------------------------------------------------
# Baseline policy (#1424): constant window / median-PCHIP drift, numerics in
# vaft.process.signal_processing.subtract_baseline
# --------------------------------------------------------------------------


def _drifting_record():
    time = np.arange(0.0, 1.0, 4e-5)
    # A slow excursion common to the channel, rising from 0.1 s and decaying
    # linearly after 0.58 s, under a fast pulse that is over by 0.36 s.
    drift = np.where(
        time < 0.1,
        0.0,
        np.where(time < 0.58, 2.0 * np.sin(np.pi / 2 * (time - 0.1) / 0.48), 2.0 - 0.8 * (time - 0.58)),
    )
    x = np.clip(time - 0.2765, 0.0, None)
    pulse = -4.4 * (x / 0.0075) * np.exp(1.0 - x / 0.0075) * (time > 0.2765)
    return time, drift, pulse


def _fit_indices(time):
    return np.flatnonzero((time < 0.274) | (time >= 0.42))


def test_median_pchip_recovers_a_pulse_under_a_slow_drift():
    from vaft.process.signal_processing import subtract_baseline

    time, drift, pulse = _drifting_record()
    recovered, _ = subtract_baseline(time, pulse + drift, _fit_indices(time), "median_pchip", bin_width=0.005)
    window = (time >= 0.26) & (time < 0.36)
    assert np.max(np.abs(recovered[window] - pulse[window])) < 0.03 * np.max(np.abs(pulse))
    assert np.max(np.abs(recovered[time >= 0.42])) < 1e-3


def test_median_pchip_leaves_a_drift_free_pulse_alone():
    from vaft.process.signal_processing import subtract_baseline

    time, _drift, pulse = _drifting_record()
    _, baseline = subtract_baseline(time, pulse, _fit_indices(time), "median_pchip", bin_width=0.005)
    assert np.max(np.abs(baseline)) < 1e-6


def test_median_pchip_uses_only_complete_bins_and_needs_two():
    from vaft.process.signal_processing import (
        DegenerateBaselineWindowError,
        subtract_baseline,
    )

    time = np.arange(0.0, 1.0, 4e-5)
    with pytest.raises(DegenerateBaselineWindowError, match="requires >= 2"):
        subtract_baseline(time, np.zeros_like(time), np.flatnonzero(time < 0.007), "median_pchip", bin_width=0.005)
    with pytest.raises(ValueError, match="bin_width"):
        subtract_baseline(time, np.zeros_like(time), _fit_indices(time), "median_pchip")


def test_constant_baseline_is_the_mean_of_the_selected_samples():
    from vaft.process.signal_processing import (
        DegenerateBaselineWindowError,
        subtract_baseline,
    )

    time = np.arange(0.0, 1.0, 4e-5)
    values = np.where(time < 0.274, -2.0 * time, -0.548)
    indices = np.flatnonzero((time >= 0.262) & (time < 0.274))
    corrected, baseline = subtract_baseline(time, values, indices, "constant")
    assert baseline[0] == np.mean(values[indices])
    assert np.array_equal(corrected, values - np.mean(values[indices]))
    with pytest.raises(DegenerateBaselineWindowError):
        subtract_baseline(time, values, np.array([], dtype=int), "constant")


def test_pf_baseline_policy_window_samples_and_an_empty_window():
    from vaft.machine_mapping.pf_active import _subtract_pf_baseline
    from vaft.machine_mapping.utils import VestConfigurationError

    time = np.arange(0.0, 1.0, 4e-5)
    values = np.where(time < 0.274, -2.0 * time, -0.548)
    windowed = _subtract_pf_baseline(
        time, values, {"baseline": {"samples": 5000, "window": [0.262, 0.274]}}, coil_index=PF5_INDEX
    )
    assert np.mean(windowed[(time >= 0.262) & (time < 0.274)]) == pytest.approx(0.0, abs=1e-12)
    leading = _subtract_pf_baseline(time, values, {"baseline": {"samples": 5000}}, coil_index=PF5_INDEX)
    assert np.array_equal(leading, values - np.mean(values[:5000]))
    late = np.arange(0.3, 1.0, 4e-5)
    with pytest.raises(VestConfigurationError, match="holds no sample"):
        _subtract_pf_baseline(late, np.zeros_like(late), {"baseline": {"window": [0.262, 0.274]}}, coil_index=0)


@pytest.mark.parametrize(
    ("shot", "window"),
    [(48861, None), (48862, [0.262, 0.274]), (49077, [0.262, 0.274])],
)
def test_baseline_window_is_scoped_to_the_2026_autumn_eras(shot, window):
    from vaft.machine_mapping.utils import resolve_vest_diagnostic as _resolve

    baseline = _resolve(shot, "pf_active")["processing"]["baseline"]
    assert baseline.get("window") == window
    assert int(baseline["samples"]) == 5000


@pytest.mark.parametrize(
    ("shot", "coils"),
    [(48865, None), (48866, [5]), (49076, [5]), (49077, [4, 5]), (49220, [4, 5]), (49221, [4, 5]), (49289, [4, 5])],
)
def test_drift_correction_is_scoped_to_the_drifting_eras(shot, coils):
    from vaft.machine_mapping.utils import resolve_vest_diagnostic as _resolve

    drift = _resolve(shot, "pf_active")["processing"].get("drift")
    assert (None if drift is None else [int(c) for c in drift["coils"]]) == coils
    if drift is not None:
        assert drift["correction"] == "median_pchip"


def test_vfit_pf_applies_the_drift_correction_per_coil(monkeypatch):
    """End to end through the channel loop on a drift-era shot: PF5 and PF6
    (drift coils there) lose the drift, PF1 keeps the pre-pulse level."""
    import vaft.machine_mapping.pf_active as pf_active

    time, drift, pulse = _drifting_record()
    records = {
        59: pulse + 0.05,  # PF1: a constant offset, no drift
        5: pulse + drift,  # PF5 under the common drift
        62: 0.6 * pulse + drift,  # PF6 under the same drift
        65: np.zeros_like(time),
        4: np.zeros_like(time),
    }
    monkeypatch.setattr(pf_active, "_safe_vest_load", lambda shot, field, raw_source=None: (time, records[field]))
    out_time, currents = vfit_pf(49100)
    out_time = np.asarray(out_time)
    window = (out_time >= 0.26) & (out_time < 0.36)
    late = out_time >= 0.5
    for index in (PF5_INDEX, PF6_INDEX):
        current = np.asarray(currents[index])
        assert np.max(np.abs(current[late])) < 5.0
        assert np.max(np.abs(current[window])) > 1.0e3
    pf1 = np.asarray(currents[PF1_INDEX])
    # 0.270 s: the 251-tap filter spreads the 0.2765 s onset ~5 ms back.
    assert abs(np.mean(pf1[(out_time >= 0.262) & (out_time < 0.270)])) < 1.0
