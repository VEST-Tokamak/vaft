"""Offline tests for the inner-Rogowski analog-integrator correction (#2516).

The process functions are checked against a simulated leaky integrator and a
synthetic quench step; the VEST wiring against synthetic raw dumps, so no SQL
or HSDS access is needed.
"""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from vaft.machine_mapping import magnetics as magnetics_mapping
from vaft.machine_mapping.magnetics import vfit_plasma_current
from vaft.process.magnetics import (
    rogowski_coil_leak_inverse,
    rogowski_coil_quench_step_removal,
)

TAU = 1.73
STEP = -8.0e3
DT = 4.0e-5  # the 25 kHz slow DAQ
TIME = np.arange(25_000) * DT


def _true_current(time):
    """A 200 kA discharge: rise from 0.27 s, flat top, 6 ms quench ending at 0.311 s."""
    rise = np.clip((time - 0.27) / 0.02, 0.0, 1.0)
    fall = np.clip(1.0 - (time - 0.305) / 0.006, 0.0, 1.0)
    return 2.0e5 * np.sin(0.5 * np.pi * rise) ** 2 * fall


def _leaky(time, current, tau):
    """Exact zero-order-hold response of y' = I' - y/tau."""
    out = np.zeros_like(current)
    decay = np.exp(-np.diff(time) / tau)
    for k in range(1, current.size):
        out[k] = out[k - 1] * decay[k - 1] + (current[k] - current[k - 1]) * (1.0 + decay[k - 1]) / 2.0
    return out


def _with_step(time, current, step):
    """The trace with an offset that forms through the fall, then stays."""
    fall = np.clip((time - 0.305) / 0.006, 0.0, 1.0)
    return current + step * fall


def _recorded(time, current, step, tau):
    """What the leaky integrator records: the area lost in the quench enters
    like an input, so the offset it leaves decays with the same tau."""
    return _leaky(time, _with_step(time, current, step), tau)


# --- leak inversion --------------------------------------------------------


def test_leak_inverse_recovers_the_ideal_integral():
    truth = _true_current(TIME)
    measured = _leaky(TIME, truth, TAU)
    assert np.max(np.abs(measured - truth)) > 1.0e3  # the leak is visible
    recovered = rogowski_coil_leak_inverse(TIME, measured, TAU, 0.22)
    assert np.max(np.abs(recovered - truth)) < 0.01 * 1.0e3


def test_leak_inverse_leaves_the_record_before_t0_and_an_infinite_tau_alone():
    measured = _leaky(TIME, _true_current(TIME), TAU) + 1.0
    out = rogowski_coil_leak_inverse(TIME, measured, TAU, 0.25)
    np.testing.assert_array_equal(out[TIME < 0.25], measured[TIME < 0.25])
    np.testing.assert_array_equal(rogowski_coil_leak_inverse(TIME, measured, np.inf, 0.25), measured)
    np.testing.assert_array_equal(rogowski_coil_leak_inverse(TIME, measured, 0.0, 0.25), measured)


# --- quench step -----------------------------------------------------------


def test_step_is_measured_and_removed_after_the_end():
    truth = _true_current(TIME)
    result = rogowski_coil_quench_step_removal(TIME, _with_step(TIME, truth, STEP))
    assert result.applied, result.reason
    assert result.step == pytest.approx(STEP, rel=1e-9)
    # the synthetic offset finishes forming at 0.311 s, just after t_end
    after = TIME >= max(result.t_end, 0.311)
    np.testing.assert_allclose(result.current[after], truth[after], atol=1e-6)
    assert result.t_peak < result.t_quench < result.t_end


def test_correction_is_continuous_and_confined_to_the_fall():
    truth = _true_current(TIME)
    measured = _with_step(TIME, truth, STEP)
    result = rogowski_coil_quench_step_removal(TIME, measured)
    corrected = result.current
    before = TIME <= result.t_quench
    np.testing.assert_array_equal(corrected[before], measured[before])
    # no jump anywhere: the largest sample-to-sample change is the raw one
    assert np.max(np.abs(np.diff(corrected))) <= np.max(np.abs(np.diff(measured))) + 1e-6
    # still falling wherever the measured trace falls
    fall = (TIME > result.t_quench) & (TIME <= result.t_end)
    idx = np.flatnonzero(fall)
    falling = np.diff(measured)[idx[:-1]] < 0
    assert np.all(np.diff(corrected)[idx[:-1]][falling] < 0)


def test_abrupt_removal_would_have_left_a_jump():
    """Why the step is spread: subtracting it at t_end alone jumps by |S|."""
    measured = _with_step(TIME, _true_current(TIME), STEP)
    result = rogowski_coil_quench_step_removal(TIME, measured)
    abrupt = measured.copy()
    abrupt[TIME >= result.t_end] -= result.step
    k = int(np.flatnonzero(TIME >= result.t_end)[0])
    assert abs(abrupt[k] - abrupt[k - 1]) > 0.5 * abs(STEP)
    assert abs(result.current[k] - result.current[k - 1]) < 0.2 * abs(STEP)


@pytest.mark.parametrize(
    ("trace", "reason"),
    [
        (lambda: 0.04 * _true_current(TIME), "below min_peak"),
        (lambda: _true_current(TIME) + 2.0e5 * (TIME > 0.31), "never falls"),
        (lambda: np.where(TIME > 0.2, np.nan, 0.0), "non-finite"),
    ],
)
def test_step_removal_declines_with_a_reason(trace, reason):
    values = trace()
    result = rogowski_coil_quench_step_removal(TIME, values)
    assert not result.applied
    assert reason in result.reason
    np.testing.assert_array_equal(result.current, values)


def test_a_positive_tail_is_not_taken_for_the_step():
    """A slow positive tail after the end is real or unrelated, never the integrator's offset."""
    values = _true_current(TIME) + 6.0e3 * (TIME > 0.311)
    result = rogowski_coil_quench_step_removal(TIME, values)
    assert not result.applied and "not negative" in result.reason
    assert result.step == pytest.approx(6.0e3, rel=0.01)


def test_a_second_discharge_is_not_subtracted():
    truth = _true_current(TIME)
    second = 1.4e5 * np.exp(-(((TIME - 0.36) / 0.01) ** 2))
    result = rogowski_coil_quench_step_removal(TIME, truth + second)
    assert not result.applied
    np.testing.assert_array_equal(result.current, truth + second)


def test_a_step_too_large_for_an_integrator_offset_is_refused():
    values = _with_step(TIME, _true_current(TIME), -0.5 * 2.0e5)
    result = rogowski_coil_quench_step_removal(TIME, values)
    assert not result.applied and "max_step_fraction" in result.reason


@pytest.mark.parametrize("glitch_time", [0.30, 0.50])
def test_a_single_glitch_sample_does_not_move_the_detection(glitch_time):
    """A spike above the peak, during the flat top or long after the end."""
    truth = _true_current(TIME)
    clean = rogowski_coil_quench_step_removal(TIME, _with_step(TIME, truth, STEP))
    glitched = _with_step(TIME, truth, STEP)
    k = int(np.searchsorted(TIME, glitch_time))
    glitched[k] = 3.0e5
    result = rogowski_coil_quench_step_removal(TIME, glitched)
    assert result.applied
    assert (result.t_peak, result.t_quench, result.t_end) == (clean.t_peak, clean.t_quench, clean.t_end)
    assert result.step == pytest.approx(clean.step, abs=1.0)


def test_a_slow_ramp_down_is_not_taken_for_a_quench():
    """A 120 ms ramp-down with a negative tail is refused; a fast fall is kept."""
    rise = np.clip((TIME - 0.27) / 0.02, 0.0, 1.0)
    slow = 2.0e5 * np.sin(0.5 * np.pi * rise) ** 2 * np.clip(1.0 - (TIME - 0.30) / 0.12, 0.0, 1.0)
    trace = slow + STEP * (TIME > 0.42)
    result = rogowski_coil_quench_step_removal(TIME, trace)
    assert not result.applied and "slow ramp-down" in result.reason
    assert result.t_end - result.t_quench > 0.030
    np.testing.assert_array_equal(result.current, trace)
    fast = rogowski_coil_quench_step_removal(TIME, _true_current(TIME) + STEP * (TIME > 0.311))
    assert fast.applied
    # the guard is the only thing refusing this trace
    assert rogowski_coil_quench_step_removal(TIME, trace, max_fall_duration=np.inf).applied


def test_step_removal_declines_when_the_record_ends_too_early():
    keep = TIME < 0.33
    result = rogowski_coil_quench_step_removal(TIME[keep], _true_current(TIME[keep]))
    assert not result.applied and "step window" in result.reason


# --- VEST wiring ------------------------------------------------------------


def _write_shot(path, shot, ip_desired, *, calibration=1.0e-5, sign=-1.0, fl10=False):
    """Raw field 109 whose processed Ip is ``ip_desired``: ip = sign * (raw/cal - baseline).

    ``fl10`` adds an FL10 record (field 25) for the subtract eras: ``True`` writes
    zeros, an array writes that record.
    """
    raw = ip_desired * sign * calibration
    fields = {"109": {"data": raw.tolist(), "type": "slow"}}
    if fl10 is not False:
        record = np.zeros_like(raw) if fl10 is True else np.asarray(fl10, dtype=float)
        fields["25"] = {"data": record.tolist(), "type": "slow"}
    payload = {"shot": shot, "fields": fields}
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)


@pytest.mark.parametrize("shot", [29361, 39915, 44794, 44795, 48000])
def test_every_field_109_shot_is_corrected(shot):
    """One policy for the whole field-109 record (first shot with it: ~29361)."""
    config = magnetics_mapping._plasma_integrator_for_shot(shot)
    assert config["correction"] == "leak_and_quench_step"
    assert config["leak_tau_s"] == pytest.approx(1.73)


def _patched_integrator(monkeypatch, edit):
    original = magnetics_mapping.resolve_vest_diagnostic

    def patched(shot, name, *args, **kwargs):
        config = original(shot, name, *args, **kwargs)
        if name == "plasma_current":
            config = json.loads(json.dumps(config))
            edit(config["processing"]["integrator"])
        return config

    monkeypatch.setattr(magnetics_mapping, "resolve_vest_diagnostic", patched)


def test_an_era_can_still_be_switched_off_by_a_revision(monkeypatch):
    _patched_integrator(
        monkeypatch,
        lambda item: item.update(revisions=[{"from_shot": 40000, "to_shot": 40999, "correction": "none"}]),
    )
    assert magnetics_mapping._plasma_integrator_for_shot(40500) is None
    assert magnetics_mapping._plasma_integrator_for_shot(41000) is not None


def test_vfit_plasma_current_removes_leak_and_step(tmp_path):
    """Shot >= 47117 (FL10 disabled): a leaky, stepped record comes back as the truth."""
    shot = 48000
    truth = _true_current(TIME)
    measured = _recorded(TIME, truth, STEP, TAU)
    source = tmp_path / "raw.json.gz"
    _write_shot(source, shot, measured)
    report: dict = {}
    _, ip = vfit_plasma_current(shot, raw_source=source, acquisition_report=report)
    record = report["plasma_current_integrator_correction"]
    assert record["step_applied"], record
    assert record["leak_tau_s"] == pytest.approx(1.73)
    tail = (TIME > 0.35) & (TIME < 0.95)
    assert np.max(np.abs(ip[tail])) < 0.1e3
    flat = (TIME > 0.29) & (TIME < 0.305)
    assert np.max(np.abs(ip[flat] - truth[flat])) < 0.1e3


def test_turning_the_correction_off_keeps_the_step(tmp_path, monkeypatch):
    shot = 48000
    measured = _recorded(TIME, _true_current(TIME), STEP, TAU)
    source = tmp_path / "raw.json.gz"
    _write_shot(source, shot, measured)
    _, corrected = vfit_plasma_current(shot, raw_source=source)
    monkeypatch.setattr(magnetics_mapping, "_plasma_integrator_for_shot", lambda shot: None)
    _, plain = vfit_plasma_current(shot, raw_source=source)
    tail = (TIME > 0.35) & (TIME < 0.95)
    assert np.median(plain[tail]) == pytest.approx(STEP, rel=0.25)  # decaying with tau
    assert abs(np.median(corrected[tail])) < 0.1e3


def test_a_declined_step_leaves_the_whole_record_uncorrected(tmp_path, monkeypatch):
    """Leak inversion and step removal are one correction: no step, no leak."""
    shot = 48000
    values = _true_current(TIME) + 6.0e3 * (TIME > 0.311)  # positive tail: declined
    source = tmp_path / "raw.json.gz"
    _write_shot(source, shot, values)
    report: dict = {}
    _, ip = vfit_plasma_current(shot, raw_source=source, acquisition_report=report)
    record = report["plasma_current_integrator_correction"]
    assert not record["step_applied"] and not record["leak_applied"]
    monkeypatch.setattr(magnetics_mapping, "_plasma_integrator_for_shot", lambda shot: None)
    _, plain = vfit_plasma_current(shot, raw_source=source)
    np.testing.assert_array_equal(ip, plain)


@pytest.mark.parametrize("shot", [45000, 46500])
def test_the_fl10_subtract_eras_are_corrected_too(tmp_path, shot):
    """The legacy-subtract (< 46403) and windowed (46403-47116) FL10 eras get both stages."""
    truth = _true_current(TIME)
    source = tmp_path / "raw.json.gz"
    _write_shot(source, shot, _recorded(TIME, truth, STEP, TAU), fl10=True)
    report: dict = {}
    _, ip = vfit_plasma_current(shot, raw_source=source, acquisition_report=report)
    assert report["plasma_current_integrator_correction"]["step_applied"]
    tail = (TIME > 0.37) & (TIME < 0.95)
    assert np.max(np.abs(ip[tail])) < 0.1e3


@pytest.mark.parametrize("shot", [45000, 46500])
def test_a_nonzero_fl10_term_reaches_the_leak_free_trace(tmp_path, monkeypatch, shot):
    """The FL10 term is subtracted from the leak-free trace exactly as from the raw one.

    The term does not depend on the Ip trace, so it is measured with the
    correction off (FL10 record minus zero record) and the expected output is the
    step removal applied to (leak-free trace without FL10) + that term.
    """
    measured = _recorded(TIME, _true_current(TIME), STEP, TAU)
    fl10 = 5.0e-2 * np.sin(2.0 * np.pi * 3.0 * TIME) * (TIME > 0.2)
    with_fl10, zero_fl10 = tmp_path / "fl10.json.gz", tmp_path / "zero.json.gz"
    _write_shot(with_fl10, shot, measured, fl10=fl10)
    _write_shot(zero_fl10, shot, measured, fl10=True)

    with monkeypatch.context() as off:
        off.setattr(magnetics_mapping, "_plasma_integrator_for_shot", lambda _shot: None)
        _, off_fl10 = vfit_plasma_current(shot, raw_source=with_fl10)
        _, off_zero = vfit_plasma_current(shot, raw_source=zero_fl10)
    term = off_fl10 - off_zero
    assert np.max(np.abs(term)) > 5.0e2  # the record really moves Ip

    _, _, baseline_config, _ = magnetics_mapping._plasma_processing_for_shot(shot)
    x_base = magnetics_mapping._plasma_current_baseline_indices(TIME, baseline_config)
    leak_free = rogowski_coil_leak_inverse(TIME, off_zero, TAU, TIME[x_base[0]])
    expected = rogowski_coil_quench_step_removal(TIME, leak_free + term)
    assert expected.applied
    _, ip = vfit_plasma_current(shot, raw_source=with_fl10)
    np.testing.assert_allclose(ip, expected.current, atol=1.0e-6 * np.max(np.abs(ip)))


def test_a_record_with_a_nan_is_left_uncorrected_and_says_so(tmp_path):
    shot = 48000
    measured = _recorded(TIME, _true_current(TIME), STEP, TAU)
    measured[int(np.searchsorted(TIME, 0.4))] = np.nan
    source = tmp_path / "raw.json.gz"
    _write_shot(source, shot, measured)
    report: dict = {}
    _, ip = vfit_plasma_current(shot, raw_source=source, acquisition_report=report)
    record = report["plasma_current_integrator_correction"]
    assert not record["leak_applied"] and not record["step_applied"]
    assert np.count_nonzero(~np.isfinite(ip)) == 1  # the bad sample is not spread


def test_an_unknown_correction_is_refused(monkeypatch):
    _patched_integrator(monkeypatch, lambda item: item.update(correction="bogus"))
    with pytest.raises(ValueError, match="bogus"):
        magnetics_mapping._plasma_integrator_for_shot(48000)
