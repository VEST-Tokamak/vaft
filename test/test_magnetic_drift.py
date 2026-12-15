"""PF-triggered additive drift: the ramp-fit kernel and the vacuum-window verdicts (#2585)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from vaft.process.signal_processing import correct_triggered_ramp, fit_triggered_ramp
from vaft.validation.magnetic_drift import (
    STATUSES,
    DriftCheck,
    ChannelDrift,
    correct_magnetic_drift,
    DriftReference,
    SlopeReference,
    check_drift,
    judge_drift,
)

ONSET = 0.0
TIME = np.arange(-0.003, 0.012, 2.5e-5)
RAMP = np.clip(TIME - ONSET, 0.0, None)


def _pf_response(tau: float = 0.004, amplitude: float = 0.05) -> np.ndarray:
    """A vacuum-like response: zero before the onset, a saturating rise after."""
    return np.where(TIME > ONSET, amplitude * (1.0 - np.exp(-(TIME - ONSET) / tau)), 0.0)


def _correlated_noise(rng, sigma: float = 2e-4) -> np.ndarray:
    return np.convolve(rng.normal(0.0, sigma, TIME.size), np.ones(5) / 5, mode="same")


# --------------------------------------------------------------------------- kernel


@pytest.mark.parametrize("slope", [1.5, -2.5])
def test_fit_recovers_an_injected_slope_of_either_sign(slope):
    rng = np.random.default_rng(1)
    reference = _pf_response()
    measured = 1.05 * reference + 1e-4 + slope * RAMP + _correlated_noise(rng)
    fit = fit_triggered_ramp(TIME, measured, reference, ONSET)
    assert fit.slope == pytest.approx(slope, abs=0.1)
    assert fit.gain == pytest.approx(1.05, abs=0.02)
    assert fit.delta_bic > 0
    assert fit.residual_improvement > 0.5
    # The slope is well separated from its (autocorrelation-inflated) sigma.
    assert fit.slope_significance > 10


def test_fit_without_a_ramp_finds_no_slope_and_does_not_prefer_m1():
    rng = np.random.default_rng(2)
    reference = _pf_response()
    measured = reference + _correlated_noise(rng)
    fit = fit_triggered_ramp(TIME, measured, reference, ONSET)
    assert abs(fit.slope) < 3 * fit.slope_sigma
    assert fit.delta_bic < 0


def test_a_physical_ramp_inside_the_reference_is_not_drift():
    # The PF drive itself ramps: the vacuum model carries it, so the measured
    # ramp is explained by the gain and no additive slope is left.
    reference = _pf_response() + 0.8 * RAMP
    fit = fit_triggered_ramp(TIME, 0.97 * reference, reference, ONSET)
    assert fit.slope == pytest.approx(0.0, abs=1e-9)
    assert fit.gain == pytest.approx(0.97)
    assert fit.ramp_independence > 0.1


def test_a_linear_reference_makes_the_slope_unidentifiable():
    fit = fit_triggered_ramp(TIME, 0.3 * RAMP + 1.0, RAMP, ONSET)
    assert fit.ramp_independence == 0.0
    assert np.isnan(fit.slope)
    assert fit.gain0 == pytest.approx(0.3)


def test_support_and_min_samples_bound_the_fit():
    reference = _pf_response()
    measured = reference + 2.0 * RAMP
    narrow = fit_triggered_ramp(TIME, measured, reference, ONSET, support=(-0.003, 0.006))
    assert narrow.support == (-0.003, 0.006)
    assert narrow.slope == pytest.approx(2.0, rel=1e-6)
    empty = fit_triggered_ramp(TIME, measured, reference, ONSET, support=(0.0, 1e-4))
    assert not empty.finite and np.isnan(empty.gain0)


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="one length"):
        fit_triggered_ramp(TIME, TIME[:-1], TIME, ONSET)


def test_correction_removes_the_ramp_and_stops_at_its_validity_bound():
    data = _pf_response() + 2.0 * RAMP
    corrected, sigma = correct_triggered_ramp(TIME, data, ONSET, 2.0, slope_sigma=0.1, valid_until=0.008)
    inside = TIME <= 0.008
    np.testing.assert_allclose(corrected[inside], _pf_response()[inside], atol=1e-12)
    np.testing.assert_allclose(sigma[inside], 0.1 * RAMP[inside])
    assert np.isnan(corrected[~inside]).all() and np.isnan(sigma[~inside]).all()
    # Before the onset nothing changes.
    before = TIME < ONSET
    np.testing.assert_array_equal(corrected[before], data[before])


# --------------------------------------------------------------------------- verdicts


@dataclass
class _Channel:
    name: str
    measured: np.ndarray
    coil_eddy: np.ndarray
    family: str = "U"
    kind: str = "b_field_pol_probe"
    index: int = 0
    r: float = 0.1
    z: float = 0.0
    time: np.ndarray = field(default_factory=lambda: TIME)
    valid: np.ndarray | None = None

    @property
    def usable(self):
        return np.ones(self.time.size, dtype=bool)


def _reference(**slopes):
    return DriftReference(
        channels={name: SlopeReference(median=m, spread=s, count=50) for name, (m, s) in slopes.items()},
        source="synthetic",
    )


def _check(channels, reference=None, **thresholds):
    return check_drift(channels, ONSET, (-0.003, 0.012), reference=reference, **thresholds)


def test_excess_slope_over_the_reference_is_drift_and_the_reference_slope_is_not():
    rng = np.random.default_rng(3)
    model = _pf_response()
    # Both channels fit a ramp; only "b" exceeds its own reference.  "a"'s
    # slope equals its reference median: model error, not drift.
    a = _Channel("a", model - 0.5 * RAMP + _correlated_noise(rng), model, index=0)
    b = _Channel("b", model - 3.0 * RAMP + _correlated_noise(rng), model, index=1)
    reference = _reference(a=(-0.5, 0.3), b=(-0.5, 0.3))
    check = _check([a, b], reference)
    status = {ch.name: ch for ch in check.channels}
    assert status["a"].status == "no_drift"
    assert status["b"].status == "drift"
    assert status["b"].excess_slope == pytest.approx(-2.5, abs=0.15)
    assert status["b"].excess_sigma == 0.3
    assert check.reference_source == "synthetic"
    record = check.record()
    assert record["channels"][1]["status"] == "drift"
    assert {c["status"] for c in record["channels"]} <= set(STATUSES)


def test_without_a_reference_a_slope_is_never_called_drift_or_clean():
    model = _pf_response()
    check = _check([_Channel("a", model - 3.0 * RAMP, model), _Channel("b", model, model, index=1)])
    assert {ch.status for ch in check.channels} == {"inconclusive"}
    assert all("no slope reference" in ch.reason for ch in check.channels)


def test_between_the_clear_and_drift_scores_is_inconclusive():
    model = _pf_response()
    check = _check([_Channel("a", model - 1.0 * RAMP, model)], _reference(a=(0.0, 0.3)))
    (ch,) = check.channels
    assert ch.status == "inconclusive"
    assert ch.score == pytest.approx(-1.0 / 0.3, rel=0.05)


def test_a_wrong_mapping_is_not_judged_as_drift():
    model = _pf_response()
    flipped = _Channel("a", -model - 3.0 * RAMP, model)
    garbage = _Channel("b", np.sin(TIME * 2e3) * 0.05, model, index=1)
    check = _check([flipped, garbage], _reference(a=(0.0, 0.3), b=(0.0, 0.3)))
    status = {ch.name: ch for ch in check.channels}
    assert status["a"].status == "inconclusive" and "mapping" in status["a"].reason
    assert status["b"].status == "inconclusive" and "does not explain" in status["b"].reason


def test_clipped_and_stepped_inputs_are_rejected():
    model = _pf_response()
    clipped = np.minimum(model - 3.0 * RAMP, -0.01)
    stepped = model - 3.0 * RAMP + np.where(TIME > 0.006, 0.03, 0.0)
    check = _check(
        [_Channel("clip", clipped, model), _Channel("step", stepped, model, index=1)],
        _reference(clip=(0.0, 0.3), step=(0.0, 0.3)),
    )
    status = {ch.name: ch for ch in check.channels}
    assert status["clip"].status == "rejected_input" and "flat or saturated" in status["clip"].reason
    assert status["step"].status == "rejected_input" and "step" in status["step"].reason


def test_an_undriven_channel_and_missing_data_are_separated():
    model = _pf_response()
    weak = _Channel("weak", model * 1e-3, model * 1e-3, index=1)
    empty = _Channel("empty", np.full(TIME.size, np.nan), model, index=2)
    check = _check([_Channel("a", model, model), weak, empty], _reference(a=(0.0, 0.3)))
    status = {ch.name: ch.status for ch in check.channels}
    assert status == {"a": "no_drift", "weak": "undriven", "empty": "no_data"}


def test_an_unidentifiable_slope_is_inconclusive_not_missing():
    fit = fit_triggered_ramp(TIME, 0.3 * RAMP + 1.0, RAMP, ONSET)
    status, reason = judge_drift(fit, relative_drive=1.0, reference=SlopeReference(0.0, 0.3, 50))
    assert status == "inconclusive" and "not identifiable" in reason


def test_reference_from_slopes_uses_robust_statistics_and_a_minimum_count():
    rng = np.random.default_rng(4)
    slopes = {"a": list(rng.normal(-0.5, 0.2, 200)) + [50.0, -80.0], "b": [0.1] * 5}
    ref = DriftReference.from_slopes(slopes, source="test", min_count=20, min_spread=0.05)
    assert set(ref.channels) == {"a"}
    assert ref.channels["a"].median == pytest.approx(-0.5, abs=0.05)
    assert ref.channels["a"].spread == pytest.approx(0.2, abs=0.04)
    assert ref.record()["channels"]["a"]["count"] == 202
    assert DriftReference.from_record(ref.record()) == ref
    floored = DriftReference.from_slopes({"c": [0.2] * 30}, min_count=20, min_spread=0.05)
    assert floored.channels["c"].spread == 0.05


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9])
def test_slope_sigma_is_calibrated_under_ar1_noise(phi):
    # The reported sigma must match the empirical scatter of the slope, not
    # inflate for autocorrelation twice.
    rng = np.random.default_rng(10)
    reference = _pf_response()
    slopes, sigmas = [], []
    for _ in range(300):
        white = rng.normal(0.0, 2e-4, TIME.size)
        noise = np.empty_like(white)
        noise[0] = white[0]
        for k in range(1, TIME.size):
            noise[k] = phi * noise[k - 1] + white[k]
        fit = fit_triggered_ramp(TIME, reference + noise, reference, ONSET)
        slopes.append(fit.slope)
        sigmas.append(fit.slope_sigma)
    ratio = float(np.mean(sigmas) / np.std(slopes))
    assert 0.7 < ratio < 1.5, ratio


def test_a_weak_noisy_channel_is_undriven_not_a_step():
    rng = np.random.default_rng(11)
    strong = _pf_response()
    weak_model = 0.01 * strong
    weak = _Channel("weak", weak_model + rng.normal(0.0, 2e-4, TIME.size), weak_model, index=1)
    check = _check([_Channel("a", strong, strong), weak], _reference(a=(0.0, 0.3), weak=(0.0, 0.3)))
    assert {ch.name: ch.status for ch in check.channels}["weak"] == "undriven"


def test_noise_does_not_read_as_a_step_on_a_driven_channel():
    rng = np.random.default_rng(12)
    model = _pf_response()
    noisy = _Channel("a", model + rng.normal(0.0, 1e-3, TIME.size), model)
    (ch,) = _check([noisy], _reference(a=(0.0, 0.3))).channels
    assert ch.status != "rejected_input", ch.reason


def test_the_drift_verdict_does_not_need_slope_zero_to_be_rejected():
    # Reference median -1.0, fitted slope 0: the excess is +1.0 = 10 spreads.
    model = _pf_response()
    (ch,) = _check([_Channel("a", model, model)], _reference(a=(-1.0, 0.1))).channels
    assert ch.status == "drift" and ch.score == pytest.approx(10.0, abs=0.2)


class _FakeOds(dict):
    """Just enough of an ODS for correct_magnetic_drift."""


def test_correct_magnetic_drift_returns_copies_and_leaves_the_ods_alone(monkeypatch):
    import vaft.validation.imas as imas

    path = "magnetics.b_field_pol_probe.3.field"
    stored = _pf_response() - 2.0 * RAMP
    ods = _FakeOds({f"{path}.data": stored.copy()})
    monkeypatch.setattr(imas, "resolve_signal_time", lambda _ods, _path: TIME)
    fit = fit_triggered_ramp(TIME, stored, _pf_response(), ONSET)
    channel = ChannelDrift(
        kind="b_field_pol_probe", index=3, name="p", family="U", r=0.1, z=0.0,
        status="drift", reason="", fit=fit, relative_drive=1.0, validity_fraction=1.0,
        reference=SlopeReference(0.0, 0.1, 50),
    )
    other = ChannelDrift(
        kind="b_field_pol_probe", index=4, name="q", family="U", r=0.1, z=0.0,
        status="no_drift", reason="", fit=fit, relative_drive=1.0, validity_fraction=1.0,
        reference=SlopeReference(0.0, 0.1, 50),
    )
    check = DriftCheck(onset_time=ONSET, window=(-0.003, 0.012), window_end_source="given", channels=(channel, other))
    (corr,) = correct_magnetic_drift(ods, check, valid_for=0.010)
    assert corr.name == "p" and corr.slope == pytest.approx(-2.0, abs=1e-6)
    inside = TIME <= 0.010
    np.testing.assert_allclose(corr.corrected[inside], _pf_response()[inside], atol=1e-9)
    assert np.isnan(corr.corrected[~inside]).all()
    corr.uncorrected[:] = 0.0
    np.testing.assert_array_equal(ods[f"{path}.data"], stored)


# --------------------------------------------------------------------------- bracketed fit

LONG = np.arange(-0.003, 0.080, 2.5e-5)
LONG_RAMP = np.clip(LONG - ONSET, 0.0, None)


def _long_response():
    rise = np.where(LONG > ONSET, 0.05 * (1.0 - np.exp(-(LONG - ONSET) / 0.004)), 0.0)
    return rise * np.exp(-np.clip(LONG - 0.03, 0.0, None) / 0.02)


def _plasma_bump():
    """A plasma contribution the vacuum model does not carry, 12-40 ms."""
    return np.where((LONG > 0.012) & (LONG < 0.040), 0.03 * np.sin(np.pi * (LONG - 0.012) / 0.028), 0.0)


def test_a_bracketed_support_skips_the_gap_and_recovers_the_slope():
    model = _long_response()
    measured = model - 1.5 * LONG_RAMP + _plasma_bump()
    bracketed = fit_triggered_ramp(LONG, measured, model, ONSET, support=[(-0.003, 0.012), (0.050, 0.080)])
    assert bracketed.slope == pytest.approx(-1.5, abs=1e-6)
    assert bracketed.support == (-0.003, 0.080)
    assert bracketed.samples == int(((LONG >= -0.003) & (LONG < 0.012)).sum() + ((LONG >= 0.050) & (LONG < 0.080)).sum())
    # Fitting through the gap instead is biased by the plasma term.
    through = fit_triggered_ramp(LONG, measured, model, ONSET, support=(-0.003, 0.080))
    assert abs(through.slope + 1.5) > 0.05


def test_a_bracketed_check_judges_the_slope_measured_across_the_plasma():
    model = _long_response()
    drifting = _Channel("b", model - 1.5 * LONG_RAMP + _plasma_bump(), model, index=1, time=LONG)
    healthy = _Channel("a", model + _plasma_bump(), model, index=0, time=LONG)
    check = check_drift(
        [healthy, drifting], ONSET, (-0.003, 0.012), post_plasma=(0.050, 0.080),
        reference=_reference(a=(0.0, 0.1), b=(0.0, 0.1)),
    )
    status = {ch.name: ch for ch in check.channels}
    assert status["b"].status == "drift" and status["b"].excess_slope == pytest.approx(-1.5, abs=1e-6)
    assert status["a"].status == "no_drift"
    assert check.post_plasma == (0.050, 0.080)
    assert check.record()["post_plasma"] == [0.050, 0.080]


def test_plasma_free_after_takes_the_latest_end():
    from types import SimpleNamespace

    from vaft.omas.vacuum_magnetics import VacuumMagneticsError, plasma_free_after

    ip = SimpleNamespace(found=True, end=0.331)
    assert plasma_free_after(SimpleNamespace(offset=0.325, offset_source="h_alpha_primary", source="h_alpha_primary", ip=ip)) == (0.331, "ip_principal")
    assert plasma_free_after(SimpleNamespace(offset=0.340, offset_source="h_alpha_primary", source="h_alpha_primary", ip=ip)) == (0.340, "h_alpha_primary")
    with pytest.raises(VacuumMagneticsError):
        plasma_free_after(SimpleNamespace(offset=None, offset_source=None, source=None, ip=None))


def test_fit_rejects_empty_support():
    y = _pf_response()
    with pytest.raises(ValueError):
        fit_triggered_ramp(TIME, y, y, ONSET, support=[])
    with pytest.raises(ValueError):
        fit_triggered_ramp(TIME, y, y, ONSET, support=[(-0.003, 0.012), (0.05, 0.05)])


def _patch_detect(monkeypatch, *, end_source, plasma_end=None, timing_found=False, record_end=0.080):
    """Wire detect_magnetic_drift to synthetic channels and a stub plasma timing."""
    from types import SimpleNamespace

    import vaft.omas.plasma_timing as timing_module
    import vaft.omas.vacuum_magnetics as vm
    import vaft.validation.imas as imas
    import vaft.validation.vacuum_mapping as mapping

    model = _long_response()
    measured = model - 1.5 * LONG_RAMP + _plasma_bump()
    keep = LONG < record_end
    end = 0.012 if end_source != "no_plasma" else 0.012

    def windowed(_ods, *, per_family=None, window=None, min_validity=None):
        mask = keep & (LONG >= window[0]) & (LONG < window[1])
        return [_Channel("b", measured[mask], model[mask], index=1, time=LONG[mask])]

    def plasma_window(_ods):
        if plasma_end is None:
            raise vm.VacuumMagneticsError("no plasma")
        return SimpleNamespace(offset=plasma_end, offset_source="h_alpha_primary", source="h_alpha_primary", ip=None)

    monkeypatch.setattr(mapping, "vacuum_mapping_window", lambda _ods: (ONSET, end, end_source))
    monkeypatch.setattr(vm, "plasma_window", plasma_window)
    monkeypatch.setattr(vm, "synthetic_vacuum_magnetics", windowed)
    monkeypatch.setattr(timing_module, "plasma_timing", lambda _ods: SimpleNamespace(found=timing_found))
    monkeypatch.setattr(imas, "validity_mask", lambda _ods, _path, *, times, min_validity: np.ones(times.size, bool))
    return _reference(b=(0.0, 0.1))


def test_detect_brackets_after_the_plasma_end(monkeypatch):
    from vaft.validation.magnetic_drift import detect_magnetic_drift

    reference = _patch_detect(monkeypatch, end_source="h_alpha_primary", plasma_end=0.040)
    check = detect_magnetic_drift(object(), reference=reference, post_plasma=(0.010, 0.080))
    assert check.post_plasma == pytest.approx((0.050, 0.080))
    (channel,) = check.channels
    assert channel.status == "drift" and channel.excess_slope == pytest.approx(-1.5, abs=1e-6)


def test_detect_refuses_a_post_plasma_interval_without_samples(monkeypatch):
    from vaft.omas.vacuum_magnetics import VacuumMagneticsError
    from vaft.validation.magnetic_drift import detect_magnetic_drift

    # The common record ends before the requested interval opens.
    reference = _patch_detect(monkeypatch, end_source="h_alpha_primary", plasma_end=0.040, record_end=0.045)
    with pytest.raises(VacuumMagneticsError, match="holds 0 samples"):
        detect_magnetic_drift(object(), reference=reference, post_plasma=(0.010, 0.080))


def test_detect_extends_without_a_plasma_only_when_timing_finds_none(monkeypatch):
    from vaft.omas.vacuum_magnetics import VacuumMagneticsError
    from vaft.validation.magnetic_drift import detect_magnetic_drift

    reference = _patch_detect(monkeypatch, end_source="no_plasma", timing_found=False)
    check = detect_magnetic_drift(object(), reference=reference, post_plasma=(0.010, 0.080))
    assert check.post_plasma == pytest.approx((0.012, 0.080))
    # A given window on a plasma-free shot takes the same path.
    check = detect_magnetic_drift(object(), reference=reference, window=(ONSET, 0.012), post_plasma=(0.010, 0.080))
    assert check.post_plasma == pytest.approx((0.012, 0.080))
    # A timing that saw a plasma it could not bound must not be bracketed through.
    _patch_detect(monkeypatch, end_source="no_plasma", timing_found=True)
    with pytest.raises(VacuumMagneticsError, match="plasma end is unknown"):
        detect_magnetic_drift(object(), reference=reference, post_plasma=(0.010, 0.080))
