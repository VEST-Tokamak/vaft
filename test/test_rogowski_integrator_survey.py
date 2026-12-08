"""Offline checks for the #2516 field-275 survey (no SQL access).

The survey's live output is a table of VEST shots; what can be pinned offline
is that its two judgements are right on synthetic truth:

* the per-record classification (placeholder / non-finite / flat / active,
  rail hits), and
* the relative 275/109 fit recovers a known gain, sign, drift and lag, even
  when the slow record carries an aliased high-frequency pickup.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "workflow" / "rogowski_integrator" / "survey_field_275.py"
)


@pytest.fixture(scope="module")
def sv():
    # Registered in sys.modules: dataclasses resolve annotations through it.
    spec = importlib.util.spec_from_file_location("survey_field_275", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = loaded
    try:
        spec.loader.exec_module(loaded)
    except Exception:
        del sys.modules[spec.name]
        raise
    yield loaded
    sys.modules.pop(spec.name, None)


FAST_T = np.linspace(0.26, 0.36, 200_000)
SLOW_T = np.linspace(0.0, 1.0, 25_000)


def _plasma_current(t):
    """A smooth ramp-up / flat-top / quench current shape [arbitrary units]."""
    up = np.clip((t - 0.28) / 0.015, 0.0, 1.0)
    down = np.clip(1.0 - (t - 0.315) / 0.004, 0.0, 1.0)
    return np.sin(0.5 * np.pi * up) ** 2 * down


def _quantize(values, lsb=6.2e-5):
    return np.round(values / lsb) * lsb


def test_flat_dc_record_is_flat(sv):
    row = sv.ShotRow(shot=1)
    rng = np.random.default_rng(0)
    values = _quantize(0.47 + 6e-5 * rng.standard_normal(FAST_T.size))
    sv.describe_275(row, FAST_T, values)
    assert row.status_275 == "flat"
    # the criterion is the peak-to-peak span in quantization steps
    assert (row.max_275_v - row.min_275_v) / row.lsb_275_v < sv.FLAT_MAX_LEVELS


def test_placeholder_and_nonfinite(sv):
    row = sv.ShotRow(shot=1)
    sv.describe_275(row, np.array([0.0]), np.array([0.0]))
    assert row.status_275 == "placeholder"

    row = sv.ShotRow(shot=1)
    values = np.sin(FAST_T * 1e3)
    values[10] = np.nan
    sv.describe_275(row, FAST_T, values)
    assert row.status_275 == "nonfinite"


def test_active_record_counts_rail_hits(sv):
    row = sv.ShotRow(shot=1)
    values = _quantize(np.clip(np.gradient(_plasma_current(FAST_T), FAST_T) / 30.0,
                               *sv.RAIL_275_V))
    sv.describe_275(row, FAST_T, values)
    assert row.status_275 == "active"
    # ramp-up peaks near +3.5 V and the quench near -8 V: both rails hit
    assert row.rail_hits_pos_275 >= sv.MIN_RAIL_HITS
    assert row.rail_hits_neg_275 >= sv.MIN_RAIL_HITS
    assert math.isclose(row.dt_275_s, 0.1 / (FAST_T.size - 1), rel_tol=1e-9)


def test_relative_fit_recovers_gain_sign_drift_and_lag(sv):
    gain, drift, lag = -470.0, 0.05, 40e-6
    current = _plasma_current(FAST_T)
    v275 = 1e-3 + 2e-3 * np.gradient(current, FAST_T)  # input offset included
    # 109 = K * integral of the offset-free 275 input, delayed by `lag`,
    # plus a linear drift; sampled on the slow grid with a 10 kHz line that
    # stands for the aliased pickup seen on the real record.
    ideal = np.interp(SLOW_T - lag, FAST_T, 2e-3 * (current - current[0]), left=0.0)
    v109 = gain * ideal + drift * SLOW_T + 0.1 * np.sin(2 * np.pi * 10e3 * SLOW_T)
    fit = sv.relative_fit(FAST_T, v275, SLOW_T, v109)
    assert fit["gain"] == pytest.approx(gain, rel=0.02)
    assert fit["drift"] == pytest.approx(drift, abs=0.02)
    # recovered here on noise-free synthetic data only; on real records the
    # 1 ms-binned lag is often unconstrained (see in_gain_population)
    assert fit["lag"] == pytest.approx(lag, abs=10e-6)
    assert fit["r2"] > 0.99


def test_unbinned_alias_would_bias_r2(sv, monkeypatch):
    """The 1 ms binning is what makes R^2 measure the chain, not the pickup."""
    current = _plasma_current(FAST_T)
    v275 = 2e-3 * np.gradient(current, FAST_T)
    ideal = np.interp(SLOW_T, FAST_T, 2e-3 * (current - current[0]), left=0.0)
    v109 = -470.0 * ideal + 0.1 * np.sin(2 * np.pi * 10e3 * SLOW_T)
    binned = sv.relative_fit(FAST_T, v275, SLOW_T, v109)["r2"]
    monkeypatch.setattr(sv, "FIT_BIN_S", 4e-5)
    unbinned = sv.relative_fit(FAST_T, v275, SLOW_T, v109)["r2"]
    assert binned > 0.99 > unbinned


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"pair_status": ""}, ""),
        ({"pair_status": "fitted", "fit_gain_per_s": -478.0, "fit_r2": 0.99,
          "peak_abs_109_v": 0.5}, "consistent"),
        # clipping bias stays inside the band
        ({"pair_status": "fitted_clipped", "fit_gain_per_s": -510.0, "fit_r2": 0.97,
          "peak_abs_109_v": 1.5}, "consistent"),
        # another signal on field 275: wrong sign / magnitude
        ({"pair_status": "fitted", "fit_gain_per_s": 2301.0, "fit_r2": 0.74,
          "peak_abs_109_v": 0.23}, "inconsistent"),
        ({"pair_status": "fitted", "fit_gain_per_s": -478.0, "fit_r2": 0.4,
          "peak_abs_109_v": 0.03}, "small_signal"),
    ],
)
def test_pair_verdict(sv, row, expected):
    assert sv.pair_verdict(row) == expected


def test_signal_floor_precedes_gain_band(sv):
    """A vacuum/PF-only record inside the gain band is not evidence of the chain."""
    row = {"pair_status": "fitted", "fit_gain_per_s": -478.0, "fit_r2": 0.99,
           "peak_abs_109_v": 0.5 * sv.SMALL_SIGNAL_109_V}
    assert sv.pair_verdict(row) == "small_signal"


def test_five_volt_range_rails(sv):
    """Past the 2V rail is not clipping on a 5V record; its own saturation is."""
    lsb = 1.559e-4
    row = sv.ShotRow(shot=1)
    values = np.round(4.0 * np.sin(2 * np.pi * 50 * (FAST_T - 0.26)) / lsb) * lsb
    sv.describe_275(row, FAST_T, values)
    assert row.adc_range_275 == "5V"
    assert row.rail_hits_pos_275 == row.rail_hits_neg_275 == 0

    row = sv.ShotRow(shot=1)
    saturated = np.round(np.clip(6.0 * np.sin(2 * np.pi * 50 * (FAST_T - 0.26)), -4.53, 4.63) / lsb) * lsb
    sv.describe_275(row, FAST_T, saturated)
    assert row.rail_hits_pos_275 > 0 and row.rail_hits_neg_275 > 0


def test_unknown_range_is_never_clipped(sv):
    cached = {"status_275": "active", "lsb_275_v": 1e-3, "rail_hits_pos_275": 49,
              "rail_hits_neg_275": 488, "pair_status": "fitted_clipped"}
    fixed = sv.normalize_row(cached)
    assert fixed["adc_range_275"] == "other"
    assert fixed["pair_status"] == "fitted"


def test_quiet_window_stops_before_an_early_event(sv):
    rng = np.random.default_rng(3)
    values = 0.02 + 4e-3 * rng.standard_normal(FAST_T.size)
    event = (FAST_T >= 0.2675) & (FAST_T < 0.2685)
    values[event] -= 1.0
    mask, short = sv.quiet_mask(FAST_T, values)
    assert not short
    assert FAST_T[mask][-1] < 0.2675 - 0.5 * sv.QUIET_EVENT_MARGIN_S
    assert values[mask].mean() == pytest.approx(0.02, abs=1e-3)


def test_single_rail_sample_is_clipped(sv):
    row = {"status_275": "active", "lsb_275_v": 6.2e-5, "rail_hits_pos_275": 1,
           "rail_hits_neg_275": 0, "pair_status": "fitted"}
    assert sv.normalize_row(row)["pair_status"] == "fitted_clipped"


def test_lag_at_edge_is_out_of_gain_population(sv):
    base = {"pair_status": "fitted", "fit_gain_per_s": -478.0, "fit_r2": 0.99,
            "peak_abs_109_v": 1.0, "adc_range_275": "2V", "fit_lag_s": 0.0}
    assert sv.in_gain_population(base)
    edge = dict(base, fit_lag_s=float(np.max(np.abs(sv.LAG_SEARCH_S))))
    assert not sv.in_gain_population(edge)
    assert not sv.in_gain_population(dict(base, adc_range_275="5V"))
