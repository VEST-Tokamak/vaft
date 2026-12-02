"""Offline checks for the #2516 integrator-tail correction (no SQL access).

Synthetic truth: a leaky integrator with a known time constant, driven by a
known current, optionally with a step added at the discharge end. The
correction must recover the current through the discharge and return the
step it removed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "workflow" / "rogowski_integrator" / "correct_ip_tail.py"
)

T = np.linspace(0.0, 1.0, 25_000)


@pytest.fixture(scope="module")
def ct():
    spec = importlib.util.spec_from_file_location("correct_ip_tail", SCRIPT)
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


def _current(t, peak=250e3):
    up = np.clip((t - 0.28) / 0.015, 0.0, 1.0)
    down = np.clip(1.0 - (t - 0.305) / 0.004, 0.0, 1.0)
    return peak * np.sin(0.5 * np.pi * up) ** 2 * down


def _leaky(t, current, tau):
    """Output of dy/dt = dI/dt - y/tau (unit gain), forward Euler on a fine grid."""
    fine = np.linspace(t[0], t[-1], 20 * t.size)
    drive = np.gradient(np.interp(fine, t, current), fine)
    y = np.zeros_like(fine)
    dt = fine[1] - fine[0]
    for i in range(1, fine.size):
        y[i] = y[i - 1] + dt * (drive[i - 1] - y[i - 1] / tau)
    return np.interp(t, fine, y)


def test_leak_inverse_recovers_the_ideal_integral(ct):
    tau = 1.8
    current = _current(T)
    measured = _leaky(T, current, tau)
    # the leak leaves a negative tail of about -int(I)/tau
    assert measured[T > 0.4].mean() < -0.5e3
    recovered = ct.leak_inverse(T, measured, tau, t0=0.0)
    assert np.max(np.abs(recovered - current)) < 0.01 * current.max()


def test_step_removal_returns_the_step_and_zeroes_after_end(ct):
    tau, step = 1.8, -10e3
    current = _current(T)
    measured = _leaky(T, current, tau)
    ends = ct.discharge_end(T, current)
    t_end = T[ends[1]]
    # a step created at the end, then held and leaked by the integrator
    measured = measured + np.where(T >= t_end, step * np.exp(-(T - t_end) / tau), 0.0)
    leak = ct.leak_inverse(T, measured, tau, t0=0.0)
    final, fitted_step = ct.remove_step(T, leak, t_end)
    assert fitted_step == pytest.approx(step, rel=0.02)
    flat = ct.window_mean(T, final, t_end, ct.FLAT_WINDOW_S)
    assert abs(flat) < 0.01 * abs(step)
    # nothing changes before the end except through the leak term
    pre = T < t_end
    assert np.max(np.abs(final[pre] - leak[pre])) == 0.0


def test_wrong_tau_leaves_a_slope_the_flatness_window_sees(ct):
    """The flatness metric is what tests tau; a wrong tau must show there."""
    true_tau, step = 1.8, -10e3
    current = _current(T)
    t_end = T[ct.discharge_end(T, current)[1]]
    measured = _leaky(T, current, true_tau) + np.where(
        T >= t_end, step * np.exp(-(T - t_end) / true_tau), 0.0)
    good = ct.remove_step(T, ct.leak_inverse(T, measured, true_tau, t0=0.0), t_end)[0]
    bad = ct.remove_step(T, ct.leak_inverse(T, measured, 0.5, t0=0.0), t_end)[0]
    rms = lambda y: ct.window_rms_about_zero(T, y, t_end, ct.FLAT_WINDOW_S)
    assert rms(bad) > 10 * rms(good)


def test_fit_decay_tau(ct):
    t_end = 0.31
    tail = np.where(T >= t_end, -10e3 * np.exp(-(T - t_end) / 1.8), 0.0)
    assert ct.fit_decay_tau(T, tail, t_end) == pytest.approx(1.8, rel=0.02)
    # no negative tail -> no fit
    assert np.isnan(ct.fit_decay_tau(T, -tail, t_end))
    # a tail that does not decay is not given a time constant
    flat = np.where(T >= t_end, -10e3, 0.0)
    assert ct.fit_decay_tau(T, flat, t_end) == np.inf


def test_discharge_end_none_when_never_down(ct):
    assert ct.discharge_end(T, np.linspace(0, 1, T.size)) is None
