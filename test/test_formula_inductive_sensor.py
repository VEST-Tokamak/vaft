"""Analytic checks of the inductive-sensor kernels: each one against an independent computation."""

import numpy as np
import pytest

from vaft.formula.constants import MU0
from vaft.formula.inductive_sensor import (
    coil_flux_linkage,
    coil_rlc_peak,
    coil_rlc_resonance,
    coil_rlc_step_response,
    coil_rlc_transfer,
    faraday_emf,
    helmholtz_axial_field,
    integrator_offset_drift,
    integrator_transfer,
    trapezoid_integrator_gain_ratio,
)
from vaft.process.coils_non_axisymmetric import biot_savart_filaments

# a small Mirnov-like coil on a cable into a 50 ohm or high-impedance digitizer
R, L, C = 2.0, 50e-6, 2e-9


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("kernel, real_args", [
    (coil_flux_linkage, (1.0, 0.5, 3)),
    (faraday_emf, (1.0, 3)),
    (coil_rlc_transfer, (R, L, C, 50.0)),
    (coil_rlc_resonance, (R, L, C, 50.0)),
    (coil_rlc_peak, (R, L, C, 50.0)),
    (coil_rlc_step_response, (0.01, R, L, C, 50.0)),
    (integrator_transfer, (1e-3, 0.1)),
    (integrator_offset_drift, (0.01, 1e-3, 1e-3, 0.1)),
    (trapezoid_integrator_gain_ratio, (1.0, 100.0)),
    (helmholtz_axial_field, (2.0, 20, 0.1, 0.0)),
])
@pytest.mark.parametrize("value", [
    1 + 2j,
    np.complex64(1 + 2j),
    np.complex128(1 + 0j),
    np.array(1 + 2j),
    np.array([1.0, 1 + 2j]),
    np.array(np.complex64(1 + 2j), dtype=object),
    np.array([1.0, np.complex128(1 + 2j)], dtype=object),
])
def test_real_arguments_reject_complex_before_casting(kernel, real_args, value):
    prefix = (1j,) if kernel in (coil_rlc_transfer, integrator_transfer) else ()
    for index in range(len(real_args)):
        args = list(real_args)
        args[index] = value
        with pytest.raises(TypeError, match="real"):
            kernel(*prefix, *args)


def test_real_object_arrays_broadcast_with_real_scalars_and_vectors():
    field = np.array([[1], [np.float32(-2)]], dtype=object)
    flux = coil_flux_linkage(field, [0.5, 1.0], np.int64(4))
    np.testing.assert_array_equal(flux, [[2.0, 4.0], [-4.0, -8.0]])
    np.testing.assert_array_equal(faraday_emf(field, [2, 3]), [[-2.0, -3.0], [4.0, 6.0]])


def test_transfer_phase_for_positive_i_omega_t():
    s = np.complex128(2j)
    # At omega = 2 the open coil denominator is 1 - 1/2 + i/2.
    assert coil_rlc_transfer(s, np.float64(1), 0.5, 0.25) == pytest.approx(1 - 1j)
    assert integrator_transfer(s, np.array(0.5, dtype=object)) == pytest.approx(-1j)


def test_faraday_of_a_sinusoidal_field_is_minus_n_a_omega_cos():
    t = np.linspace(0.0, 1e-3, 20001)
    omega, b0, area, turns = 2 * np.pi * 10e3, 1e-3, 1e-4, 30
    flux_per_turn = coil_flux_linkage(b0 * np.sin(omega * t), area)  # one turn
    v = faraday_emf(np.gradient(flux_per_turn, t), turns)
    expected = -turns * area * b0 * omega * np.cos(omega * t)
    assert np.allclose(v[5:-5], expected[5:-5], atol=1e-4 * np.max(np.abs(expected)))
    assert coil_flux_linkage(2.0, 0.5, 3) == pytest.approx(3.0)


def test_rlc_transfer_matches_its_resonance_parameters_off_the_axis():
    s = np.array([1e3 + 2e5j, -4e4 + 7e6j, 3e5 - 1e6j])
    for r_load in (np.inf, 50.0, 1e4):
        f0, zeta, k = coil_rlc_resonance(R, L, C, r_load)
        w0 = 2 * np.pi * f0
        second_order = k * w0**2 / (s**2 + 2 * zeta * w0 * s + w0**2)
        assert np.allclose(coil_rlc_transfer(s, R, L, C, r_load), second_order, rtol=1e-12)
        assert coil_rlc_transfer(0.0, R, L, C, r_load) == pytest.approx(k)
        # real elements: H(s*) = H(s)*, so the gain carries no Fourier sign
        assert np.allclose(coil_rlc_transfer(np.conj(s), R, L, C, r_load),
                           np.conj(coil_rlc_transfer(s, R, L, C, r_load)))


def test_finite_load_transfer_is_the_series_shunt_voltage_divider():
    s = 2j * np.pi * np.logspace(2, 8, 60)
    for r_load in (50.0, 1e4):
        z_shunt = r_load / (1 + s * r_load * C)             # C parallel to R_L
        divider = z_shunt / (R + s * L + z_shunt)
        assert np.allclose(coil_rlc_transfer(s, R, L, C, r_load), divider, rtol=1e-12)


def test_ideal_integrator_is_singular_only_at_zero():
    assert integrator_transfer(0.0, 1e-3) == complex(np.inf, 0.0)
    assert np.isfinite(integrator_transfer(0.0, 1e-3, 1e-2))


def test_open_load_resonance_is_the_lc_frequency_and_rings_at_one_over_two_zeta():
    f0, zeta, k = coil_rlc_resonance(R, L, C)
    assert f0 == pytest.approx(1 / (2 * np.pi * np.sqrt(L * C)))
    assert zeta == pytest.approx(0.5 * R * np.sqrt(C / L)) and k == 1.0
    assert abs(coil_rlc_transfer(2j * np.pi * f0, R, L, C)) == pytest.approx(1 / (2 * zeta))
    # the same transfer from the textbook series form, never through the resonance parameters
    w = 2j * np.pi * np.logspace(3, 8, 50)
    z_c = 1 / (w * C)
    assert np.allclose(coil_rlc_transfer(w, R, L, C), z_c / (R + w * L + z_c))
    with pytest.raises(ValueError):
        coil_rlc_resonance(R, L, 0.0)


def test_a_matched_load_damps_the_resonance():
    _, zeta_open, _ = coil_rlc_resonance(R, L, C)
    r_match = np.sqrt(L / C) / 2 ** 0.5  # near-critical load: zeta ~ 1/sqrt2 here
    _, zeta_matched, _ = coil_rlc_resonance(R, L, C, r_match)
    assert zeta_open < 0.1 < 0.5 < zeta_matched < 1.0


def test_integrators_reduce_to_the_ideal_and_the_rc_forms():
    s = 2j * np.pi * np.logspace(0, 6, 40)
    assert np.allclose(integrator_transfer(s, 1e-3), 1 / (s * 1e-3))
    assert np.allclose(integrator_transfer(s, 1e-3, 1e-3), 1 / (1 + s * 1e-3))
    # a leaky integrator integrates above its corner and is flat below it
    tau_int, tau_leak = 1e-4, 1e-1
    assert abs(integrator_transfer(0.0, tau_int, tau_leak)) == pytest.approx(tau_leak / tau_int)
    high = 2j * np.pi * 1e5
    assert integrator_transfer(high, tau_int, tau_leak) == pytest.approx(1 / (high * tau_int), rel=1e-3)


def test_offset_drift_solves_the_integrator_ode():
    t = np.linspace(0.0, 0.5, 50001)
    v_off, tau_int, tau_leak = 1e-3, 1e-3, 0.1
    leaky = integrator_offset_drift(t, v_off, tau_int, tau_leak)
    # dV/dt = V_off / tau_int - V / tau_leak, by finite difference
    residual = np.gradient(leaky, t) - (v_off / tau_int - leaky / tau_leak)
    assert np.max(np.abs(residual[1:-1])) < 1e-6 * v_off / tau_int
    assert leaky[-1] == pytest.approx(v_off * tau_leak / tau_int, rel=1e-2)  # saturated after 5 tau_leak
    ideal = integrator_offset_drift(t, v_off, tau_int)
    assert np.allclose(ideal, v_off * t / tau_int)
    assert np.all(leaky <= ideal + 1e-15)
    assert integrator_offset_drift(-1.0, v_off, tau_int) == 0.0


def test_trapezoid_ratio_is_the_discrete_transfer_over_the_ideal_and_real():
    fs = 1e6
    f = np.linspace(1.0, 0.45 * fs, 200)
    T = 1 / fs
    for sign in (+1, -1):  # either Fourier sign: z = exp(+-i omega T), s = +-i omega
        z = np.exp(sign * 2j * np.pi * f * T)
        h_trap = 0.5 * T * (1 + 1 / z) / (1 - 1 / z)
        ratio = h_trap * (sign * 2j * np.pi * f)
        assert np.allclose(ratio.imag, 0.0, atol=1e-9)
        assert np.allclose(ratio.real, trapezoid_integrator_gain_ratio(f, fs), rtol=1e-9)
    assert trapezoid_integrator_gain_ratio(0.0, fs) == 1.0
    assert trapezoid_integrator_gain_ratio(0.1 * fs, fs) == pytest.approx(1 - (0.1 * np.pi) ** 2 / 3, abs=2e-3)
    with pytest.raises(ValueError):
        trapezoid_integrator_gain_ratio(0.5 * fs, fs)


def test_helmholtz_field_matches_biot_savart_and_is_flat_at_the_centre():
    a, turns, current = 0.1, 20, 2.0
    centre = helmholtz_axial_field(current, turns, a)
    assert centre == pytest.approx((4 / 5) ** 1.5 * MU0 * turns * current / a)
    angles = np.linspace(0.0, 2 * np.pi, 2001)
    loops = [np.c_[a * np.cos(angles), a * np.sin(angles), np.full_like(angles, z0)] for z0 in (-a / 2, a / 2)]
    for loop in loops:
        loop[-1] = loop[0]
    z = np.array([0.0, 0.02, -0.05, 0.3])
    probes = np.c_[np.zeros_like(z), np.zeros_like(z), z]
    b = biot_savart_filaments(loops, [turns * current] * 2, probes)
    assert np.allclose(b[:, 2], helmholtz_axial_field(current, turns, a, z), rtol=1e-5)
    # no z^2 term: the field is uniform to fourth order at the centre
    h = 1e-3
    curvature = (helmholtz_axial_field(current, turns, a, h) - 2 * centre + helmholtz_axial_field(current, turns, a, -h))
    assert abs(curvature) < 1e-6 * centre


# a coil with a strong and a weak resonance, open and loaded: R, L, C, R_L
_PEAK_CASES = [(10.0, 1e-4, 1e-9, np.inf), (100.0, 1e-4, 1e-9, np.inf), (10.0, 1e-4, 1e-9, 2e3), (5.0, 1e-4, 1e-9, 600.0)]


@pytest.mark.parametrize("r, ell, c, r_load", _PEAK_CASES)
def test_coil_rlc_peak_is_the_maximum_of_the_loaded_transfer(r, ell, c, r_load):
    f0, zeta, _ = coil_rlc_resonance(r, ell, c, r_load)
    f = np.linspace(1e-3, 2.0, 400001) * f0
    gain = np.abs(coil_rlc_transfer(2j * np.pi * f, r, ell, c, r_load))
    f_peak, peak = coil_rlc_peak(r, ell, c, r_load)
    if zeta < 2**-0.5:
        assert f_peak == pytest.approx(f[np.argmax(gain)], rel=1e-4)
        assert peak == pytest.approx(gain.max(), rel=1e-8)
        assert f_peak < f0
    else:
        assert f_peak == 0.0 and np.all(np.diff(gain) < 0)


def _rlc_ode(r, ell, c, r_load, t):
    """Integrate L di/dt = 1 - R i - v, C dv/dt = i - v/R_L from rest for a unit EMF step."""
    from scipy.integrate import solve_ivp

    g = 0.0 if np.isinf(r_load) else 1.0 / r_load
    rhs = lambda _, y: [(1.0 - r * y[0] - y[1]) / ell, (y[0] - g * y[1]) / c]
    sol = solve_ivp(rhs, (0.0, t[-1]), [0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-13, method="DOP853")
    return sol.y[1]


@pytest.mark.parametrize("r, ell, c, r_load", _PEAK_CASES + [(632.4555320336759, 1e-4, 1e-9, np.inf),
                                                              (2000.0, 1e-4, 1e-9, np.inf)])
def test_coil_rlc_step_response_solves_the_circuit_ode(r, ell, c, r_load):
    f0, zeta, dc = coil_rlc_resonance(r, ell, c, r_load)
    t = np.linspace(0.0, 30.0 / f0, 3001)
    y = coil_rlc_step_response(t, r, ell, c, r_load)
    assert np.allclose(y, _rlc_ode(r, ell, c, r_load, t), atol=1e-7)
    w0 = 2 * np.pi * f0
    slowest = w0 * (zeta - np.sqrt(zeta**2 - 1)) if zeta > 1 else zeta * w0   # the slowest decay rate
    assert coil_rlc_step_response(50.0 / slowest, r, ell, c, r_load) == pytest.approx(dc, rel=1e-12, abs=1e-12)
    assert coil_rlc_step_response(-1.0, r, ell, c, r_load) == 0.0


def test_heavily_overdamped_step_response_keeps_its_slow_pole():
    # R = 2e8, L = C = 1, open load: zeta = 1e8, and the response is the RC
    # charge 1 - exp(-t/(RC)) up to O(1/R^2) corrections.
    r = 2e8
    t = r * np.array([0.0, 0.01, 1.0, 5.0, 40.0])
    y = coil_rlc_step_response(t, r, 1.0, 1.0)
    assert np.allclose(y, -np.expm1(-t / r), rtol=0.0, atol=1e-12)
