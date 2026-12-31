"""Inductive magnetic sensors: Faraday pick-up, coil circuit, integrator and calibration field.

The chain every inductive magnetic diagnostic shares -- a pick-up coil, a
flux loop or a Rogowski coil -- before any machine knows which: the coil
turns a changing flux into a voltage, its own inductance, resistance and
the capacitance of winding and cable shape that voltage, an analog or
digital integrator turns it back into flux, and a Helmholtz pair supplies
the known field it is calibrated against.  The voltage is what is
measured; field, flux and current are inferred from it through every one
of these steps.

The frequency-domain kernels take the Laplace variable ``s`` rather than a
frequency, so they carry no Fourier sign convention: a transfer function
of real circuit elements obeys $H(s^*) = H(s)^*$, its magnitude on the
imaginary axis is the same whichever sign a convention gives the
frequency, and only its phase needs one.  Machine-specific inversions
(VEST's leaky Rogowski integrator) belong to the processing layer, not
here.

Only the Laplace variable ``s`` accepts complex values.  All other inputs
must be real.  Complex scalars and array elements raise ``TypeError``
even when their imaginary part is zero.

Notation
--------
s        : Laplace variable, $e^{st}$ time dependence            [1/s]
N        : number of turns                                       [-]
A        : area of one turn                                      [m^2]
R        : series resistance of the coil and its leads           [ohm]
L        : self-inductance of the coil                           [H]
C        : shunt capacitance of winding and cable                [F]
R_L      : load (input) resistance of the acquisition            [ohm]
tau_int  : integration time constant                             [s]
tau_leak : leak time constant of a lossy integrator              [s]
f_s      : sample rate of a digital integrator                   [Hz]
"""

from __future__ import annotations

import numpy as np

from vaft.formula.constants import MU0

__all__ = [
    "coil_flux_linkage",
    "coil_rlc_peak",
    "coil_rlc_resonance",
    "coil_rlc_step_response",
    "coil_rlc_transfer",
    "faraday_emf",
    "helmholtz_axial_field",
    "integrator_offset_drift",
    "integrator_transfer",
    "trapezoid_integrator_gain_ratio",
]


def _require_real(value):
    """Check before casting, since NumPy can discard the imaginary part."""
    array = np.asarray(value)
    if np.iscomplexobj(array) or (
        array.dtype.kind == "O" and any(np.iscomplexobj(item) for item in array.flat)
    ):
        raise TypeError("Expected real input. Only the Laplace variable s may be complex.")


def _real_array(value):
    _require_real(value)
    return np.asarray(value, dtype=float)


def _real_scalar(value):
    _require_real(value)
    return float(value)


def coil_flux_linkage(b_normal, area, turns=1.0):
    r"""Flux linked by a pick-up coil in a uniform normal field.

    Definition: $\Lambda = N A B_n$, the field component along the coil
    normal times the effective area $N A$.

    Parameters
    ----------
    b_normal : float or ndarray
        Field component along the coil normal, uniform over the turn [T].
    area : float or ndarray
        Area of one turn [m^2].
    turns : float or ndarray
        Number of turns [-].

    Returns
    -------
    float or ndarray
        Linked flux $N A B_n$ [Wb].

    Assumptions
    -----------
    The field is uniform over the coil.  A field that varies across the
    coil is averaged by it: the coil reads the area mean of $B_n$, which is
    the finite-aperture effect a probe array must model.

    References
    ----------
    .. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
       Cambridge University Press (2002), ch. 2.
    """
    return _real_array(turns) * _real_array(area) * _real_array(b_normal)


def faraday_emf(flux_rate, turns=1.0):
    r"""Open-circuit voltage of a coil from the rate of change of its flux (Faraday's law).

    Definition: $V = -N\,\mathrm{d}\Phi/\mathrm{d}t$.

    Parameters
    ----------
    flux_rate : float or ndarray
        Rate of change of the flux through one turn [Wb/s].
    turns : float or ndarray
        Number of turns [-].

    Returns
    -------
    float or ndarray
        Induced electromotive force [V].

    Convention
    ----------
    The voltage is positive in the circulation that is right-handed about
    the normal along which $\Phi$ is counted (Lenz's law gives the minus
    sign).  Which coil terminal that is, is a wiring fact the formula
    cannot know: a polarity error is a sign flip of the whole channel.

    References
    ----------
    .. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
       Cambridge University Press (2002), ch. 2.
    """
    return -_real_array(turns) * _real_array(flux_rate)


def coil_rlc_transfer(s, resistance, inductance, capacitance, load_resistance=np.inf):
    r"""Voltage transfer of a pick-up coil, its shunt capacitance and the acquisition load.

    Definition: the coil is its EMF in series with $R$ and $L$; the
    winding and cable capacitance $C$ and the load $R_L$ are in parallel
    across the output, so

    $H(s) = V_\mathrm{out}/V_\mathrm{emf}
    = R_L / \left[(R + sL)(1 + s R_L C) + R_L\right]$,

    which is $1/(1 + sRC + s^2 LC)$ for an open load.

    Parameters
    ----------
    s : complex or ndarray
        Laplace variable; $s = 2\pi i f$ for a sinusoid under the
        $e^{+i\omega t}$ convention [1/s].
    resistance : float
        Series resistance $R$ of coil and leads [ohm].
    inductance : float
        Self-inductance $L$ of the coil [H].
    capacitance : float
        Shunt capacitance $C$ of winding and cable [F].
    load_resistance : float
        Load resistance $R_L$; ``inf`` for an open (high-impedance) input [ohm].

    Returns
    -------
    complex or ndarray
        Output voltage over EMF [-].

    Convention
    ----------
    Written in the Laplace variable with time dependence $e^{st}$, so no
    Fourier sign enters: the gain $|H|$ at frequency $f$ is
    ``abs(coil_rlc_transfer(2j*pi*f, ...))`` whichever sign a convention
    gives the frequency, because $H(s^*) = H(s)^*$ for real elements.
    Only the phase needs a convention ($s = +i\omega$ for $e^{+i\omega t}$,
    $s = -i\omega$ for $e^{-i\omega t}$).

    Assumptions
    -----------
    Lumped elements: the cable is short against the wavelength, so its
    distributed capacitance acts as one shunt $C$; the coil's
    inter-winding capacitance adds to it.  Mutual coupling to nearby
    conductors is left out.

    References
    ----------
    .. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
       Cambridge University Press (2002), ch. 2.
    .. [2] E. J. Strait, "Magnetic diagnostic system of the DIII-D
       tokamak", Rev. Sci. Instrum. 77, 023502 (2006).
    """
    s = np.asarray(s, dtype=complex)
    r, ell, c = _real_scalar(resistance), _real_scalar(inductance), _real_scalar(capacitance)
    r_load = _real_scalar(load_resistance)
    if np.isinf(r_load):
        return 1.0 / (1.0 + s * r * c + s * s * ell * c)
    return r_load / ((r + s * ell) * (1.0 + s * r_load * c) + r_load)


def coil_rlc_resonance(resistance, inductance, capacitance, load_resistance=np.inf):
    r"""Natural frequency, damping ratio and DC gain of the coil circuit of :func:`coil_rlc_transfer`.

    Definition: the denominator of $H(s)$ written as
    $\omega_0^2 + 2\zeta\omega_0 s + s^2$ gives
    $\omega_0^2 = (R + R_L)/(L C R_L)$ and
    $2\zeta\omega_0 = (L + R R_L C)/(L C R_L)$; for an open load
    $\omega_0 = 1/\sqrt{LC}$ and $\zeta = (R/2)\sqrt{C/L}$.  The DC gain is
    $R_L/(R + R_L)$.

    Parameters
    ----------
    resistance : float
        Series resistance $R$ of coil and leads [ohm].
    inductance : float
        Self-inductance $L$ of the coil [H].
    capacitance : float
        Shunt capacitance $C$ of winding and cable [F].
    load_resistance : float
        Load resistance $R_L$; ``inf`` for an open input [ohm].

    Returns
    -------
    f0 : float
        Undamped natural frequency $\omega_0/2\pi$ [Hz].
    zeta : float
        Damping ratio; below $1/\sqrt{2}$ the gain peaks near $f_0$ [-].
    dc_gain : float
        Gain at zero frequency [-].

    Physical interpretation
    -----------------------
    Below $f_0$ the coil reads $-N\,\mathrm{d}\Phi/\mathrm{d}t$ faithfully;
    near $f_0$ an underdamped coil rings and its gain peaks, and above it
    the signal is shunted away.  A matched load ($\zeta \approx 1/\sqrt 2$)
    trades a little low-frequency gain for a flat band up to $f_0$.

    References
    ----------
    .. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
       Cambridge University Press (2002), ch. 2.
    """
    r, ell, c = _real_scalar(resistance), _real_scalar(inductance), _real_scalar(capacitance)
    r_load = _real_scalar(load_resistance)
    if not (ell > 0 and c > 0 and r >= 0 and r_load > 0):
        raise ValueError("need L > 0, C > 0, R >= 0 and R_L > 0")
    if np.isinf(r_load):
        omega0 = 1.0 / np.sqrt(ell * c)
        return omega0 / (2 * np.pi), 0.5 * r * np.sqrt(c / ell), 1.0
    omega0 = np.sqrt((r + r_load) / (ell * c * r_load))
    zeta = (ell + r * r_load * c) / (ell * c * r_load) / (2.0 * omega0)
    return omega0 / (2 * np.pi), zeta, r_load / (r + r_load)


def coil_rlc_peak(resistance, inductance, capacitance, load_resistance=np.inf):
    r"""Frequency and height of the gain peak of the coil circuit of :func:`coil_rlc_transfer`.

    Definition: with $f_0$, $\zeta$ and the DC gain $K$ of
    :func:`coil_rlc_resonance`, $H(s) = K\omega_0^2/(s^2 + 2\zeta\omega_0 s
    + \omega_0^2)$ for any load, and $|H(i\omega)|$ peaks at
    $f_\mathrm{peak} = f_0\sqrt{1 - 2\zeta^2}$ with height
    $K/(2\zeta\sqrt{1 - \zeta^2})$ when $\zeta < 1/\sqrt2$.  For
    $\zeta \ge 1/\sqrt2$ the gain falls monotonically from $K$ at $f = 0$.

    Parameters
    ----------
    resistance : float
        Series resistance $R$ of coil and leads [ohm].
    inductance : float
        Self-inductance $L$ of the coil [H].
    capacitance : float
        Shunt capacitance $C$ of winding and cable [F].
    load_resistance : float
        Load resistance $R_L$; ``inf`` for an open input [ohm].

    Returns
    -------
    f_peak : float
        Frequency of the largest gain; 0 when there is no resonant peak [Hz].
    peak_gain : float
        The largest gain $|H|$ [-].

    Physical interpretation
    -----------------------
    The peak sits *below* the undamped natural frequency $f_0$, and only
    approaches it as $\zeta \to 0$; at $f_0$ itself the gain is
    $K/2\zeta$.  Finite loading changes $f_0$, $\zeta$ and $K$ but not the
    form of these expressions, because the loaded circuit is still a
    second-order low-pass with a constant numerator.

    References
    ----------
    .. [1] K. Ogata, *Modern Control Engineering*, 5th ed., Prentice Hall
       (2010), sec. 7-2: resonant peak and resonant frequency of a
       second-order system.
    """
    f0, zeta, gain = coil_rlc_resonance(resistance, inductance, capacitance, load_resistance)
    if zeta >= 1.0 / np.sqrt(2.0) - 1e-12:      # the Butterworth boundary, robust to round-off
        return 0.0, gain
    return f0 * np.sqrt(1.0 - 2.0 * zeta**2), gain / (2.0 * zeta * np.sqrt(1.0 - zeta**2))


def coil_rlc_step_response(time, resistance, inductance, capacitance, load_resistance=np.inf):
    r"""Output of the coil circuit of :func:`coil_rlc_transfer` after a unit step of the coil EMF.

    Definition: the inverse Laplace transform of $H(s)/s$ with
    $H = K\omega_0^2/(s^2 + 2\zeta\omega_0 s + \omega_0^2)$, starting from rest:
    $y = K[1 - e^{-\zeta\omega_0 t}(\cos\omega_d t + \zeta\omega_0/\omega_d
    \sin\omega_d t)]$ with $\omega_d = \omega_0\sqrt{1 - \zeta^2}$ for
    $\zeta < 1$, $y = K[1 - (1 + \omega_0 t)e^{-\omega_0 t}]$ for
    $\zeta = 1$, and $y = K[1 - (p_2 e^{p_1 t} - p_1 e^{p_2 t})/(p_2 - p_1)]$
    with $p_{1,2} = -\omega_0(\zeta \mp \sqrt{\zeta^2 - 1})$ for $\zeta > 1$.

    Parameters
    ----------
    time : array_like
        Time since the step; zero output before it [s].
    resistance : float
        Series resistance $R$ of coil and leads [ohm].
    inductance : float
        Self-inductance $L$ of the coil [H].
    capacitance : float
        Shunt capacitance $C$ of winding and cable [F].
    load_resistance : float
        Load resistance $R_L$; ``inf`` for an open input [ohm].

    Returns
    -------
    ndarray
        Output voltage per volt of EMF step [-].

    Physical interpretation
    -----------------------
    The input is the coil's EMF, not the field: an EMF step is a field
    *ramp*.  An underdamped circuit overshoots and rings at $\omega_d$ --
    the time-domain face of the Bode peak -- inside an envelope
    $e^{-\zeta\omega_0 t}$; an overdamped one creeps to $K$ without
    overshoot.

    References
    ----------
    .. [1] K. Ogata, *Modern Control Engineering*, 5th ed., Prentice Hall
       (2010), sec. 5-3: unit-step response of second-order systems.
    """
    f0, zeta, gain = coil_rlc_resonance(resistance, inductance, capacitance, load_resistance)
    w0 = 2.0 * np.pi * f0
    t = _real_array(time)
    tp = np.maximum(t, 0.0)
    if np.isclose(zeta, 1.0, rtol=0.0, atol=1e-12):
        y = 1.0 - (1.0 + w0 * tp) * np.exp(-w0 * tp)
    elif zeta < 1.0:
        wd = w0 * np.sqrt(1.0 - zeta**2)
        y = 1.0 - np.exp(-zeta * w0 * tp) * (np.cos(wd * tp) + zeta * w0 / wd * np.sin(wd * tp))
    else:
        root = np.sqrt(zeta**2 - 1.0)
        # zeta - root cancels catastrophically for zeta >> 1; since
        # (zeta - root)(zeta + root) = 1, take the slow pole as -w0/(zeta + root).
        p1, p2 = -w0 / (zeta + root), -w0 * (zeta + root)
        y = 1.0 - (p2 * np.exp(p1 * tp) - p1 * np.exp(p2 * tp)) / (p2 - p1)
    return np.where(t < 0.0, 0.0, gain * y)


def integrator_transfer(s, tau_int, tau_leak=np.inf):
    r"""Transfer function of an ideal or leaky integrator.

    Definition: $H(s) = 1/\left[\tau_\mathrm{int}\,(s + 1/\tau_\mathrm{leak})\right]$:
    the ideal integrator $1/(s\tau_\mathrm{int})$ for
    $\tau_\mathrm{leak} \to \infty$, and the passive RC integrator
    $1/(1 + sRC)$ for $\tau_\mathrm{int} = \tau_\mathrm{leak} = RC$.

    Parameters
    ----------
    s : complex or ndarray
        Laplace variable [1/s].
    tau_int : float
        Integration time constant ($RC$ of the integrating stage) [s].
    tau_leak : float
        Leak time constant; ``inf`` for an ideal integrator [s].

    Returns
    -------
    complex or ndarray
        Output over input voltage [-].

    Convention
    ----------
    Laplace variable with $e^{st}$ time dependence, as in
    :func:`coil_rlc_transfer`: the gain is convention-free, the phase
    needs $s = \pm i\omega$ to be chosen.  The ideal integrator is
    singular at $s = 0$ and returns a real infinity there.  An inverting active stage
    multiplies by $-1$; that sign is wiring, not included here.

    Physical interpretation
    -----------------------
    Above $1/(2\pi\tau_\mathrm{leak})$ the leaky integrator integrates;
    below it, it is a constant gain $\tau_\mathrm{leak}/\tau_\mathrm{int}$
    and slow flux changes are lost -- the price paid to bound the drift of
    :func:`integrator_offset_drift`.

    References
    ----------
    .. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
       Cambridge University Press (2002), ch. 2.
    """
    s = np.asarray(s, dtype=complex)
    tau_leak = _real_scalar(tau_leak)
    leak = 0.0 if np.isinf(tau_leak) else 1.0 / tau_leak
    denominator = _real_scalar(tau_int) * (s + leak)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denominator == 0, complex(np.inf, 0.0), 1.0 / np.where(denominator == 0, 1.0, denominator))
    return out if out.ndim else complex(out)


def integrator_offset_drift(time, offset_voltage, tau_int, tau_leak=np.inf):
    r"""Output drift of an integrator fed a constant input offset from $t = 0$.

    Definition: $V_\mathrm{out}(t) = V_\mathrm{off}\,t/\tau_\mathrm{int}$ for
    an ideal integrator; $V_\mathrm{off}\,(\tau_\mathrm{leak}/\tau_\mathrm{int})
    \left(1 - e^{-t/\tau_\mathrm{leak}}\right)$ for a leaky one, which
    saturates at $V_\mathrm{off}\tau_\mathrm{leak}/\tau_\mathrm{int}$.

    Parameters
    ----------
    time : float or ndarray
        Time since integration started; negative times give zero [s].
    offset_voltage : float
        Constant input offset (amplifier offset, thermoelectric or
        digitizer bias) [V].
    tau_int : float
        Integration time constant [s].
    tau_leak : float
        Leak time constant; ``inf`` for an ideal integrator [s].

    Returns
    -------
    float or ndarray
        Integrator output error [V].

    Physical interpretation
    -----------------------
    An ideal integrator turns any constant offset into a ramp that grows
    without bound, which is why long-pulse magnetics needs drift
    compensation or a pre-shot offset measurement.  A leak bounds the
    error but forgets slow signals in the same way.

    References
    ----------
    .. [1] I. H. Hutchinson, *Principles of Plasma Diagnostics*, 2nd ed.,
       Cambridge University Press (2002), ch. 2.
    .. [2] E. J. Strait, "Magnetic diagnostic system of the DIII-D
       tokamak", Rev. Sci. Instrum. 77, 023502 (2006).
    """
    t = np.clip(_real_array(time), 0.0, None)
    v, tau = _real_scalar(offset_voltage), _real_scalar(tau_int)
    leak = _real_scalar(tau_leak)
    if np.isinf(leak):
        return v * t / tau
    return v * (leak / tau) * -np.expm1(-t / leak)


def trapezoid_integrator_gain_ratio(frequency, sample_rate):
    r"""Gain of a trapezoidal digital integrator relative to the ideal one, for a sinusoid.

    Definition: the trapezoid rule is $H(z) = (T/2)(1 + z^{-1})/(1 - z^{-1})$
    with $T = 1/f_s$; on $z = e^{sT}$, $s = \pm i\omega$, its ratio to $1/s$
    is real, $x\cot x$ with $x = \pi f/f_s$.

    Parameters
    ----------
    frequency : float or ndarray
        Signal frequency, $0 \le f < f_s/2$ [Hz].
    sample_rate : float
        Sample rate $f_s$ [Hz].

    Returns
    -------
    float or ndarray
        Digital over ideal integrator gain; 1 at DC, tending to 0 as $f \\to f_s/2$ [-].

    Physical interpretation
    -----------------------
    The trapezoid rule adds no phase error -- the ratio is real for either
    sign of the frequency -- but its gain falls as $1 - x^2/3$, so a signal
    at a tenth of the sample rate is integrated 3 % low.  Content above
    $f_s/2$ is not integrated wrongly but aliased: it must be filtered out
    before sampling.

    References
    ----------
    .. [1] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal
       Processing*, 3rd ed., Pearson (2010), bilinear transformation.
    """
    x = np.pi * _real_array(frequency) / _real_scalar(sample_rate)
    if np.any(np.abs(x) >= np.pi / 2):
        raise ValueError("frequency must lie below the Nyquist frequency sample_rate / 2")
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(x == 0.0, 1.0, x / np.tan(np.where(x == 0.0, 1.0, x)))
    return ratio if ratio.ndim else float(ratio)


def helmholtz_axial_field(current, turns, radius, z=0.0):
    r"""On-axis field of a Helmholtz pair, two coaxial coils one radius apart.

    Definition: with the coils at $z = \pm a/2$,

    $B_z(z) = \tfrac12\mu_0 N I a^2 \left\{[a^2 + (z - a/2)^2]^{-3/2}
    + [a^2 + (z + a/2)^2]^{-3/2}\right\}$,

    which is $(4/5)^{3/2}\mu_0 N I/a$ at the centre.

    Parameters
    ----------
    current : float or ndarray
        Current in each coil [A].
    turns : float
        Turns per coil $N$ [-].
    radius : float
        Coil radius $a$, also the coil separation [m].
    z : float or ndarray
        Axial position from the midpoint [m].

    Returns
    -------
    float or ndarray
        Axial field on the axis [T].

    Physical interpretation
    -----------------------
    The separation $a$ cancels the curvature of the field at the centre,
    so the field has no $z^2$ term there and first deviates as $z^4$: the known field a
    pick-up coil's effective area $NA$ is calibrated against.

    References
    ----------
    .. [1] J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley
       (1999), sec. 5.5 (field on the axis of a circular loop).
    """
    a = _real_scalar(radius)
    zz = _real_array(z)
    pref = 0.5 * MU0 * _real_scalar(turns) * _real_array(current) * a * a
    return pref * ((a * a + (zz - 0.5 * a) ** 2) ** -1.5 + (a * a + (zz + 0.5 * a) ** 2) ** -1.5)
