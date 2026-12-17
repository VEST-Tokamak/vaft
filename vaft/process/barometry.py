"""Penning ion-gauge signal processing: discharge current to pressure.

A cold-cathode (Penning) gauge measures pressure through the current of a
self-sustained discharge between its electrodes.  Over its calibrated range the
current follows a power law of the pressure, ``I = c * P**g``, so a recorded
current is turned into pressure by inverting that law, and the result is then
smoothed to suppress discharge noise.  These are the steps here, each a plain
function of arrays:

* :func:`penning_pressure_from_current` inverts the power-law calibration;
* :func:`odd_window_span` turns a smoothing width in time into a sample count;
* :func:`moving_mean_omitnan` is the centred moving mean that ignores NaN;
* :func:`screen_clipping_mask` marks samples a digitiser recorded at its
  full-scale limit, where the pressure is only a lower bound.

Nothing here knows a machine: the calibration coefficients, shunt and timing of
the VEST in-situ gauge live in ``vest.yaml`` and are applied by
:mod:`vaft.machine_mapping.barometry`.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "moving_mean_omitnan",
    "odd_window_span",
    "penning_pressure_from_current",
    "screen_clipping_mask",
]


def penning_pressure_from_current(current, coefficient: float, exponent: float) -> np.ndarray:
    """Invert a Penning gauge power-law calibration ``I = c * P**g``.

    Parameters
    ----------
    current : array_like
        Gauge discharge current [A].
    coefficient : float
        Calibration coefficient ``c`` of ``I = c * P**g``, in amperes per
        (pressure unit)**g [A].
    exponent : float
        Calibration exponent ``g`` [-].

    Returns
    -------
    np.ndarray
        Pressure ``P = (I / c)**(1/g)`` in the pressure unit the calibration was
        fitted in, NaN where the current is not positive [calibration pressure unit].

    Raises
    ------
    ValueError
        ``coefficient`` or ``exponent`` is not a positive finite number.

    Convention
    ----------
    A non-positive current has no pressure under the power law (the discharge
    is extinguished or the sample sits at the digitiser floor), so it becomes
    NaN rather than zero or a clipped minimum: no pressure is invented. The
    pressure unit is whatever the calibration was fitted in; convert it
    afterwards.

    Applicability
    -------------
    Machine-independent. Valid only inside the pressure, gas and magnetic-field
    domain the calibration was measured in; nothing here extrapolates or
    corrects for gas species or field.

    Provenance
    ----------
    .. [1] VEST in-situ Penning gauge processing, ``read_pig_plot_raw.m``
       (VEST_MainPlot field 900): ``P = (I / 0.39445)**(1/0.8768)`` mbar from
       the 260611 bootstrap calibration ``I = 0.39445 * P**0.8768``.
    """
    c = float(coefficient)
    g = float(exponent)
    if not (np.isfinite(c) and c > 0.0):
        raise ValueError(f"coefficient must be a positive finite number, got {coefficient!r}")
    if not (np.isfinite(g) and g > 0.0):
        raise ValueError(f"exponent must be a positive finite number, got {exponent!r}")
    values = np.asarray(current, dtype=float)
    pressure = np.full(values.shape, np.nan, dtype=float)
    positive = values > 0.0
    pressure[positive] = (values[positive] / c) ** (1.0 / g)
    return pressure


def odd_window_span(time, width: float) -> int:
    """Number of samples of a centred window ``width`` long on a uniform grid.

    Parameters
    ----------
    time : array_like
        Sample times, monotonically increasing [s].
    width : float
        Window width [s].

    Returns
    -------
    int
        Odd sample count ``2*floor(width/(2*dt) + 1e-9) + 1``, where ``dt`` is
        the median sample interval [-].

        It is not capped at the record length: :func:`moving_mean_omitnan`
        clips each window to the record, as MATLAB ``movmean`` does, so a span
        longer than a short record averages it whole.

    Raises
    ------
    ValueError
        ``time`` has fewer than two samples or no positive interval, or
        ``width`` is negative.

    Convention
    ----------
    The window is centred, so it holds the sample itself and ``floor(width /
    (2 dt))`` samples on each side. The ``1e-9`` guard keeps a width that is an
    exact multiple of ``2 dt`` from losing a sample to rounding.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] VEST in-situ Penning gauge processing, ``smooth_pig_plot.m``: a
       0.05 ms window gives 51 samples at 1 us and 125 samples at 0.4 us.
    """
    if float(width) < 0.0:
        raise ValueError(f"width must be non-negative, got {width!r}")
    t = np.asarray(time, dtype=float).reshape(-1)
    if t.size < 2:
        raise ValueError("time needs at least two samples to define an interval")
    steps = np.diff(t)
    steps = steps[np.isfinite(steps) & (steps > 0.0)]
    if steps.size == 0:
        raise ValueError("time has no positive sample interval")
    dt = float(np.median(steps))
    return int(2 * np.floor(float(width) / (2.0 * dt) + 1e-9) + 1)


def moving_mean_omitnan(array, span: int) -> np.ndarray:
    """Centred moving mean that ignores NaN and shrinks at the record ends.

    Parameters
    ----------
    array : array_like
        The waveform, one-dimensional [any].
    span : int
        Window width in samples; an even value is reduced by one [-].

    Returns
    -------
    np.ndarray
        Mean of the finite samples inside each window, same length as
        ``array``; NaN only where a window holds no finite sample [any].

    Raises
    ------
    ValueError
        ``array`` is not one-dimensional, or ``span`` is less than one.

    Convention
    ----------
    Zero-phase: the window is centred on each sample. Near an end the window is
    cut off at the record boundary (asymmetric, not shrunk symmetrically as in
    :func:`vaft.process.signal_processing.smooth`), and NaN samples inside a
    window are left out of both the sum and the count, so a NaN sample gets the
    mean of its finite neighbours.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] MATLAB ``smoothdata(y, 'movmean', n, 'omitnan')`` with its default
       ``'shrink'`` end treatment, as used by the VEST in-situ Penning gauge
       processing ``smooth_pig_plot.m``; equivalent to pandas
       ``Series.rolling(n, center=True, min_periods=1).mean()``.
    """
    values = np.asarray(array, dtype=float)
    if values.ndim != 1:
        raise ValueError("`array` must be one-dimensional.")
    span = int(span)
    if span < 1:
        raise ValueError(f"span must be at least one sample, got {span}")
    if span % 2 == 0:
        span -= 1
    count = values.size
    if count == 0 or span == 1:
        return values.copy()
    half = (span - 1) // 2
    finite = np.isfinite(values)
    sums = np.concatenate(([0.0], np.cumsum(np.where(finite, values, 0.0))))
    counts = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    index = np.arange(count)
    lo = np.clip(index - half, 0, count)
    hi = np.clip(index + half + 1, 0, count)
    window_count = counts[hi] - counts[lo]
    out = np.full(count, np.nan, dtype=float)
    held = window_count > 0
    out[held] = (sums[hi] - sums[lo])[held] / window_count[held]
    return out


def screen_clipping_mask(signal, full_scale: float, *, tolerance: float = 1e-9) -> np.ndarray:
    """Mark samples recorded at or above a digitiser's full-scale limit.

    Parameters
    ----------
    signal : array_like
        Recorded signal [V].
    full_scale : float
        Highest value the digitiser could record for this channel setting, such
        as an oscilloscope's top-of-screen level [V].
    tolerance : float, optional
        Allowance below ``full_scale`` still counted as clipped [V].

    Returns
    -------
    np.ndarray
        Boolean mask, True where the sample is clipped [-].

    Raises
    ------
    ValueError
        ``full_scale`` is not finite.

    Convention
    ----------
    A clipped sample is a lower bound on the true signal, so anything computed
    from it -- a pressure through a monotonic calibration -- is a lower bound as
    well. The mask says where; it does not alter the data.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] VEST in-situ Penning gauge share package ``make_pig_share.py``:
       the CH1 top of screen is ``(5 div - position) * V/div`` of the
       Tektronix MDO3014 export header.
    """
    top = float(full_scale)
    if not np.isfinite(top):
        raise ValueError(f"full_scale must be finite, got {full_scale!r}")
    values = np.asarray(signal, dtype=float)
    return values >= top - float(tolerance)
