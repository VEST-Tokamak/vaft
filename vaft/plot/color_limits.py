"""Robust default colour limits for raster images (#2533).

A camera frame autoscaled to its raw minimum and maximum spends most of the
colour range on a handful of hot or saturated pixels: on shot 48909 frame 13
the maximum is 255 from 17 of 1.3 million pixels while the 99.9th percentile
is 162, so the plasma renders dim.  These helpers pick limits from
percentiles instead, and keep an explicit caller limit when one is given.

The rule is shared by the single-frame recipes and the animation path, so a
movie and a still of the same frame use the same kind of scale.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "ROBUST_PERCENTILES",
    "SYMMETRIC_PERCENTILE",
    "robust_limits",
    "symmetric_limits",
    "robust_range_note",
    "symmetric_range_note",
]

#: Lower and upper percentiles of an intensity image's default colour range.
ROBUST_PERCENTILES: tuple[float, float] = (0.5, 99.9)
#: Percentile of ``|value|`` that bounds a signed (diverging) image's range.
SYMMETRIC_PERCENTILE: float = 99.9


def _finite(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def robust_limits(
    values: Any, percentiles: tuple[float, float] = ROBUST_PERCENTILES
) -> tuple[float | None, float | None]:
    """``(vmin, vmax)`` at the given percentiles of the finite values.

    Falls back to the raw range when the percentiles coincide (a nearly
    uniform frame), and to ``(None, None)`` -- Matplotlib's own choice -- when
    there is nothing finite or the frame is constant.
    """
    finite = _finite(values)
    if not finite.size:
        return None, None
    low, high = (float(v) for v in np.percentile(finite, percentiles))
    if not high > low:
        low, high = float(finite.min()), float(finite.max())
    if not high > low:
        return None, None
    return low, high


def symmetric_limits(
    values: Any, percentile: float = SYMMETRIC_PERCENTILE
) -> tuple[float | None, float | None]:
    """``(-a, a)`` with ``a`` the given percentile of ``|values|``.

    A diverging colour map puts zero at its centre colour only when the range
    is symmetric about zero.  Falls back to the largest ``|value|`` when the
    percentile is zero, and to ``(None, None)`` for an all-zero frame.
    """
    magnitude = np.abs(_finite(values))
    if not magnitude.size:
        return None, None
    bound = float(np.percentile(magnitude, percentile))
    if not bound > 0:
        bound = float(magnitude.max())
    if not bound > 0:
        return None, None
    return -bound, bound


def robust_range_note(percentiles: tuple[float, float] = ROBUST_PERCENTILES) -> str:
    """The colour-bar suffix that says the range was clipped."""
    low, high = percentiles
    return f"clipped to p{low:g}-p{high:g}"


def symmetric_range_note(percentile: float = SYMMETRIC_PERCENTILE) -> str:
    """The colour-bar suffix of a symmetric clipped range."""
    return f"clipped to ±p{percentile:g} of |value|"
