"""Geometry-only current-path helpers for magnetic forward models.

Use the existing biot_savart_filaments kernel for closed circuits. An
injector-to-electrode plasma leg is not a closed magnetostatic source.
Machine-specific electrodes and return conductors must be supplied by callers.
"""
from __future__ import annotations

import numpy as np

__all__ = ["assemble_current_loop", "toroidal_winding_number"]


def _path(points, name):
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 2:
        raise ValueError(f"{name} must have shape (N, 3), N >= 2")
    if not np.isfinite(pts).all():
        raise ValueError(f"{name} must contain finite coordinates")
    if np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) == 0):
        raise ValueError(f"{name} contains a zero-length segment")
    return pts


def assemble_current_loop(plasma_path_xyz, return_path_xyz, *, atol_m=1e-9):
    """Join two oriented polylines into a closed current circuit.

    Parameters
    ----------
    plasma_path_xyz : array_like
        Injector-to-electrode vertices, shape (N, 3) [m].
    return_path_xyz : array_like
        Electrode-to-injector conductor vertices, shape (M, 3) [m].
    atol_m : float, optional
        Absolute tolerance for the two shared endpoints [m].

    Returns
    -------
    numpy.ndarray
        Closed Cartesian polyline, with no duplicated junction vertices [m].

    Convention
    ----------
    Current is positive in vertex order; the return leg has the same
    current as the plasma leg. No missing return path is invented.

    Limitations
    -----------
    A single unbranched circuit. Near-coincident endpoints are snapped to
    the plasma endpoints within the explicit tolerance. This is not a
    model of current spreading through a conducting vessel.
    """
    a = _path(plasma_path_xyz, "plasma_path_xyz")
    b = _path(return_path_xyz, "return_path_xyz")
    if not np.isfinite(atol_m) or atol_m < 0:
        raise ValueError("atol_m must be finite and nonnegative")
    if (np.linalg.norm(a[-1] - b[0]) > atol_m
            or np.linalg.norm(b[-1] - a[0]) > atol_m):
        raise ValueError("return path must connect the oriented plasma endpoints")
    # Require explicit return geometry, rather than silently adding a chord.
    loop = np.concatenate((a, b[1:-1], a[:1]), axis=0)
    return _path(loop, "assembled circuit")


def toroidal_winding_number(points_xyz, *, axis_tolerance_m=1e-9):
    """Signed toroidal turns of an oriented Cartesian polyline.

    Parameters
    ----------
    points_xyz : array_like
        Ordered path vertices, shape (N, 3) [m].
    axis_tolerance_m : float, optional
        Reject segments approaching the toroidal axis within this distance [m].

    Returns
    -------
    float
        Net unwrapped toroidal angle divided by 2*pi [-].

    Convention
    ----------
    Right-handed Cartesian coordinates, phi = atan2(y, x). Reversing
    the path reverses the sign. For an unbranched plasma leg carrying
    signed current I, I times this result is its toroidally averaged
    toroidal current contribution [A], excluding the return conductor.

    Limitations
    -----------
    Applies to the supplied piecewise-linear geometry. Sampling must
    resolve a curved trajectory; omitted turns cannot be recovered.
    """
    pts = _path(points_xyz, "points_xyz")
    if not np.isfinite(axis_tolerance_m) or axis_tolerance_m <= 0:
        raise ValueError("axis_tolerance_m must be finite and positive")
    a, b = pts[:-1, :2], pts[1:, :2]
    delta = b - a
    length2 = np.sum(delta * delta, axis=1)
    fraction = np.divide(-np.sum(a * delta, axis=1), length2,
                         out=np.zeros_like(length2), where=length2 > 0)
    closest = a + np.clip(fraction, 0, 1)[:, None] * delta
    if np.any(np.linalg.norm(closest, axis=1) <= axis_tolerance_m):
        raise ValueError("path intersects or approaches the toroidal axis")
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = np.sum(a * b, axis=1)
    return float(np.arctan2(cross, dot).sum() / (2 * np.pi))
