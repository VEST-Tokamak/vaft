"""Toroidal magnetic current moments of an axisymmetric current distribution (#943 Part B).

Implementation module; :mod:`vaft.process.equilibrium` is the stable public
import location, the same arrangement as ``_equilibrium_moments``.

Notes
-----
Two centres of a toroidal current are kept apart by name throughout:

- the *geometric current centroid* ``(<R>_J, <Z>_J)``, the first spatial
  moments of ``J_phi`` (``current_centroid``, Part A);
- the *magnetic current centre* ``(R_m, Z_m)``, where the first toroidal
  magnetic moments vanish: ``R_m**2 = <R**2>_J`` and
  ``Z_m = <Z R**2>_J / <R**2>_J``.

They coincide only for a current concentrated at one radius. The magnetic
moments ``Q_alpha = integral f_alpha J_phi dA`` use the Delta*-homogeneous
weights of ``vaft.formula.equilibrium.toroidal_current_moment_basis`` about a
fixed, explicit reference origin, so they are linear in ``J_phi`` and can
equally be evaluated from flux on a closed contour.

Provenance
----------
.. [1] Owner decision on the Part B basis, VEST-Tokamak/vaft issue #943
   (2026-12-04): Option A, fixed reference origin, ``f^a_1 = (Z - Z_0) R**2/R_0**2``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.constants import mu_0 as MU0

from vaft.data.equilibrium import DerivationProvenance, ToroidalCurrentMomentRepresentation
from vaft.formula.equilibrium import (
    geometric_vertical_centroid_weight,
    toroidal_current_moment_basis,
    toroidal_current_moment_basis_gradient,
)

from ._equilibrium_moments import _grid, current_centroid

#: default relative floor on |I_p| / integral |J_phi| dA below which a normalized centre is refused
_NEAR_ZERO_RTOL = 1e-6


def _labels(max_order: int) -> tuple[str, ...]:
    out = ["f0s"]
    for m in range(1, int(max_order) + 1):
        out += [f"f{m}s", f"f{m}a"]
    return tuple(out)


def _order_from_size(size: int) -> int:
    if size < 1 or size % 2 == 0:
        raise ValueError(f"a moment vector has 2 M + 1 entries; got {size}")
    return (size - 1)//2


def _reference(reference: Any) -> tuple[float, float]:
    r0, z0 = (float(v) for v in reference)
    if not (math.isfinite(r0) and math.isfinite(z0)) or r0 <= 0.0:
        raise ValueError("reference must be a finite (R_0, Z_0) with R_0 > 0")
    return r0, z0


def _max_order(max_order: Any) -> int:
    if isinstance(max_order, bool):
        raise ValueError("max_order must be an integer of at least 1")
    m = int(max_order)
    if m != max_order or m < 1:
        raise ValueError("max_order must be an integer of at least 1")
    return m


def toroidal_current_moments(
    j_tor: Any, r: Any, z: Any, *, reference: tuple[float, float], max_order: int = 2, weights: Any = None,
) -> np.ndarray:
    """Raw toroidal magnetic current moments of a gridded current density, about a fixed origin.

    ``Q_alpha = integral f_alpha(R, Z) J_phi dA`` for every weight of
    ``vaft.formula.equilibrium.toroidal_current_moment_basis`` up to
    *max_order*, ordered ``f0s, f1s, f1a, f2s, f2a, ...``.

    Parameters
    ----------
    j_tor : array_like
        Toroidal current density, indexed ``(R, Z)`` [A/m^2].
    r : array_like
        Major-radius grid axis [m].
    z : array_like
        Height grid axis [m].
    reference : tuple of float
        Fixed reference origin ``(R_0, Z_0)`` of the weights, with R_0 > 0 [m].
    max_order : int, optional
        Highest order M, at least one [-].
    weights : array_like, optional
        Fraction of each cell to integrate, such as
        :func:`fractional_cell_weights_from_boundary` gives; all ones when not
        given [-].

    Returns
    -------
    np.ndarray
        The 2 M + 1 raw moments; entry of order m in A m**m [A].

    Raises
    ------
    ValueError
        Disagreeing shapes, non-finite current where the weight is nonzero,
        a reference with R_0 <= 0, or *max_order* below one.

    Defaults
    --------
    ``max_order = 2`` is a numerical convenience: order one locates the
    magnetic current centre and order two is the first shape information;
    the m <= 2 weights are the ones checked against the tabulated basis.

    Convention
    ----------
    Unnormalized and about the fixed *reference*, so the moments are linear
    in ``J_phi``, additive over sources and defined for mixed-sign current
    and for zero net current. The area element is ``dR dZ`` times the
    weight, so ``Q_f0s`` is the plasma current. Moments about another origin
    follow from :func:`translate_toroidal_current_moments`.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] Basis and origin: owner decision on VEST-Tokamak/vaft issue #943
       (2026-12-04); weights for m <= 2 as tabulated by A. J. Wootton
       (secondary source for Zakharov and Shafranov 1973), m >= 3 the
       extension proposed in #943.
    """
    r0, z0 = _reference(reference)
    m = _max_order(max_order)
    element, rm, zm, _ = _grid(j_tor, r, z, weights)
    basis = toroidal_current_moment_basis(rm, zm, m, r0, z0)
    return np.tensordot(basis, element, axes=([1, 2], [0, 1]))


def filament_toroidal_current_moments(
    r_f: Any, z_f: Any, current: Any, *, reference: tuple[float, float], max_order: int = 2,
) -> np.ndarray:
    """Raw toroidal magnetic current moments of a set of coaxial filament rings, about a fixed origin.

    ``Q_alpha = sum_k f_alpha(R_k, Z_k) I_k``: the discrete form of
    :func:`toroidal_current_moments`, with the same weights and ordering.

    Parameters
    ----------
    r_f : array_like
        Filament major radii, positive [m].
    z_f : array_like
        Filament heights [m].
    current : array_like
        Filament currents, any sign [A].
    reference : tuple of float
        Fixed reference origin ``(R_0, Z_0)`` of the weights, with R_0 > 0 [m].
    max_order : int, optional
        Highest order M, at least one [-].

    Returns
    -------
    np.ndarray
        The 2 M + 1 raw moments; entry of order m in A m**m [A].

    Raises
    ------
    ValueError
        Arrays of different sizes, a non-finite value, a filament at R <= 0,
        a reference with R_0 <= 0, or *max_order* below one.

    Defaults
    --------
    ``max_order = 2`` is a numerical convenience, as for
    :func:`toroidal_current_moments`.

    Convention
    ----------
    As :func:`toroidal_current_moments`: unnormalized, about the fixed
    *reference*, linear in the currents, defined for mixed signs and zero
    net current.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] Basis and origin: owner decision on VEST-Tokamak/vaft issue #943
       (2026-12-04).
    """
    r0, z0 = _reference(reference)
    m = _max_order(max_order)
    rf, zf, cur = (np.asarray(a, dtype=float).reshape(-1) for a in (r_f, z_f, current))
    if not (rf.size == zf.size == cur.size) or rf.size == 0:
        raise ValueError("r_f, z_f and current must be non-empty and of one size")
    if not (np.all(np.isfinite(rf)) and np.all(np.isfinite(zf)) and np.all(np.isfinite(cur))):
        raise ValueError("filament positions and currents must be finite")
    if np.any(rf <= 0.0):
        raise ValueError("filament radii must be positive")
    return toroidal_current_moment_basis(rf, zf, m, r0, z0) @ cur


def closed_contour_outward_normals(r: Any, z: Any) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals ``(n_R, n_Z)`` at the nodes of a closed contour in the (R, Z) plane.

    Central differences of the node positions give the tangent; the normal
    points away from the enclosed area whichever way the contour runs.

    Parameters
    ----------
    r : array_like
        Node major radii, the contour closed implicitly (a repeated last
        node is dropped) [m].
    z : array_like
        Node heights [m].

    Returns
    -------
    tuple of np.ndarray
        ``(n_R, n_Z)`` at each node, unit length [-].

    Raises
    ------
    ValueError
        Fewer than three distinct nodes, non-finite nodes, or a contour
        enclosing no area.

    Applicability
    -------------
    Machine-independent.
    """
    rr, zz = _contour_nodes(r, z)
    return _outward_normals(rr, zz)


def _contour_nodes(r: Any, z: Any) -> tuple[np.ndarray, np.ndarray]:
    rr = np.asarray(r, dtype=float).reshape(-1)
    zz = np.asarray(z, dtype=float).reshape(-1)
    if rr.size != zz.size:
        raise ValueError("r and z must have one size")
    if rr.size > 1 and rr[0] == rr[-1] and zz[0] == zz[-1]:
        rr, zz = rr[:-1], zz[:-1]
    if rr.size < 3:
        raise ValueError("a closed contour needs at least three distinct nodes")
    if not (np.all(np.isfinite(rr)) and np.all(np.isfinite(zz))):
        raise ValueError("contour nodes must be finite")
    return rr, zz


def _outward_normals(rr: np.ndarray, zz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    area = 0.5*float(np.sum(rr*np.roll(zz, -1) - np.roll(rr, -1)*zz))  # > 0 counter-clockwise in (R, Z)
    if area == 0.0:
        raise ValueError("the contour encloses no area")
    tr = np.roll(rr, -1) - np.roll(rr, 1)
    tz = np.roll(zz, -1) - np.roll(zz, 1)
    norm = np.hypot(tr, tz)
    if np.any(norm == 0.0):
        raise ValueError("the contour has repeated consecutive nodes")
    sign = 1.0 if area > 0 else -1.0
    return sign*tz/norm, -sign*tr/norm


def _contour_quadrature(r: Any, z: Any, psi: Any, dpsi_dn: Any, psi_per_radian: bool):
    given = np.asarray(r).reshape(-1).size
    rr, zz = _contour_nodes(r, z)
    n = rr.size
    p = np.asarray(psi, dtype=float).reshape(-1)
    dp = np.asarray(dpsi_dn, dtype=float).reshape(-1)
    if given == n + 1 and p.size == n + 1 and dp.size == n + 1:   # values on the repeated closing node too
        p, dp = p[:-1], dp[:-1]
    if p.size != n or dp.size != n:
        raise ValueError("psi and dpsi_dn need one value per contour node")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(dp))):
        raise ValueError("psi and dpsi_dn must be finite")
    if np.any(rr <= 0.0):
        raise ValueError("the contour must lie at R > 0")
    if not isinstance(psi_per_radian, bool):
        raise TypeError("psi_per_radian must be True (Wb/rad) or False (Wb)")
    scale = 1.0 if psi_per_radian else 1.0/(2.0*np.pi)
    # Fixed gauge: oint (dn f)/R dl vanishes in the continuum for homogeneous weights f, but
    # discrete quadrature can leak a psi offset through nonconstant weights (a constant weight,
    # i.e. total current, is unaffected). Mean centring keeps superposition and picks no special
    # node; subtracting p[0] first gives fresh storage and centres constant psi exactly.
    p = p - p[0]
    p -= np.mean(p)
    n_r, n_z = _outward_normals(rr, zz)
    seg = np.hypot(np.roll(rr, -1) - rr, np.roll(zz, -1) - zz)
    dl = 0.5*(seg + np.roll(seg, 1))                  # periodic trapezoid weights
    return rr, zz, scale*p, scale*dp, n_r, n_z, dl


def toroidal_current_moments_from_contour(
    r: Any, z: Any, psi: Any, dpsi_dn: Any, *, reference: tuple[float, float], max_order: int = 2,
    psi_per_radian: bool,
) -> np.ndarray:
    """Raw toroidal magnetic current moments from flux and its normal derivative on a closed contour.

    By the Green identity for the homogeneous weights,
    ``Q_alpha = (1/mu0) oint (psi dn f_alpha - f_alpha dn psi)/R dl``,
    every source inside the contour counts and none outside it does. This is
    a quadrature of supplied boundary values, not a reconstruction.

    Parameters
    ----------
    r : array_like
        Contour node major radii, closed implicitly [m].
    z : array_like
        Contour node heights [m].
    psi : array_like
        Poloidal flux at the nodes [Wb].
    dpsi_dn : array_like
        Its outward normal derivative at the nodes, in the unit of *psi* per
        metre [Wb/m].
    reference : tuple of float
        Fixed reference origin ``(R_0, Z_0)`` of the weights, with R_0 > 0 [m].
    max_order : int, optional
        Highest order M, at least one [-].
    psi_per_radian : bool
        Whether *psi* is per radian (Wb/rad) or the full flux (Wb); required,
        no default [-].

    Returns
    -------
    np.ndarray
        The 2 M + 1 raw moments of the enclosed current; order m in A m**m [A].

    Raises
    ------
    ValueError
        Fewer than three nodes, a contour at R <= 0 or enclosing no area,
        values not one per node or not finite, or a bad reference or order.
    TypeError
        *psi_per_radian* is not a bool.

    Processing steps
    ----------------
    1. Drop a repeated closing node and take outward unit normals from the
       node tangents, whichever way the contour runs.
    2. Convert full-weber flux to per radian by 1/(2 pi).
    3. Sum ``(psi dn f - f dn psi)/(mu0 R)`` with periodic trapezoid weights.

    Defaults
    --------
    ``max_order = 2`` is a numerical convenience, as for
    :func:`toroidal_current_moments`.

    Convention
    ----------
    The flux must increase towards positive toroidal current, with the sign
    of ``vaft.formula.green.green_psi_exact`` (which returns full weber, so
    pass ``psi_per_radian=False`` for it): ``psi = R A_phi`` per radian in a
    right-handed (R, phi, Z) frame, so that
    ``Delta* psi = -mu0 R J_phi`` (COCOS 3 for Wb/rad, 13 for Wb). Then the
    outward ``dpsi_dn = R (n_R B_Z - n_Z B_R)`` per radian. Flux of the
    opposite sign gives moments of the opposite sign. The additive constant
    of psi does not matter.

    Applicability
    -------------
    Machine-independent.

    Limitations
    -----------
    Second order in the node spacing, because the normals come from central
    differences of the nodes; 800 nodes on a 0.3 m contour give about 1e-6
    relative. A contour passing close to a current needs nodes much denser
    than that distance.

    Provenance
    ----------
    .. [1] M. Brusati et al., Comput. Phys. Rep. 1 (1984) 345, Eq. 14 (the
       contour form of the moments).
    .. [2] O. Sauter and S. Yu. Medvedev, Comput. Phys. Commun. 184 (2013)
       293, for the flux sign and 2 pi.
    """
    r0, z0 = _reference(reference)
    m = _max_order(max_order)
    rr, zz, p, dp, n_r, n_z, dl = _contour_quadrature(r, z, psi, dpsi_dn, psi_per_radian)
    f = toroidal_current_moment_basis(rr, zz, m, r0, z0)
    d_r, d_z = toroidal_current_moment_basis_gradient(rr, zz, m, r0, z0)
    dn_f = d_r*n_r + d_z*n_z
    return np.sum((p*dn_f - f*dp)/rr*dl, axis=1)/MU0


def geometric_vertical_current_centroid_from_contour(
    r: Any, z: Any, psi: Any, dpsi_dn: Any, *, psi_per_radian: bool, z_reference: float = 0.0,
    absolute_current: float | None = None, rtol: float = _NEAR_ZERO_RTOL,
) -> tuple[float, float]:
    """Enclosed current and its geometric vertical centroid from flux on a closed contour.

    The weights ``1`` and ``Z - Z_0`` both solve ``Delta* f = 0``, so
    ``I_p`` and ``integral (Z - Z_0) J_phi dA`` follow from the Green
    identity, and ``<Z>_J = Z_0 + (that)/I_p``. The radial centroid
    ``<R>_J`` has no such weight and cannot be found this way.

    Parameters
    ----------
    r : array_like
        Contour node major radii, closed implicitly [m].
    z : array_like
        Contour node heights [m].
    psi : array_like
        Poloidal flux at the nodes [Wb].
    dpsi_dn : array_like
        Its outward normal derivative at the nodes [Wb/m].
    psi_per_radian : bool
        Whether *psi* is per radian (Wb/rad) or the full flux (Wb); required,
        no default [-].
    z_reference : float, optional
        Reference height Z_0 of the weight; the result does not depend on it
        beyond rounding [m].
    absolute_current : float, optional
        ``integral |J_phi| dA`` of the enclosed sources, when known (a
        contour alone cannot tell it); a net current below ``rtol`` times it
        is refused [A].
    rtol : float, optional
        Relative floor on the net current, see *absolute_current* [-].

    Returns
    -------
    tuple of float
        ``(I_p, <Z>_J)``, the enclosed current and its geometric vertical
        centroid, in ampere and metre [-].

    Raises
    ------
    ValueError
        As for :func:`toroidal_current_moments_from_contour`, a zero
        enclosed current, which leaves the centroid undefined, or one below
        ``rtol * absolute_current``.
    TypeError
        *psi_per_radian* is not a bool.

    Processing steps
    ----------------
    1. Outward normals and trapezoid weights as in
       :func:`toroidal_current_moments_from_contour`.
    2. ``I_p = -(1/mu0) oint dn psi / R dl`` (Ampere's law).
    3. The ``Z - Z_0`` moment, divided by ``I_p``, plus Z_0.

    Defaults
    --------
    ``z_reference = 0`` is a numerical convenience: any finite value gives
    the same centroid. ``rtol = 1e-6`` is a numerical convenience, as for
    :func:`magnetic_current_centre`; with no *absolute_current* only an
    exactly zero net current is refused, so a near-cancelling mixed-sign
    enclosed current gives an ill-conditioned centroid.

    Convention
    ----------
    The flux convention of :func:`toroidal_current_moments_from_contour`.
    This is the *geometric* vertical centroid ``<Z>_J``, weighting every
    element of current equally. The magnetic current centre's height,
    ``<Z R**2>_J / <R**2>_J`` from :func:`magnetic_current_centre`, weights
    it by ``R**2``; the two differ for up-down asymmetric current.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] M. Brusati et al., Comput. Phys. Rep. 1 (1984) 345, Eq. 17
       (``f^z_1 = Z``) and Eq. 24, the contour form of ``Z_c``, kept as a
       weight separate from the polynomial hierarchy (owner decision on
       VEST-Tokamak/vaft issue #943, 2026-12-04).
    """
    z0 = float(z_reference)
    if not math.isfinite(z0):
        raise ValueError("z_reference must be finite")
    rr, zz, p, dp, n_r, n_z, dl = _contour_quadrature(r, z, psi, dpsi_dn, psi_per_radian)
    total = float(np.sum(-dp/rr*dl)/MU0)
    g = geometric_vertical_centroid_weight(zz, z0)
    q = float(np.sum((p*n_z - g*dp)/rr*dl)/MU0)
    if total == 0.0 or not math.isfinite(total):
        raise ValueError("the enclosed current is zero or not finite; the vertical centroid is undefined")
    if absolute_current is not None and abs(total) < float(rtol)*abs(float(absolute_current)):
        raise ValueError(
            f"the enclosed net current {total:.3g} A is below {rtol:g} of the absolute current "
            f"{float(absolute_current):.3g} A; the vertical centroid is not meaningful")
    return total, z0 + q/total


def magnetic_current_centre(
    moments: Any, *, reference: tuple[float, float], absolute_current: float | None = None,
    rtol: float = _NEAR_ZERO_RTOL,
) -> tuple[float, float]:
    """The toroidal magnetic current centre ``(R_m, Z_m)``, where the first magnetic moments vanish.

    From raw moments about any reference ``(R_0, Z_0)``:
    ``<R**2>_J = R_0**2 + 2 R_0 Q_f1s / I_p``, ``R_m = sqrt(<R**2>_J)`` and
    ``Z_m = Z_0 + R_0**2 Q_f1a / (I_p <R**2>_J)``, i.e.
    ``R_m**2 = <R**2>_J`` and ``Z_m = <Z R**2>_J / <R**2>_J``.

    Parameters
    ----------
    moments : array_like
        Raw moments ordered ``f0s, f1s, f1a, ...`` about *reference*, at
        least the first three; order m in A m**m [A].
    reference : tuple of float
        The origin ``(R_0, Z_0)`` the moments were taken about [m].
    absolute_current : float, optional
        ``integral |J_phi| dA`` (or ``sum |I_k|``) of the same source; when
        given, a net current below ``rtol`` times it is refused [A].
    rtol : float, optional
        Relative floor on the net current, see *absolute_current* [-].

    Returns
    -------
    tuple of float
        ``(R_m, Z_m)`` in metre [m].

    Raises
    ------
    ValueError
        Fewer than three moments, a zero or non-finite net current, a net
        current below ``rtol * absolute_current``, or ``<R**2>_J <= 0``
        (possible for mixed-sign current).

    Defaults
    --------
    ``rtol = 1e-6`` is a numerical convenience: well above rounding in the
    moment sums, well below any plasma with a net current. With no
    *absolute_current* only an exactly zero net current is refused;
    :func:`derive_toroidal_current_moments` always passes it.

    Convention
    ----------
    The *magnetic* current centre, not the geometric centroid
    ``(<R>_J, <Z>_J)`` of :func:`current_centroid`: weighting by ``R**2``
    puts it outboard of the geometric centroid (``<R**2> >= <R>**2`` for
    one-sign current) and moves its height towards the outboard current.
    It is a normalized, nonlinear quantity; the raw moments it comes from
    are not.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] M. Brusati et al., Comput. Phys. Rep. 1 (1984) 345, Eq. 23
       (``R_c``, where the first radial moment vanishes).
    .. [2] The height from ``f^a_1 = (Z - Z_0) R**2/R_0**2``, owner decision
       on VEST-Tokamak/vaft issue #943 (2026-12-04).
    """
    r0, z0 = _reference(reference)
    q = np.asarray(moments, dtype=float).reshape(-1)
    if q.size < 3:
        raise ValueError("the magnetic current centre needs the f0s, f1s and f1a moments")
    total = float(q[0])
    if total == 0.0 or not math.isfinite(total):
        raise ValueError("the net current is zero or not finite; the magnetic current centre is undefined")
    if absolute_current is not None and abs(total) < float(rtol)*abs(float(absolute_current)):
        raise ValueError(
            f"the net current {total:.3g} A is below {rtol:g} of the absolute current "
            f"{float(absolute_current):.3g} A; the magnetic current centre is not meaningful")
    r2 = r0**2 + 2.0*r0*float(q[1])/total
    if not r2 > 0.0:
        raise ValueError("<R**2>_J is not positive (mixed-sign current); the magnetic current centre is undefined")
    return math.sqrt(r2), z0 + r0**2*float(q[2])/(total*r2)


def translate_toroidal_current_moments(
    moments: Any, *, reference: tuple[float, float], new_reference: tuple[float, float],
) -> np.ndarray:
    """Raw toroidal magnetic current moments re-expressed about another fixed origin.

    Up to any order M the weights about ``(R_0, Z_0)`` and about
    ``(R_0', Z_0')`` span the same space of polynomials, so
    ``f'_alpha = sum_beta T_alpha_beta f_beta`` exactly and, by linearity,
    ``Q' = T Q``. No current density is needed.

    Parameters
    ----------
    moments : array_like
        Raw moments ordered ``f0s, f1s, f1a, ...`` about *reference*,
        2 M + 1 of them; order m in A m**m [A].
    reference : tuple of float
        The origin ``(R_0, Z_0)`` of *moments* [m].
    new_reference : tuple of float
        The origin ``(R_0', Z_0')`` to express them about [m].

    Returns
    -------
    np.ndarray
        The 2 M + 1 moments about *new_reference*; order m in A m**m [A].

    Raises
    ------
    ValueError
        A moment vector whose size is not odd, or a bad origin.

    Processing steps
    ----------------
    1. Expand every weight about both origins into monomials
       ``R**a (Z - Z_0')**b``, with exact rational coefficients (binomial
       re-expansion of the height).
    2. Solve ``f' = T f`` by exact rational Gaussian elimination.
    3. Apply T, converted to floating point, to the moments.

    Convention
    ----------
    T is exact for any finite shift; only its application rounds. For a
    shift large against the moments' natural scale, high orders mix in
    large multiples of low ones, so the result inherits cancellation from
    the input moments, not from T. The origin is a bookkeeping choice, not a
    physical one; the magnetic current centre from the translated moments is
    the same point.

    Applicability
    -------------
    Machine-independent.

    Provenance
    ----------
    .. [1] Origin closure of the basis span, the property that made Option A
       acceptable (owner decision on VEST-Tokamak/vaft issue #943,
       2026-12-04).
    """
    r0, z0 = _reference(reference)
    r1, z1 = _reference(new_reference)
    q = np.asarray(moments, dtype=float).reshape(-1)
    m = _order_from_size(q.size)
    return _translation_matrix(m, (r0, z0), (r1, z1)) @ q


def _basis_as_monomials(max_order: int, origin: tuple[float, float], z_ref: float) -> list[dict]:
    """Each weight about *origin* as exact coefficients of ``R**a (Z - z_ref)**b``."""
    from fractions import Fraction
    from math import comb

    from vaft.formula.equilibrium import _toroidal_moment_polynomials

    r0, z0 = Fraction(origin[0]), Fraction(origin[1])
    d = Fraction(z_ref) - z0                               # Z - Z_0 = (Z - z_ref) + d
    out = []
    for m, poly in _toroidal_moment_polynomials(max_order):
        terms: dict = {}
        for (i, j), c in poly.items():
            base = c*r0**(m - i - j)                       # c R_0^m (R/R_0)^i ((Z - Z_0)/R_0)^j
            for b in range(j + 1):
                key = (i, b)
                terms[key] = terms.get(key, 0) + base*comb(j, b)*d**(j - b)
        out.append({k: v for k, v in terms.items() if v != 0})
    return out


def _translation_matrix(max_order: int, old: tuple[float, float], new: tuple[float, float]) -> np.ndarray:
    """``T`` with ``f_new = T f_old`` as polynomials, solved in exact rational arithmetic."""
    from fractions import Fraction

    old_polys = _basis_as_monomials(max_order, old, new[1])
    new_polys = _basis_as_monomials(max_order, new, new[1])
    monomials = sorted({k for p in old_polys + new_polys for k in p})
    n = len(old_polys)
    # rows: monomials; columns: the old basis, augmented with the new basis
    rows = [[p.get(k, Fraction(0)) for p in old_polys] + [p.get(k, Fraction(0)) for p in new_polys]
            for k in monomials]
    pivot_row = 0
    for col in range(n):
        pick = next((r for r in range(pivot_row, len(rows)) if rows[r][col] != 0), None)
        if pick is None:
            raise ValueError("the old basis is singular; this cannot happen for a valid origin")
        rows[pivot_row], rows[pick] = rows[pick], rows[pivot_row]
        lead = rows[pivot_row][col]
        rows[pivot_row] = [v/lead for v in rows[pivot_row]]
        for r in range(len(rows)):
            if r != pivot_row and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [a - factor*b for a, b in zip(rows[r], rows[pivot_row])]
        pivot_row += 1
    if any(v != 0 for row in rows[n:] for v in row):
        raise ValueError("the new basis is not in the span of the old one; this cannot happen")
    # row k of the reduced system: old_k-coefficient of each new function, i.e. T[new, old] = rows[old][n + new]
    return np.array([[float(rows[k][n + a]) for k in range(n)] for a in range(n)])


def derive_toroidal_current_moments(
    equilibrium: Any, *, reference: tuple[float, float], max_order: int = 2, j_tor: Any = None,
) -> ToroidalCurrentMomentRepresentation:
    """Reduce an equilibrium's toroidal current to raw magnetic moments about a fixed origin.

    The magnetic counterpart of :func:`derive_current_moments`: the same
    current density and fractional LCFS weights, integrated against the
    Delta*-homogeneous weights, plus both named centres.

    Parameters
    ----------
    equilibrium : EquilibriumData, ODS, GEQDSK or path
        Adapted through :func:`as_equilibrium`; needs a psi map and an LCFS [-].
    reference : tuple of float
        Fixed reference origin ``(R_0, Z_0)``, recorded in the result [m].
    max_order : int, optional
        Highest order M, at least one [-].
    j_tor : array_like, optional
        A canonical toroidal current density on the record's grid, indexed
        ``(R, Z)``; derived from the record's ``p'`` and ``FF'`` when not
        given [A/m^2].

    Returns
    -------
    ToroidalCurrentMomentRepresentation
        Raw moments, their labels and origin, the net and absolute current,
        the geometric current centroid, the magnetic current centre (None
        where undefined), the current-density source and provenance [-].

    Raises
    ------
    ValueError
        No psi map or LCFS, a record with neither *j_tor* nor the convention
        and profiles to derive one, or a bad reference or order.

    Processing steps
    ----------------
    1. Take *j_tor*, or evaluate the Grad-Shafranov current from ``p'`` and
       ``FF'`` exactly as :func:`derive_current_moments` does.
    2. Weight each cell by the fraction of it inside the LCFS.
    3. Integrate the raw moments about *reference*.
    4. Compute the geometric current centroid and the magnetic current
       centre; record None for either where the net current is too small.

    Defaults
    --------
    ``max_order = 2`` is a numerical convenience, as for
    :func:`toroidal_current_moments`.

    Convention
    ----------
    Raw, unnormalized moments about the explicit *reference* (A m**m), and
    the area element ``dR dZ`` times the LCFS weight, so ``f0s`` is the
    plasma current. The two centres are named apart: the geometric current
    centroid ``(<R>_J, <Z>_J)`` and the magnetic current centre
    ``(sqrt(<R**2>_J), <Z R**2>_J / <R**2>_J)``.

    Applicability
    -------------
    Machine-independent.

    Limitations
    -----------
    Current outside the LCFS is excluded by the weighting; the contour form
    :func:`toroidal_current_moments_from_contour` instead counts every
    source its contour encloses, vessel currents included.

    Provenance
    ----------
    .. [1] Basis, origin and naming: owner decision on VEST-Tokamak/vaft
       issue #943 (2026-12-04).
    .. [2] O. Sauter and S. Yu. Medvedev, Comput. Phys. Commun. 184 (2013)
       293, Eq. 12, for the sign and 2 pi of the Grad-Shafranov current.
    """
    from vaft.process.equilibrium import as_equilibrium, fractional_cell_weights_from_boundary

    from ._equilibrium_moments import _flux_function_current

    r0, z0 = _reference(reference)
    m = _max_order(max_order)
    eq = as_equilibrium(equilibrium)
    if eq.psi is None or eq.r is None or eq.z is None:
        raise ValueError("the equilibrium carries no (R, Z) psi map")
    if eq.lcfs is None:
        raise ValueError("the equilibrium has no LCFS to bound the integration")
    weights = fractional_cell_weights_from_boundary(eq.r, eq.z, eq.lcfs.r, eq.lcfs.z)
    if j_tor is None:
        j = _flux_function_current(eq)
        source = "grad_shafranov_flux_functions"
    else:
        j = np.array(j_tor, dtype=float)
        source = "supplied"
        missing = (weights > 0) & ~np.isfinite(j)
        if np.any(missing):
            j[missing] = _flux_function_current(eq)[missing]
            source = f"supplied; {int(np.sum(missing))} partial LCFS cells filled from p'/FF'"
    q = toroidal_current_moments(j, eq.r, eq.z, reference=(r0, z0), max_order=m, weights=weights)
    element, _, _, _ = _grid(j, eq.r, eq.z, weights)
    absolute = float(np.sum(np.abs(element)))
    try:
        _, rg, zg = current_centroid(j, eq.r, eq.z, weights=weights)
        geometric = (rg, zg)
    except ValueError:
        geometric = None
    try:
        magnetic = magnetic_current_centre(q, reference=(r0, z0), absolute_current=absolute)
    except ValueError:
        magnetic = None
    provenance = DerivationProvenance(
        "fractional-LCFS-cell quadrature of raw toroidal magnetic current moments",
        source_type=str(eq.metadata.get("source_type", "native")),
        source_fields=("psi", "lcfs") + (("pprime", "ffprime") if j_tor is None else ("j_tor",)),
        source_time=eq.time, convention=eq.convention,
        notes=(f"current density: {source}",
               f"raw moments about the fixed reference ({r0:g}, {z0:g}) m, unnormalized (A m**m)"),
    )
    return ToroidalCurrentMomentRepresentation(
        moments=q, labels=_labels(m), reference_r=r0, reference_z=z0, max_order=m,
        total_current=float(q[0]), absolute_current=absolute,
        geometric_current_centroid=geometric, magnetic_current_centre=magnetic,
        current_density_source=source, provenance=provenance,
    )


__all__ = [
    "closed_contour_outward_normals",
    "derive_toroidal_current_moments",
    "filament_toroidal_current_moments",
    "geometric_vertical_current_centroid_from_contour",
    "magnetic_current_centre",
    "toroidal_current_moments",
    "toroidal_current_moments_from_contour",
    "translate_toroidal_current_moments",
]
