"""Axisymmetric toroidal current filaments: their magnetic response and their current moments.

Implementation module; :mod:`vaft.process.equilibrium` is the stable public
import location, the same arrangement as ``_equilibrium_moments``.  A filament
is a coaxial ring of zero cross-section carrying a current ``I_k`` at
``(R_k, Z_k)``: ``J_phi(R, Z) = sum_k I_k delta(R - R_k) delta(Z - Z_k)``.
Nothing here fits filaments to data; it is the forward model and the moment
bookkeeping a fit, a reconstruction or a diagram is built on (issue #2468).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vaft.data.equilibrium import CurrentMomentRepresentation, DerivationProvenance
from vaft.formula.green import green_br_bz_exact, green_psi_exact

#: Observation points closer than this fraction of the filament radius to a
#: filament are refused.  This catches (near-)exact coincidence only, where the
#: elliptic kernels return inf or NaN; a point a little farther out gets the
#: ideal ring's large 1/d field, which is the correct answer for a ring.
_COINCIDENT_FRACTION = 1e-9


def _filaments(r_filament: Any, z_filament: Any, current: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.asarray(r_filament, dtype=float).reshape(-1)
    z = np.asarray(z_filament, dtype=float).reshape(-1)
    i = np.asarray(current, dtype=float).reshape(-1)
    if not (r.size == z.size == i.size) or r.size == 0:
        raise ValueError(
            f"r_filament, z_filament and current need one entry per filament, got {r.size}, {z.size}, {i.size}"
        )
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(z)) and np.all(np.isfinite(i))):
        raise ValueError("filament positions and currents must be finite")
    if np.any(r <= 0.0):
        raise ValueError("filament radii must be positive: a ring needs R > 0")
    return r, z, i


def filament_flux_and_field(
    r_filament: Any, z_filament: Any, current: Any, r_obs: Any, z_obs: Any, *, psi_per_radian: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Poloidal flux and field of a set of toroidal current filaments at observation points.

    The forward model of every filament method: the linear superposition
    ``psi(R, Z) = sum_k I_k mu0 G(R, Z; R_k, Z_k)`` and the matching
    ``(B_R, B_Z)``, each from the exact elliptic-integral ring Green function.

    Parameters
    ----------
    r_filament : array_like
        Filament major radii, positive [m].
    z_filament : array_like
        Filament heights [m].
    current : array_like
        Filament currents, one per filament [A].
    r_obs : array_like
        Observation major radii [m].
    z_obs : array_like
        Observation heights, broadcast against *r_obs* [m].
    psi_per_radian : bool
        Required, no default.  ``False`` returns the full flux through the
        toroidal circle (Wb, the IMAS Data Dictionary storage since #278/#281);
        ``True`` returns it divided by 2 pi (Wb/rad, the g-file family) [-].

    Returns
    -------
    tuple of np.ndarray
        ``(psi, b_r, b_z)`` with the broadcast shape of the observation
        points; psi in Wb or Wb/rad as *psi_per_radian* says, the fields in
        tesla [-].

    Raises
    ------
    ValueError
        Filament arrays of different lengths, empty, non-finite, or a
        non-positive filament radius; *psi_per_radian* not a bool; a
        non-finite or negative-radius observation point; an observation point
        on a filament, where the ring flux and field diverge.

    Processing steps
    ----------------
    1. Validate the filaments and the observation points, and refuse an
       observation point closer to a filament than 1e-9 times its radius.
    2. Sum ``I_k`` times :func:`vaft.formula.green.green_psi_exact` and
       :func:`vaft.formula.green.green_br_bz_exact` over the filaments.
    3. Divide the flux by 2 pi when *psi_per_radian* is true.

    Input semantics
    ---------------
    Filaments are a numerical representation of a toroidal current, not a
    physical current profile: positions and currents may come from a fit, a
    discretization of a reconstructed ``J_phi``, or a prescribed test.

    Output semantics
    ----------------
    The plasma (or coil) contribution only; a measured signal also contains the
    PF and passive-structure fields, which superpose linearly.

    Convention
    ----------
    The flux grows towards a positive current (current in +phi of a
    right-handed ``(R, phi, Z)``), as :func:`green_psi_exact` returns it: the
    COCOS 13 sign for Wb and COCOS 3 for Wb/rad.  Negate the flux for COCOS 11
    (IMAS) or 1; the fields are physical and carry no COCOS.  To compare with
    an ODS ``psi``, convert with
    :func:`vaft.data.eqdsk.ods_psi_to_wb_per_radian_factor` first.

    Applicability
    -------------
    Machine-independent.

    Limitations
    -----------
    The ideal ring is singular on itself: within a few filament spacings of a
    filament the flux and field are those of a line current, not of the
    distributed current it stands for.  Use
    :func:`vaft.formula.green.straight_filament_core_field` for a finite-core
    local regularization.

    Provenance
    ----------
    .. [1] Issue #2468, current filament methods; the Green function is
       :func:`vaft.formula.green.green_psi_exact`.
    """
    if not isinstance(psi_per_radian, (bool, np.bool_)):
        raise ValueError(f"psi_per_radian must be True (Wb/rad) or False (Wb), not {psi_per_radian!r}")
    r, z, i = _filaments(r_filament, z_filament, current)
    ro, zo = np.broadcast_arrays(np.asarray(r_obs, dtype=float), np.asarray(z_obs, dtype=float))
    if not (np.all(np.isfinite(ro)) and np.all(np.isfinite(zo))) or np.any(ro < 0.0):
        raise ValueError("observation points must be finite with R >= 0")
    shape = ro.shape
    ro, zo = ro.reshape(-1, 1), zo.reshape(-1, 1)
    distance = np.hypot(ro - r[None, :], zo - z[None, :])
    if np.any(distance <= _COINCIDENT_FRACTION * r[None, :]):
        raise ValueError(
            "an observation point lies on a filament, where the ring flux and field diverge; "
            "move it or regularize with straight_filament_core_field"
        )
    psi = green_psi_exact(ro, zo, r[None, :], z[None, :]) @ i
    br, bz = green_br_bz_exact(ro, zo, r[None, :], z[None, :])
    if psi_per_radian:
        psi = psi / (2.0 * np.pi)
    return psi.reshape(shape), (br @ i).reshape(shape), (bz @ i).reshape(shape)


def discrete_current_moments(
    r_filament: Any, z_filament: Any, current: Any, *, max_order: int = 4,
) -> CurrentMomentRepresentation:
    """Total current, centroid and central moments of a set of toroidal current filaments.

    The discrete form of :func:`derive_current_moments`:
    ``I_p = sum_k I_k``, ``(R_c, Z_c) = (1/I_p) sum_k I_k (R_k, Z_k)`` and
    ``mu_pq = (1/I_p) sum_k I_k (R_k - R_c)**p (Z_k - Z_c)**q`` for
    ``2 <= p + q <= max_order``, in the same representation, so a filament
    set and a gridded ``J_phi`` are compared moment by moment.

    Parameters
    ----------
    r_filament : array_like
        Filament major radii, positive [m].
    z_filament : array_like
        Filament heights [m].
    current : array_like
        Filament currents [A].
    max_order : int, optional
        Highest total order ``p + q``, at least two [-].

    Returns
    -------
    CurrentMomentRepresentation
        The same record :func:`derive_current_moments` returns, with
        ``current_density_source = "filaments"`` [-].

    Raises
    ------
    ValueError
        Inconsistent or non-finite filament arrays, *max_order* below two, or
        a zero total current, which leaves the centroid undefined.

    Processing steps
    ----------------
    1. Sum the currents and their first moments for the centroid.
    2. Sum every central moment with ``2 <= p + q <= max_order``, normalized
       by the total current.

    Defaults
    --------
    ``max_order = 4`` is a numerical convenience, the same as
    :func:`derive_current_moments`.

    Convention
    ----------
    Moments of the current through the poloidal cross-section (no 2 pi R
    weight), central about the current centroid and normalized by ``I_p``, in
    m**(p+q) -- the convention of :class:`CurrentMomentRepresentation`.  A
    gridded density becomes filaments with ``I_k = J_phi dR dZ`` per cell,
    and then both routes give the same numbers.  ``(R_c, Z_c)`` is the
    geometric current centroid, not the toroidal magnetic current centre; for
    that, use :func:`filament_toroidal_current_moments` with
    :func:`magnetic_current_centre`.

    Applicability
    -------------
    Machine-independent.

    Limitations
    -----------
    These are geometric moments of the filament set, not the magnetic
    (Grad-Shafranov-compatible) multipole moments an exterior field
    measures; those are issue #943 Part B.  With currents of one sign the
    covariance is positive semi-definite and its rank is at most
    ``min(2, N_f - 1)``; with mixed signs it can be indefinite and the
    "widths" lose their meaning, and a near-cancelling total makes every
    normalized moment ill-conditioned.  Only an exactly zero total is refused,
    as in :func:`derive_current_moments`; a relative near-zero threshold
    waits on the #943 Part B decision and will apply to both.  A set of N filaments determines its
    moments, not the reverse: filament count alone does not say which moment
    orders magnetic data can recover.

    Provenance
    ----------
    .. [1] Issue #2468 (discrete moments) and issue #943 (moment definitions).
    """
    r, z, i = _filaments(r_filament, z_filament, current)
    if isinstance(max_order, bool) or int(max_order) != max_order or int(max_order) < 2:
        raise ValueError(f"max_order must be an integer of at least 2, not {max_order!r}")
    total = float(np.sum(i))
    if total == 0.0 or not np.isfinite(total):
        raise ValueError("the total filament current is zero; the centroid is undefined")
    r_c = float(np.sum(i * r) / total)
    z_c = float(np.sum(i * z) / total)
    dr, dz = r - r_c, z - z_c
    moments = {
        (p, n - p): float(np.sum(i * dr**p * dz**(n - p)) / total)
        for n in range(2, int(max_order) + 1) for p in range(n, -1, -1)
    }
    provenance = DerivationProvenance(
        "discrete sum of central current moments over toroidal filaments",
        source_type="filaments",
        source_fields=("r_filament", "z_filament", "current"),
        notes=(f"{r.size} filaments", "moments central about the current centroid, normalized by I_p"),
    )
    return CurrentMomentRepresentation(total, r_c, z_c, moments, int(max_order), "filaments", provenance)


__all__ = ["discrete_current_moments", "filament_flux_and_field"]
