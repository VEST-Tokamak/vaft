"""Toroidal magnetic current moments (#943 Part B).

Independent truths only: exact polynomial algebra for Delta* f = 0, the
m <= 2 table as Wootton tabulates it, polar Gauss quadrature of a uniform
disk, ring Green functions on a contour (Green identity), and closed forms
for two filaments. The two named centres -- geometric current centroid and
magnetic current centre -- are checked to differ where they must.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vaft.data.equilibrium import DerivationProvenance, ToroidalCurrentMomentRepresentation
from vaft.formula import equilibrium as fe
from vaft.formula.equilibrium import (
    geometric_vertical_centroid_weight,
    toroidal_current_moment_basis,
    toroidal_current_moment_basis_gradient,
)
from vaft.formula.green import green_br_bz_exact, green_psi_exact
from vaft.process.equilibrium import (
    closed_contour_outward_normals,
    current_centroid,
    derive_current_moments,
    derive_toroidal_current_moments,
    filament_toroidal_current_moments,
    fractional_cell_weights_from_boundary,
    geometric_vertical_current_centroid_from_contour,
    magnetic_current_centre,
    solovev_example,
    toroidal_current_moments,
    toroidal_current_moments_from_contour,
    translate_toroidal_current_moments,
)

R0, Z0 = 0.4, 0.05


# --- the basis -------------------------------------------------------------------------------

def _delta_star_poly(poly):
    """Delta* of a polynomial in X = R/R0, Y = (Z-Z0)/R0, times R0**2 (exact algebra)."""
    out = {}
    for (i, j), c in poly.items():
        if i >= 2 and i*(i - 2):                       # (d_X**2 - X**-1 d_X) X**i = i (i-2) X**(i-2)
            out[(i - 2, j)] = out.get((i - 2, j), 0.0) + c*i*(i - 2)
        if j >= 2:
            out[(i, j - 2)] = out.get((i, j - 2), 0.0) + c*j*(j - 1)
    return {k: v for k, v in out.items() if abs(v) > 1e-12}


@pytest.mark.parametrize("order", [0, 1, 2, 4, 8])
def test_every_weight_solves_the_homogeneous_grad_shafranov_equation_exactly(order):
    for _, poly in fe._toroidal_moment_polynomials(order):
        assert _delta_star_poly(poly) == {}


def test_order_two_matches_the_table_as_wootton_gives_it():
    rng = np.random.default_rng(3)
    r, z = rng.uniform([0.12, -0.4], [0.9, 0.4], (40, 2)).T
    x, y = r - R0, z - Z0
    table = [
        np.ones_like(r),
        x*(1 + x/(2*R0)),
        y*(1 + x/R0)**2,
        x**2*(1 + x/(2*R0))**2 - y**2*(1 + x/R0)**2,
        (2*x*y*(1 + x/(2*R0)) - 4*y**3/(3*R0))*(1 + x/R0)**2,
    ]
    basis = toroidal_current_moment_basis(r, z, 2, R0, Z0)
    for k, expected in enumerate(table):
        np.testing.assert_allclose(basis[k], expected, rtol=0, atol=1e-14)
    # the owner's antisymmetric first order, not Brusati's Z
    np.testing.assert_allclose(basis[2], (z - Z0)*r**2/R0**2, atol=1e-15)
    np.testing.assert_allclose(basis[1], (r**2 - R0**2)/(2*R0), atol=1e-15)


@pytest.mark.parametrize("m", [1, 2, 3, 5])
def test_each_order_reduces_to_the_cylindrical_multipole_at_large_aspect_ratio(m):
    # f^s_m + i f^a_m = (x + iz)**m (1 + O(rho/R0)): the error is one order higher than the term
    t = np.linspace(0, 2*np.pi, 7)
    errors = []
    for eps in (0.01, 0.005):
        x, z = eps*np.cos(t), eps*np.sin(t)
        basis = toroidal_current_moment_basis(R0 + x, Z0 + z, m, R0, Z0)
        cyl = (x + 1j*z)**m
        err = np.abs(basis[2*m - 1] + 1j*basis[2*m] - cyl).max()
        assert err < 4*m*(eps/R0)*eps**m
        errors.append(err)
    assert errors[0]/errors[1] == pytest.approx(2.0**(m + 1), rel=0.1)


def test_gradient_matches_finite_differences():
    r, z, h = np.array([0.2, 0.55]), np.array([-0.1, 0.3]), 1e-6
    d_r, d_z = toroidal_current_moment_basis_gradient(r, z, 5, R0, Z0)
    f = lambda rr, zz: toroidal_current_moment_basis(rr, zz, 5, R0, Z0)
    np.testing.assert_allclose(d_r, (f(r + h, z) - f(r - h, z))/(2*h), rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(d_z, (f(r, z + h) - f(r, z - h))/(2*h), rtol=1e-6, atol=1e-9)


def test_the_span_does_not_depend_on_the_origin():
    rng = np.random.default_rng(4)
    r, z = rng.uniform([0.1, -0.6], [1.2, 0.6], (300, 2)).T
    for order in (2, 3, 4):
        a = toroidal_current_moment_basis(r, z, order, R0, Z0).T
        b = toroidal_current_moment_basis(r, z, order, 0.7, -0.2).T
        assert np.linalg.matrix_rank(a) == np.linalg.matrix_rank(np.hstack([a, b])) == 2*order + 1


def test_brusati_weight_is_separate_and_is_z_minus_z0():
    assert geometric_vertical_centroid_weight(0.3, 0.1) == pytest.approx(0.2)
    # it is not the hierarchy's antisymmetric first order
    assert toroidal_current_moment_basis(0.6, 0.3, 1, R0, 0.1)[2] != pytest.approx(0.2)


def test_basis_refuses_bad_input():
    with pytest.raises(ValueError):
        toroidal_current_moment_basis(0.5, 0.0, 2, 0.0)
    with pytest.raises(ValueError):
        toroidal_current_moment_basis(0.5, 0.0, 1.5, R0)
    with pytest.raises(ValueError):
        toroidal_current_moment_basis(np.nan, 0.0, 2, R0)
    with pytest.raises(ValueError):
        toroidal_current_moment_basis(0.5, 0.0, True, R0)
    with pytest.raises(ValueError):
        filament_toroidal_current_moments([0.3], [0.0], [1.0], reference=(R0, Z0), max_order=True)


# --- area moments ----------------------------------------------------------------------------

def test_gridded_disk_matches_polar_gauss_quadrature():
    rc, zc, a, j0 = 0.45, 0.08, 0.12, 3.0e6
    xg, wg = np.polynomial.legendre.leggauss(40)
    rho = 0.5*a*(xg + 1); wr = 0.5*a*wg*rho
    th = np.linspace(0, 2*np.pi, 80, endpoint=False)
    rr = (rc + rho[:, None]*np.cos(th)).ravel(); zz = (zc + rho[:, None]*np.sin(th)).ravel()
    w = (wr[:, None]*np.full(th.size, 2*np.pi/th.size)).ravel()
    truth = toroidal_current_moment_basis(rr, zz, 3, R0, Z0) @ (j0*w)

    r = np.linspace(0.25, 0.65, 321); z = np.linspace(-0.12, 0.28, 321)
    t = np.linspace(0, 2*np.pi, 1441)
    weights = fractional_cell_weights_from_boundary(r, z, rc + a*np.cos(t), zc + a*np.sin(t))
    q = toroidal_current_moments(np.full((r.size, z.size), j0), r, z, reference=(R0, Z0), max_order=3,
                                 weights=weights)
    np.testing.assert_allclose(q, truth, rtol=2e-3, atol=2e-3*abs(truth[0])*a**3)


def test_filament_moments_are_the_weighted_sums_and_linear():
    rf, zf = np.array([0.3, 0.5]), np.array([0.1, -0.05])
    q1 = filament_toroidal_current_moments(rf, zf, [1.0, 0.0], reference=(R0, Z0), max_order=3)
    q2 = filament_toroidal_current_moments(rf, zf, [0.0, 1.0], reference=(R0, Z0), max_order=3)
    q = filament_toroidal_current_moments(rf, zf, [2.0, -3.0], reference=(R0, Z0), max_order=3)
    np.testing.assert_allclose(q, 2*q1 - 3*q2, rtol=1e-14)
    np.testing.assert_allclose(q1, toroidal_current_moment_basis(0.3, 0.1, 3, R0, Z0), rtol=1e-14)


def test_translation_is_exact():
    rng = np.random.default_rng(5)
    rf, zf = rng.uniform([0.2, -0.3], [0.7, 0.3], (6, 2)).T
    cur = rng.uniform(-1e5, 2e5, 6)
    q_a = filament_toroidal_current_moments(rf, zf, cur, reference=(R0, Z0), max_order=4)
    q_b = filament_toroidal_current_moments(rf, zf, cur, reference=(0.9, -0.25), max_order=4)
    moved = translate_toroidal_current_moments(q_a, reference=(R0, Z0), new_reference=(0.9, -0.25))
    np.testing.assert_allclose(moved, q_b, rtol=1e-9, atol=1e-9*np.abs(q_b).max())


@pytest.mark.parametrize("order, new", [(8, (4.0, 0.0)), (10, (0.05, 2.0)), (10, (0.9, -0.25))])
def test_translation_stays_exact_for_large_shifts_and_high_orders(order, new):
    # a least-squares fit of T lost all accuracy here (100 % at M = 8); the rational solve does not
    rng = np.random.default_rng(7)
    rf, zf = rng.uniform([0.2, -0.3], [0.7, 0.3], (8, 2)).T
    cur = rng.uniform(-1e5, 2e5, 8)
    q_a = filament_toroidal_current_moments(rf, zf, cur, reference=(R0, 0.0), max_order=order)
    q_b = filament_toroidal_current_moments(rf, zf, cur, reference=new, max_order=order)
    moved = translate_toroidal_current_moments(q_a, reference=(R0, 0.0), new_reference=new)
    np.testing.assert_allclose(moved, q_b, rtol=0, atol=1e-12*np.abs(q_b).max())


# --- contour moments (Green identity) ---------------------------------------------------------

_RF = np.array([0.25, 0.45, 0.6, 0.35])
_ZF = np.array([0.1, -0.15, 0.05, 0.2])
_IF = np.array([1.0e5, 8.0e4, -2.0e4, 5.0e4])


def _contour_fields(sources, n=800):
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    rc, zc = 0.42 + 0.32*np.cos(t), 0.38*np.sin(t)
    psi = np.zeros_like(rc); br = np.zeros_like(rc); bz = np.zeros_like(rc)
    for r, z, i in sources:
        psi += i*green_psi_exact(rc, zc, r, z)
        b_r, b_z = green_br_bz_exact(rc, zc, r, z)
        br += i*b_r; bz += i*b_z
    n_r, n_z = closed_contour_outward_normals(rc, zc)
    dpsi_dn = 2*np.pi*rc*(n_r*bz - n_z*br)                # full-weber flux
    return rc, zc, psi, dpsi_dn


def test_contour_moments_equal_the_enclosed_filament_moments_and_ignore_outside_sources():
    inside = list(zip(_RF, _ZF, _IF))
    rc, zc, psi, dpsi = _contour_fields(inside + [(1.3, 0.0, 3.0e5)])
    q = toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(R0, Z0), max_order=4,
                                              psi_per_radian=False)
    truth = filament_toroidal_current_moments(_RF, _ZF, _IF, reference=(R0, Z0), max_order=4)
    np.testing.assert_allclose(q, truth, rtol=0, atol=1e-5*np.abs(truth).max())
    # Ampere's law: the constant weight gives the enclosed current
    assert q[0] == pytest.approx(_IF.sum(), rel=1e-5)


def test_contour_moments_are_the_same_in_wb_per_radian_and_either_orientation():
    rc, zc, psi, dpsi = _contour_fields(list(zip(_RF, _ZF, _IF)))
    wb = toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(R0, Z0), psi_per_radian=False)
    rad = toroidal_current_moments_from_contour(rc[::-1], zc[::-1], psi[::-1]/(2*np.pi), dpsi[::-1]/(2*np.pi),
                                                reference=(R0, Z0), psi_per_radian=True)
    np.testing.assert_allclose(rad, wb, rtol=1e-12)
    # the unit flag matters: the wrong one is off by 2 pi
    wrong = toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(R0, Z0), psi_per_radian=True)
    np.testing.assert_allclose(wrong, 2*np.pi*wb, rtol=1e-12)
    with pytest.raises(TypeError):
        toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(R0, Z0), psi_per_radian=1)
    # one value too many on an open (not repeated) contour is a mismatch, not a closing node
    with pytest.raises(ValueError, match="one value per contour node"):
        toroidal_current_moments_from_contour(rc, zc, np.r_[psi, psi[0]], np.r_[dpsi, dpsi[0]],
                                              reference=(R0, Z0), psi_per_radian=False)
    # a repeated closing node may carry its values
    closed = toroidal_current_moments_from_contour(np.r_[rc, rc[0]], np.r_[zc, zc[0]], np.r_[psi, psi[0]],
                                                   np.r_[dpsi, dpsi[0]], reference=(R0, Z0), psi_per_radian=False)
    np.testing.assert_allclose(closed, wb, rtol=1e-12)


def test_contour_gives_the_geometric_vertical_centroid_not_the_magnetic_height():
    rc, zc, psi, dpsi = _contour_fields(list(zip(_RF, _ZF, _IF)))
    total, z_geo = geometric_vertical_current_centroid_from_contour(rc, zc, psi, dpsi, psi_per_radian=False,
                                                                   z_reference=0.3)
    assert total == pytest.approx(_IF.sum(), rel=1e-5)
    assert z_geo == pytest.approx(float(_ZF @ _IF/_IF.sum()), abs=1e-6)
    z_mag = float((_ZF*_RF**2) @ _IF/((_RF**2) @ _IF))
    assert abs(z_geo - z_mag) > 1e-2
    with pytest.raises(ValueError, match="below"):
        geometric_vertical_current_centroid_from_contour(rc, zc, psi, dpsi, psi_per_radian=False,
                                                         absolute_current=1e12)


def _nonuniform_ellipse(n=600):
    s = np.linspace(0, 2*np.pi, n, endpoint=False)
    t = s + 0.4*np.sin(s + 0.79)                            # uneven, up-down asymmetric node sampling
    return 0.42 + 0.32*np.cos(t), 0.38*np.sin(t)


def test_constant_flux_with_zero_normal_derivative_gives_zero_contour_moments():
    rc, zc = _nonuniform_ellipse()
    psi, dpsi = np.full(rc.size, 0.73), np.zeros(rc.size)
    psi_before = psi.copy()
    for per_radian in (False, True):
        q = toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(R0, Z0), max_order=4,
                                                  psi_per_radian=per_radian)
        np.testing.assert_allclose(q, 0.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(psi, psi_before)          # the gauge does not touch the caller's array


def test_a_constant_flux_offset_leaves_contour_moments_and_vertical_centroid_invariant():
    rc, zc = _nonuniform_ellipse()
    psi = np.zeros_like(rc); br = np.zeros_like(rc); bz = np.zeros_like(rc)
    for r, z, i in zip(_RF, _ZF, _IF):
        psi += i*green_psi_exact(rc, zc, r, z)
        b_r, b_z = green_br_bz_exact(rc, zc, r, z)
        br += i*b_r; bz += i*b_z
    n_r, n_z = closed_contour_outward_normals(rc, zc)
    dpsi = 2*np.pi*rc*(n_r*bz - n_z*br)                     # full-weber flux, held fixed
    shifted = psi + 5.0                                     # an offset far above the flux variation
    shifted_before = shifted.copy()
    q = toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(R0, Z0), max_order=4,
                                              psi_per_radian=False)
    q_shift = toroidal_current_moments_from_contour(rc, zc, shifted, dpsi, reference=(R0, Z0), max_order=4,
                                                    psi_per_radian=False)
    np.testing.assert_allclose(q_shift, q, rtol=0, atol=1e-11*np.abs(q).max())
    total, z_geo = geometric_vertical_current_centroid_from_contour(rc, zc, psi, dpsi, psi_per_radian=False,
                                                                   z_reference=0.3)
    total_s, z_geo_s = geometric_vertical_current_centroid_from_contour(rc, zc, shifted, dpsi,
                                                                       psi_per_radian=False, z_reference=0.3)
    assert total_s == pytest.approx(total, rel=1e-14)
    assert z_geo_s == pytest.approx(z_geo, abs=1e-12)
    np.testing.assert_array_equal(shifted, shifted_before)


def test_raw_contour_moments_are_linear_in_independent_sources_on_a_coarse_asymmetric_grid():
    # A gauge taken from nonlinear statistics of psi (e.g. its midrange) breaks superposition by
    # ~0.65 A m in the first moments here; a mean-centred gauge keeps it to rounding.
    u = 2*np.pi*np.arange(40)/40
    t = u + 0.44*np.sin(u + 0.79)
    rc, zc = 0.45 + 0.22*np.cos(t), 0.055 + 0.34*np.sin(t)
    n_r, n_z = closed_contour_outward_normals(rc, zc)

    def fields(r, z, i):
        b_r, b_z = green_br_bz_exact(rc, zc, r, z)
        return i*green_psi_exact(rc, zc, r, z), 2*np.pi*rc*i*(n_r*b_z - n_z*b_r)   # full-weber flux

    psi_a, dpsi_a = fields(0.35, -0.04, 24000.0)
    psi_b, dpsi_b = fields(0.53, 0.21, -18000.0)

    def q(psi, dpsi):
        return toroidal_current_moments_from_contour(rc, zc, psi, dpsi, reference=(0.44, -0.03), max_order=2,
                                                     psi_per_radian=False)

    residual = q(psi_a + psi_b, dpsi_a + dpsi_b) - q(psi_a, dpsi_a) - q(psi_b, dpsi_b)
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1e-9)


def test_outward_normals_point_away_from_the_area_either_way():
    t = np.linspace(0, 2*np.pi, 64, endpoint=False)
    r, z = 0.5 + 0.2*np.cos(t), 0.2*np.sin(t)
    for sign in (1, -1):
        n_r, n_z = closed_contour_outward_normals(r[::sign], z[::sign])
        np.testing.assert_allclose(n_r, np.cos(t)[::sign], atol=2e-3)
        np.testing.assert_allclose(n_z, np.sin(t)[::sign], atol=2e-3)
    with pytest.raises(ValueError):
        closed_contour_outward_normals([0.1, 0.2], [0.0, 0.1])


# --- the two centres: worked two-filament example ---------------------------------------------

def test_two_filament_worked_example():
    """Equal currents at (0.2, +0.1) and (0.6, -0.1) m, as recorded on #943."""
    q = filament_toroidal_current_moments([0.2, 0.6], [0.1, -0.1], [1.0, 1.0], reference=(0.4, 0.0))
    r_m, z_m = magnetic_current_centre(q, reference=(0.4, 0.0))
    assert (r_m, z_m) == pytest.approx((math.sqrt(0.2), -0.08), abs=1e-14)
    # the geometric centroid of the same pair, through the API on a grid holding the two currents
    r = np.round(np.linspace(0.1, 0.7, 61), 12); z = np.round(np.linspace(-0.2, 0.2, 41), 12)
    j = np.zeros((r.size, z.size))
    for rk, zk in ((0.2, 0.1), (0.6, -0.1)):
        j[np.argmin(abs(r - rk)), np.argmin(abs(z - zk))] = 1.0
    _, r_geo, z_geo = current_centroid(j, r, z)
    assert (r_geo, z_geo) == pytest.approx((0.4, 0.0), abs=1e-12)
    # the magnetic centre does not depend on the reference the moments were taken about
    moved = translate_toroidal_current_moments(q, reference=(0.4, 0.0), new_reference=(1.1, 0.3))
    assert magnetic_current_centre(moved, reference=(1.1, 0.3)) == pytest.approx((r_m, z_m), abs=1e-10)


def test_the_two_centres_separate_most_at_low_aspect_ratio():
    gaps = []
    for big_r in (0.4, 1.0, 4.0):
        rf, zf = [big_r - 0.2, big_r + 0.2], [0.1, -0.1]
        q = filament_toroidal_current_moments(rf, zf, [1.0, 1.0], reference=(big_r, 0.0))
        r_m, z_m = magnetic_current_centre(q, reference=(big_r, 0.0))
        assert r_m > big_r                                  # outboard of the geometric centroid
        gaps.append(math.hypot(r_m - big_r, z_m - 0.0))
    assert gaps[0] > gaps[1] > gaps[2]


# --- mixed sign and near-zero current ---------------------------------------------------------

def test_mixed_sign_raw_moments_are_defined_but_the_centre_is_refused_when_ill_posed():
    q = filament_toroidal_current_moments([0.3, 0.5], [0.0, 0.0], [1.0, -1.0], reference=(R0, Z0))
    assert q[0] == 0.0 and np.all(np.isfinite(q))
    with pytest.raises(ValueError, match="zero"):
        magnetic_current_centre(q, reference=(R0, Z0))
    near = filament_toroidal_current_moments([0.3, 0.5], [0.0, 0.0], [1.0, -0.9999999], reference=(R0, Z0))
    with pytest.raises(ValueError, match="below"):
        magnetic_current_centre(near, reference=(R0, Z0), absolute_current=2.0)
    # a net current dominated by an inboard ring of the other sign: <R**2> < 0
    neg = filament_toroidal_current_moments([0.1, 1.0], [0.0, 0.0], [1.0, -0.9], reference=(R0, Z0))
    with pytest.raises(ValueError, match="not positive"):
        magnetic_current_centre(neg, reference=(R0, Z0))


# --- the equilibrium path ---------------------------------------------------------------------

def test_equilibrium_path_names_both_centres_and_agrees_with_part_a():
    eq = solovev_example("limited")
    rep = derive_toroidal_current_moments(eq, reference=(0.4, 0.0), max_order=3)
    part_a = derive_current_moments(eq)
    assert isinstance(rep, ToroidalCurrentMomentRepresentation)
    assert rep.labels == ("f0s", "f1s", "f1a", "f2s", "f2a", "f3s", "f3a")
    assert rep.total_current == pytest.approx(part_a.total_current, rel=1e-12)
    assert rep.geometric_current_centroid == pytest.approx(part_a.geometric_current_centroid, rel=1e-12)
    r_m, z_m = rep.magnetic_current_centre
    assert r_m > part_a.centroid_r                         # R**2 weighting moves it outboard
    assert r_m**2 == pytest.approx(part_a.centroid_r**2 + part_a.central_moments[(2, 0)], rel=1e-9)
    assert rep.moment("f0s") == rep.total_current
    assert "fixed reference" in " ".join(rep.provenance.notes)


def test_up_down_asymmetric_equilibrium_has_different_vertical_centres():
    rep = derive_toroidal_current_moments(solovev_example("single_null"), reference=(0.4, 0.0))
    (_, z_geo), (_, z_mag) = rep.geometric_current_centroid, rep.magnetic_current_centre
    assert z_geo != pytest.approx(z_mag, abs=1e-4)


def test_representation_validates_its_shape():
    prov = DerivationProvenance("test")
    with pytest.raises(ValueError):
        ToroidalCurrentMomentRepresentation(np.zeros(4), ("f0s", "f1s", "f1a", "f2s"), 0.4, 0.0, 2, 0.0, 0.0,
                                            None, None, "test", prov)


def test_current_centroid_is_the_geometric_one():
    r = np.linspace(0.2, 0.6, 41); z = np.linspace(-0.2, 0.2, 41)
    j = np.ones((r.size, z.size))
    total, rg, zg = current_centroid(j, r, z)
    q = toroidal_current_moments(j, r, z, reference=(R0, 0.0), max_order=1)
    r_m, _ = magnetic_current_centre(q, reference=(R0, 0.0))
    assert r_m > rg
