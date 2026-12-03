"""Toroidal current filaments: the finite-core kernel, the forward model and discrete moments (#2468).

The truths are independent of the code under test: closed-form straight-core
and thin-ring results, Ampere's law evaluated on the Solov'ev equilibrium's own
flux map (not on a current that was handed to the filaments), and the gridded
moments of #943 Part A.  No check feeds the filament total current back in as
its own reference.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline

from vaft.formula.constants import MU0
from vaft.formula.green import green_psi_exact, straight_filament_core_field
from vaft.process._equilibrium_moments import _flux_function_current
from vaft.process.equilibrium import (
    current_centroid,
    current_moment,
    derive_current_moments,
    discrete_current_moments,
    filament_flux_and_field,
    fractional_cell_weights_from_boundary,
    solovev_example,
)


def _uniform_core(r0=1.0, z0=0.0, a=0.02, current=1.0e5, nr=40, nt=64):
    """A uniform circular core as equal-area polar cells, one filament per cell."""
    edges = np.sqrt(np.linspace(0.0, 1.0, nr + 1)) * a
    rho = 0.5 * (edges[1:] + edges[:-1])
    rr, tt = np.meshgrid(rho, (np.arange(nt) + 0.5) * 2 * np.pi / nt, indexing="ij")
    return (r0 + rr * np.cos(tt)).ravel(), (z0 + rr * np.sin(tt)).ravel(), np.full(rr.size, current / rr.size)


def _solovev_filaments(topology):
    eq = solovev_example(topology)
    w = fractional_cell_weights_from_boundary(eq.r, eq.z, eq.lcfs.r, eq.lcfs.z)
    j = _flux_function_current(eq)
    cells = j * w * np.gradient(eq.r)[:, None] * np.gradient(eq.z)[None, :]
    rm, zm = np.meshgrid(eq.r, eq.z, indexing="ij")
    keep = cells != 0.0
    return eq, j, w, rm[keep], zm[keep], cells[keep]


# ----------------------------------------------------------------- straight core


def test_straight_core_is_the_line_current_outside_and_finite_inside():
    a, current = 0.05, 2.0e5
    rho = np.array([0.0, 0.5 * a, a, 2 * a, 10 * a])
    b, flux = straight_filament_core_field(rho, current, a)
    line = MU0 * current / (2 * np.pi)
    np.testing.assert_allclose(b[2:], line / rho[2:])
    np.testing.assert_allclose(flux[2:], line * np.log(a / rho[2:]))
    assert b[0] == 0.0 and flux[0] == pytest.approx(line / 2)            # finite on the axis
    assert b[1] == pytest.approx(line * 0.5 / a)                          # linear inside
    # continuous at the surface, and B = -dA/drho throughout
    np.testing.assert_allclose(straight_filament_core_field(a * (1 - 1e-12), current, a), (b[2], flux[2]), atol=1e-9)
    grid = np.linspace(1e-4, 5 * a, 2001)
    bb, aa = straight_filament_core_field(grid, current, a)
    np.testing.assert_allclose(-np.gradient(aa, grid)[5:-5], bb[5:-5], rtol=2e-3, atol=1e-6)


def test_straight_core_tends_to_the_line_as_the_core_shrinks():
    b_line = MU0 * 1.0e5 / (2 * np.pi * 0.01)
    for a in (1e-3, 1e-5):
        assert straight_filament_core_field(0.01, 1.0e5, a)[0] == pytest.approx(b_line)
    assert straight_filament_core_field(0.0, 1.0e5, 1e-5)[0] == 0.0     # the singularity is removed, not moved


def test_straight_core_embedded_in_a_ring_is_the_thin_ring_limit_of_the_exact_kernel():
    r0, a, current = 1.0, 0.01, 1.0e5
    for rho in (0.01, 0.02, 0.04):
        _, flux = straight_filament_core_field(rho, current, a)
        embedded = 2 * np.pi * r0 * (flux + MU0 * current / (2 * np.pi) * (np.log(8 * r0 / a) - 2))
        exact = current * green_psi_exact(r0, rho, r0, 0.0)
        # O(rho/R) corrections, measured below 5e-4: tight enough that a wrong constant (-7/4 for -2) fails
        assert embedded == pytest.approx(exact, rel=2e-3)


def test_straight_core_mean_flux_gives_the_ring_self_inductance():
    r0, a = 1.0, 0.01
    rho = np.linspace(0.0, a, 4001)
    _, flux = straight_filament_core_field(rho, 1.0, a)
    mean = np.trapezoid(flux * 2 * rho / a**2, rho)                       # current-weighted over the core
    inductance = 2 * np.pi * r0 * (mean + MU0 / (2 * np.pi) * (np.log(8 * r0 / a) - 2))
    assert inductance == pytest.approx(MU0 * r0 * (np.log(8 * r0 / a) - 1.75), rel=1e-6)


@pytest.mark.parametrize("bad", [dict(distance=-1e-3), dict(distance=np.nan), dict(core_radius=0.0),
                                 dict(core_radius=np.nan), dict(core_radius=np.inf), dict(current=np.inf)])
def test_straight_core_rejects_bad_geometry(bad):
    kw = dict(distance=0.1, current=1.0, core_radius=0.05) | bad
    with pytest.raises(ValueError):
        straight_filament_core_field(**kw)


# ----------------------------------------------------------------- forward model


def test_filament_flux_needs_an_explicit_unit_and_scales_by_two_pi():
    with pytest.raises(TypeError):
        filament_flux_and_field(1.0, 0.0, 1.0, 1.2, 0.1)                  # no silent default
    with pytest.raises(ValueError):
        filament_flux_and_field(1.0, 0.0, 1.0, 1.2, 0.1, psi_per_radian="Wb")
    wb = filament_flux_and_field([1.0, 0.8], [0.0, 0.2], [1e5, -3e4], 1.2, 0.1, psi_per_radian=False)
    rad = filament_flux_and_field([1.0, 0.8], [0.0, 0.2], [1e5, -3e4], 1.2, 0.1, psi_per_radian=True)
    assert wb[0] == pytest.approx(2 * np.pi * rad[0])
    assert (wb[1], wb[2]) == (rad[1], rad[2])


def test_filament_flux_is_linear_superposition_and_keeps_the_observation_shape():
    rf, zf, cur = np.array([0.5, 0.7, 0.6]), np.array([0.0, 0.1, -0.2]), np.array([1e4, 2e4, -5e3])
    ro, zo = np.meshgrid(np.linspace(0.2, 1.0, 5), np.linspace(-0.5, 0.5, 4), indexing="ij")
    total = filament_flux_and_field(rf, zf, cur, ro, zo, psi_per_radian=False)
    parts = [filament_flux_and_field(rf[k], zf[k], cur[k], ro, zo, psi_per_radian=False) for k in range(3)]
    for t, p in zip(total, zip(*parts)):
        assert t.shape == ro.shape
        np.testing.assert_allclose(t, sum(p), rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(total[0], (green_psi_exact(ro[..., None], zo[..., None], rf, zf) * cur).sum(-1))


def test_filament_field_is_the_curl_of_its_flux_in_either_unit():
    rf, zf, cur = [0.55, 0.62], [0.05, -0.08], [6e4, 4e4]
    r, z, h = 0.9, 0.17, 1e-5
    for per_radian, factor in ((False, 2 * np.pi), (True, 1.0)):
        def psi(rr, zz):
            return filament_flux_and_field(rf, zf, cur, rr, zz, psi_per_radian=per_radian)[0]
        _, br, bz = filament_flux_and_field(rf, zf, cur, r, z, psi_per_radian=per_radian)
        dpsi_dr = (psi(r + h, z) - psi(r - h, z)) / (2 * h)
        dpsi_dz = (psi(r, z + h) - psi(r, z - h)) / (2 * h)
        # the green_psi_exact sign: flux grows towards a positive current
        assert bz == pytest.approx(dpsi_dr / (factor * r), rel=1e-6)
        assert br == pytest.approx(-dpsi_dz / (factor * r), rel=1e-6)


def test_filament_flux_refuses_points_on_a_filament_and_bad_filaments():
    with pytest.raises(ValueError, match="on a filament"):
        filament_flux_and_field([0.5, 0.6], [0.0, 0.0], [1.0, 1.0], [0.6, 0.9], [0.0, 0.0], psi_per_radian=False)
    for bad in (([0.0], [0.0], [1.0]), ([0.5, 0.6], [0.0], [1.0]), ([0.5], [np.nan], [1.0]), ([], [], [])):
        with pytest.raises(ValueError):
            filament_flux_and_field(*bad, 0.9, 0.0, psi_per_radian=False)
    for r_obs, z_obs in ((np.nan, 0.0), (0.9, np.inf), (-0.1, 0.0)):
        with pytest.raises(ValueError, match="observation"):
            filament_flux_and_field([0.5], [0.0], [1.0], r_obs, z_obs, psi_per_radian=False)


def test_discretized_core_reproduces_the_regularized_ring_inside_and_outside():
    r0, a, current = 1.0, 0.02, 1.0e5
    rf, zf, cur = _uniform_core(r0, 0.0, a, current)
    for rho in (1e-7, 0.5 * a, 1.5 * a, 3 * a):
        psi, _, _ = filament_flux_and_field(rf, zf, cur, r0, rho, psi_per_radian=False)
        _, flux = straight_filament_core_field(rho, current, a)
        local = 2 * np.pi * r0 * (flux + MU0 * current / (2 * np.pi) * (np.log(8 * r0 / a) - 2))
        assert psi == pytest.approx(local, rel=3 * a / r0)


def _loop_integral(br, bz, r, z):
    """``loop integral B . dl`` over a closed (R, Z) polygon, in the right-handed sense about +phi.

    With R to the right and Z up that sense is clockwise: above a +phi current
    ``B = mu0 I/(2 pi rho) phi x rho`` points to +R.
    """
    dr, dz = np.roll(r, -1) - r, np.roll(z, -1) - z
    bm_r, bm_z = 0.5 * (br + np.roll(br, -1)), 0.5 * (bz + np.roll(bz, -1))
    sign = np.sign(np.sum(r * np.roll(z, -1) - np.roll(r, -1) * z))     # +1 if the polygon runs counter-clockwise
    return -sign * np.sum(bm_r * dr + bm_z * dz)


@pytest.mark.parametrize("topology", ["limited", "single_null"])
def test_filament_field_obeys_ampere_against_the_solovev_flux_map(topology):
    """The truth is the equilibrium's own flux map: mu0 I_p is the loop integral of its B_pol on the LCFS.

    The Solov'ev source fills all space, so only the LCFS bounds the plasma
    current; the filaments carry just that current, so any loop around them
    must give the same circulation.
    """
    eq, _, _, rf, zf, cur = _solovev_filaments(topology)
    # the record is COCOS 11, full Wb: B_R = psi_Z/(2 pi R), B_Z = -psi_R/(2 pi R)
    spline = RectBivariateSpline(eq.r, eq.z, eq.psi, kx=5, ky=5)
    lr, lz = np.asarray(eq.lcfs.r, dtype=float), np.asarray(eq.lcfs.z, dtype=float)
    if np.hypot(lr[0] - lr[-1], lz[0] - lz[-1]) < 1e-12:
        lr, lz = lr[:-1], lz[:-1]
    truth = _loop_integral(spline.ev(lr, lz, dy=1) / (2 * np.pi * lr), -spline.ev(lr, lz, dx=1) / (2 * np.pi * lr),
                           lr, lz)
    t = np.linspace(0.0, 2 * np.pi, 2001)[:-1]
    rc = 0.5 * (lr.min() + lr.max())
    loop_r, loop_z = rc + 0.29 * np.cos(t), 0.47 * np.sin(t)
    _, br, bz = filament_flux_and_field(rf, zf, cur, loop_r, loop_z, psi_per_radian=False)
    filament = _loop_integral(br, bz, loop_r, loop_z)
    # COCOS 11 orients the flux, not the field: Ampere gives +mu0 I_p for a +phi current
    assert truth == pytest.approx(MU0 * eq.ip, rel=3e-3)
    assert filament == pytest.approx(truth, rel=3e-3)


# ----------------------------------------------------------------- discrete moments


def test_discrete_moments_of_gridded_current_equal_the_gridded_moments():
    """An identity check, not an independent truth: both routes use the same cell areas."""
    eq, j, w, rf, zf, cur = _solovev_filaments("single_null")
    rep = discrete_current_moments(rf, zf, cur, max_order=4)
    total, r_c, z_c = current_centroid(j, eq.r, eq.z, weights=w)
    assert (rep.total_current, rep.centroid_r, rep.centroid_z) == (
        pytest.approx(total), pytest.approx(r_c), pytest.approx(z_c))
    for pq, value in rep.central_moments.items():
        assert value == pytest.approx(current_moment(j, eq.r, eq.z, *pq, weights=w), rel=1e-9, abs=1e-15)
    ref = derive_current_moments(eq)
    assert rep.covariance == pytest.approx(ref.covariance, rel=1e-9)
    assert rep.current_density_source == "filaments"


def test_discrete_moments_of_a_uniform_core_are_the_disk_moments():
    rep = discrete_current_moments(*_uniform_core(1.0, 0.1, 0.05, 1e5, nr=200, nt=128), max_order=4)
    assert rep.total_current == pytest.approx(1e5)
    assert (rep.centroid_r, rep.centroid_z) == (pytest.approx(1.0), pytest.approx(0.1))
    np.testing.assert_allclose(rep.covariance, np.diag([0.05**2 / 4] * 2), rtol=1e-4, atol=1e-12)
    assert rep.central_moments[(4, 0)] == pytest.approx(0.05**4 / 8, rel=1e-3)


def test_covariance_rank_is_at_most_min_two_n_minus_one_for_one_sign():
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 6):
        r, z = 0.5 + 0.1 * rng.random(n), 0.1 * rng.standard_normal(n)
        cov = discrete_current_moments(r, z, rng.uniform(0.1, 1.0, n), max_order=2).covariance
        values = np.linalg.eigvalsh(cov)
        assert np.all(values > -1e-15)
        assert int(np.sum(values > 1e-12)) == min(2, n - 1)


def test_mixed_signs_can_make_the_covariance_indefinite():
    # a net-positive pair along R and a net-negative-weighted pair along Z
    cov = discrete_current_moments([0.4, 0.6, 0.5, 0.5], [0.0, 0.0, -0.1, 0.1], [1.0, 1.0, -0.4, -0.4]).covariance
    assert np.linalg.eigvalsh(cov).min() < 0.0


def test_central_moments_are_invariant_under_rigid_shift_and_current_scaling():
    r, z, cur = np.array([0.5, 0.62, 0.55, 0.47]), np.array([0.0, 0.05, -0.1, 0.12]), np.array([3.0, 1.0, 2.0, 1.5])
    a = discrete_current_moments(r, z, cur)
    b = discrete_current_moments(r + 0.07, z - 0.03, 4.2 * cur)
    assert b.centroid_r - a.centroid_r == pytest.approx(0.07)
    assert b.total_current == pytest.approx(4.2 * a.total_current)
    for pq in a.central_moments:
        assert b.central_moments[pq] == pytest.approx(a.central_moments[pq], rel=1e-9, abs=1e-15)


def test_discrete_moments_refuse_a_zero_total_and_a_low_order():
    with pytest.raises(ValueError, match="zero"):
        discrete_current_moments([0.5, 0.6], [0.0, 0.0], [1.0, -1.0])
    for order in (1, 2.9):
        with pytest.raises(ValueError):
            discrete_current_moments([0.5], [0.0], [1.0], max_order=order)
