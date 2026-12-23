"""Current filament diagrams, part 1 (#2468): every drawn number is checked against an independent truth."""

import math

import numpy as np
import pytest
from _diagram_layout import assert_clean, check_layout

import vaft.diagram
from vaft.diagram import _current_filaments as cf
from vaft.diagram._scene import Label
from vaft.formula.green import green_br_bz_exact, green_psi_exact
from vaft.formula.magnetics import project_poloidal_field
from vaft.process.equilibrium import filament_flux_and_field, solovev_example

NAMES = cf.EXPORTS


@pytest.mark.parametrize("name", NAMES)
def test_deterministic_exported_and_registered(name):
    fn = getattr(vaft.diagram, name)
    assert fn().tikz == fn().tikz
    assert f"{name}.svg" in cf.CANONICAL_ASSETS


@pytest.mark.parametrize("name", NAMES)
def test_labels_toggle_and_validation(name):
    fn = getattr(vaft.diagram, name)
    bare = fn(labels=False)
    # chart axes keep their titles and ticks; the annotations, titles and notes go
    annotations = [it for it in bare.scene.items if isinstance(it, Label) and it.role not in ("axes", "ticks")]
    assert not annotations
    with pytest.raises(ValueError):
        fn(labels="yes")


@pytest.mark.parametrize("name", NAMES)
def test_layout_is_clean(name):
    assert_clean(check_layout(getattr(vaft.diagram, name)()), name)


# ----------------------------------------------------------------- toroidal_current_filament


def test_lumped_rings_keep_the_distributed_current_and_centroid_but_not_the_axis():
    model = vaft.diagram.toroidal_current_filament().model
    assert model["lumped_total"] == pytest.approx(model["distributed_total"], rel=1e-12)
    np.testing.assert_allclose(model["lumped_centroid"], model["distributed_centroid"], rtol=1e-12, atol=1e-12)
    # the analytic equilibrium's own plasma current, not the rings', is the reference
    assert model["distributed_total"] == pytest.approx(solovev_example("limited").ip, rel=2e-3)
    # lumping loses the variance inside each lattice cell
    assert np.trace(model["lumped_covariance"]) < np.trace(model["distributed_covariance"])
    assert np.all(np.linalg.eigvalsh(model["lumped_covariance"]) > 0)
    # the current centroid is a moment, the axis an extremum of psi: they differ
    assert math.dist(model["lumped_centroid"], model["axis"]) > 0.01


def test_every_lumped_ring_is_drawn_and_dot_area_follows_the_current():
    d = vaft.diagram.toroidal_current_filament()
    dots = d.scene.role("filament")
    assert len(dots) == d.model["n_filaments"] == 24
    fil = cf.equivalent_filaments()
    radii = np.array([np.ptp(np.asarray(p.points)[:, 0]) / 2 for p in dots])
    big = radii > 0.061                                                   # above the visibility floor
    ratio = radii[big] ** 2 / np.abs(fil["current"][big])
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-2)               # area proportional to I_k
    assert np.all(radii >= 0.06 - 1e-9)


def test_the_drawn_ring_is_one_of_the_lumped_filaments():
    d = vaft.diagram.toroidal_current_filament()
    rk, zk, ik = d.model["filament"]
    fil = cf.equivalent_filaments()
    k = int(np.argmin(np.hypot(fil["r"] - rk, fil["z"] - zk)))
    assert (fil["r"][k], fil["z"][k], fil["current"][k]) == (rk, zk, ik)
    assert d.scene.role("filament_ring") and d.scene.role("filament_current")


# ----------------------------------------------------------------- current_filament_magnetic_response


def test_response_matrix_columns_are_the_ring_green_functions():
    """A wiring check: the drawn matrix is the kernels, column by column (the kernels are verified elsewhere)."""
    m = cf.response_model()
    loops, probes, angles = m["loops"], m["probes"], m["angles"]
    sources = np.concatenate([m["sources"][g] for g in ("plasma", "PF", "wall")])
    assert m["matrix"].shape == (len(loops) + len(probes), len(sources))
    for j, (r, z) in enumerate(sources):
        np.testing.assert_allclose(m["matrix"][:len(loops), j], green_psi_exact(loops[:, 0], loops[:, 1], r, z))
        br, bz = green_br_bz_exact(probes[:, 0], probes[:, 1], r, z)
        np.testing.assert_allclose(m["matrix"][len(loops):, j], project_poloidal_field(br, bz, angles))


def test_response_is_linear_in_the_source_currents():
    m = cf.response_model()
    fil = cf.equivalent_filaments()
    psi, br, bz = filament_flux_and_field(fil["r"], fil["z"], fil["current"], m["loops"][:, 0], m["loops"][:, 1],
                                          psi_per_radian=False)
    _, br, bz = filament_flux_and_field(fil["r"], fil["z"], fil["current"], m["probes"][:, 0], m["probes"][:, 1],
                                        psi_per_radian=False)
    expected = np.concatenate([psi, project_poloidal_field(br, bz, m["angles"])])
    np.testing.assert_allclose(m["plasma_signals"], expected, rtol=1e-12)


def test_flux_loop_response_is_reciprocal():
    # a wiring check of the loop/source ordering: green_psi_exact is symmetric by construction, so this
    # confirms which index is the sensor, not the physics
    m = cf.response_model()
    loops = m["loops"]
    wall = m["sources"]["wall"]
    first_wall = list(m["groups"]).index("wall")
    for i, (rl, zl) in enumerate(loops):
        for j, (rw, zw) in enumerate(wall):
            assert m["matrix"][i, first_wall + j] == pytest.approx(float(green_psi_exact(rw, zw, rl, zl)), rel=1e-10)


def test_probe_orientation_is_tangential_to_the_probe_ring():
    _, angles = cf._probes()
    pos, _ = cf._probes()
    c_r, c_z = np.cos(angles), -np.sin(angles)                       # probe_axis of the DD clockwise angle
    radial = pos - np.array([0.425, 0.0])
    normal = radial / np.array([0.25**2, 0.53**2])                    # the ellipse's gradient
    assert np.allclose(c_r * normal[:, 0] + c_z * normal[:, 1], 0.0, atol=1e-12)


# ----------------------------------------------------------------- filament_singularity_regularization


def test_ring_field_is_a_line_current_near_the_ring_and_the_core_removes_the_singularity():
    m = vaft.diagram.filament_singularity_regularization().model
    x, ring_b, core_b = m["x"], m["ring_b"], m["core_b"]
    near = x < -1.0
    slope = np.polyfit(x[near], np.log10(ring_b[near]), 1)[0]
    assert slope == pytest.approx(-1.0, abs=0.01)                     # |B| ~ 1/d
    inside = x < -0.05
    assert np.all(np.diff(core_b[inside]) > 0)                        # linear rise inside the core
    assert core_b.max() == pytest.approx(1.0, rel=1e-3)              # B_a at the surface
    outside = (x > 0.05) & (x < 0.5)
    np.testing.assert_allclose(core_b[outside], ring_b[outside], rtol=0.05)  # O(d/R) apart outside


def test_core_sampled_as_rings_follows_the_core_not_the_ring():
    m = vaft.diagram.filament_singularity_regularization().model
    core_at = np.interp(m["xs"], m["x"], m["core_b"])
    ring_at = np.interp(m["xs"], m["x"], m["ring_b"])
    inside = m["xs"] < 0
    # inside the core: the rings add the ring's own O(a/R) toroidal field, a few percent of B_a
    assert np.max(np.abs(m["samples_b"][inside] - core_at[inside])) < 0.05
    deep = m["xs"] < -0.3
    assert np.all(ring_at[deep] > 2 * m["samples_b"][deep])
    psi_core = np.interp(m["xs"], m["x"], m["core_psi"])
    np.testing.assert_allclose(m["samples_psi"], psi_core, rtol=0.02)


def test_flux_is_logarithmic_for_the_ring_and_finite_for_the_core():
    m = vaft.diagram.filament_singularity_regularization().model
    r, a = cf._RING_R, cf._CORE_A
    d = a * 10.0 ** m["x"]
    thin = m["x"] < -1.0
    np.testing.assert_allclose(m["ring_psi"][thin], np.log(8 * r / d[thin]) - 2, rtol=5e-3)
    assert m["core_psi"][0] == pytest.approx(np.log(8 * r / a) - 1.5, rel=1e-3)


@pytest.mark.parametrize("samples", [32, 5])
def test_filament_lattice_weights_match_per_offset_containment(samples):
    from matplotlib.path import Path

    from vaft.process.equilibrium import fractional_cell_weights_from_boundary

    r = np.array([0.12, 0.24, 0.37, 0.55, 0.76])
    z = np.array([-0.36, -0.11, 0.08, 0.33])
    boundary = np.array([[0.18, -0.20], [0.57, -0.27], [0.66, 0.09], [0.35, 0.28], [0.18, -0.20]])
    path = Path(boundary)
    rm, zm = np.meshgrid(r, z, indexing="ij")
    dr, dz = np.gradient(r)[:, None], np.gradient(z)[None, :]
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    counts = np.zeros(rm.shape, dtype=int)
    for radial in offsets:
        for vertical in offsets:
            points = np.column_stack(((rm + radial * dr).ravel(), (zm + vertical * dz).ravel()))
            counts += path.contains_points(points, radius=1e-14).reshape(rm.shape)

    expected = counts / (samples * samples)
    assert np.any((expected > 0) & (expected < 1))
    actual = fractional_cell_weights_from_boundary(r, z, *boundary.T, samples_per_axis=samples)
    np.testing.assert_array_equal(actual, expected)


def test_binary_lattice_total_current_changes_with_phase_fractional_does_not():
    totals = {frac: [cf._lattice_core(cf._H_COARSE * cf._CORE_A, ph, frac)[2].sum() for ph in (0.0, 0.3, 0.6)]
              for frac in (False, True)}
    assert np.ptp(totals[False]) > 0.01 * cf._RING_I                     # not renormalized
    # 32 x 32 sub-samples per cell approximate each area fraction to well within 0.1 % in total
    np.testing.assert_allclose(totals[True], cf._RING_I, rtol=1e-3)
    assert np.ptp(totals[True]) < 0.25 * np.ptp(totals[False])


def test_fractional_weights_and_finer_lattices_reduce_the_phase_error():
    errors = vaft.diagram.filament_lattice_phase_error().model["errors"]
    worst = {k: float(np.max(np.abs(v))) for k, v in errors.items()}
    assert worst["fractional_coarse"] < 0.25 * worst["binary_coarse"]
    assert worst["binary_fine"] < 0.5 * worst["binary_coarse"]
    # one full lattice shift is the identity
    for v in errors.values():
        assert v[0] == pytest.approx(v[-1], abs=0.05 * max(worst.values()))


def test_binary_flux_error_is_mostly_the_current_error_and_fractional_suppresses_both():
    m = vaft.diagram.filament_lattice_phase_error().model
    psi, cur = m["errors"], m["current_errors"]
    residual = {k: float(np.max(np.abs(np.asarray(psi[k]) - np.asarray(cur[k])))) for k in psi}
    # binary: the total-current swing carries most of the flux error
    assert residual["binary_coarse"] < 0.25 * float(np.max(np.abs(psi["binary_coarse"])))
    # fractional: the total current is kept, and what is left is small but not zero
    assert float(np.max(np.abs(cur["fractional_coarse"]))) < 0.1
    assert 0.0 < residual["fractional_coarse"] < 0.1 * residual["binary_coarse"]
    assert 0.0 < m["boundary_cell"]["fraction"] < 1.0


def test_the_zoomed_cell_is_cut_by_the_boundary_and_its_ring_is_off_the_cell_centre():
    fil = cf.equivalent_filaments()
    col, row = cf._ZOOM_CELL
    re0, re1 = fil["r_edges"][col], fil["r_edges"][col + 1]
    ze0, ze1 = fil["z_edges"][row], fil["z_edges"][row + 1]
    inside = (fil["r"] >= re0) & (fil["r"] <= re1) & (fil["z"] >= ze0) & (fil["z"] <= ze1)
    assert inside.sum() == 1
    # the plasma boundary crosses the cell: part of the LCFS lies inside the box, part outside
    lcfs = cf.distributed_current()["lcfs"]
    in_box = (lcfs[:, 0] > re0) & (lcfs[:, 0] < re1) & (lcfs[:, 1] > ze0) & (lcfs[:, 1] < ze1)
    assert 0 < in_box.sum() < len(lcfs)
    k = int(np.flatnonzero(inside)[0])
    centre = (0.5 * (re0 + re1), 0.5 * (ze0 + ze1))
    assert math.dist((fil["r"][k], fil["z"][k]), centre) > 0.05 * min(re1 - re0, ze1 - ze0)
    assert 0 < fil["current"][k] < np.max(fil["current"])


def test_response_figure_outlines_one_column_and_one_row_and_sketches_them():
    d = vaft.diagram.current_filament_magnetic_response()
    assert d.scene.role("highlight:column") and d.scene.role("highlight:row")
    m = cf.response_model()
    assert m["groups"][m["groups"].index("PF") + cf._HIGHLIGHT_PF] == "PF"
    assert cf._HIGHLIGHT_PROBE < m["n_probes"]
    column_arrows = [x for x in d.scene.role("sketch:column") if type(x).__name__ == "Arrow"]
    row_arrows = [x for x in d.scene.role("sketch:row") if type(x).__name__ == "Arrow"]
    assert len(column_arrows) == 4 and len(row_arrows) == 3


@pytest.mark.parametrize("name, keys, index", [
    ("current_filament_magnetic_response", ("matrix",), (0, 0)),
    ("filament_singularity_regularization", ("core_b",), (0,)),
    ("filament_lattice_phase_error", ("errors", "binary_coarse"), (0,)),
])
def test_mutating_a_returned_model_does_not_alter_later_diagrams(name, keys, index):
    """#2468: the public model is a copy, so a caller's edits cannot reach the cached data behind later calls."""
    fn = getattr(vaft.diagram, name)
    first = fn().model
    target = first
    for key in keys:
        target = target[key]
    pristine = float(target[index])
    nested = [key for key, value in first.items() if isinstance(value, dict)]
    try:
        target[index] = pristine + 1.0
        for key in nested:
            first[key]["__mutated__"] = True
        fresh = fn().model
        value = fresh
        for key in keys:
            value = value[key]
        assert float(value[index]) == pristine
        for key in nested:
            assert fresh[key] is not first[key]
            assert "__mutated__" not in fresh[key]
    finally:
        target[index] = pristine
        for key in nested:
            first[key].pop("__mutated__", None)
