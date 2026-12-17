"""Standalone #2685 WP3 diverted probe for NumPy and native OFT 26.9.

Run python -B test/tokamaker_diverted_probe.py for JSON. OFT 26.9 must be
importable with python -I. Each request has its own process and equilibrium.
Physical s runs from axis to separatrix. The axis and axis_reversed cases
request the same axis and seven interior surfaces in opposite native orders.
Only the interior surfaces have reference integrals. Both endpoints are raw
diagnostics.

VAFT_RUN_OFT_DIVERTED=1 python -B test/tokamaker_diverted_probe.py --sauter
runs only calc_sauter_fc on the seven interior surfaces. B and B2 denote
the surface means of |B| [T] and |B|² [T²]. Bmax is the sampled maximum
on each reference contour. OFT does not return its internal maximum.
The reference uses 32 projected subdivisions per chord. Relative errors
are native / reference - 1, or 16x / 32x - 1 for refinement. Flux errors
are normalized by the core-to-edge flux span.

The opt-in probe cases sauter_axis and sauter_axis_reversed include the
axis in ascending and descending native psi, respectively. sauter_lcfs adds
the separatrix to the interior grid and sauter_both includes both endpoints,
in ascending native psi. These probes are separate from the four --sauter controls.

With the same opt-in, --stats compares get_stats with direct calls in native
psi and at fixed physical s. q_0 samples a padded interior surface.
Pressure is in Pa. Only the direct calls return sampling coordinates.

--profiles uses the same opt-in to check get_profiles against the prescribed
linear GS sources, including the axis and separatrix. F is in T m, P in Pa
and primes differentiate with respect to solver flux in Wb/rad. This check
does not measure surface integral accuracy.
"""

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

INTERIOR = np.arange(1, 8) / 8
CASES = ("interior", "padded", "axis", "lcfs", "both", "axis_reversed")
SAUTER_CASES = ("sauter_interior", "sauter_padded")
SAUTER_AXIS_CASES = ("sauter_axis", "sauter_axis_reversed")
SAUTER_LCFS_CASES = ("sauter_lcfs", "sauter_both")
SAUTER_PROBES = SAUTER_CASES + SAUTER_AXIS_CASES + SAUTER_LCFS_CASES
# Qualification limits, including when the 26.9 regression reproduces a failure.
SAUTER_RTOL = {"fc": 5e-5, "B": 1e-5, "B2": 1e-5, "<R>": 1e-5, "<1/R>": 1e-5, "<a>": 3e-5}
FIELDS = ("q", "<R>", "<1/R>", "<1/R^2>", "dV/dPsi")
SUCCESS = "OFT diverted probe finished"


def _solve(convention):
    from OpenFUSIONToolkit import OFT_env
    from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing

    gs = TokaMaker(OFT_env(nthreads=1, unique_tempfiles="local_dir", quiet=True))
    gs.psi_convention = convention
    gs.settings.free_boundary = True
    gs.settings.opoint_target_weight = -1.0
    gs.settings.pm = False
    gs.settings.nl_tol = 1e-9
    gs.settings.maxits = 200

    mesh = meshing.gs_Domain()
    mesh.define_region("AIR", 0.09, "boundary")
    mesh.define_region("PLASMA", 0.022, "plasma")
    theta = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    wall = np.column_stack((1 + 0.32 * np.cos(theta), 0.54 * np.sin(theta)))
    mesh.add_polygon(wall, "PLASMA", parent_name="AIR")
    # Outboard pair supplies the vertical field and differential Z control.
    # A slightly stronger bottom coil selects a single lower null.
    for name, r, z in (
        ("UP", 1.45, 0.25),
        ("DOWN", 1.45, -0.25),
        ("TOP", 0.91, 0.66),
        ("BOTTOM", 0.91, -0.66),
    ):
        mesh.define_region(name, 0.02, "coil", nTurns=10, coil_set=name)
        mesh.add_rectangle(r, z, 0.08, 0.08, name, parent_name="AIR")
    gs.setup_mesh(*mesh.build_mesh())
    gs.setup_regions(mesh.get_conductors(), mesh.get_coils())
    gs.setup(order=3, F0=1.0)
    # OFT's default y=[1,0] would reverse the physical profiles in convention 1.
    x = np.array([0.0, 1.0])
    profile = {"type": "linterp", "x": x, "y": x if convention else 1 - x}
    gs.set_profiles(ffp_prof=profile, pp_prof=profile)
    gs.set_coil_vsc({"UP": 1.0, "DOWN": -1.0})
    gs.set_coil_currents({"UP": -3500.0, "DOWN": -3500.0, "TOP": 6975.0, "BOTTOM": 7500.0})
    gs.set_targets(Ip=100_000.0, Z0=0.0)
    gs.init_psi(1.0, 0.0, 0.2, 1.4, 0.0)
    eq, iterations = gs.solve(return_its=True)
    if eq.psi_convention != convention or not 0 < iterations <= gs.settings.maxits:
        raise ValueError(f"Unexpected convention or iteration count: {eq.psi_convention}, {iterations}")
    return eq, iterations, gs.lim_contour.copy()


def _qualify(eq, iterations, wall):
    points, diverted = eq.get_xpoints()
    if not (
        eq.free_boundary
        and not eq.Vacuum
        and eq.diverted
        and diverted
        and points is not None
        and len(points)
    ):
        raise ValueError("Expected a free-boundary diverted plasma with an active X-point")
    # OFT stores the active X-point last. In a diverted state lim_point
    # denotes that null. The physical limiter is the separate mesh contour.
    active, axis = points[-1], eq.o_point
    edge, core = eq.psi_bounds
    flux = eq.get_psi(False)
    ip = eq.get_globals()[0]
    if not (
        np.isfinite(flux).all()
        and np.isfinite([edge, core]).all()
        and np.ptp(flux) >= core - edge > 0.001
        and abs(ip - 100_000) < 0.1
    ):
        raise ValueError(f"Bad plasma flux or current: {edge}, {core}, {ip}")

    # Distance to the nearest point on any segment of the closed limiter.
    delta = np.diff(wall, axis=0)
    t = ((active - wall[:-1]) * delta).sum(axis=1) / (delta**2).sum(axis=1)
    nearest = wall[:-1] + np.clip(t, 0, 1)[:, None] * delta
    clearance = np.linalg.norm(nearest - active, axis=1).min()
    if not (
        np.allclose(active, eq.lim_point, atol=1e-6, rtol=0)
        and np.linalg.norm(axis - [1.0, 0.0]) < 0.03
        and abs(axis[1]) < 1e-5
        and np.linalg.norm(active - axis) > 0.2
        and active[1] < 0
        and clearance > 0.05
        and np.linalg.norm((active - [1.0, 0.0]) / [0.32, 0.54]) < 1
    ):
        raise ValueError(f"Bad axis, active null or clearance: {axis}, {active}, {clearance}")

    psi = eq.get_field_eval("psi")
    grad = eq.get_field_eval("dpsi")
    critical = np.stack([active, axis])
    # Verify the edge flux and saddle locally, independently of the flag.
    around = psi.eval(active + 0.01 * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]))
    if not (
        np.allclose(psi.eval(critical).ravel(), [edge, core], rtol=0, atol=1e-7)
        and np.max(np.abs(grad.eval(critical))) < 1e-5
        and around.min() < edge - 1e-6
        and around.max() > edge + 1e-6
    ):
        raise ValueError("Critical points inconsistent with flux bounds or saddle")
    return {
        "iterations": iterations,
        "ip": float(ip),
        "diverted": bool(diverted),
        "free_boundary": bool(eq.free_boundary),
        "vacuum": bool(eq.Vacuum),
        "axis": axis.tolist(),
        "bounds": eq.psi_bounds.tolist(),
        "active_x": active.tolist(),
        "lim_point": eq.lim_point.tolist(),
        "clearance": float(clearance),
    }


def _contours(eq):
    """Check closure, nesting and physical flux before either quadrature."""
    psi = eq.get_field_eval("psi")
    previous_area = 0.0
    for s in INTERIOR:
        path = eq.trace_surf(1 - s if eq.psi_convention else s)
        if path is None or len(path) < 50 or not np.isfinite(path).all():
            raise ValueError(f"Missing or invalid contour at s={s}")
        r, z = path.T
        dl = np.linalg.norm(path - np.roll(path, 1, axis=0), axis=1)
        area = abs(np.dot(r, np.roll(z, 1)) - np.dot(z, np.roll(r, 1))) / 2
        edge, core = eq.psi_bounds
        error = np.max(np.abs((core - psi.eval(path)) / (core - edge) - s))
        if not (
            dl.max() < 0.015
            and area > previous_area + 0.005
            and error < 5e-5
            and np.all(path.min(axis=0) < eq.o_point)
            and np.all(eq.o_point < path.max(axis=0))
        ):
            raise ValueError(f"Unstable contour at s={s}: area={area}, gap={dl.max()}, error={error}")
        previous_area = area
        yield s, path, dl, area, error


def _references(eq):
    """Closed-contour trapezoids on trace_surf, independent of get_q's integrals."""
    grad, field = (eq.get_field_eval(key) for key in ("dpsi", "F"))
    refs = {}
    for s, path, dl, area, error in _contours(eq):
        r, z = path.T

        # dV weights are proportional to R dl / |grad psi|. For this plasma
        # psi decreases outward, hence the negative sign of dV/dPsi.
        weight = r * (dl + np.roll(dl, -1)) / (2 * np.linalg.norm(grad.eval(path), axis=1))
        values = [
            np.dot(field.eval(path).ravel() / r**2, weight) / (2 * np.pi),
            *(np.average(v, weights=weight) for v in (r, 1 / r, 1 / r**2)),
            -2 * np.pi * weight.sum(),
        ]
        if not (np.isfinite(values).all() and min(values[:-1]) > 0 and values[-1] < 0):
            raise ValueError(f"Invalid line integrals at s={s}: {values}")
        refs[s] = dict(
            zip(FIELDS, values),
            length=dl.sum(),
            extrema=[r.min(), r.max(), z.min(), z.max()],
            area=area,
            flux_error=error,
        )
    return refs


def _json_values(data):
    return np.where(np.isfinite(data), data, None).tolist()


def sample(eq, case, refs):
    """Record native data. 'failed' excludes raw endpoints from all comparisons.

    'field_failed' flags zeros, nonfinites and disagreements with available
    line integrals. A clear field flag alone cannot validate an endpoint.
    """
    grid = np.arange(9) / 8
    physical = 1 - grid if eq.psi_convention else grid
    axis_grid = grid[physical < 1]
    requested = {
        "interior": INTERIOR,
        "padded": INTERIOR,
        "axis": axis_grid,
        "axis_reversed": axis_grid[::-1],
        "lcfs": grid[physical > 0],
        "both": grid,
    }[case]
    args = {"psi_pad": 1 / 8, "npsi": 7} if case == "padded" else {"psi": requested.copy()}
    record = {"requested": requested.tolist()}
    try:
        result = eq.get_q(compute_geo=True, **args)
    except Exception as exc:  # noqa: BLE001 - OFT raises plain Exception on native errors
        return dict(record, returned=None, error=repr(exc))

    returned, q, averages, length, rbounds, zbounds = result
    s = 1 - returned if eq.psi_convention else returned
    # Preserve call order even when the native coordinates change. Never
    # assign a reference to either endpoint, even for a finite nonzero q.
    endpoint = (s == 0) | (s == 1)
    nonfinite = ~np.isfinite(s)
    failed = (returned != requested) | ~np.isin(s, INTERIOR)
    record.update(
        returned=_json_values(returned),
        s=_json_values(s),
        endpoint=endpoint.tolist(),
        field_failed={},
        zero={},
    )
    for key in FIELDS:
        data = q if key == "q" else averages[key]
        record[key] = _json_values(data)
        record["zero"][key] = (data == 0).tolist()
        nonfinite |= ~np.isfinite(data)
        bad = ~np.isfinite(data) | (data == 0)
        for i, location in enumerate(s):
            if location in refs:
                # Worst observed relative discrepancy with the independent
                # polygon quadrature is ~3.3e-5 on this mesh.
                bad[i] |= not np.isclose(data[i], refs[location][key], rtol=2e-4, atol=0)
        record["field_failed"][key] = bad.tolist()
        failed |= bad
    # OFT 26.9 reports one geometry tuple. Preserve the entire tuple and
    # native warnings, including when LCFS projection is skipped.
    record["geometry"] = {
        "length": _json_values(length),
        "rbounds": _json_values(rbounds),
        "zbounds": _json_values(zbounds),
    }
    return dict(record, failed=failed.tolist(), nonfinite=nonfinite.tolist())


def _sauter_average(modb, weight):
    """Sauter Eqs. 4, 7, 18–19, with b = |B| / max_contour |B|."""
    if not (
        np.isfinite(modb).all()
        and modb.min() > 0
        and np.ptp(modb) > 0
        and np.isfinite(weight).all()
        and weight.min() >= 0
        and 0 < weight.sum() < np.inf
    ):
        raise ValueError("Invalid field strength or surface weights")

    def kernel(u):
        y = np.sqrt(1 - u)
        return (2 + y) / (2 * (1 + y)**2)

    b = modb / modb.max()
    mean = np.average(b, weights=weight)
    return np.average(b**2, weights=weight) * (
        0.75 * kernel(mean) + 0.25 * np.average(kernel(b), weights=weight)
    )


def _sauter_surface(path, dl, axis, grad, f, field):
    """Use physical psi [Wb/rad], F [T m] and (Br, Bphi, Bz) [T]."""
    r = path[:, 0]
    norm = np.linalg.norm(grad, axis=1)
    # Both conventions use the same physical field. Check components
    # before normalizing, since a uniform field scale error cancels in fc.
    expected = np.column_stack((-grad[:, 1], f, grad[:, 0]))
    if not (
        np.isfinite(expected).all()
        and np.isfinite(field).all()
        and np.isfinite(norm).all()
        and norm.min() > 0
        and r.min() > 0
        and np.all(np.abs(f - 1.0) < 0.02)  # F0 = 1 T m on this fixture
        and np.allclose(field * r[:, None], expected, rtol=0, atol=5e-12)
    ):
        raise ValueError("Invalid physical field, radius or flux gradient")
    modb = np.linalg.norm(field, axis=1)
    density = r / norm
    weight = density * (dl + np.roll(dl, -1)) / 2
    fc = _sauter_average(modb, weight)
    values = (modb, modb**2, r, 1 / r, np.linalg.norm(path - axis, axis=1))
    means = np.average(values, weights=weight, axis=1)
    moments = dict(zip(("B", "B2", "<R>", "<1/R>", "<a>"), means))
    if not (0 < fc < 1 and modb.min() < moments["B"] < np.sqrt(moments["B2"]) < modb.max()):
        raise ValueError("Unphysical circulating fraction or field moments")
    return dict(moments, fc=fc, Bmin=modb.min(), Bmax=modb.max())


def _project_chords(path, subdivisions, target, psi, grad):
    """Subdivide every chord, including the closing one, then restore physical psi."""
    delta = np.roll(path, -1, axis=0) - path
    t = np.arange(subdivisions) / subdivisions
    points = (path[:, None, :] + t[:, None] * delta[:, None, :]).reshape(-1, 2)
    for _ in range(3):
        g = grad.eval(points)
        norm2 = (g**2).sum(axis=1)
        residual = psi.eval(points).ravel() - target
        if not (np.isfinite(residual).all() and np.isfinite(norm2).all() and norm2.min() > 0):
            raise ValueError("Invalid flux or gradient during contour projection")
        points -= (residual / norm2)[:, None] * g
    return points


def _sauter_references(eq):
    psi, grad, f, field = (eq.get_field_eval(key) for key in ("psi", "dpsi", "F", "B"))
    edge, core = eq.psi_bounds
    refs = {}
    for s, path, _, area, error in _contours(eq):
        target = core + s * (edge - core)
        levels = []
        for n in (16, 32):
            points = _project_chords(path, n, target, psi, grad)
            flux_error = np.max(np.abs(psi.eval(points).ravel() - target)) / (core - edge)
            if not flux_error < 1e-12:
                raise ValueError(f"Off-surface quadrature at s={s}, n={n}: {flux_error}")
            dl = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
            ref = _sauter_surface(
                points, dl, eq.o_point, grad.eval(points), f.eval(points).ravel(), field.eval(points)
            )
            levels.append(dict(ref, subdivisions=n, points=len(points), flux_error=flux_error))
        coarse, fine = levels
        change = {key: coarse[key] / fine[key] - 1 for key in (*SAUTER_RTOL, "Bmax")}
        if not all(abs(value) < 5e-8 for value in change.values()):
            raise ValueError(f"Unconverged Sauter reference at s={s}: {change}")
        refs[s] = dict(
            fine,
            coarse=coarse,
            refinement_relative_error=change,
            area=area,
            trace_points=len(path),
            trace_flux_error=error,
        )
    return refs


def sample_sauter(eq, case, refs):
    """Retain call order. Neither endpoint has a reference or can qualify."""
    # Native psi at the axis equals the convention number.
    axis_grid = np.sort(np.append(INTERIOR, eq.psi_convention))
    requested = {
        "sauter_interior": INTERIOR,
        "sauter_padded": INTERIOR,
        "sauter_axis": axis_grid,
        "sauter_axis_reversed": axis_grid[::-1],
        "sauter_lcfs": np.sort(np.append(INTERIOR, 1 - eq.psi_convention)),
        "sauter_both": np.arange(9) / 8,
    }[case]
    args = (
        {"psi_pad": 1 / 8, "npsi": len(INTERIOR)}
        if case == "sauter_padded"
        else {"psi": requested.copy()}
    )
    record = {"requested": requested.tolist(), "relative_error": {}, "field_failed": {}}
    errors = []
    try:
        result = tuple(eq.calc_sauter_fc(**args))
    except Exception as exc:  # noqa: BLE001 - native errors use plain Exception
        errors.append(repr(exc))
        result = ()
    # A truncated return can still contain useful native vectors.
    returned, fc, radii, moments = result[:4] + (None,) * (4 - len(result))
    data = {"fc": fc}
    if isinstance(radii, Mapping):
        data.update({key: radii.get(key) for key in ("<R>", "<1/R>", "<a>")})
    elif radii is not None:
        record["raw_radii"] = _json_values(radii)
    if moments is not None:
        # Keep a surviving first row if the second is missing. Extra rows
        # or a flat array do not establish the identity of either moment.
        if np.isscalar(moments) or getattr(moments, "ndim", None) == 0 or len(moments) > 2:
            record["raw_moments"] = _json_values(moments)
            errors.append("Unexpected moments shape")
        else:
            data.update(zip(("B", "B2"), moments))

    # Store the native shape, but compare only full vectors. NaN placeholders
    # force a full-length failure mask without broadcasting a short return.
    nonfinite = np.zeros_like(requested, dtype=bool)

    def vector(key, raw):
        if raw is None:
            record[key] = None
            errors.append(f"Missing {key}")
        else:
            raw = np.asarray(raw, dtype=float)
            record[key] = _json_values(raw)
            if raw.shape == requested.shape:
                nonfinite[:] |= ~np.isfinite(raw)
                return raw
            errors.append(f"Unexpected {key} shape {raw.shape}")
        return np.full_like(requested, np.nan)

    grid = vector("returned", returned)
    if returned is not None:
        returned = np.asarray(returned, dtype=float)
        record["s"] = _json_values(1 - returned if eq.psi_convention else returned)
    else:
        record["s"] = None
    s = 1 - grid if eq.psi_convention else grid
    mismatch = grid != requested
    if case in SAUTER_AXIS_CASES + SAUTER_LCFS_CASES:
        # On a missing or truncated grid only the requested slots are known.
        coords = grid if returned is not None and returned.shape == requested.shape else requested
        record["endpoint"] = ((coords == 0) | (coords == 1)).tolist()
    record["coordinate_mismatch"] = mismatch.tolist()
    interior = np.isin(s, INTERIOR)
    failed = mismatch | ~interior
    rows = [refs.get(x) if valid else None for x, valid in zip(s, interior)]
    for key, rtol in SAUTER_RTOL.items():
        raw = vector(key, data.get(key))
        expected = np.array([row[key] if row is not None else np.nan for row in rows])
        relative = raw / expected - 1
        bad = ~np.isfinite(relative) | (np.abs(relative) > rtol) | (raw <= 0)
        if key == "fc":
            bad |= raw >= 1
        record["relative_error"][key] = _json_values(relative)
        record["field_failed"][key] = bad.tolist()
        failed |= bad
    if errors:
        record["error"] = ", ".join(errors)
    return dict(
        record, failed=failed.tolist(), nonfinite=nonfinite.tolist(), qualified=not failed.any()
    )


def sample_stats(eq):
    """Compare sampling locations, without treating get_q as an accuracy reference."""
    stats = eq.get_stats()

    def coordinates(x):
        # The same reflection maps native psi to s and s back to native psi.
        return 1 - x if eq.psi_convention else x

    def direct(field, psi, **kwargs):
        requested = psi.tolist()
        if field == "q":
            returned, values, *_ = eq.get_q(psi=psi, **kwargs)
        else:
            returned, _, _, values, _ = eq.get_profiles(psi=psi)
        return {
            "requested": requested,
            "returned": _json_values(returned),
            "s": _json_values(coordinates(returned)),
            field: _json_values(values),
        }

    return {
        **{key: _json_values(stats[key]) for key in ("q_95", "q_0", "P_ax")},
        # Match the diverted trace order, including the first geometry surface.
        "native_q": direct("q", np.array([0.99, 0.95, 0.02]), compute_geo=True),
        "native_p": direct("P", np.array([0.001])),
        "physical_q": direct("q", coordinates(np.array([0.02, 0.05, 0.95, 0.98]))),
        "physical_p": direct("P", coordinates(np.array([0.0, 0.001, 0.999]))),
    }


def _profile_reference(t, ffp_scale, p_scale, flux_span):
    """Integrate from the edge (F0=1, P=0) to t=1-s on this fixture."""
    # ffp_scale multiplies t in d(F²)/dpsi, twice F F'.
    ffprime = ffp_scale * t / 2
    f = np.sqrt(1 + ffprime * flux_span * t)
    pp = p_scale * t / (4e-7 * np.pi)
    return {
        "F": f,
        "Fprime": ffprime / f,
        "F*Fprime": ffprime,
        "P": pp * flux_span * t / 2,
        "Pprime": pp,
    }


def _profile_sample(eq, requested, scales, *, padded=False):
    """Compare at actual coordinates. A changed grid separately fails the request."""
    args = {"psi_pad": 1 / 8, "npsi": len(requested)} if padded else {"psi": requested.copy()}
    record = {
        "requested": requested.tolist(),
        "field_failed": {},
        "field_nonfinite": {},
        "relative_error": {},
    }
    errors = []
    try:
        result = tuple(eq.get_profiles(**args))
    except Exception as exc:  # noqa: BLE001 - OFT raises plain Exception
        result = ()
        errors.append(repr(exc))

    keys = ("returned", "F", "Fprime", "P", "Pprime")
    if len(result) != len(keys):
        errors.append(f"Expected five get_profiles outputs, got {len(result)}")
    nonfinite = np.zeros(requested.shape, dtype=bool)
    vectors = {}
    for i, key in enumerate(keys):
        raw = result[i] if i < len(result) else None
        try:
            values = np.asarray(raw, dtype=float)
        except (TypeError, ValueError, OverflowError):
            errors.append(f"Invalid {key}: {raw!r}")
            values = np.asarray(np.nan)
        record[key] = _json_values(values)
        record["field_nonfinite"][key] = (~np.isfinite(values)).tolist() if raw is not None else None
        if key == "returned":
            record["s"] = _json_values(1 - values if eq.psi_convention else values)
        if values.shape != requested.shape:
            # Preserve truncated vectors without broadcasting or filling in native data.
            errors.append(f"Unexpected {key} shape {values.shape}")
            values = np.full_like(requested, np.nan)
        else:
            nonfinite |= ~np.isfinite(values)
        vectors[key] = values

    x = vectors["returned"]
    mismatch = x != requested
    failed = mismatch.copy()
    t = np.where((x >= 0) & (x <= 1), x if eq.psi_convention else 1 - x, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        vectors["F*Fprime"] = vectors["F"] * vectors["Fprime"]
        record["F*Fprime"] = _json_values(vectors["F*Fprime"])
        reference = _profile_reference(t, **scales)
        record["reference"] = {k: _json_values(v) for k, v in reference.items()}
        for key, expected in reference.items():
            raw = vectors[key]
            # Edge zeros are exact. Relative error there is undefined (JSON null).
            record["relative_error"][key] = _json_values(raw / expected - 1)
            bad = ~np.isfinite(raw) | ~np.isclose(raw, expected, rtol=1e-12, atol=0)
            record["field_failed"][key] = bad.tolist()
            failed |= bad
    if errors:
        record["error"] = ", ".join(errors)
    return dict(
        record,
        coordinate_mismatch=mismatch.tolist(),
        nonfinite=nonfinite.tolist(),
        failed=failed.tolist(),
        qualified=not errors and not failed.any(),
    )


def sample_profiles(eq):
    edge, core = eq.psi_bounds
    scales = {"ffp_scale": eq.ffp_scale, "p_scale": eq.p_scale, "flux_span": core - edge}
    if not (core > edge and np.isfinite(list(scales.values())).all()):
        raise ValueError(f"Invalid GS source parameters: {scales}")
    return {
        **scales,
        "interior": _profile_sample(eq, INTERIOR, scales),
        "padded": _profile_sample(eq, INTERIOR, scales, padded=True),
        "both": _profile_sample(eq, np.arange(9) / 8, scales),
    }


def _check_opt_in(case):
    if case == "profiles" and os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1":
        raise RuntimeError("Set VAFT_RUN_OFT_DIVERTED=1 to run get_profiles")
    if case == "stats" and os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1":
        raise RuntimeError("Set VAFT_RUN_OFT_DIVERTED=1 to run get_stats")
    if case in SAUTER_PROBES and os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1":
        raise RuntimeError("Set VAFT_RUN_OFT_DIVERTED=1 to run calc_sauter_fc")


def _native(convention, case):
    _check_opt_in(case)
    import OpenFUSIONToolkit as oft

    if oft.__version__ != "26.9":
        raise RuntimeError(f"Requires OFT 26.9, found {oft.__version__}")
    eq, iterations, wall = _solve(convention)
    state = _qualify(eq, iterations, wall)
    report = {
        "version": oft.__version__,
        "convention": eq.psi_convention,
        "case": case,
        "state": state,
    }
    if case == "stats":
        report["get_stats"] = sample_stats(eq)
    elif case == "profiles":
        report["get_profiles"] = sample_profiles(eq)
    else:
        sauter = case in SAUTER_PROBES
        refs = _sauter_references(eq) if sauter else _references(eq)
        report["contours"] = [dict(s=s, **ref) for s, ref in refs.items()]
        if sauter:
            report["calc_sauter_fc"] = sample_sauter(eq, case, refs)
        else:
            report["get_q"] = sample(eq, case, refs)
    Path("report.json").write_text(json.dumps(report, allow_nan=False))
    print(SUCCESS, flush=True)


def probe(convention, case):
    """Isolate individual calls, including endpoints that might STOP Fortran."""
    _check_opt_in(case)
    with tempfile.TemporaryDirectory() as work:
        env = dict(
            os.environ,
            TMPDIR=work,
            MPLCONFIGDIR=work,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        command = [
            sys.executable,
            "-I",
            "-B",
            "-u",
            "-X",
            "faulthandler",
            str(Path(__file__).resolve()),
            "--child",
            str(convention),
            case,
        ]
        with tempfile.TemporaryFile(dir=work) as output:
            try:
                result = subprocess.run(
                    command,
                    cwd=work,
                    env=env,
                    timeout=30,
                    check=False,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"OFT {convention}/{case} timed out after {exc.timeout}s") from exc
            output.seek(max(0, output.tell() - 4096))
            log = output.read().decode(errors="replace")
        path = Path(work, "report.json")
        if result.returncode or SUCCESS not in log.splitlines() or not path.is_file():
            raise RuntimeError(f"OFT {convention}/{case} incomplete, exit {result.returncode}\n{log}")
        return dict(json.loads(path.read_text()), log=log)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        _native(int(sys.argv[2]), sys.argv[3])
    else:
        cases = SAUTER_CASES if sys.argv[1:] == ["--sauter"] else CASES
        if sys.argv[1:] == ["--stats"]:
            cases = ("stats",)
        elif sys.argv[1:] == ["--profiles"]:
            cases = ("profiles",)
        print(json.dumps([probe(c, case) for case in cases for c in (0, 1)], allow_nan=False))
