"""Standalone #2685 WP3 diverted probe for NumPy and native OFT 26.9.

Run python -B test/tokamaker_diverted_probe.py for JSON. OFT 26.9 must be
importable with python -I. Each request has its own process and equilibrium.
Physical s runs from axis to separatrix. The axis and axis_reversed cases
request the same axis and seven interior surfaces in opposite native orders.
Only the interior surfaces have reference integrals. Both endpoints are raw
diagnostics.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

INTERIOR = np.arange(1, 8) / 8
CASES = ("interior", "padded", "axis", "lcfs", "both", "axis_reversed")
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


def _references(eq):
    """Closed-contour trapezoids on trace_surf, independent of get_q's integrals."""
    psi, grad, field = (eq.get_field_eval(key) for key in ("psi", "dpsi", "F"))
    refs = {}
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


def _native(convention, case):
    import OpenFUSIONToolkit as oft

    if oft.__version__ != "26.9":
        raise RuntimeError(f"Requires OFT 26.9, found {oft.__version__}")
    eq, iterations, wall = _solve(convention)
    state = _qualify(eq, iterations, wall)
    refs = _references(eq)
    report = {
        "version": oft.__version__,
        "convention": eq.psi_convention,
        "case": case,
        "state": state,
        "contours": [dict(s=s, **ref) for s, ref in refs.items()],
        "get_q": sample(eq, case, refs),
    }
    Path("report.json").write_text(json.dumps(report, allow_nan=False))
    print(SUCCESS, flush=True)


def probe(convention, case):
    """Isolate individual calls, including endpoints that might STOP Fortran."""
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
        print(json.dumps([probe(c, case) for case in CASES for c in (0, 1)], allow_nan=False))
