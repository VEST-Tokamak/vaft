"""Standalone #2685 WP3 reproducer. Run with Python, NumPy and OFT only.

Each child solves one fixed-boundary equilibrium. Arrays and masks stay in
call order. s is the returned normalized flux measured from axis to LCFS.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def surface_limits(s):
    """Independent continuum values, including limits, never substituted for data.

    R^2 = 1 + 2 rho cos(theta), Z = rho sin(theta), rho^2 = s/16.
    The volume element is rho d(rho) d(theta) d(phi), so the flux-surface
    average is uniform in theta and dV/dPsi = -4 pi^2. Thus q = F <1/R^2>.
    """
    theta = np.arange(128) * (2 * np.pi / 128)
    r = np.sqrt(1 + .5 * np.sqrt(s[:, None]) * np.cos(theta))
    inv_r2 = 1 / np.sqrt(1 - s / 4)
    return {"q": np.sqrt(4 + (1 - s) / 16) * inv_r2,
            "<R>": r.mean(axis=1), "<1/R>": (1 / r).mean(axis=1),
            "<1/R^2>": inv_r2, "dV/dPsi": np.full_like(s, -4 * np.pi**2)}


def _solve(convention):
    from OpenFUSIONToolkit import OFT_env
    from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing

    gs = TokaMaker(OFT_env(nthreads=1, unique_tempfiles="local_dir", quiet=True))
    gs.psi_convention = convention  # copied into the equilibrium at setup
    gs.settings.free_boundary = False
    gs.settings.pm = False
    gs.settings.nl_tol = 1e-10

    # Solov'ev psi = 1/32 - (R^2 - 1)^2/8 - Z^2/2. Its zero contour
    # is regular and Delta* psi = -R^2 - 1, so mu0 P' = FF' = 1.
    theta = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    boundary = np.column_stack((np.sqrt(1 + .5 * np.cos(theta)), .25 * np.sin(theta)))
    mesh = meshing.gs_Domain()
    mesh.define_region("plasma", .009, "plasma")
    mesh.add_polygon(boundary, "plasma")
    gs.setup_mesh(*mesh.build_mesh())
    gs.setup(order=3, F0=2.)
    gs.set_profiles(ffp_prof={"type": "flat"}, pp_prof={"type": "flat"})
    gs.ffp_scale = 2.  # coefficient of F^2, checked via F * F' in pytest
    gs.p_scale = 1.
    gs.init_psi()
    eq = gs.solve()
    r, z = gs.r[:, :2].T
    exact = 1 / 32 - (r**2 - 1)**2 / 8 - z**2 / 2
    state = dict(axis=eq.o_point.tolist(), bounds=eq.psi_bounds.tolist(),
                 diverted=bool(eq.diverted), vacuum=bool(eq.Vacuum),
                 max_flux_error=float(np.max(np.abs(eq.get_psi(False) - exact))))
    return eq, state


def sample(eq, method, requested, *, padded=False):
    """Keep failed calls distinct from failures at known returned locations."""
    args = dict(psi_pad=1/8, npsi=7) if padded else dict(psi=requested.copy())
    record = dict(requested=requested.tolist())
    try:
        result = getattr(eq, method)(**args)
    except Exception as exc:
        return dict(record, error=repr(exc), returned=None)
    psi = result[0]
    s = 1 - psi if eq.psi_convention else psi
    if method == "get_profiles":
        _, f, fp, p, pp = result
        values = dict(F=f, Fprime=fp, P=p, Pprime=pp)
        # P vanishes at the boundary. Record edge derivative zeros separately
        # from the plasma-side limits, which need not be the API's edge values.
        invalid = (f <= 0) | (p < 0) | ((s < 1) & ((p == 0) | (fp <= 0) | (pp <= 0)))
    else:
        _, q, averages, *_ = result
        values = dict(q=q, **averages)
        # OFT 26.9, this regular case only. Across five fields and both
        # conventions, worst padded relative errors at 128/.018, 256/.009
        # and 512/.0045 were 1.70e-4, 3.982e-5 and 9.86e-6. At 256/.009
        # 1e-4 allows discretization error, well below convention 0's
        # axis-first 0.1161 and LCFS-only 1.0 at all three resolutions.
        invalid = np.zeros_like(s, dtype=bool)
        record["field_failed"] = {}
        record["max_relative_error"] = {}
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            for key, expected in surface_limits(s).items():
                data = values[key]
                failed = ~np.isfinite(data) | ~np.isclose(data, expected, rtol=1e-4, atol=0)
                invalid |= failed
                record["field_failed"][key] = failed.tolist()
                # Nonfinite samples stay in the mask even when no finite
                # relative error is available for the JSON summary.
                relative = np.abs((data - expected) / expected)
                finite = relative[np.isfinite(relative)]
                record["max_relative_error"][key] = float(finite.max()) if finite.size else None
    nonfinite = ~np.isfinite(psi)
    for data in values.values():
        nonfinite |= ~np.isfinite(data)
    record["zero"] = {key: (data == 0).tolist() for key, data in values.items() if (data == 0).any()}
    record["nonfinite"] = nonfinite.tolist()
    record["failed"] = (nonfinite | invalid | (psi != requested)).tolist()
    for key, data in dict(returned=psi, s=s, **values).items():
        record[key] = np.where(np.isfinite(data), data, None).tolist()
    return record


def _native(convention, grid_name=None):
    import OpenFUSIONToolkit as oft

    eq, state = _solve(convention)
    grid = np.arange(9) / 8  # binary fractions exactly shared with psi_pad
    s = 1 - grid if convention else grid
    grids = dict(padded=grid[1:-1], interior=grid[1:-1], axis=grid[s < 1],
                 lcfs=grid[s > 0], both=grid)
    report = dict(version=oft.__version__, convention=eq.psi_convention, state=state)
    for method in ("get_profiles", "get_q"):
        # Isolate a single trace for pytest so its native warnings are attributable.
        if method == "get_q" and grid_name is not None:
            grids = {grid_name: grids[grid_name]}
            report["grid"] = grid_name
        report[method] = {name: sample(eq, method, x, padded=name == "padded")
                          for name, x in grids.items()}
    Path("report.json").write_text(json.dumps(report, allow_nan=False))


def probe(convention, grid_name=None):
    with tempfile.TemporaryDirectory() as work:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", TMPDIR=work, MPLCONFIGDIR=work)
        args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--child", str(convention)]
        if grid_name is not None:
            args.append(grid_name)
        child = subprocess.run(
            args,
            env=env, cwd=work, timeout=30, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        path = Path(work, "report.json")
        if child.returncode or not path.exists():
            raise RuntimeError(f"OFT convention {convention}, exit {child.returncode}\n{child.stdout}")
        return dict(json.loads(path.read_text()), log=child.stdout)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        _native(int(sys.argv[2]), *sys.argv[3:])
    else:
        print(json.dumps([probe(0), probe(1)], indent=2))
