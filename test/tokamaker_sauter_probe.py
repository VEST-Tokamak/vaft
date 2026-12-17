"""Standalone #2685 Sauter probe. Run directly for raw samples and native logs.

Each isolated child makes just one calc_sauter_fc call so a trace warning
belongs to a known grid. Only the child needs OFT. No VAFT imports.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# On _solve's mesh with OFT 26.9 the padded absolute errors were below
# 2.14e-4 (quadrature change <1e-9). Allow roughly twice that for mesh and
# trace error, including the sampled B maximum. A zero or an axis value
# repeated on any of the seven interior surfaces misses by at least .34.
FC_ATOL = 5e-4


def reference(s, n=4096):
    """Circulating fraction for _solve's regular Solov'ev case, axis to LCFS.

    R^2 = 1 + 2x, x = rho cos(theta), Z = rho sin(theta), rho^2 = s/16.
    R dR dZ = rho d(rho) d(theta), so the surface average is uniform in
    theta. F^2 = 4 + (1-s)/16 and |grad psi|^2 = R^2 x^2 + Z^2 give
    B^2 = (65/16 + 2x^3)/(1 + 2x), decreasing on [-1/4, 1/4].
    """
    s = np.asarray(s, float)
    fc = np.full_like(s, np.nan)
    # Only the regular axis limit has constant nonzero B and hence fc = 1.
    fc[s == 0] = 1.
    valid = (s > 0) & (s <= 1)
    rho = np.sqrt(s[valid, None]) / 4

    def field(x):
        return np.sqrt((65/16 + 2*x**3) / (1 + 2*x))

    # Midpoints on the symmetric half contour. Use the analytic inboard
    # maximum, independent of both the quadrature and OFT's traced extrema.
    theta = (np.arange(n) + .5) * (np.pi / n)
    b = field(rho * np.cos(theta)) / field(-rho)

    def kernel(u):
        y = np.sqrt(1 - u)
        return (2 + y) / (2 * (1 + y)**2)

    # v26.9 grad_shaf_util.F90, sauter_apply/sauter_fc, Eqs 4, 7, 18-19.
    # 1 - (.75 ft_upper + .25 ft_lower), not an exact kinetic fraction.
    fc[valid] = (b**2).mean(axis=1) * (
        .75 * kernel(b.mean(axis=1)) + .25 * kernel(b).mean(axis=1))
    return fc


def grids(convention):
    """Binary fractions keep padded and explicit coordinates exactly comparable."""
    psi = np.arange(9) / 8
    s = 1 - psi if convention else psi
    return {"padded": psi[1:-1], "interior": psi[1:-1], "axis": psi[s < 1],
            "lcfs": psi[s > 0], "both": psi}


def sample(eq, grid):
    requested = grids(eq.psi_convention)[grid]
    args = {"psi_pad": 1/8, "npsi": 7} if grid == "padded" else {"psi": requested.copy()}
    record = {"requested": requested.tolist()}
    try:
        result = eq.calc_sauter_fc(**args)
    except Exception as exc:  # noqa: BLE001 - the 26.9 binding raises plain Exception
        return dict(record, error=repr(exc), raw=None)
    psi, fc, radii, (b, b2) = result
    raw = dict(psi=psi, fc=fc, **radii, B=b, B2=b2)
    s = 1 - psi if eq.psi_convention else psi
    expected = reference(s)
    nonfinite = {k: ~np.isfinite(v) for k, v in raw.items()}
    zero = {k: v == 0 for k, v in raw.items()}
    mismatch = psi != requested
    fc_failed = ~np.isclose(fc, expected, atol=FC_ATOL, rtol=0) | (fc <= 0) | (fc > 1)
    # A skipped trace can leave the binding's zero-initialized outputs.
    # psi=0 is a coordinate and <a>=0 is physical on the axis.
    invalid = (b <= 0) | (b2 <= 0) | (radii["<R>"] <= 0) | (radii["<1/R>"] <= 0)
    invalid |= (radii["<a>"] < 0) | ((s != 0) & zero["<a>"])
    failed = mismatch | fc_failed | invalid | np.logical_or.reduce(list(nonfinite.values()))

    def values(data):
        return np.where(np.isfinite(data), data, None).tolist()

    return dict(record, raw={k: values(v) for k, v in raw.items()},
                zero={k: v.tolist() for k, v in zero.items()},
                nonfinite={k: v.tolist() for k, v in nonfinite.items()},
                s=values(s), reference=values(expected), mismatch=mismatch.tolist(),
                fc_failed=fc_failed.tolist(), failed=failed.tolist())


def _native(convention, grid):
    import OpenFUSIONToolkit as oft

    sys.path.insert(0, str(Path(__file__).resolve().parent))  # isolated -I child
    from tokamaker_surface_probe import _solve

    eq, state = _solve(convention)
    report = {"version": oft.__version__, "convention": eq.psi_convention, "state": state,
              "grid": grid, "sample": sample(eq, grid)}
    Path("report.json").write_text(json.dumps(report, allow_nan=False))


def probe(convention, grid):
    with tempfile.TemporaryDirectory() as work:
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", TMPDIR=work, MPLCONFIGDIR=work)
        child = subprocess.run(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--child",
             str(convention), grid], cwd=work, env=env, timeout=30, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False,
        )
        path = Path(work, "report.json")
        if child.returncode or not path.exists():
            raise RuntimeError(f"OFT {convention} {grid}, exit {child.returncode}\n{child.stdout}")
        return dict(json.loads(path.read_text()), log=child.stdout)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        _native(int(sys.argv[2]), sys.argv[3])
    else:
        print(json.dumps([probe(c, g) for c in (0, 1) for g in grids(c)], indent=2))
