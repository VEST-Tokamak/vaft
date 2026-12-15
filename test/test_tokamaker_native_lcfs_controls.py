"""Synthetic fixed-boundary OFT LCFS export controls for #2685.

VAFT_RUN_OFT_LCFS=1 python -B -m pytest -qs test/test_tokamaker_native_lcfs_controls.py
Each solve requires OFT installed in the interpreter used with python -I.
"""

import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

ENABLED = os.environ.get("VAFT_RUN_OFT_LCFS") == "1"
SUCCESS = "OFT LCFS export checks passed"
MU0 = 4e-7 * math.pi
N = 65
# Integrate (R + 1/R)/mu0 over psi = 1/32 - (R² - 1)²/8 - Z²/2 >= 0.
IP_A = (math.pi / 16 + math.pi / 2 * (1 - math.sqrt(0.75))) / MU0
# OFT 26.9 on this polygon/mesh differs from the continuum by 102 A
# (3.2e-4 relative). Allow modest mesh variation independently of file rounding.
MESH_RTOL = 5e-4
# OFT 26.9 output is consistent with float32 rounding before E16.9
# (323616.16191 A becomes 323616.156 A). Keep zero comparisons exact.
FILE_RTOL = 2**-24 + 5e-9


def _check_export(case):
    try:
        import OpenFUSIONToolkit as oft
        from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing
        from OpenFUSIONToolkit.TokaMaker.util import read_eqdsk
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Cannot import OFT/TokaMaker under {sys.executable} -I") from exc

    import numpy as np

    # Select this checkout explicitly after importing OFT in isolated mode.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vaft.code.tokamaker.profiles import TokaMakerProfiles
    from vaft.data.eqdsk import read_geqdsk

    print(f"OFT {getattr(oft, '__version__', 'unknown')} {case}")
    gs = TokaMaker(oft.OFT_env(nthreads=1, unique_tempfiles="local_dir", quiet=True))
    gs.psi_convention = 0
    gs.settings.free_boundary = False
    gs.settings.pm = False
    gs.settings.nl_tol = 1e-10
    theta = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    boundary = np.column_stack((np.sqrt(1 + 0.5 * np.cos(theta)), 0.25 * np.sin(theta)))
    mesh = meshing.gs_Domain()
    mesh.define_region("plasma", 0.009, "plasma")
    mesh.add_polygon(boundary, "plasma")
    gs.setup_mesh(*mesh.build_mesh())
    gs.setup(order=3, F0=2.0)
    if case == "flat":
        gs.set_profiles(ffp_prof={"type": "flat"}, pp_prof={"type": "flat"})
    else:
        # Unit shapes only. No pressure or current targets are imposed.
        shapes = TokaMakerProfiles(
            psi_n=np.array([0.0, 1.0]), pprime=np.ones(2),
            ffprime=np.array([1.0, 0.0 if case == "taper-ffprime" else 1.0]),
            axis_pressure_Pa=1.0,
        )
        gs.set_profiles(**shapes.solver_tables())
    gs.ffp_scale = 2.0  # coefficient of F²
    gs.p_scale = 1.0
    gs.init_psi()
    eq = gs.solve()

    grid = np.linspace(0.0, 1.0, N)
    psi_n, f, fp, _, pp = eq.get_profiles(psi=grid.copy())
    np.testing.assert_array_equal(psi_n, grid)
    ffp = f * fp
    ip = eq.get_globals()[0]
    print(f"Native Ip={ip} A, last two mu0 P'={MU0 * pp[-2:]}, FF'={ffp[-2:]}")

    # With truncate_eq=False the q tracing pad leaves the source grid intact.
    path = "lcfs.geqdsk"
    eq.save_eqdsk(
        path, nr=N, nz=N, rbounds=np.array([0.7, 1.23]), zbounds=np.array([-0.26, 0.26]),
        rcentr=1.0, lcfs_pad=0.01, truncate_eq=False, cocos=2,
    )
    raw = read_eqdsk(path)  # OFT fixed-width reader, independent of VAFT
    g = read_geqdsk(path)
    print(f"COCOS 2 CURRENT={raw['ip']} A, PPRIME={raw['pprime'][-2:]}, FFPRIM={raw['ffprim'][-2:]}")
    assert (g["NW"], g["NH"]) == (N, N)
    assert g["SIMAG"] < g["SIBRY"]
    assert math.isfinite(ip) and ip > 0
    assert math.isclose(raw["ip"], ip, rel_tol=FILE_RTOL), (raw["ip"], ip)
    assert g["CURRENT"] == raw["ip"]
    # COCOS 2 reverses native flux and its derivatives, preserving Ip.
    for key, native in (("pprime", pp), ("ffprim", ffp)):
        np.testing.assert_allclose(raw[key][-2:], -native[-2:], rtol=FILE_RTOL, atol=0)
        np.testing.assert_array_equal(g[key.upper()], raw[key])

    # Flat has a special exact-edge zero. Constant linterp retains both
    # slopes there. Tapering FF' changes the equilibrium and only FF' vanishes.
    edge = 0.0 if case == "flat" else 1.0
    np.testing.assert_allclose(MU0 * pp[-2:], [1.0, edge], rtol=1e-12, atol=0)
    if case == "taper-ffprime":
        np.testing.assert_allclose(ffp[-2:], 1.0 - grid[-2:], rtol=1e-12, atol=0)
    else:
        np.testing.assert_allclose(ffp[-2:], [1.0, edge], rtol=1e-12, atol=0)
        assert math.isclose(raw["ip"], IP_A, rel_tol=MESH_RTOL), (raw["ip"], IP_A)


@pytest.mark.slow
@pytest.mark.skipif(not ENABLED, reason="Set VAFT_RUN_OFT_LCFS=1 to run native OFT solves")
@pytest.mark.parametrize("case", ["flat", "constant-linterp", "taper-ffprime"])
def test_native_lcfs_export(tmp_path, case):
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    command = [
        sys.executable, "-I", "-B", "-u", "-X", "faulthandler",
        str(Path(__file__).resolve()), case,
    ]
    try:
        result = subprocess.run(
            command, cwd=tmp_path, env=env, timeout=120,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode(errors="replace")
        pytest.fail(f"OFT timed out after {exc.timeout} s\n{output}")
    output = result.stdout.decode(errors="replace")
    # A Fortran STOP can return zero before the checks complete.
    if result.returncode != 0 or SUCCESS not in output.splitlines():
        pytest.fail(f"OFT checks failed or incomplete (exit {result.returncode})\n{output}")
    print(output)


if __name__ == "__main__" and ENABLED:
    _check_export(sys.argv[1])
    print(SUCCESS)
