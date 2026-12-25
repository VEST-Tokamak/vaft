"""Native fixed-boundary, flat-source OFT solves with Ip and either pax or R0.

VAFT_RUN_OFT_TARGET_PAIRS=1 python -B -m pytest -qs test/packages/code/tokamaker/test_tokamaker_native_target_pairs.py

Install OpenFUSIONToolkit in the interpreter environment used for pytest.
Each solve runs under python -I, which ignores PYTHONPATH and user site packages.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ENABLED = os.environ.get("VAFT_RUN_OFT_TARGET_PAIRS") == "1"
SUCCESS = "OFT target pair checks passed"
MU0 = 4e-7 * math.pi
# Solov'ev psi = 1/32 - (R² - 1)²/8 - Z²/2. Integrate (R + 1/R)/mu0
# over psi >= 0 for Ip. Only the nominal targets use the analytic solution.
IP_A = (math.pi / 16 + math.pi / 2 * (1 - math.sqrt(0.75))) / MU0
PAX_PA = 1 / (32 * MU0)

# Absolute target errors, independent of the nonlinear stopping criterion.
# Allow 10x the OFT 26.9 bounds (1e-7 A, 1e-3 Pa) across all three Ip+pax
# cases on this mesh (nominal, lower pax, higher Ip).
IP_ATOL_A = 1e-6
PAX_ATOL_PA = 1e-2
# Both OFT 26.9 radial errors were about 2e-9 m on this mesh. Allow build
# variation while resolving each 3e-3 m displacement from the nominal axis.
R0_ATOL_M = 1e-6


def _check_target(name, measured, requested, unit, atol):
    residual = measured - requested
    print(f"{name}={measured} {unit}, achieved minus requested={residual:+.9g} {unit}")
    assert math.isfinite(residual), f"Nonfinite {name} residual"
    assert abs(residual) <= atol, f"{name} residual exceeds {atol} {unit}"


def _solve(ip, target, value):
    try:
        import OpenFUSIONToolkit as oft
        from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Cannot import OpenFUSIONToolkit/TokaMaker under {sys.executable} -I. "
            "Install OFT in this interpreter environment."
        ) from exc

    print(f"OFT {getattr(oft, '__version__', 'unknown')}: Ip={ip} A, {target}={value}")
    import numpy as np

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
    gs.set_profiles(ffp_prof={"type": "flat"}, pp_prof={"type": "flat"})
    gs.ffp_scale = 2.0
    gs.p_scale = 1.0
    gs.set_targets(Ip=ip, **{target: value})
    gs.init_psi()

    # OFT raises on solve errors. Check iteration count before measuring targets.
    equilibrium, iterations = gs.solve(return_its=True)
    print(f"Nonlinear iterations: {iterations}/{gs.settings.maxits}")
    assert 0 < iterations <= gs.settings.maxits, "Invalid nonlinear iteration count"

    _check_target("Ip", equilibrium.get_globals()[0], ip, "A", IP_ATOL_A)
    if target == "R0":
        _check_target("R0", equilibrium.o_point[0], value, "m", R0_ATOL_M)
    else:
        # Convention 0 puts the magnetic axis at exactly zero. Avoid profile padding.
        psi, _, _, pressure, _ = equilibrium.get_profiles(psi=np.array([0.0], dtype=np.float64))
        np.testing.assert_array_equal(psi, [0.0])
        _check_target("pax", float(pressure[0]), value, "Pa", PAX_ATOL_PA)


@pytest.mark.slow
@pytest.mark.skipif(not ENABLED, reason="Set VAFT_RUN_OFT_TARGET_PAIRS=1 to run native OFT solves")
@pytest.mark.parametrize(
    "ip, target, value",
    [
        pytest.param(IP_A, "pax", PAX_PA, id="nominal"),
        pytest.param(IP_A, "pax", 0.8 * PAX_PA, id="lower-pax"),
        pytest.param(1.1 * IP_A, "pax", PAX_PA, id="higher-Ip"),
        pytest.param(IP_A, "R0", 0.997, id="lower-R0"),
        pytest.param(IP_A, "R0", 1.003, id="higher-R0"),
    ],
)
def test_native_fixed_boundary_flat_target_pair(tmp_path, ip, target, value):
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    command = [
        sys.executable, "-I", "-B", "-u", "-X", "faulthandler",
        str(Path(__file__).resolve()), str(ip), target, str(value),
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
    # A native STOP can exit with status zero before the assertions run.
    if result.returncode != 0 or SUCCESS not in output.splitlines():
        pytest.fail(f"OFT checks failed or incomplete (exit {result.returncode})\n{output}")
    print(output)


if __name__ == "__main__" and ENABLED:
    _solve(float(sys.argv[1]), sys.argv[2], float(sys.argv[3]))
    print(SUCCESS)
