"""Native OFT free-boundary Ip + hard Z0 control with a synthetic coil pair.

VAFT_RUN_OFT_VSC=1 python -B -m pytest -qs test/test_tokamaker_native_vsc.py

Install OpenFUSIONToolkit in the pytest interpreter. Each solve uses python -I
and a fresh working directory. These regression checks, including the
no-VSC error, are qualified only for OFT 26.9.
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ENABLED = os.environ.get("VAFT_RUN_OFT_VSC") == "1"
SUCCESS = "OFT native VSC checks passed"
OFT_VERSION = "26.9"
UNSUPPORTED = f"Native VSC regression checks require OFT {OFT_VERSION}"
UNSUPPORTED_EXIT = 77
IP_A = 100_000.0
BASE_A = -2500.0
GAINS = {"UPPER": 1.0, "LOWER": -1.0}
DZ_M = 0.005
# OFT 26.9 residuals on this mesh were below 1e-10 m and 0.004 A.
# Allow build variation while resolving 1/5000 of the requested displacement
# and limiting the current error to 0.5 ppm.
Z_ATOL_M = 1e-6
IP_ATOL_A = 0.05


def _solve(target_z, use_vsc):
    import numpy as np
    import OpenFUSIONToolkit as oft
    from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing

    print(f"OFT {oft.__version__}, Ip={IP_A} A, Z0={target_z} m, VSC={use_vsc}")
    if oft.__version__ != OFT_VERSION:
        print(UNSUPPORTED)
        raise SystemExit(UNSUPPORTED_EXIT)

    gs = TokaMaker(oft.OFT_env(nthreads=1, unique_tempfiles="local_dir", quiet=True))
    gs.settings.free_boundary = True
    gs.settings.opoint_target_weight = -1.0  # Hard magnetic-axis target
    gs.settings.pm = False
    gs.settings.nl_tol = 1e-10
    gs.settings.maxits = 250

    # Circular limiter and two outboard coils. The common current provides
    # the equilibrium vertical field, the differential current controls Z.
    mesh = meshing.gs_Domain()
    mesh.define_region("AIR", 0.09, "boundary")
    mesh.define_region("PLASMA", 0.015, "plasma")
    theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    limiter = np.column_stack((1.0 + 0.25 * np.cos(theta), 0.25 * np.sin(theta)))
    mesh.add_polygon(limiter, "PLASMA", parent_name="AIR")
    for name, sign in GAINS.items():
        mesh.define_region(name, 0.02, "coil", nTurns=10, coil_set=name)
        mesh.add_rectangle(1.45, sign * 0.25, 0.08, 0.08, name, parent_name="AIR")
    gs.setup_mesh(*mesh.build_mesh())
    coils = mesh.get_coils()
    gs.setup_regions(mesh.get_conductors(), coils)
    gs.setup(order=3, F0=1.0)

    if use_vsc:
        gs.set_coil_vsc(GAINS)
    gs.set_coil_currents(dict.fromkeys(GAINS, BASE_A))
    gs.set_targets(Ip=IP_A, Z0=target_z)
    gs.init_psi(0.95, 0.0, 0.20, 1.0, 0.0)  # Identical midplane seed

    if not use_vsc:
        # Without the differential actuator the hard target matrix is singular.
        expected = r"^Error in solve: Matrix solve failed for targets\s*$"
        with pytest.raises(ValueError, match=expected) as exc:
            gs.solve(return_its=True)
        print(str(exc.value).strip())
        return

    equilibrium, iterations = gs.solve(return_its=True)
    z = float(equilibrium.o_point[1])
    ip = equilibrium.get_globals()[0]
    print(
        f"{iterations} iterations, Z={z} m (error {z - target_z:+.9g} m), "
        f"Ip={ip} A (error {ip - IP_A:+.9g} A)"
    )
    assert 0 < iterations <= gs.settings.maxits
    assert math.isfinite(z) and z * target_z > 0
    assert abs(z - target_z) <= Z_ATOL_M
    assert math.isfinite(ip) and abs(ip - IP_A) <= IP_ATOL_A

    # OFT already includes the VSC contribution in each physical current.
    # The second result is the same current times the turns in that region.
    currents, amp_turns = equilibrium.get_coil_currents()
    for name, coil in coils.items():
        current = currents[name]
        assert math.isfinite(current)
        region_a = amp_turns[coil["reg_id"] - 1] / coil["nturns"]
        assert abs(current - region_a) <= 1e-9
    upper = currents["UPPER"] - BASE_A
    lower = currents["LOWER"] - BASE_A
    print(f"Coil increments from {BASE_A} A: upper={upper:+.9g} A, lower={lower:+.9g} A")
    # At plasma spacings of 0.012, 0.015 and 0.018 m, current shifts were
    # <=2.16 A at Z=0 and 25.63–29.98 A at Z=±0.005 m. 10 A separates them.
    assert min(abs(upper), abs(lower)) > 10.0
    # The observed sign is specific to this fixture and its current and
    # VSC gain conventions on OFT 26.9.
    assert upper * target_z < 0
    # The configured gains apply equal and opposite increments.
    assert abs(upper + lower) <= 1e-9


@pytest.mark.slow
@pytest.mark.skipif(not ENABLED, reason="Set VAFT_RUN_OFT_VSC=1 to run native OFT solves")
@pytest.mark.parametrize(
    "target_z, use_vsc",
    [
        pytest.param(DZ_M, True, id="up"),
        pytest.param(-DZ_M, True, id="down"),
        pytest.param(DZ_M, False, id="up-without-vsc"),
    ],
)
def test_native_free_boundary_vsc(tmp_path, target_z, use_vsc):
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    command = [
        sys.executable, "-I", "-B", "-u", "-X", "faulthandler",
        str(Path(__file__).resolve()), str(target_z), str(int(use_vsc)),
    ]
    try:
        result = subprocess.run(
            command, cwd=tmp_path, env=env, timeout=120, check=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode(errors="replace")
        pytest.fail(f"OFT timed out after {exc.timeout} s\n{output}")
    output = result.stdout.decode(errors="replace")
    lines = output.splitlines()
    if result.returncode == UNSUPPORTED_EXIT and UNSUPPORTED in lines:
        pytest.skip(output.strip())
    # A native STOP can exit with status zero before the assertions run.
    if result.returncode != 0 or SUCCESS not in lines:
        pytest.fail(f"OFT checks failed or incomplete (exit {result.returncode})\n{output}")
    print(output)


if __name__ == "__main__" and ENABLED:
    _solve(float(sys.argv[1]), bool(int(sys.argv[2])))
    print(SUCCESS)
