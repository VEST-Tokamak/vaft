"""Native OFT free-boundary Ip + hard Z0 requests and the forward V0 alias.

VAFT_RUN_OFT_VSC=1 python -B -m pytest -qs test/packages/code/tokamaker/test_tokamaker_native_vsc.py

Install OpenFUSIONToolkit in the pytest interpreter. Each solve uses python -I
and a fresh working directory. These regression checks, including the
no-VSC error, are qualified only for OFT 26.9.
"""

import json
import math
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

ENABLED = os.environ.get("VAFT_RUN_OFT_VSC") == "1"
SUCCESS = "OFT native VSC checks passed"
RESULT = "OFT measurements "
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
# At plasma spacings 0.012, 0.015 and 0.018 m the symmetric inverse
# solution was within 3.6 um of Z=0. Allow 0.2% of the requested shift.
MIDPLANE_ATOL_M = 1e-5
BOUNDS_A = (-4000.0, -1000.0)


def _solve(targets, use_vsc, inverse):
    import numpy as np
    import OpenFUSIONToolkit as oft
    from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing

    requested = ", ".join(f"{key}={value} m" for key, value in targets.items())
    print(f"OFT {oft.__version__}, Ip={IP_A} A, requested {requested}, VSC={use_vsc}, isoflux={inverse}")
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
    gs.set_targets(Ip=IP_A, **targets)
    # OFT 26.9 gives deprecated V0 precedence even when it is exactly zero.
    target_z = targets["V0"] if "V0" in targets else targets["Z0"]
    gs.init_psi(0.95, 0.0, 0.20, 1.0, 0.0)  # Identical midplane seed

    if not use_vsc:
        # Without the differential actuator the hard target matrix is singular.
        expected = r"^Error in solve: Matrix solve failed for targets\s*$"
        with pytest.raises(ValueError, match=expected) as exc:
            gs.solve(return_its=True)
        print(str(exc.value).strip())
        return

    # Same eight samples on an up/down symmetric ellipse for all solves.
    # OFT uses the outboard midplane point as reference.
    angle = theta[::16]
    points = np.column_stack((1.0 + 0.20 * np.cos(angle), 0.225 * np.sin(angle)))
    if inverse:
        gs.set_isoflux_constraints(points.copy(), weights=np.ones(len(points)))
        gs.set_coil_bounds(dict.fromkeys(GAINS, BOUNDS_A))
        # Match refinement.py's penalty on (I - I_initial) / 1000 A.
        terms = [
            gs.coil_reg_term({name: 1 / 1000.0}, target=BASE_A / 1000.0, weight=1e-5)
            for name in GAINS
        ]
        gs.set_coil_reg(reg_terms=terms)

    equilibrium, iterations = gs.solve(return_its=True)
    r, z = map(float, equilibrium.o_point)
    ip = equilibrium.get_globals()[0]
    psi = equilibrium.get_field_eval("psi").eval(points)
    assert psi.shape in ((8,), (8, 1))
    assert np.isfinite(psi).all()
    spread = float(np.ptp(psi))
    psi_bounds = equilibrium.psi_bounds
    psi_span = abs(float(psi_bounds[1]) - float(psi_bounds[0]))
    assert math.isfinite(psi_span) and psi_span > 0
    normalized_spread = spread / psi_span
    assert math.isfinite(normalized_spread) and normalized_spread > 0
    print(
        f"Converged in {iterations} iterations, R={r} m, Z={z} m (error {z - target_z:+.9g} m), "
        f"Ip={ip} A (error {ip - IP_A:+.9g} A), Z target met={abs(z - target_z) <= Z_ATOL_M}, "
        f"psi spread={spread:.9g} Wb/rad, psi span={psi_span:.9g} Wb/rad, "
        f"normalized spread={normalized_spread:.9g}"
    )
    assert 0 < iterations <= gs.settings.maxits
    assert math.isfinite(r) and math.isfinite(z)
    assert math.isfinite(ip) and abs(ip - IP_A) <= IP_ATOL_A
    assert math.isfinite(spread) and spread > 0

    # OFT already includes the VSC contribution in each physical current.
    # The second result is the same current times the turns in that region.
    currents, amp_turns = equilibrium.get_coil_currents()
    for name, coil in coils.items():
        current = currents[name]
        assert math.isfinite(current)
        region_at = amp_turns[coil["reg_id"] - 1]
        print(f"{name}={current:.12g} A, {region_at:.12g} A-turns")
        region_a = region_at / coil["nturns"]
        assert abs(current - region_a) <= 1e-9
        if inverse:
            assert BOUNDS_A[0] < current < BOUNDS_A[1]
    upper = currents["UPPER"] - BASE_A
    lower = currents["LOWER"] - BASE_A
    print(f"Coil increments from {BASE_A} A: upper={upper:+.9g} A, lower={lower:+.9g} A")
    measurements = {
        "z": z, "spread": spread, "normalized_spread": normalized_spread,
        "upper": float(upper), "lower": float(lower),
    }
    if inverse:
        # OFT 26.9 warns that it ignores Z0 with isoflux. Check the
        # converged equilibrium independently of that diagnostic.
        assert abs(z) <= MIDPLANE_ATOL_M
        assert abs(z - target_z) >= DZ_M - MIDPLANE_ATOL_M
        # Both coils moved by +250 to +255 A across the three meshes.
        assert min(upper, lower) > 200.0
        return measurements

    assert abs(z - target_z) <= Z_ATOL_M
    # The configured gains apply equal and opposite increments.
    assert abs(upper + lower) <= 1e-9
    # At plasma spacings of 0.012, 0.015 and 0.018 m, current shifts were
    # <=2.16 A at Z=0 and 25.63–29.98 A at Z=±0.005 m. 10 A separates them.
    if target_z == 0.0:
        assert max(abs(upper), abs(lower)) < 10.0
        return measurements

    assert z * target_z > 0
    assert min(abs(upper), abs(lower)) > 10.0
    # The observed sign is specific to this fixture and its current and
    # VSC gain conventions on OFT 26.9.
    assert upper * target_z < 0
    return measurements


def _run_child(tmp_path, targets, use_vsc, inverse):
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"
    command = [
        sys.executable, "-I", "-B", "-u", "-X", "faulthandler",
        str(Path(__file__).resolve()), json.dumps(targets), str(int(use_vsc)), str(int(inverse)),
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
    records = [line.removeprefix(RESULT) for line in lines if line.startswith(RESULT)]
    assert len(records) == 1, output
    return json.loads(records[0])


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not ENABLED, reason="Set VAFT_RUN_OFT_VSC=1 to run native OFT solves"),
]


@pytest.fixture(scope="module")
def run_case(tmp_path_factory):
    # Reuse only the measurements from the forward controls, never OFT state.
    @cache
    def run(*, use_vsc, inverse=False, **targets):
        return _run_child(tmp_path_factory.mktemp("oft"), targets, use_vsc, inverse)

    return run


@pytest.mark.parametrize(
    "target_z, use_vsc",
    [
        pytest.param(DZ_M, True, id="up"),
        pytest.param(-DZ_M, True, id="down"),
        pytest.param(DZ_M, False, id="up-without-vsc"),
    ],
)
def test_native_free_boundary_vsc(run_case, target_z, use_vsc):
    run_case(Z0=target_z, use_vsc=use_vsc)


@pytest.mark.parametrize(
    "targets, control_z",
    [
        pytest.param({"V0": DZ_M}, DZ_M, id="v0-up"),
        pytest.param({"Z0": DZ_M, "V0": 0.0}, 0.0, id="zero-v0-overrides-z0"),
    ],
)
def test_native_forward_v0_alias(run_case, targets, control_z):
    control = run_case(Z0=control_z, use_vsc=True)
    alias = run_case(use_vsc=True, **targets)
    # On the same mesh, require agreement to the forward 1 um tolerance.
    assert abs(alias["z"] - control["z"]) <= Z_ATOL_M
    # A ~30 A change over 5 mm gives ~0.006 A for 1 um. Allow 0.05 A
    # for numerical variation, well below 1% of the forward response.
    for name in ("upper", "lower"):
        assert abs(alias[name] - control[name]) <= 0.05


def test_native_inverse_isoflux_vsc(run_case):
    forward = [run_case(Z0=z, use_vsc=True) for z in (DZ_M, -DZ_M)]
    centered = run_case(Z0=0.0, use_vsc=True)
    inverse = [run_case(Z0=z, use_vsc=True, inverse=True) for z in (DZ_M, -DZ_M)]
    for control, fit in zip(forward, inverse):
        print(
            f"Forward Z={control['z']:+.9g} m: raw spread reduction "
            f"{control['spread'] / fit['spread']:.6g}x, normalized reduction vs Z0=0 "
            f"{centered['normalized_spread'] / fit['normalized_spread']:.6g}x"
        )
        # Peak-to-peak psi fell from ~0.0105 to ~0.00015 Wb/rad.
        # Require at least a 20-fold reduction at the same eight points.
        assert fit["spread"] < control["spread"] / 20
        # With both axes near Z=0, the eight-point normalized spread fell
        # from 0.7071 to 0.00956 (~74x) on this mesh. Require an 80% drop
        # to distinguish shape improvement from small numerical changes
        # without tying the test to the residual of this particular fit.
        assert fit["normalized_spread"] < centered["normalized_spread"] / 5

    up, down = inverse
    forward_dz = forward[0]["z"] - forward[1]["z"]
    inverse_dz = up["z"] - down["z"]
    print(f"Axis separation for +/-5 mm: forward={forward_dz:.9g} m, inverse={inverse_dz:.9g} m")
    assert abs(forward_dz - 2 * DZ_M) <= 2 * Z_ATOL_M
    # Identical inverse results locally. Resolve 1 um of the 10 mm
    # separation and 1 A of the >50 A forward swing per coil.
    assert abs(inverse_dz) <= Z_ATOL_M
    for name in ("upper", "lower"):
        assert abs(up[name] - down[name]) <= 1.0


if __name__ == "__main__" and ENABLED:
    result = _solve(json.loads(sys.argv[1]), bool(int(sys.argv[2])), bool(int(sys.argv[3])))
    print(RESULT + json.dumps(result, allow_nan=False))
    print(SUCCESS)
