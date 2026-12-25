"""Synthetic fixed-boundary OFT LCFS export controls for #2685.

VAFT_RUN_OFT_LCFS=1 python -B -m pytest -qs test/packages/code/tokamaker/test_tokamaker_native_lcfs_controls.py
Each solve requires OFT installed in the interpreter used with python -I.
Add --runxfail to see the original endpoint assertion in the isolated solve.

On the local OFT 26.9 build, a +0.007 Wb/rad shift gave zero LCFS PPRIME
and FFPRIM despite nonzero native derivatives at exactly psi_n=1. The
roundoff residual is diagnostic only. Which offsets expose the failure
can vary by build and platform. The COCOS 2 sign checks describe OFT's
export of this fixture.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import pytest

ENABLED = os.environ.get("VAFT_RUN_OFT_LCFS") == "1"
SHIFT_CASE = "constant-linterp+0.007"
RESULT = "OFT LCFS result "
SUCCESS = "OFT LCFS export checks completed"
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
# The same-mesh re-solve differed by up to 2.58e-10 Wb/rad at +0.007
# on OFT 26.9. Allow several times that for solver and mesh variation.
GAUGE_ATOL = 2e-9


class ShiftedLCFSDoubleZero(Exception):
    """VAFT #2685 reproduction with both shifted LCFS derivatives lost."""


def _verified_case(case, version):
    return case == SHIFT_CASE and version == "26.9"


def _check_derivatives(raw, pp, ffp, *, case, version, shifted, runxfail=False):
    import numpy as np

    if case == SHIFT_CASE:
        assert raw["pprime"].shape == raw["ffprim"].shape == pp.shape == ffp.shape == (N,)
        np.testing.assert_allclose(
            [raw["pprime"][:-1], raw["ffprim"][:-1]], [-pp[:-1], -ffp[:-1]],
            rtol=FILE_RTOL, atol=0, equal_nan=False,
        )

    # OFT COCOS 2 reverses native flux and its derivatives, preserving Ip.
    try:
        np.testing.assert_allclose(
            [raw["pprime"][-2:], raw["ffprim"][-2:]], [-pp[-2:], -ffp[-2:]],
            rtol=FILE_RTOL, atol=0, equal_nan=False,
        )
    except AssertionError:
        if not (shifted and _verified_case(case, version) and not runxfail
                and raw["pprime"][-1] == raw["ffprim"][-1] == 0.0
                and math.isfinite(pp[-1]) and pp[-1] != 0.0
                and math.isfinite(ffp[-1]) and ffp[-1] != 0.0):
            raise
        traceback.print_exc()  # Retain the numerical failure in oft.log.
        return "double-zero"
    return "pass"


def _check_export(case, *, runxfail=False):
    try:
        import OpenFUSIONToolkit as oft
        from OpenFUSIONToolkit.TokaMaker import TokaMaker, meshing
        from OpenFUSIONToolkit.TokaMaker.util import read_eqdsk
    except (ImportError, OSError) as exc:
        raise RuntimeError(f"Cannot import OFT/TokaMaker under {sys.executable} -I") from exc

    import numpy as np

    # Select this checkout explicitly after importing OFT in isolated mode.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from vaft.code.tokamaker.profiles import TokaMakerProfiles
    from vaft.data.eqdsk import read_geqdsk

    version = getattr(oft, "__version__", "unknown")
    print(f"OFT {version} {case}")
    original_case = case
    truncation = case == "taper-ffprime-trunc"
    if truncation:
        case = "taper-ffprime"
    case, _, offset = case.partition("+")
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

    def record(solved, stem, shift, iterations=None, *, pad=0.01, truncate=False):
        # Sample before file rounding. Only truncation shortens the source
        # grid in native axis-to-LCFS coordinates. Otherwise pad affects q.
        sample = grid * (1.0 - pad) if truncate else grid.copy()
        psi_n, f, fp, p, pp = (a.copy() for a in solved.get_profiles(psi=sample))
        ffp = f * fp
        ip = float(solved.get_globals()[0])
        state = dict(
            psi=solved.get_psi(False).copy(), bounds=solved.psi_bounds.copy(),
            ip=ip, psi_n=psi_n, f=f, p=p, pp=pp, ffp=ffp,
        )
        edge, axis = state["bounds"]
        residual = axis - (axis - edge) - edge
        print(f"OFT {version} offset={shift:+g} Wb/rad edge={edge:.17g} axis={axis:.17g} "
              f"axis-(axis-edge)-edge={residual:.17g} iterations={iterations}")
        print(f"Native Ip={ip} A, P'={pp[-2:].tolist()}, FF'={ffp[-2:].tolist()}")
        if offset:
            np.savez(f"{stem}.npz", **state, shift=shift, version=str(version))
        if truncation:
            print(f"{stem} lcfs_pad={pad} truncate_eq={truncate} cocos=2 "
                  f"native psi_n={psi_n[-2:].tolist()}")
            np.savez(f"{stem}.npz", **state, version=str(version),
                     lcfs_pad=pad, truncate_eq=truncate, cocos=2)

        path = f"{stem}.geqdsk"
        solved.save_eqdsk(
            path, nr=N, nz=N, rbounds=np.array([0.7, 1.23]), zbounds=np.array([-0.26, 0.26]),
            rcentr=1.0, lcfs_pad=pad, truncate_eq=truncate, cocos=2,
        )
        raw = read_eqdsk(path)  # OFT fixed-width reader, independent of VAFT
        print(f"COCOS 2 CURRENT={raw['ip']} A, PPRIME={raw['pprime'][-2:].tolist()}, "
              f"FFPRIM={raw['ffprim'][-2:].tolist()}")
        if truncation:
            print(f"SIMAG={raw['psimag']} SIBRY={raw['psibry']} Wb/rad "
                  f"CURRENT - native total Ip={raw['ip'] - ip} A")
        return state, raw, read_geqdsk(path)

    if truncation:
        # Keep all four raw files and native samples from one solve, even
        # when one of the derivative comparisons below fails.
        exports = {
            (pad, truncate): record(eq, f"pad-{pad:g}-truncate-{truncate}", 0.0,
                                    pad=pad, truncate=truncate)
            for pad in (0.01, 0.20) for truncate in (False, True)
        }
        records = list(exports.values())
    else:
        before, raw, g = record(eq, "lcfs", 0.0)
        records = [(before, raw, g)]
    if offset:
        shift = float(offset)
        gs.set_psi(before["psi"] + shift, update_bounds=True)
        # Refresh the source profiles before sampling or exporting the new gauge.
        eq, its = gs.solve(return_its=True)
        after, raw, g = record(eq, "shifted", shift, its)
        records.append((after, raw, g))
        delta = after["psi"] - shift - before["psi"]
        print(f"Max nodal gauge error={np.max(np.abs(delta)):.17g} Wb/rad")

    # Establish reader agreement for both derivatives before checking either
    # against the solver, including when the exported endpoint is defective.
    for _, raw, g in records:
        assert (g["NW"], g["NH"]) == (N, N)
        assert g["SIMAG"] < g["SIBRY"]
        assert g["CURRENT"] == raw["ip"]
        for key in ("pprime", "ffprim"):
            np.testing.assert_array_equal(g[key.upper()], raw[key])

    if truncation:
        _check_truncation(exports, grid)
        return version, "pass"

    if offset:
        assert 0 < its <= gs.settings.maxits
        for key in ("psi", "bounds"):
            np.testing.assert_allclose(
                after[key] - shift, before[key], rtol=0, atol=GAUGE_ATOL, equal_nan=False,
            )
        # A 2e-9 flux error is ~6.4e-8 of the 1/32 span. Allow that scale
        # for Ip and propagate errors at both ends via P'=1/mu0 and F'=1/F.
        assert math.isclose(after["ip"], before["ip"], rel_tol=1e-7, abs_tol=0)
        np.testing.assert_allclose(after["p"], before["p"], rtol=0, atol=2 * GAUGE_ATOL / MU0)
        np.testing.assert_allclose(after["f"], before["f"], rtol=0, atol=GAUGE_ATOL)

    for state, raw, _ in records:
        np.testing.assert_array_equal(state["psi_n"], grid)
        ip, pp, ffp = state["ip"], state["pp"], state["ffp"]
        assert math.isfinite(ip) and ip > 0
        assert math.isclose(raw["ip"], ip, rel_tol=FILE_RTOL), (raw["ip"], ip)
        if offset:
            for values in state.values():
                assert np.isfinite(values).all()

        # Flat has a special exact-edge zero. Constant linterp retains both
        # slopes there. Tapering FF' changes the equilibrium and only FF' vanishes.
        edge = 0.0 if case == "flat" else 1.0
        np.testing.assert_allclose(MU0 * pp[-2:], [1.0, edge], rtol=1e-12, atol=0)
        if case == "taper-ffprime":
            np.testing.assert_allclose(ffp[-2:], 1.0 - grid[-2:], rtol=1e-12, atol=0)
        else:
            np.testing.assert_allclose(ffp[-2:], [1.0, edge], rtol=1e-12, atol=0)
            assert math.isclose(raw["ip"], IP_A, rel_tol=MESH_RTOL), (raw["ip"], IP_A)

        outcome = _check_derivatives(
            raw, pp, ffp, case=original_case, version=version,
            shifted=state is not before, runxfail=runxfail,
        )
    return version, outcome


def _enclosed_current(g, order):
    """Integrate the file's COCOS 2 j_phi over its convex R,Z polygon in A."""
    import numpy as np
    from scipy.interpolate import RegularGridInterpolator

    for key in ("RLEFT", "RDIM", "ZMID", "ZDIM", "RMAXIS", "ZMAXIS", "RBBBS", "ZBBBS",
                "SIMAG", "SIBRY", "PSIRZ", "PPRIME", "FFPRIM"):
        assert np.isfinite(g[key]).all(), key
    r = g["RLEFT"] + np.linspace(0, g["RDIM"], g["NW"])
    z = g["ZMID"] + np.linspace(-0.5, 0.5, g["NH"]) * g["ZDIM"]
    assert 0 < r[0] < r[-1] and z[0] < z[-1]
    psi = RegularGridInterpolator((r, z), g["PSIRZ"], bounds_error=True)
    axis = np.array([g["RMAXIS"], g["ZMAXIS"]])
    vertices = np.column_stack((g["RBBBS"], g["ZBBBS"]))
    assert len(vertices) == g["NBBBS"] >= 3
    assert (([r[0], z[0]] <= vertices) & (vertices <= [r[-1], z[-1]])).all()

    # Fan from the magnetic axis. Either winding is valid, and a repeated
    # closing vertex contributes zero area.
    a = vertices - axis
    b = np.roll(a, -1, axis=0)
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    assert (det >= 0).all() or (det <= 0).all()
    assert np.abs(det).sum() > 0

    # Gauss-Legendre on [0,1]^2. At radius u along each ray to edge
    # point (1-v)*a + v*b, dR dZ = u*|det(a,b)| du dv (no 2*pi).
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2
    v = x[:, None]
    rays = (1 - v) * a[:, None, :] + v * b[:, None, :]
    points = axis + x[:, None, None] * rays[:, None, :, :]
    psi_n = (psi(points) - g["SIMAG"]) / (g["SIBRY"] - g["SIMAG"])
    # Bilinear flux interpolation near the axis and edge has errors of
    # order (8.3 mm grid spacing / 0.25 m minor radius)^2. Allow twice
    # that scale before np.interp holds a profile at its endpoint.
    assert np.isfinite(psi_n).all()
    assert psi_n.min() >= -0.0023 and psi_n.max() <= 1.0023, (psi_n.min(), psi_n.max())
    s = np.linspace(0, 1, g["NW"])
    radius = points[..., 0]
    j_phi = (-radius * np.interp(psi_n, s, g["PPRIME"])
             - np.interp(psi_n, s, g["FFPRIM"]) / (MU0 * radius))
    assert np.isfinite(j_phi).all()
    current = np.abs(det) @ (j_phi @ w) @ (x * w)
    assert math.isfinite(current) and current > 0
    return current


def _check_truncation(exports, grid):
    import numpy as np

    reference, _, _ = next(iter(exports.values()))
    edge, axis = reference["bounds"]
    assert axis > edge
    currents = {}
    for (pad, truncate), (state, raw, g) in exports.items():
        label = f"lcfs_pad={pad} truncate_eq={truncate}"
        for key, values in state.items():
            assert np.isfinite(values).all(), (label, key)
        for key in ("psi", "bounds", "ip"):
            np.testing.assert_array_equal(state[key], reference[key], err_msg=label)
        for key in ("psimag", "psibry", "ip", "pprime", "ffprim"):
            assert np.isfinite(raw[key]).all(), (label, key)
        assert (raw["nr"], raw["nz"]) == (N, N)
        assert (g["SIMAG"], g["SIBRY"]) == (raw["psimag"], raw["psibry"])

        # COCOS 2 reverses flux and both derivatives. Check the physical
        # boundary independently of the profile samples and q tracing.
        boundary = edge + pad * (axis - edge) if truncate else edge
        np.testing.assert_allclose(
            [g["SIMAG"], g["SIBRY"]], [-axis, -boundary],
            rtol=FILE_RTOL, atol=0, equal_nan=False, err_msg=label,
        )
        # get_globals() measures the full equilibrium, not the current
        # enclosed by an interior surface. Log both headers against it.
        assert raw["ip"] > 0 and state["ip"] > 0
        if not truncate:
            assert math.isclose(raw["ip"], state["ip"], rel_tol=FILE_RTOL), label

        psi_n = grid * ((axis - boundary) / (axis - edge))
        np.testing.assert_allclose(state["psi_n"], psi_n, rtol=1e-14, atol=0)
        np.testing.assert_allclose(MU0 * state["pp"][-2:], 1.0, rtol=1e-12, atol=0)
        np.testing.assert_allclose(state["ffp"][-2:], 1.0 - psi_n[-2:], rtol=1e-12, atol=0)
        for index, point in ((-2, "penultimate"), (-1, "final")):
            for field, native in (("pprime", "pp"), ("ffprim", "ffp")):
                actual, expected = raw[field][index], -state[native][index]
                assert math.isclose(actual, expected, rel_tol=FILE_RTOL, abs_tol=0), (
                    label, point, field, psi_n[index], actual, expected,
                )
        # The tapered source is nonzero at the cut, zero only at the LCFS.
        if truncate:
            assert raw["ffprim"][-1] < 0
        else:
            assert raw["ffprim"][-1] == 0.0

        coarse, fine = (_enclosed_current(g, order) for order in (32, 64))
        print(f"{label} enclosed I32={coarse:.3f} A I64={fine:.3f} A "
              f"CURRENT={g['CURRENT']} A I64-CURRENT={fine - g['CURRENT']:+.3f} A")
        # Bound quadrature change on the very same serialized grid.
        assert math.isclose(coarse, fine, rel_tol=2e-5), label
        currents[pad, truncate] = fine
        if not truncate:
            # The 65x65 flux grid and polygon give ~0.13% full-current
            # error here. Allow 0.3%, below even the shallow cut's effect.
            assert math.isclose(fine, g["CURRENT"], rel_tol=0.003), label

    for key in ("PPRIME", "FFPRIM"):
        np.testing.assert_array_equal(exports[0.01, False][2][key], exports[0.20, False][2][key])
    # A cut removes positive current whether CURRENT reports full Ip
    # (OFT 26.9) or a future exporter reports the enclosed current.
    assert currents[0.20, True] < currents[0.01, True] < min(
        currents[0.01, False], currents[0.20, False]
    ), currents


def _child_result(case, returncode, output):
    # A Fortran STOP can return zero before the checks complete.
    lines = output.splitlines()
    results = [line for line in lines if line.startswith(RESULT)]
    if (returncode != 0 or len(results) != 1 or lines[-2:] != [results[0], SUCCESS]
            or lines.count(SUCCESS) != 1):
        pytest.fail(f"OFT checks failed or incomplete (exit {returncode})\n{output}")
    payload = json.loads(results[0][len(RESULT):])
    if not isinstance(payload, list) or len(payload) != 3 or payload[0] != case:
        pytest.fail(f"Unexpected OFT result for {case}\n{output}")
    _, version, outcome = payload
    verified = _verified_case(case, version)
    if outcome != "pass" and not (verified and outcome == "double-zero"):
        pytest.fail(f"Unexpected OFT outcome for {case}\n{output}")
    return verified, outcome


def test_lcfs_signature():
    import numpy as np

    pp, ffp = np.full(N, 1 / MU0), np.ones(N)
    raw = {"pprime": -pp, "ffprim": -ffp}
    options = {"case": SHIFT_CASE, "version": "26.9", "shifted": True}
    assert _check_derivatives(raw, pp, ffp, **options) == "pass"
    raw["pprime"][-1] = raw["ffprim"][-1] = 0.0
    assert _check_derivatives(raw, pp, ffp, **options) == "double-zero"

    for change in (
        {"case": "constant-linterp+0.005"}, {"version": "26.9.dev1"},
        {"version": "unknown"}, {"shifted": False}, {"runxfail": True},
    ):
        with pytest.raises(AssertionError):
            _check_derivatives(raw, pp, ffp, **(options | change))
    for field, native in (("pprime", pp), ("ffprim", ffp)):
        for sample, index, value in (
            (raw[field], -1, 1e-30), (raw[field], 0, 0.0),
            (raw[field], N - 2, 0.0), (native, -1, 0.0),
        ):
            previous = sample[index]
            sample[index] = value
            with pytest.raises(AssertionError):
                _check_derivatives(raw, pp, ffp, **options)
            sample[index] = previous


def test_lcfs_child_result():
    record = RESULT + json.dumps([SHIFT_CASE, "26.9", "double-zero"]) + "\n"
    complete = record + SUCCESS + "\n"
    assert _child_result(SHIFT_CASE, 0, complete) == (True, "double-zero")
    assert _child_result(SHIFT_CASE, 0, complete.replace("double-zero", "pass")) == (True, "pass")
    for code, output in ((0, record), (0, SUCCESS), (0, record + complete),
                         (0, complete + "STOP\n"), (1, complete), (-11, complete),
                         (0, complete.replace("26.9", "27.0"))):
        with pytest.raises(pytest.fail.Exception):
            _child_result(SHIFT_CASE, code, output)


@pytest.mark.slow
@pytest.mark.skipif(not ENABLED, reason="Set VAFT_RUN_OFT_LCFS=1 to run native OFT solves")
@pytest.mark.parametrize("case", [
    "flat", "constant-linterp", "taper-ffprime",
    "constant-linterp+0.005", SHIFT_CASE, "constant-linterp+0.012",
    "taper-ffprime-trunc",
])
def test_native_lcfs_export(tmp_path, case, request):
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
    if request.config.getoption("runxfail"):
        command.append("--runxfail")
    try:
        result = subprocess.run(
            command, cwd=tmp_path, env=env, timeout=120,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode(errors="replace")
        pytest.fail(f"OFT timed out after {exc.timeout} s\n{output}")
    output = result.stdout.decode(errors="replace")
    (tmp_path / "oft.log").write_text(output, encoding="utf-8")
    verified, outcome = _child_result(case, result.returncode, output)
    print(output)
    if verified:
        # Mark a clean solve too, so a fix on this build is a strict XPASS.
        request.node.add_marker(pytest.mark.xfail(
            strict=True, raises=ShiftedLCFSDoubleZero,
            reason="#2685 OFT 26.9 exports zero shifted LCFS PPRIME and FFPRIM at +0.007",
        ))
        if outcome == "double-zero":
            raise ShiftedLCFSDoubleZero(output)


if __name__ == "__main__" and ENABLED:
    version, outcome = _check_export(sys.argv[1], runxfail="--runxfail" in sys.argv[2:])
    print(RESULT + json.dumps([sys.argv[1], version, outcome]))
    print(SUCCESS)
