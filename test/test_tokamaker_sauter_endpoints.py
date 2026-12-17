"""#2685 WP3. Set VAFT_RUN_OFT_SAUTER=1 for strict native fraction checks.

Run test/tokamaker_sauter_probe.py directly for the full JSON and OFT logs.
The comparison is specific to this regular, limited synthetic equilibrium.
On this fixture, the strict native checks failed with OFT 26.9 on the
"axis" grid for convention 0 and on the "lcfs" and "both" (both endpoints)
grids for conventions 0 and 1. Use --runxfail for the original assertions.

For a separate check of F^2 and plasma-side F*Fprime (s < 1), run
test_native_source_profiles in test_tokamaker_surface_endpoints.py
with VAFT_RUN_OFT_SURFACE=1.
"""

import json
import os
import subprocess
import sys
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from tokamaker_sauter_probe import FC_ATOL, grids, probe, reference, sample

INTERIOR = np.arange(1, 8) / 8


def _interior(record):
    """Match by returned physical flux, retaining every interior failure."""
    assert "error" not in record, record
    np.testing.assert_array_equal(record["raw"]["psi"], record["requested"])
    s = np.asarray(record["s"], float)
    indices = np.argsort(s)
    indices = indices[(s[indices] > 0) & (s[indices] < 1)]
    np.testing.assert_array_equal(s[indices], INTERIOR)
    return np.asarray(record["raw"]["fc"], float)[indices]


def test_reference_from_poloidal_integral():
    # This cross-check shares the physical model with reference(). Gauss-Legendre
    # quadrature with explicit R dl / |grad psi| weighting checks its uniform
    # midpoint average in theta. The original trapped-fraction expressions
    # check its simplified algebra. Use the axis limit separately.
    s = np.arange(1, 9) / 8
    nodes, weights = np.polynomial.legendre.leggauss(96)
    theta = (nodes + 1) * np.pi / 2
    rho = np.sqrt(s[:, None]) / 4
    r = np.sqrt(1 + 2 * rho * np.cos(theta))
    z = rho * np.sin(theta)
    grad = np.hypot(r * (r**2 - 1) / 2, z)
    dl = np.hypot(-z / r, rho * np.cos(theta))
    measure = weights * r * dl / grad

    def average(a):
        return (a * measure).sum(axis=1) / measure.sum(axis=1)

    f2 = 4 + (1 - s[:, None]) / 16
    b = np.sqrt(f2 + grad**2) / r
    bmax = np.sqrt(f2 / (1 - 2 * rho) + rho**2)
    u = b / bmax
    h, h2 = average(u), average(u**2)
    upper = 1 - h2 / h**2 * (1 - np.sqrt(1 - h) * (1 + h / 2))
    lower = 1 - h2 * average((1 - np.sqrt(1 - u) * (1 + u / 2)) / u**2)
    trapped = .75 * upper + .25 * lower
    np.testing.assert_allclose(reference(s), 1 - trapped, rtol=0, atol=1e-9)
    assert reference([0])[0] == 1
    assert np.all(np.diff(reference(np.arange(9) / 8)) < 0)


def _result(psi, fc):
    radii = {key: np.ones_like(psi) for key in ("<R>", "<1/R>", "<a>")}
    return psi, fc, radii, np.ones((2, len(psi)))


@pytest.mark.parametrize("convention", [0, 1])
def test_grids_and_endpoint_influence(convention):
    def evaluate(psi=None, **kwargs):
        if psi is None:
            assert kwargs == {"psi_pad": .125, "npsi": 7}
            psi = INTERIOR.copy()
        s = 1 - psi if convention else psi
        fc = reference(s)
        if s[0] == 0:
            fc[:] = .9999  # finite, in range, and wrong off axis
        if s[0] == 1:
            fc[0] = 0
        result = _result(psi, fc)
        result[2]["<a>"][s == 0] = 0
        return result

    eq = SimpleNamespace(psi_convention=convention, calc_sauter_fc=evaluate)
    for grid in grids(convention):
        record = sample(eq, grid)
        s = np.array(record["s"])
        assert (0 in s) == (grid in ("axis", "both"))
        assert (1 in s) == (grid in ("lcfs", "both"))
        if s[0] == 0:
            np.testing.assert_array_equal(_interior(record), np.full(7, .9999))
            np.testing.assert_array_equal(record["failed"], s != 0)
        else:
            np.testing.assert_allclose(_interior(record), reference(INTERIOR))
            np.testing.assert_array_equal(record["failed"], (s == 1) & (s[0] == 1))
            assert record["zero"]["fc"][0] == (s[0] == 1)


def test_raw_evidence_survives_json_and_uses_returned_coordinates():
    def evaluate(psi):
        psi[[0, 1]] = psi[[1, 0]]
        psi[2:4] = [np.nan, 1.01]
        fc = reference(psi)
        fc[2:6] = [.5, .5, np.inf, 0]
        result = _result(psi, fc)
        result[3][0, 6] = np.nan
        result[2]["<a>"][0] = 0
        return result

    eq = SimpleNamespace(psi_convention=0, calc_sauter_fc=evaluate)
    record = json.loads(json.dumps(sample(eq, "axis"), allow_nan=False))
    assert record["requested"][:2] == [0, .125]
    assert record["raw"]["psi"][:4] == [.125, 0, None, 1.01]
    assert record["reference"][1:4] == [1., None, None]
    assert record["raw"]["fc"][2:6] == [.5, .5, None, 0]
    assert np.flatnonzero(record["mismatch"]).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(record["nonfinite"]["psi"]).tolist() == [2]
    assert np.flatnonzero(record["nonfinite"]["fc"]).tolist() == [4]
    assert np.flatnonzero(record["zero"]["fc"]).tolist() == [5]
    assert np.flatnonzero(record["fc_failed"]).tolist() == [2, 3, 4, 5]
    assert np.flatnonzero(record["failed"]).tolist() == list(range(7))
    with pytest.raises(AssertionError):
        _interior(record)


def test_call_error_has_no_invented_coordinates():
    def evaluate(psi):
        raise ValueError("trace failed")

    eq = SimpleNamespace(psi_convention=1, calc_sauter_fc=evaluate)
    record = sample(eq, "both")
    assert record["raw"] is None and "trace failed" in record["error"]


@pytest.fixture(scope="module")
def native():
    if os.environ.get("VAFT_RUN_OFT_SAUTER") != "1":
        pytest.skip("set VAFT_RUN_OFT_SAUTER=1 for native Sauter checks")
    absent = subprocess.check_output(
        [sys.executable, "-I", "-B", "-c",
         "import importlib.util; print(importlib.util.find_spec('OpenFUSIONToolkit') is None)"],
        text=True, timeout=30,
    )
    if absent.strip() == "True":
        pytest.skip("optional OpenFUSIONToolkit is absent")

    @cache
    def run(convention, grid):
        report = probe(convention, grid)
        assert report["convention"] == convention
        assert report["grid"] == grid
        state = report["state"]
        assert not state["diverted"] and not state["vacuum"]
        assert state["max_flux_error"] < 2e-5
        np.testing.assert_allclose(state["axis"], [1., 0.], atol=2e-5)
        np.testing.assert_allclose(state["bounds"], [0., 1 / 32], atol=2e-5)
        return report

    return run


class _SauterTraceFailure(AssertionError):
    """Only the independently identified #2685 trace can raise this."""


_TRACE_WARNING = "WARNING: sauter_fc: Trace did not complete"
_MOMENTS = ("<R>", "<1/R>", "<a>", "B", "B2")


def _moment_limits(s):
    # Same uniform poloidal measure as reference(), independent of the trace.
    rho = np.sqrt(s[:, None]) / 4
    x = rho * np.cos(np.arange(128) * (2 * np.pi / 128))
    r = np.sqrt(1 + 2 * x)
    a = np.sqrt((r - 1)**2 + (rho**2 - x**2))
    b2 = (65/16 + 2 * x**3) / (1 + 2 * x)
    return np.mean([r, 1 / r, a, np.sqrt(b2), b2], axis=2)


def _check_sauter(report, convention, grid):
    assert "error" not in report
    assert (report["version"], report["convention"], report["grid"]) == ("26.9", convention, grid)
    record = report["sample"]
    assert "error" not in record, record
    raw = record["raw"]
    psi = grids(convention)[grid]
    s = 1 - psi if convention else psi
    expected = reference(s)
    np.testing.assert_array_equal(record["requested"], psi)
    np.testing.assert_array_equal(raw["psi"], psi)
    np.testing.assert_array_equal(record["s"], s)
    np.testing.assert_array_equal(record["reference"], expected)
    assert record["mismatch"] == [False] * len(s)

    failed = any(record["failed"])
    axis_first = failed and s[0] == 0
    skipped = (s == 1) & failed & (not axis_first)
    warnings = [" ".join(line.split()) for line in report["log"].splitlines()
                if line.strip() != "Warning: Could not detect number of physical cores"
                and any(word in line.lower() for word in ("warn", "trace", "error", "exception", "fatal"))]
    assert warnings == ([_TRACE_WARNING] if skipped.any() else [])
    assert raw.keys() == record["zero"].keys() == record["nonfinite"].keys() == {"psi", "fc", *_MOMENTS}
    for key, values in raw.items():
        data = np.asarray(values, float)
        assert data.shape == s.shape and np.isfinite(data).all()
        assert record["nonfinite"][key] == [False] * len(s)
        assert record["zero"][key] == (data == 0).tolist()
        if key != "psi":
            # A corrected trace may return the exact zero minor radius.
            regular = (s != 0) if key == "<a>" and not failed else np.ones_like(s, bool)
            assert np.all(data >= 0)
            np.testing.assert_array_equal(data[regular] == 0, skipped[regular])
    fc = np.asarray(raw["fc"])
    mask = (s > 0) if axis_first else skipped
    assert record["failed"] == record["fc_failed"] == mask.tolist()
    assert np.all(fc <= 1)
    np.testing.assert_array_equal(~np.isclose(fc, expected, rtol=0, atol=FC_ATOL), mask)
    if axis_first:
        # Observed 26.9 axis, first step and subsequent near-axis traces.
        fraction = [.999843585, .999778523, .999686492, .999687280, .999686533,
                    .999686970, .999686877, .999686845, .999687169]
        np.testing.assert_allclose(fc, fraction[:len(s)], rtol=0, atol=1e-8)
        radius = report["state"]["axis"][0]
        edge, axis = report["state"]["bounds"]
        b = np.sqrt(4 + 2 * (axis - edge) * (1 - s)) / radius
        a = [1.144677e-8, 2.294723e-8] + [4.594821e-8] * (len(s) - 2)
        for key, value in zip(_MOMENTS, (radius, 1 / radius, a, b, b**2)):
            np.testing.assert_allclose(raw[key], value, rtol=1e-6 if key == "<a>" else 1e-9,
                                       atol=0, err_msg=key)
    else:
        moments = np.array([raw[key] for key in _MOMENTS])
        np.testing.assert_allclose(moments[:, ~skipped], _moment_limits(s[~skipped]),
                                   rtol=2e-4, atol=2e-8)
    return failed


@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("grid", ["padded", "interior", "axis", "lcfs", "both"])
def test_native_sauter_fraction(native, convention, grid, request):
    report = native(convention, grid)
    record = report["sample"]
    actual = _interior(record)
    control = native(1 - convention if grid == "padded" else convention, "padded")
    baseline = _interior(control["sample"])
    warnings = [line for line in report["log"].splitlines() if "Trace did not complete" in line]
    failures = [(record["s"][i], record["raw"]["fc"][i], record["reference"][i])
                for i in np.flatnonzero(record["failed"])]
    message = (f'OFT {report["version"]} {convention=} {grid=} {warnings}\n'
               f'failed (s, fc, reference) = {failures}')
    if report["version"] == "26.9" and not request.config.getoption("runxfail"):
        reproduced = _check_sauter(report, convention, grid)
        if (grid, convention) in {("axis", 0), ("lcfs", 0), ("lcfs", 1), ("both", 0), ("both", 1)}:
            for c in (0, 1):
                padded = native(c, "padded")
                _check_sauter(padded, c, "padded")
                np.testing.assert_allclose(_interior(padded["sample"]), baseline, rtol=0, atol=5e-5)
                if c != convention:
                    for key in _MOMENTS:
                        np.testing.assert_allclose(padded["sample"]["raw"][key][::-1],
                                                   control["sample"]["raw"][key], rtol=1e-6, atol=0)
            if reproduced and convention == 0 and grid != "lcfs":
                assert np.all(np.abs(actual - baseline) > 5e-5)
            else:
                np.testing.assert_allclose(actual, baseline, rtol=0, atol=5e-5)
                interior = np.isin(record["s"], INTERIOR)
                for key in _MOMENTS:
                    np.testing.assert_allclose(np.asarray(record["raw"][key])[interior],
                                               control["sample"]["raw"][key], rtol=1e-6, atol=0)
                if convention == 1 and grid == "both":
                    axis = native(1, "axis")
                    _check_sauter(axis, 1, "axis")
                    for key in ("fc", *_MOMENTS):
                        np.testing.assert_allclose(record["raw"][key][-1], axis["sample"]["raw"][key][-1],
                                                   rtol=1e-6, atol=0)
            # Only this exception is expected. A clean run falls through to XPASS(strict).
            request.node.add_marker(pytest.mark.xfail(
                strict=True, raises=_SauterTraceFailure, reason=f"#2685 OFT 26.9 sauter_fc {grid}-{convention}"))
            if reproduced:
                raise _SauterTraceFailure(message)
    # Reversing trace order changed padded fc by up to 1.89e-5 on 26.9.
    # Same-mesh comparisons should be tighter than the continuum check.
    np.testing.assert_allclose(actual, baseline, rtol=0, atol=5e-5, equal_nan=False, err_msg=message)
    assert not failures and not warnings, message


def _sauter_example(convention, grid, corrected=False):
    """Offline axis-first observations and synthetic regular contours."""
    psi = grids(convention)[grid]
    s = 1 - psi if convention else psi
    fc = reference(s)
    moments = _moment_limits(s)
    moments[2, s == 0] = 1.390927e-8
    log = ""
    if not corrected and s[0] == 0:
        fc[:] = [.999843585, .999778523, .999686492, .999687280, .999686533,
                 .999686970, .999686877, .999686845, .999687169][:len(s)]
        moments[0] = .999993459
        moments[1] = 1.000006541
        moments[2] = 4.594821e-8
        moments[2, :2] = [1.144677e-8, 2.294723e-8]
        moments[3] = [2.015572870, 2.013634472, 2.011694206, 2.009752067, 2.007808049,
                      2.005862147, 2.003914356, 2.001964669, 2.000013082][:len(s)]
        moments[4] = moments[3]**2
    elif not corrected and 1 in s:
        log = _TRACE_WARNING
        fc[s == 1] = 0
        moments[:, s == 1] = 0
    radii = dict(zip(_MOMENTS[:3], moments[:3]))
    eq = SimpleNamespace(psi_convention=convention, calc_sauter_fc=lambda **kw: (psi, fc, radii, moments[3:]))
    return {"version": "26.9", "convention": convention, "grid": grid, "log": log,
            "state": {"axis": [.999993458934, 0], "bounds": [0, .031240423499]},
            "sample": sample(eq, grid)}


@pytest.mark.parametrize("grid,convention", [("axis", 0), ("both", 0), ("lcfs", 0), ("lcfs", 1), ("both", 1)])
def test_sauter_signature(grid, convention):
    marks = []
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: False),
                              node=SimpleNamespace(add_marker=marks.append))
    with pytest.raises(_SauterTraceFailure):
        test_native_sauter_fraction(_sauter_example, convention, grid, request)
    # A clean correction must keep the strict mark and reach the original assertions.
    test_native_sauter_fraction(lambda c, g: _sauter_example(c, g, corrected=True), convention, grid, request)
    assert len(marks) == 2
    for mark in marks:
        assert mark.name == "xfail" and mark.kwargs["strict"] and mark.kwargs["raises"] is _SauterTraceFailure


@pytest.mark.parametrize("grid,damage", [
    ("axis", "version"), ("axis", "warning"), ("axis", "control"), ("both", "mask"),
    ("lcfs", "warning"), ("lcfs", "interior"), ("lcfs", "zero"), ("lcfs", "error"),
    ("lcfs", "reference"), ("lcfs", "nonfinite"), ("lcfs", "mismatch"),
    *(("both", key) for key in ("fc", *_MOMENTS)),
])
def test_sauter_near_miss_is_not_marked(grid, damage):
    native = cache(_sauter_example)
    report, control = native(0, grid), native(0, "padded")
    record = report["sample"]
    if damage == "version":
        report["version"] = "26.9.dev1"
    elif damage == "warning":
        report["log"] += "\n" + _TRACE_WARNING
    elif damage == "control":
        control["sample"]["raw"]["fc"][2] += .01
    elif damage == "mask":
        record["fc_failed"][2] = False
    elif damage == "zero":
        record["zero"]["B"][-1] = False
    elif damage == "error":
        record["error"] = "trace failed"
    elif damage == "interior":
        record["raw"]["fc"][2] += 1e-4  # passes continuum, fails same-mesh
    elif damage == "reference":
        record["reference"][-1] += 1e-5
    elif damage == "nonfinite":
        record["raw"]["B"][3] = None
    elif damage == "mismatch":
        record["mismatch"][1] = True
    else:
        record["raw"][damage][3] *= .99999

    marks = []
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: False),
                              node=SimpleNamespace(add_marker=marks.append))
    with pytest.raises(AssertionError):
        test_native_sauter_fraction(native, 0, grid, request)
    assert not marks
