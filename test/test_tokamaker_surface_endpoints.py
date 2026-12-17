"""#2685 WP3. Set VAFT_RUN_OFT_SURFACE=1 for strict native checks.

Run test/tokamaker_surface_probe.py directly for raw samples, masks and OFT
warnings. On 26.9 an axis-first trace can spoil even finite interior samples.
Use --runxfail for the original assertions.
"""

import json
import os
import subprocess
import sys
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from tokamaker_surface_probe import probe, sample, surface_limits

SOURCE = ("F", "Fprime", "P", "Pprime")
SURFACE = ("q", "<R>", "<1/R>", "<1/R^2>", "dV/dPsi")
INTERIOR = np.arange(1, 8) / 8


def _interior(record, fields):
    """Match by returned physical coordinate, without dropping failed points."""
    assert "error" not in record, record
    np.testing.assert_array_equal(record["returned"], record["requested"])
    s = np.asarray(record["s"], float)
    indices = np.argsort(s)
    indices = indices[(s[indices] > 0) & (s[indices] < 1)]
    np.testing.assert_array_equal(s[indices], INTERIOR)
    return np.array([record[key] for key in fields], float)[:, indices]


def test_interior_q_reference_by_poloidal_line_integral():
    # Evaluate F/(2 pi) integral dl/(R |grad psi|) on regular contours.
    # This uses neither the surface-average identity nor an axis trace.
    theta = np.arange(256) * (2 * np.pi / 256)
    rho = np.sqrt(INTERIOR[:, None]) / 4
    r = np.sqrt(1 + 2 * rho * np.cos(theta))
    z = rho * np.sin(theta)
    dl_dtheta = np.hypot(-z / r, rho * np.cos(theta))
    grad = np.hypot(r * (r**2 - 1) / 2, z)
    psi = 1 / 32 - (r**2 - 1)**2 / 8 - z**2 / 2
    q = (np.sqrt(4 + 2 * psi) * dl_dtheta / (r * grad)).mean(axis=1)
    np.testing.assert_allclose(surface_limits(INTERIOR)["q"], q, rtol=1e-13)


def test_matching_uses_returned_flux_and_separates_source_from_trace_failures():
    # Synthetic test doubles, in LCFS-to-axis order. Damage just the surface
    # integrals, including a finite, nonzero repetition of an adjacent value.
    grid = np.arange(9) / 8
    s = 1 - grid
    flux = (1 - s) / 32
    f = np.sqrt(4 + 2 * flux)
    mu0 = 4e-7 * np.pi
    moments = surface_limits(s)
    q = moments.pop("q")
    q[0] = 0
    q[2] = q[1]
    moments["<R>"][6] = np.nan
    eq = SimpleNamespace(
        psi_convention=1,
        get_profiles=lambda psi: (psi, f, 1 / f, flux / mu0, np.ones(9) / mu0),
        get_q=lambda psi: (psi, q, moments, None, None, None),
    )
    source = sample(eq, "get_profiles", grid)
    trace = sample(eq, "get_q", grid)
    assert not any(source["failed"])
    assert source["zero"]["P"] == (grid == 0).tolist()
    assert np.flatnonzero(trace["failed"]).tolist() == [0, 2, 6]
    assert np.flatnonzero(trace["nonfinite"]).tolist() == [6]
    assert trace["field_failed"]["q"] == np.isin(grid, [0, .25]).tolist()
    assert trace["field_failed"]["<R>"] == (grid == .75).tolist()
    assert trace["max_relative_error"]["q"] == 1.
    assert trace["max_relative_error"]["<R>"] == 0.
    json.dumps(trace, allow_nan=False)
    np.testing.assert_array_equal(_interior(source, SOURCE)[2], (1 - INTERIOR) / 32 / mu0)
    actual = _interior(trace, SURFACE)
    assert np.isnan(actual[1, 1])
    assert actual[0, 5] == actual[0, 6]


@pytest.mark.parametrize("field", SURFACE)
def test_surface_error_is_attributed_only_to_damaged_field(field):
    values = surface_limits(INTERIOR)
    values[field][[1, 4]] *= [1.125, .75]
    q = values.pop("q")
    eq = SimpleNamespace(psi_convention=0, get_q=lambda psi: (psi, q, values))
    trace = sample(eq, "get_q", INTERIOR)
    assert trace["field_failed"] == {
        key: [(key == field and i in (1, 4)) for i in range(7)] for key in SURFACE
    }
    assert trace["failed"] == trace["field_failed"][field]
    assert trace["max_relative_error"] == pytest.approx(
        {key: .25 if key == field else 0. for key in SURFACE}
    )


def test_surface_error_without_finite_samples_is_json_null():
    values = surface_limits(INTERIOR)
    values["dV/dPsi"][:] = np.inf
    q = values.pop("q")
    eq = SimpleNamespace(psi_convention=0, get_q=lambda psi: (psi, q, values))
    trace = json.loads(json.dumps(sample(eq, "get_q", INTERIOR), allow_nan=False))
    assert all(trace["field_failed"]["dV/dPsi"])
    assert all(trace["nonfinite"]) and all(trace["failed"])
    assert trace["max_relative_error"]["dV/dPsi"] is None


def test_changed_coordinates_and_failed_calls_are_not_replaced_by_requests():
    def failed(psi):
        raise ValueError("trace failed")

    eq = SimpleNamespace(psi_convention=0, get_q=failed)
    trace = sample(eq, "get_q", INTERIOR)
    assert trace["returned"] is None and "trace failed" in trace["error"]
    eq.get_profiles = lambda psi: (psi[::-1], *[np.ones_like(psi)] * 4)
    source = sample(eq, "get_profiles", INTERIOR)
    assert source["returned"] == INTERIOR[::-1].tolist()
    assert source["failed"] == (INTERIOR != INTERIOR[::-1]).tolist()
    with pytest.raises(AssertionError):
        _interior(source, SOURCE)
    values = surface_limits(INTERIOR[::-1])
    q = values.pop("q")
    eq.get_q = lambda psi: (psi[::-1], q, values)
    trace = sample(eq, "get_q", INTERIOR)
    assert trace["failed"] == source["failed"]
    assert not any(map(any, trace["field_failed"].values()))


@pytest.fixture(scope="module")
def native():
    if os.environ.get("VAFT_RUN_OFT_SURFACE") != "1":
        pytest.skip("set VAFT_RUN_OFT_SURFACE=1 for the native endpoint probe")
    # Only absence in the probe interpreter is optional. Let discovery
    # errors propagate and let the probe import any installed build.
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
        np.testing.assert_allclose(state["axis"], [1., 0.], atol=2e-5)
        np.testing.assert_allclose(state["bounds"], [0., 1 / 32], atol=2e-5)
        assert state["max_flux_error"] < 2e-5
        return report

    return run


@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
def test_native_source_profiles(native, convention):
    report = native(convention, "padded")
    edge, axis = report["state"]["bounds"]
    reference = _interior(native(0, "padded")["get_profiles"]["padded"], SOURCE)
    for record in report["get_profiles"].values():
        np.testing.assert_allclose(_interior(record, SOURCE), reference, rtol=1e-12, atol=0)
        assert not any(record["failed"]), record
        s = np.array(record["s"])
        flux = (1 - s) * (axis - edge)
        f, fp, p, pp = (np.array(record[key]) for key in SOURCE)
        np.testing.assert_allclose(f**2, 4 + 2 * flux, rtol=1e-12)
        np.testing.assert_allclose(4e-7 * np.pi * p, flux, rtol=1e-12)
        # The source is discontinuous at the edge. Only the plasma side
        # fixes these derivatives. The probe records the exact edge values.
        np.testing.assert_allclose((f * fp)[s < 1], 1., rtol=1e-12)
        np.testing.assert_allclose(4e-7 * np.pi * pp[s < 1], 1., rtol=1e-12)


class _SurfaceTraceFailure(AssertionError):
    """Only the independently identified #2685 trace can raise this."""


_TRACE_WARNING = "WARNING: gs_get_qprof: Trace did not complete at psi = 1.0000"


def _check_surface(report, convention, grid):
    """Check the full raw record, including points outside the interior comparison."""
    assert "error" not in report
    assert (report["version"], report["convention"], report["grid"]) == ("26.9", convention, grid)
    record = report["get_q"][grid]
    assert "error" not in record, record
    s = np.arange(9) / 8
    if grid not in ("axis", "both"):
        s = s[s != 0]
    if grid not in ("lcfs", "both"):
        s = s[s != 1]
    if convention:
        s = s[::-1]
    psi = 1 - s if convention else s
    np.testing.assert_array_equal(record["requested"], psi)
    np.testing.assert_array_equal(record["returned"], psi)
    np.testing.assert_array_equal(record["s"], s)

    failed = any(record["failed"])
    axis_first = failed and s[0] == 0
    skipped = (s == 1) & failed & (not axis_first)
    warnings = [" ".join(line.split()) for line in report["log"].splitlines()
                if line.strip() != "Warning: Could not detect number of physical cores"
                and any(word in line.lower() for word in ("warn", "trace", "error", "exception", "fatal"))]
    assert warnings == ([_TRACE_WARNING] if skipped.any() else [])
    assert record["nonfinite"] == [False] * len(s)
    assert record["zero"] == ({key: skipped.tolist() for key in SURFACE} if skipped.any() else {})
    assert record["field_failed"].keys() == record["max_relative_error"].keys() == set(SURFACE)
    assert record["failed"] == ((s > 0) if axis_first else skipped).tolist()
    for key, expected in surface_limits(s).items():
        data = np.asarray(record[key], float)
        assert data.shape == s.shape and np.isfinite(data).all()
        mask = (s > 0) if axis_first and key != "dV/dPsi" else skipped
        assert record["field_failed"][key] == mask.tolist()
        np.testing.assert_array_equal(~np.isclose(data, expected, rtol=1e-4, atol=0), mask)
        np.testing.assert_array_equal(data == 0, skipped)
        assert record["max_relative_error"][key] == np.max(np.abs((data - expected) / expected))

    if axis_first:
        # The trace stays at the axis. F still follows the requested flux,
        # and q = -F <1/R^2> (dV/dPsi)/(4 pi^2) at every position.
        radius = report["state"]["axis"][0]
        edge, axis = report["state"]["bounds"]
        f = np.sqrt(4 + 2 * (axis - edge) * (1 - s))
        dv = np.array([-39.478390515, -39.478388290] + [-39.478388199] * (len(s) - 2))
        for key, value in zip(SURFACE, (-f * dv / (4 * np.pi**2 * radius**2),
                                        radius, 1 / radius, 1 / radius**2, dv)):
            np.testing.assert_allclose(record[key], value, rtol=1e-9, atol=0, err_msg=key)
    return failed


@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("grid", ["padded", "interior", "axis", "lcfs", "both"])
def test_native_surface_integrals(native, convention, grid, request):
    report = native(convention, grid)
    record = report["get_q"][grid]
    actual = _interior(record, SURFACE)
    # Compare padded runs across conventions, all others to their own control.
    control = native(0 if grid == "padded" else convention, "padded")
    reference = _interior(control["get_q"]["padded"], SURFACE)
    failures = [(record["s"][i], record["q"][i]) for i in np.flatnonzero(record["failed"])]
    indices = {key: np.flatnonzero(mask).tolist() for key, mask in record["field_failed"].items()}
    message = (f'get_q failed (s, q) = {failures}, zero fields = {list(record["zero"])}\n'
               f'failed indices by field = {indices}\n'
               f'max finite relative errors = {record["max_relative_error"]}')
    if report["version"] == "26.9" and not request.config.getoption("runxfail"):
        reproduced = _check_surface(report, convention, grid)
        if (grid, convention) in {("axis", 0), ("lcfs", 0), ("lcfs", 1), ("both", 0), ("both", 1)}:
            for c in (0, 1):
                padded = native(c, "padded")
                _check_surface(padded, c, "padded")
                np.testing.assert_allclose(_interior(padded["get_q"]["padded"], SURFACE),
                                           reference, rtol=1e-6, atol=0)
            if convention == 1 and grid == "both":
                axis = native(1, "axis")
                _check_surface(axis, 1, "axis")
                for key in SURFACE:
                    np.testing.assert_allclose(record[key][-1], axis["get_q"]["axis"][key][-1],
                                               rtol=1e-6, atol=0)
            # Only the first interior dV/dPsi survives the same-mesh check
            # on axis-first traces. LCFS skips must leave all interiors intact.
            mismatch = np.zeros_like(actual, dtype=bool)
            if reproduced and convention == 0 and grid != "lcfs":
                mismatch[:-1] = True
                mismatch[-1, 1:] = True
            np.testing.assert_array_equal(~np.isclose(actual, reference, rtol=1e-6, atol=0), mismatch)
            # Only this exception is expected. A clean run falls through to XPASS(strict).
            request.node.add_marker(pytest.mark.xfail(
                strict=True, raises=_SurfaceTraceFailure, reason=f"#2685 OFT 26.9 get_q {grid}-{convention}"))
            if reproduced:
                raise _SurfaceTraceFailure(message)
    # Same mesh, different trace order. This is tighter than the independent
    # continuum check in sample(), which also covers the requested endpoints.
    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=0, equal_nan=False, err_msg=message)
    assert not failures, message


def _surface_example(convention, grid, corrected=False):
    """Offline 26.9 observations on axis-first calls, analytic controls elsewhere."""
    psi = np.arange(9) / 8
    s = 1 - psi if convention else psi
    keep = ((s > 0) | (grid in ("axis", "both"))) & ((s < 1) | (grid in ("lcfs", "both")))
    s, psi = s[keep], psi[keep]
    values = surface_limits(s)
    values["dV/dPsi"] += 3.2e-4 * s  # small mesh error, as in the padded run
    log = ""
    if not corrected and s[0] == 0:
        values["q"] = np.array([2.015584671, 2.013646148, 2.011705866, 2.009763715, 2.007819686,
                                2.005873773, 2.003925971, 2.001976273, 2.000024675])[:len(s)]
        values["<R>"][:] = .999993459
        values["<1/R>"][:] = 1.000006541
        values["<1/R^2>"][:] = 1.000013082
        values["dV/dPsi"][:] = -39.478388199
        values["dV/dPsi"][:2] = [-39.478390515, -39.478388290]
    elif not corrected and 1 in s:
        log = _TRACE_WARNING
        for data in values.values():
            data[s == 1] = 0
    q = values.pop("q")
    eq = SimpleNamespace(psi_convention=convention, get_q=lambda psi: (psi, q, values))
    return {"version": "26.9", "convention": convention, "grid": grid, "log": log,
            "state": {"axis": [.999993458934, 0], "bounds": [0, .031240423499]},
            "get_q": {grid: sample(eq, "get_q", psi)}}


@pytest.mark.parametrize("grid,convention", [("axis", 0), ("both", 0), ("lcfs", 0), ("lcfs", 1), ("both", 1)])
def test_surface_signature(grid, convention):
    marks = []
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: False),
                              node=SimpleNamespace(add_marker=marks.append))
    with pytest.raises(_SurfaceTraceFailure):
        test_native_surface_integrals(_surface_example, convention, grid, request)
    # A clean correction must keep the strict mark and reach the original assertions.
    test_native_surface_integrals(lambda c, g: _surface_example(c, g, corrected=True), convention, grid, request)
    assert len(marks) == 2
    for mark in marks:
        assert mark.name == "xfail" and mark.kwargs["strict"] and mark.kwargs["raises"] is _SurfaceTraceFailure


@pytest.mark.parametrize("grid,damage", [
    ("axis", "version"), ("axis", "warning"), ("axis", "control"), ("both", "mask"),
    ("lcfs", "warning"), ("lcfs", "interior"), ("lcfs", "zero"), ("lcfs", "error"),
    *(("both", key) for key in SURFACE),
])
def test_surface_near_miss_is_not_marked(grid, damage):
    native = cache(_surface_example)
    report, control = native(0, grid), native(0, "padded")
    record = report["get_q"][grid]
    if damage == "version":
        report["version"] = "26.9.dev1"
    elif damage == "warning":
        report["log"] += "\n" + _TRACE_WARNING
    elif damage == "control":
        control["get_q"]["padded"]["q"][2] *= 1.01
    elif damage == "mask":
        record["field_failed"]["q"][2] = False
    elif damage == "zero":
        record["zero"]["q"][-1] = False
    elif damage == "error":
        record["error"] = "trace failed"
    elif damage == "interior":
        record["q"][2] *= 1.00001  # passes continuum, fails same-mesh
    else:
        record[damage][3] *= 1.00001

    marks = []
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda name: False),
                              node=SimpleNamespace(add_marker=marks.append))
    with pytest.raises(AssertionError):
        test_native_surface_integrals(native, 0, grid, request)
    assert not marks
