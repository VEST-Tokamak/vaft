"""#2685 WP3. Set VAFT_RUN_OFT_SAUTER=1 for strict native fraction checks.

Run test/tokamaker_sauter_probe.py directly for the full JSON and OFT logs.
The comparison is specific to this regular, limited synthetic equilibrium.
On this fixture, the strict native checks failed with OFT 26.9 on the
"axis" grid for convention 0 and on the "lcfs" and "both" (both endpoints)
grids for conventions 0 and 1. Keep these failures visible as strict failures.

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
from tokamaker_sauter_probe import grids, probe, reference, sample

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
        state = report["state"]
        assert not state["diverted"] and not state["vacuum"]
        assert state["max_flux_error"] < 2e-5
        return report

    return run


@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("grid", ["padded", "interior", "axis", "lcfs", "both"])
def test_native_sauter_fraction(native, convention, grid):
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
    # Reversing trace order changed padded fc by up to 1.89e-5 on 26.9.
    # Same-mesh comparisons should be tighter than the continuum check.
    np.testing.assert_allclose(actual, baseline, rtol=0, atol=5e-5, equal_nan=False, err_msg=message)
    assert not failures and not warnings, message
