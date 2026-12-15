"""#2685 WP3. Set VAFT_RUN_OFT_SURFACE=1 for strict native checks.

Run test/tokamaker_surface_probe.py directly for raw samples, masks and OFT
warnings. On 26.9 an axis-first trace can spoil even finite interior samples.
"""

import json
import os
import subprocess
import sys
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
    reports = [probe(0), probe(1)]
    for convention, report in enumerate(reports):
        assert report["convention"] == convention
        state = report["state"]
        assert not state["diverted"] and not state["vacuum"]
        np.testing.assert_allclose(state["axis"], [1., 0.], atol=2e-5)
        np.testing.assert_allclose(state["bounds"], [0., 1 / 32], atol=2e-5)
        assert state["max_flux_error"] < 2e-5
    return reports


@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
def test_native_source_profiles(native, convention):
    report = native[convention]
    edge, axis = report["state"]["bounds"]
    reference = _interior(native[0]["get_profiles"]["padded"], SOURCE)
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


@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("grid", ["padded", "interior", "axis", "lcfs", "both"])
def test_native_surface_integrals(native, convention, grid):
    record = native[convention]["get_q"][grid]
    actual = _interior(record, SURFACE)
    # Compare padded runs across conventions, all others to their own control.
    control = native[0 if grid == "padded" else convention]["get_q"]["padded"]
    reference = _interior(control, SURFACE)
    failures = [(record["s"][i], record["q"][i]) for i in np.flatnonzero(record["failed"])]
    indices = {key: np.flatnonzero(mask).tolist() for key, mask in record["field_failed"].items()}
    message = (f'get_q failed (s, q) = {failures}, zero fields = {list(record["zero"])}\n'
               f'failed indices by field = {indices}\n'
               f'max finite relative errors = {record["max_relative_error"]}')
    # Same mesh, different trace order. This is tighter than the independent
    # continuum check in sample(), which also covers the requested endpoints.
    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=0, equal_nan=False, err_msg=message)
    assert not failures, message
