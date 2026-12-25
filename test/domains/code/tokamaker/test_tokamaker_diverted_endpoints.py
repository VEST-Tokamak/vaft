"""#2685 WP3 diverted surfaces only. Enable OFT 26.9 with VAFT_RUN_OFT_DIVERTED=1.

OFT 26.9 must be importable with python -I for the isolated native tests.
The axis-first tests deliberately characterize this release's incorrect
interior results. Reversing native input puts the axis first in convention 1
and last in convention 0.
No endpoint value is a reference, including a finite q at the separatrix.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tokamaker_diverted_probe as probe


def _expected_s(convention, case):
    grid = np.arange(9) / 8
    expected = {
        "axis": grid[:-1],
        "axis_reversed": grid[:-1][::-1],
        "lcfs": grid[1:],
        "both": grid,
    }.get(case, grid[1:-1])
    return expected[::-1] if convention else expected


@pytest.mark.parametrize(
    "convention, case", [(1, "both"), (0, "axis_reversed"), (1, "axis_reversed")]
)
def test_raw_endpoints_and_interior_damage_stay_in_call_order(convention, case):
    s = _expected_s(convention, case)
    refs = {x: dict.fromkeys(probe.FIELDS, 2 + x) for x in probe.INTERIOR}
    values = {key: 2 + s for key in probe.FIELDS}
    q = values.pop("q")
    q[2] = q[1]  # finite but from the wrong contour
    values["<R>"][4] = np.inf
    values["dV/dPsi"][6] = 0.0
    eq = SimpleNamespace(
        psi_convention=convention, get_q=lambda **kw: (kw["psi"], q, values, 1.0, [], [])
    )
    record = probe.sample(eq, case, refs)
    json.dumps(record, allow_nan=False)
    assert record["requested"] == record["returned"] == (1 - s if convention else s).tolist()
    assert record["s"] == s.tolist()
    assert record["q"] == q.tolist()
    assert record["endpoint"] == np.isin(s, [0, 1]).tolist()
    assert record["<R>"][4] is None
    assert np.flatnonzero(record["nonfinite"]).tolist() == [4]
    assert np.flatnonzero(record["zero"]["dV/dPsi"]).tolist() == [6]
    assert np.flatnonzero(record["field_failed"]["q"]).tolist() == [2]
    failed = np.isin(s, [0, 1])
    failed[[2, 4, 6]] = True
    assert record["failed"] == failed.tolist()


def test_changed_coordinates_and_call_errors_are_preserved():
    def reversed_grid(psi_pad, npsi, compute_geo):
        assert compute_geo
        grid = np.linspace(1 - psi_pad, psi_pad, npsi)
        return grid, grid, dict.fromkeys(probe.FIELDS[1:], grid), 1.0, [], []

    eq = SimpleNamespace(psi_convention=0, get_q=reversed_grid)
    refs = {s: dict.fromkeys(probe.FIELDS, s) for s in probe.INTERIOR}
    record = probe.sample(eq, "padded", refs)
    assert record["returned"] == record["requested"][::-1]
    assert record["failed"] == (probe.INTERIOR != 0.5).tolist()
    assert not any(map(any, record["field_failed"].values()))

    def failed(psi, compute_geo):
        raise ValueError("native tracing failed")

    eq.get_q = failed
    record = probe.sample(eq, "lcfs", refs)
    assert record["requested"] == (np.arange(1, 9) / 8).tolist()
    assert record["returned"] is None and "native tracing failed" in record["error"]


@pytest.mark.parametrize("fault", ["limited", "vacuum", "missing", "axis", "wall", "flat", "nan"])
def test_unqualified_solutions_rejected_before_tracing(fault):
    axis = np.array([1.0, 0.0])
    active = {"axis": axis, "wall": np.array([1.0, -0.54])}.get(fault, np.array([1.0, -0.38]))
    points = None if fault == "missing" else active[None, :]
    eq = SimpleNamespace(
        free_boundary=True,
        Vacuum=fault == "vacuum",
        diverted=fault != "limited",
        get_xpoints=lambda: (points, True),
        o_point=axis,
        lim_point=active,
        psi_bounds=[0.03, 0.03 if fault == "flat" else 0.045],
        get_psi=lambda normalized: np.array([0.0, np.nan if fault == "nan" else 0.05]),
        get_globals=lambda: (100_000.0,),
    )
    wall = np.array([[0.68, 0.0], [1.0, -0.54], [1.32, 0.0], [1.0, 0.54], [0.68, 0.0]])
    with pytest.raises(ValueError):
        probe._qualify(eq, 75, wall)


def test_exit_zero_without_success_sentinel_fails(monkeypatch):
    def stopped(command, cwd, **kwargs):
        assert "-I" in command and kwargs["timeout"] > 0
        Path(cwd, "report.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(probe.subprocess, "run", stopped)
    with pytest.raises(RuntimeError, match="incomplete, exit 0"):
        probe.probe(0, "lcfs")


native = pytest.mark.skipif(
    os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1",
    reason="Set VAFT_RUN_OFT_DIVERTED=1 for native OFT 26.9",
)


def _checked_call(convention, case):
    report = probe.probe(convention, case)
    assert report["version"] == "26.9" and report["convention"] == convention
    state = report["state"]
    assert state["free_boundary"] and state["diverted"] and not state["vacuum"]
    assert state["clearance"] > 0.05 and state["bounds"][1] > state["bounds"][0]
    np.testing.assert_allclose(state["active_x"], state["lim_point"], atol=1e-6, rtol=0)
    record = report["get_q"]
    assert "error" not in record, report
    np.testing.assert_array_equal(record["returned"], record["requested"])
    s = np.asarray(record["s"])
    np.testing.assert_array_equal(s, _expected_s(convention, case))
    np.testing.assert_array_equal(record["endpoint"], (s == 0) | (s == 1))
    assert np.all(np.asarray(record["failed"])[record["endpoint"]])
    return report


def _interior(record):
    # Compare at matching physical coordinates without filtering bad samples.
    s = np.asarray(record["s"])
    indices = [np.flatnonzero(s == x).item() for x in probe.INTERIOR]
    return np.array([record[key] for key in probe.FIELDS], float)[:, indices]


@pytest.fixture(scope="module")
def padded():
    controls = [_checked_call(c, "padded") for c in (0, 1)]
    for report in controls:
        assert not any(report["get_q"]["failed"]), report
    return controls


@native
@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
def test_native_interior_and_padded_geometry(padded, convention):
    explicit = _checked_call(convention, "interior")
    control = padded[convention]
    for report in (explicit, control):
        record = report["get_q"]
        assert not any(record["failed"]), record
        for key in ("bounds", "axis", "active_x"):
            np.testing.assert_allclose(report["state"][key], padded[0]["state"][key], atol=1e-7, rtol=0)
        # With projection skipped, 26.9 returns geometry for the first
        # requested surface, which changes with the convention.
        first = next(row for row in report["contours"] if row["s"] == record["s"][0])
        geometry = record["geometry"]
        assert geometry["length"] == pytest.approx(first["length"], rel=0.002)
        r = np.asarray(geometry["rbounds"])
        z = np.asarray(geometry["zbounds"])
        assert np.isfinite([r, z]).all()
        np.testing.assert_allclose(np.r_[r[:, 0], z[:, 1]], first["extrema"], atol=5e-5, rtol=0)

    # Identical requests for each convention. Reversing the tracing order
    # changes the outermost q by about 7.4e-6 relative on this mesh.
    np.testing.assert_allclose(
        _interior(explicit["get_q"]), _interior(control["get_q"]), rtol=1e-10, atol=0, equal_nan=False
    )
    for key in ("length", "rbounds", "zbounds"):
        np.testing.assert_allclose(
            explicit["get_q"]["geometry"][key], control["get_q"]["geometry"][key], atol=1e-9, rtol=0
        )
    np.testing.assert_allclose(
        _interior(explicit["get_q"]), _interior(padded[0]["get_q"]), rtol=3e-5, atol=0, equal_nan=False
    )


@native
@pytest.mark.slow
@pytest.mark.parametrize(
    "convention, case", [(0, "lcfs"), (1, "lcfs"), (1, "axis"), (1, "both"), (0, "axis_reversed")]
)
def test_native_interior_with_raw_endpoints(padded, convention, case):
    record = _checked_call(convention, case)["get_q"]
    assert record["failed"] == record["endpoint"], record
    np.testing.assert_allclose(
        _interior(record), _interior(padded[convention]["get_q"]), rtol=3e-5, atol=0, equal_nan=False
    )


@native
@pytest.mark.slow
@pytest.mark.parametrize("convention, case", [(0, "axis"), (0, "both"), (1, "axis_reversed")])
def test_native_reproduces_axis_first_interior_corruption(padded, convention, case):
    """Characterize the 26.9 failure explicitly so a changed signature is visible."""
    record = _checked_call(convention, case)["get_q"]
    actual = _interior(record)
    reference = _interior(padded[convention]["get_q"])
    assert np.isfinite(actual).all() and (actual != 0).all()
    assert all(record["failed"])
    assert all(record["field_failed"]["q"][1:8])
    assert all(record["field_failed"]["dV/dPsi"][1:8])
    assert np.all(np.abs(actual[0] / reference[0] - 1) > 0.05)
    # The geometry freezes near the axis throughout the interior.
    np.testing.assert_allclose(actual[1:], np.repeat(actual[1:, :1], 7, axis=1), rtol=1e-6)
