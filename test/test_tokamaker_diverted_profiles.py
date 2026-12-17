"""#2685 WP3. GS source functions on the 22 mm diverted fixture."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import tokamaker_diverted_probe as probe

FIELDS = ("F", "Fprime", "F*Fprime", "P", "Pprime")
FULL = np.arange(9) / 8
GRIDS = {"interior": FULL[1:-1], "padded": FULL[1:-1], "both": FULL}


def test_profiles_require_opt_in_before_launch_or_import(monkeypatch):
    monkeypatch.delenv("VAFT_RUN_OFT_DIVERTED", raising=False)
    for run in (probe.probe, probe._native):
        with pytest.raises(RuntimeError, match="VAFT_RUN_OFT_DIVERTED=1"):
            run(0, "profiles")


def _fake(convention, damage=None):
    calls = []

    def get_profiles(psi=None, **kwargs):
        if psi is None:
            calls.append(kwargs)
            psi = np.linspace(0.125, 0.875, 7)
        else:
            calls.append({"psi": psi.tolist(), **kwargs})
        t = psi if convention else 1 - psi
        f = np.sqrt(1 - 0.75 * t**2)
        result = [psi, f, -t / f, 3 * t**2, 8 * t]
        return damage(*result) if damage else result

    return SimpleNamespace(
        psi_convention=convention,
        psi_bounds=(-0.25, 0.5),
        ffp_scale=-2.0,
        p_scale=3.2e-6 * np.pi,
        get_profiles=get_profiles,
        calls=calls,
    )


def _check_grids(data, convention):
    for name, grid in GRIDS.items():
        row = data[name]
        assert row["qualified"] and "error" not in row
        assert not any(row["failed"]) and not any(row["nonfinite"])
        assert not any(row["coordinate_mismatch"])
        assert row["requested"] == row["returned"] == grid.tolist()
        assert row["s"] == (grid[::-1] if convention else grid).tolist()
        for key in FIELDS:
            assert row["field_failed"][key] == [False] * len(grid)
            expected = np.array(row["reference"][key])
            values = np.array(row[key])
            np.testing.assert_allclose(values, expected, rtol=1e-12, atol=0, equal_nan=False)
            errors = row["relative_error"][key]
            np.testing.assert_array_equal([e is None for e in errors], expected == 0)
            assert all(abs(e) < 1e-12 for e in errors if e is not None)
    for key in FIELDS:
        assert data["interior"][key] == data["padded"][key] == data["both"][key][1:-1]
    edge = 0 if convention else -1
    assert [data["both"][k][edge] for k in FIELDS] == [1, 0, 0, 0, 0]


@pytest.mark.parametrize("convention", [0, 1])
def test_linear_sources_and_exact_edge_zeros(convention):
    eq = _fake(convention)
    data = probe.sample_profiles(eq)
    assert eq.calls == [
        {"psi": FULL[1:-1].tolist()},
        {"psi_pad": 0.125, "npsi": 7},
        {"psi": FULL.tolist()},
    ]
    json.dumps(data, allow_nan=False)
    _check_grids(data, convention)
    axis = -1 if convention else 0
    assert [data["both"][k][axis] for k in FIELDS] == [0.5, -2, -1, 3, 8]
    # A self-consistent set of samples cannot override the solved amplitudes.
    eq.ffp_scale /= 2
    eq.p_scale *= 2
    row = probe.sample_profiles(eq)["interior"]
    assert all(all(row["field_failed"][k]) for k in FIELDS)


def test_native_order_and_individual_failures_survive_bad_samples():
    def damaged(psi, f, fp, p, pp):
        psi[0] = np.nan
        psi[1] = 1.1
        psi[2] = psi[3]
        fp[3] *= f[3]  # F F' substituted for F'
        p[4] = np.inf
        pp[5] = -pp[5]
        f[6] = 0
        p[-1] = 1e-20  # even a tiny nonzero edge pressure must fail
        return psi, f, fp, p, pp

    row = probe.sample_profiles(_fake(0, damaged))["both"]
    json.dumps(row, allow_nan=False)
    assert not row["qualified"] and row["requested"] == FULL.tolist()
    assert row["returned"] == row["s"] == [None, 1.1, 0.375, *FULL[3:]]
    assert row["P"][4] is None and row["P"][-1] == 1e-20
    assert row["F"][6] == 0 and row["F*Fprime"][6] == 0
    assert np.flatnonzero(row["coordinate_mismatch"]).tolist() == [0, 1, 2]
    assert np.flatnonzero(row["nonfinite"]).tolist() == [0, 4]
    assert np.flatnonzero(row["field_nonfinite"]["returned"]).tolist() == [0]
    assert np.flatnonzero(row["field_nonfinite"]["P"]).tolist() == [4]
    assert np.flatnonzero(row["failed"]).tolist() == [0, 1, 2, 3, 4, 5, 6, 8]
    for key, extra in zip(FIELDS, ([6], [3], [3, 6], [4, 8], [5])):
        assert np.flatnonzero(row["field_failed"][key]).tolist() == [0, 1, 2, *extra]


def test_coordinate_failure_is_separate_from_relative_tolerance_at_actual_psi():
    def changed(psi, f, fp, p, pp):
        for values in (psi, f, fp, p, pp):
            values[0] = values[1]
        p[1:4] *= 1 + np.array([0.5, -2, 2]) * 1e-12
        return psi, f, fp, p, pp

    row = probe.sample_profiles(_fake(1, changed))["interior"]
    assert row["s"][0] == 0.75 and row["P"][0] == row["reference"]["P"][0]
    assert np.flatnonzero(row["coordinate_mismatch"]).tolist() == [0]
    assert np.flatnonzero(row["field_failed"]["P"]).tolist() == [2, 3]
    assert np.flatnonzero(row["failed"]).tolist() == [0, 2, 3]


def test_malformed_results_keep_surviving_vectors_without_broadcasting():
    def truncated(psi, f, fp, p, pp):
        return psi, f[:1], fp, p[:, None]

    row = probe.sample_profiles(_fake(1, truncated))["interior"]
    json.dumps(row, allow_nan=False)
    assert row["error"] and not row["qualified"] and all(row["failed"])
    assert len(row["F"]) == 1 and np.shape(row["P"]) == (7, 1)
    assert row["Pprime"] is None and len(row["Fprime"]) == 7
    for key in FIELDS:
        assert row["field_failed"][key] == [key != "Fprime"] * 7


def test_short_grid_and_native_error_do_not_fall_back_to_requested_grid():
    def broken(psi, f, fp, p, pp):
        if len(psi) == 7:
            raise ValueError("failed call")
        return psi[:1], f, fp, p, pp

    data = probe.sample_profiles(_fake(1, broken))
    json.dumps(data, allow_nan=False)
    assert data["both"]["returned"] == [0] and data["both"]["s"] == [1]
    assert "failed call" in data["padded"]["error"] and data["padded"]["returned"] is None
    for name, grid in GRIDS.items():
        row = data[name]
        assert row["requested"] == grid.tolist()
        assert row["coordinate_mismatch"] == row["failed"] == [True] * len(grid)
        assert all(all(row["field_failed"][k]) for k in FIELDS)


@pytest.mark.skipif(
    os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1", reason="Opt in to native OFT 26.9"
)
@pytest.mark.slow
def test_native_26_9_profiles_cli():
    output = subprocess.check_output([sys.executable, "-B", probe.__file__, "--profiles"])
    reports = json.loads(output)
    assert [r["convention"] for r in reports] == [0, 1]
    for report in reports:
        c = report["convention"]
        assert report["case"] == "profiles" and report["version"] == "26.9"
        assert "contours" not in report and "get_q" not in report
        state = report["state"]
        assert state["diverted"] and state["free_boundary"] and not state["vacuum"]
        data = report["get_profiles"]
        _check_grids(data, c)
        peak = max(
            abs(e)
            for name in GRIDS
            for errors in data[name]["relative_error"].values()
            for e in errors if e is not None
        )
        print(f"Convention {c}, maximum relative error {peak:.3g}")
        edge, core = state["bounds"]
        assert data["flux_span"] == core - edge > 0
        row = data["both"]
        t = FULL if c else FULL[::-1]
        f, fp, ffp, p, pp = (np.asarray(row[k]) for k in FIELDS)
        np.testing.assert_array_equal(f * fp, ffp)
        np.testing.assert_allclose(2 * ffp, data["ffp_scale"] * t, rtol=1e-12, atol=0)
        np.testing.assert_allclose(pp * (4e-7 * np.pi), data["p_scale"] * t, rtol=1e-12, atol=0)
        assert np.all(p[t > 0] > 0) and np.all(ffp[t > 0] != 0)
    for key in FIELDS:
        first, second = (r["get_profiles"]["both"][key] for r in reports)
        np.testing.assert_allclose(first, second[::-1], rtol=1e-7, atol=0)
