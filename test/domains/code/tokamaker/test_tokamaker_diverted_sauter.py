"""#2685 WP3. Diverted circulating fraction, LCFS traces and axis request order."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import tokamaker_diverted_probe as probe


def test_weighted_sauter_uses_field_maximum_and_both_averages():
    # Discrete quadrature with an off-centre peak and unequal weights.
    # Evaluate the original (unrationalized) kernel independently.
    field = np.array([1.0, 1.6, 1.2])
    weights = np.array([2.0, 1.0, 5.0])
    b = field / 1.6

    def k(x):
        return (1 - np.sqrt(1 - x) * (1 + x / 2)) / x**2

    upper = k(b @ weights / 8)
    lower = k(b) @ weights / 8
    expected = (b**2 @ weights / 8) * (3 * upper + lower) / 4
    assert probe._sauter_average(field, weights) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("fault", [None, "units", "sign", "zero_gradient", "nan_F", "inf_B", "zero_R"])
def test_physical_field_and_closed_polygon_weights(fault):
    path = np.array([[1.1, 0], [1, 0.2], [0.9, 0], [1, -0.1]])
    grad = np.array([[-0.1, 0], [0, -0.2], [0.1, 0], [0, 0.1]])
    f = np.ones(4)
    field = np.column_stack((-grad[:, 1], f, grad[:, 0])) / path[:, :1]
    dl = np.linalg.norm(path - np.roll(path, 1, axis=0), axis=1)
    if fault is None:
        ref = probe._sauter_surface(path, dl, [1, 0], grad, f, field)
        b = np.linalg.norm(field, axis=1)
        # Independently sum endpoint contributions segment by segment.
        density = np.array([11, 5, 9, 10])
        weights = np.zeros(4)
        for i, length in enumerate(dl):
            for j in (i - 1, i):
                weights[j] += length * density[j] / 2
        assert ref["Bmax"] == b.max()
        assert ref["fc"] == pytest.approx(probe._sauter_average(b, weights), abs=1e-15)
        r = path[:, 0]
        for key, values in {
            "B": b,
            "B2": b**2,
            "<R>": r,
            "<1/R>": 1 / r,
            "<a>": np.array([0.1, 0.2, 0.1, 0.1]),
        }.items():
            assert ref[key] == pytest.approx(values @ weights / weights.sum(), abs=1e-15)
        return
    if fault == "units":
        field *= 2 * np.pi
    elif fault == "sign":
        field[:, 2] *= -1
    elif fault == "zero_gradient":
        grad[0] = 0
        field[0, 2] = 0
    elif fault == "nan_F":
        f[2] = np.nan
    elif fault == "inf_B":
        field[1, 0] = np.inf
    else:
        path[0, 0] = 0
    with pytest.raises(ValueError, match="physical field"):
        probe._sauter_surface(path, dl, [1, 0], grad, f, field)


def test_projection_includes_closing_chord_and_restores_physical_flux():
    axis = np.array([1.0, 0.0])
    theta = np.arange(16) * np.pi / 8
    path = axis + 0.2 * np.column_stack((np.cos(theta), np.sin(theta)))
    psi = SimpleNamespace(eval=lambda p: 0.09 - ((p - axis) ** 2).sum(axis=1))
    grad = SimpleNamespace(eval=lambda p: -2 * (p - axis))
    points = probe._project_chords(path, 4, 0.05, psi, grad)
    # For circular flux surfaces the exact projection is radial.
    closed = np.vstack([path, path[0]])
    chords = np.vstack([np.linspace(p, q, 4, endpoint=False) for p, q in zip(path, closed[1:])])
    radial = chords - axis
    exact = axis + 0.2 * radial / np.linalg.norm(radial, axis=1)[:, None]
    np.testing.assert_allclose(points, exact, atol=1e-14, rtol=0)
    np.testing.assert_allclose(psi.eval(points), 0.05, atol=1e-14, rtol=0)


def test_actual_coordinates_and_failures_stay_in_native_order():
    refs = {x: dict.fromkeys(probe.SAUTER_RTOL, x) for x in probe.INTERIOR}

    def damaged(psi):
        # Mutate the input too. The requested grid must survive the call.
        psi[:2] = psi[1::-1]
        s = 1 - psi
        fc = s.copy()
        fc[2] = fc[3]  # plausible value from a different contour
        fc[3] = 0
        moments = np.stack([s, s])
        moments[1, 4] = np.inf
        psi[5] = 1  # no axis reference
        radii = dict.fromkeys(("<R>", "<1/R>", "<a>"), s)
        return psi, fc, radii, moments

    eq = SimpleNamespace(psi_convention=1, calc_sauter_fc=damaged)
    record = probe.sample_sauter(eq, "sauter_interior", refs)
    json.dumps(record, allow_nan=False)
    assert record["requested"] == (np.arange(1, 8) / 8).tolist()
    assert record["returned"] == [0.25, 0.125, 0.375, 0.5, 0.625, 1, 0.875]
    assert record["s"] == [0.75, 0.875, 0.625, 0.5, 0.375, 0, 0.125]
    assert record["fc"] == [0.75, 0.875, 0.5, 0, 0.375, 0.25, 0.125]
    assert record["relative_error"]["fc"][2] == pytest.approx(-0.2)
    assert record["relative_error"]["fc"][5] is None
    assert record["B2"][4] is None
    assert np.flatnonzero(record["coordinate_mismatch"]).tolist() == [0, 1, 5]
    assert np.flatnonzero(record["field_failed"]["fc"]).tolist() == [2, 3, 5]
    assert np.flatnonzero(record["field_failed"]["B2"]).tolist() == [4, 5]
    assert np.flatnonzero(record["nonfinite"]).tolist() == [4]
    assert record["failed"] == [True] * 6 + [False]


def _expected_psi(convention, case):
    if case == "sauter_both":
        return np.arange(9) / 8
    if case == "sauter_lcfs":
        return (np.arange(1, 9) - convention) / 8
    if case in probe.SAUTER_CASES:
        return np.arange(1, 8) / 8
    grid = (np.arange(8) + convention) / 8
    return grid[::-1] if case == "sauter_axis_reversed" else grid


@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("case", probe.SAUTER_AXIS_CASES + probe.SAUTER_LCFS_CASES)
def test_endpoint_masks_follow_returned_coordinates(convention, case):
    requested = _expected_psi(convention, case)
    returned = requested.copy()
    returned[[0, -1]] = returned[[-1, 0]]
    s = 1 - returned if convention else returned
    endpoint = (s == 0) | (s == 1)
    values = (1 + s) / 3
    # Even plausible matching endpoint references must be ignored.
    refs = {x: dict.fromkeys(probe.SAUTER_RTOL, (1 + x) / 3) for x in s}

    def native(psi):
        np.testing.assert_array_equal(psi, requested)
        psi[:] = returned
        radii = dict.fromkeys(("<R>", "<1/R>", "<a>"), values)
        return psi, values, radii, np.stack([values, values])

    eq = SimpleNamespace(psi_convention=convention, calc_sauter_fc=native)
    record = probe.sample_sauter(eq, case, refs)
    json.dumps(record, allow_nan=False)
    assert record["requested"] == requested.tolist()
    assert record["returned"] == returned.tolist() and record["s"] == s.tolist()
    assert record["endpoint"] == endpoint.tolist()
    assert record["coordinate_mismatch"] == (requested != returned).tolist()
    assert record["failed"] == ((requested != returned) | endpoint).tolist()
    assert not record["qualified"] and not any(record["nonfinite"])
    for key in probe.SAUTER_RTOL:
        assert record[key] == values.tolist()
        assert record["relative_error"][key] == [None if end else 0 for end in endpoint]
        assert record["field_failed"][key] == record["endpoint"]


def test_truncated_lcfs_call_keeps_raw_fields_and_full_failure_masks():
    def truncated(psi):
        return psi[:-1], np.r_[0.0, psi[1:]], {"<R>": psi[:2]}

    eq = SimpleNamespace(psi_convention=1, calc_sauter_fc=truncated)
    record = probe.sample_sauter(eq, "sauter_both", {})
    json.dumps(record, allow_nan=False)
    grid = np.arange(9) / 8
    assert record["requested"] == record["fc"] == grid.tolist()
    assert record["returned"] == grid[:-1].tolist()
    assert record["s"] == (1 - grid[:-1]).tolist()
    assert record["<R>"] == [0, 0.125] and record["B"] is record["B2"] is None
    assert record["error"] and not record["qualified"]
    assert record["endpoint"] == [True] + [False] * 7 + [True]
    assert record["failed"] == record["coordinate_mismatch"] == [True] * 9
    for key in probe.SAUTER_RTOL:
        assert record["field_failed"][key] == [True] * 9
        assert record["relative_error"][key] == [None] * 9


def test_padded_call_failure_preserves_request():
    def failed(psi_pad, npsi):
        assert (psi_pad, npsi) == (0.125, 7)
        raise ValueError("native trace failed")

    eq = SimpleNamespace(psi_convention=0, calc_sauter_fc=failed)
    record = probe.sample_sauter(eq, "sauter_padded", {})
    assert record["requested"] == probe.INTERIOR.tolist()
    assert record["returned"] is None and "native trace failed" in record["error"]
    assert record["failed"] == [True] * 7


def test_short_return_is_not_broadcast():
    def short(psi):
        return psi[:1], psi[:1], {}, np.ones((2, 1))

    eq = SimpleNamespace(psi_convention=0, calc_sauter_fc=short)
    record = probe.sample_sauter(eq, "sauter_interior", {})
    assert record["returned"] == record["s"] == record["fc"] == [0.125]
    assert "shape" in record["error"] and record["failed"] == [True] * 7
    assert record["coordinate_mismatch"] == [True] * 7
    for key in probe.SAUTER_RTOL:
        assert record["field_failed"][key] == [True] * 7
        assert record["relative_error"][key] == [None] * 7


@pytest.mark.parametrize(
    "fault, invalid",
    [
        ("missing_radius", {"<a>"}),
        ("missing_radii", {"<R>", "<1/R>", "<a>"}),
        ("column", {"<1/R>"}),
        ("short_fc", {"fc"}),
        ("one_row", {"B2"}),
        ("short_row", {"B2"}),
        ("flat", {"B", "B2"}),
        ("extra_row", {"B", "B2"}),
        ("missing_moments", {"B", "B2"}),
    ],
)
def test_incomplete_native_fields_preserve_raw_values_and_masks(fault, invalid):
    grid = probe.INTERIOR
    refs = {x: dict.fromkeys(probe.SAUTER_RTOL, x) for x in grid}
    radii = dict.fromkeys(("<R>", "<1/R>", "<a>"), grid)
    fc = grid
    moments = np.stack([grid, grid])
    if fault == "missing_radius":
        del radii["<a>"]
    elif fault == "missing_radii":
        radii = None
    elif fault == "column":
        radii["<1/R>"] = grid[:, None]
    elif fault == "short_fc":
        fc = grid[:1]
    elif fault == "one_row":
        moments = moments[:1]
    elif fault == "short_row":
        moments = [grid, grid[:-1]]
    elif fault == "flat":
        moments = grid
    elif fault == "extra_row":
        moments = np.stack([grid] * 3)
    else:
        moments = None

    eq = SimpleNamespace(psi_convention=0, calc_sauter_fc=lambda psi: (psi, fc, radii, moments))
    record = probe.sample_sauter(eq, "sauter_interior", refs)
    json.dumps(record, allow_nan=False)
    assert record["error"] and not record["qualified"]
    assert record["requested"] == record["returned"] == record["s"] == grid.tolist()
    assert record["failed"] == [True] * 7
    assert not any(record["coordinate_mismatch"])
    assert record["fc"] == fc.tolist()
    if fault == "column":
        assert record["<1/R>"] == grid[:, None].tolist()
    if fault == "short_row":
        assert record["B2"] == grid[:-1].tolist()
    if fault in {"flat", "extra_row"}:
        assert record["raw_moments"] == moments.tolist()
    for key in probe.SAUTER_RTOL:
        assert record["field_failed"][key] == [key in invalid] * 7
        if key in invalid:
            assert record["relative_error"][key] == [None] * 7
        else:
            assert record[key] == grid.tolist()
            assert record["relative_error"][key] == [0.0] * 7


@pytest.mark.parametrize("ppm, qualified", [(49, True), (51, False), (-51, False)])
def test_fc_qualification_is_two_sided_at_50_ppm(ppm, qualified):
    refs = {x: dict.fromkeys(probe.SAUTER_RTOL, x) for x in probe.INTERIOR}

    def native(psi):
        fc = psi.copy()
        fc[2] *= 1 + ppm * 1e-6
        return psi, fc, dict.fromkeys(("<R>", "<1/R>", "<a>"), psi), np.stack([psi, psi])

    eq = SimpleNamespace(psi_convention=0, calc_sauter_fc=native)
    record = probe.sample_sauter(eq, "sauter_interior", refs)
    assert record["qualified"] is qualified
    assert record["relative_error"]["fc"][2] * 1e6 == pytest.approx(ppm)
    expected = [False, False, not qualified, False, False, False, False]
    assert record["field_failed"]["fc"] == record["failed"] == expected


@pytest.mark.parametrize("case", probe.SAUTER_PROBES)
def test_sauter_probe_requires_opt_in(monkeypatch, case):
    monkeypatch.delenv("VAFT_RUN_OFT_DIVERTED", raising=False)
    with pytest.raises(RuntimeError, match="VAFT_RUN_OFT_DIVERTED=1"):
        probe.probe(0, case)


def _checked_sauter(convention, case):
    report = probe.probe(convention, case)
    assert report["version"] == "26.9" and report["convention"] == convention
    assert report["case"] == case and "get_q" not in report
    state = report["state"]
    assert state["free_boundary"] and state["diverted"] and not state["vacuum"]
    record = report["calc_sauter_fc"]
    assert "error" not in record and not any(record["nonfinite"]), record
    assert not any(record["coordinate_mismatch"])
    grid = np.arange(1, 8) / 8
    psi = _expected_psi(convention, case)
    s = 1 - psi if convention else psi
    endpoint = (s == 0) | (s == 1)
    axis_first = s[0] == 0
    np.testing.assert_array_equal(record["requested"], psi)
    np.testing.assert_array_equal(record["returned"], psi)
    np.testing.assert_array_equal(record["s"], s)
    if endpoint.any():
        np.testing.assert_array_equal(record["endpoint"], endpoint)
    # These trace and edge signatures apply only to the 22 mm synthetic OFT 26.9
    # fixture. Neither edge result validates the LCFS.
    warned = "Trace did not complete" in report["log"]
    assert warned == (1 in s and not axis_first), report["log"]
    if 1 in s:
        edge = np.flatnonzero(s == 1).item()
        raw = [record[key][edge] for key in ("fc", "B", "B2", "<R>", "<1/R>", "<a>")]
        if axis_first:
            np.testing.assert_allclose(
                raw[:5], [0.999759, 0.994521, 0.989072, 1.005509, 0.994521], rtol=1e-5, atol=0
            )
            # The edge <a> is submicrometre. Axis-last controls resolve interior <a> >= 0.072 m.
            assert 0 < raw[5] < 1e-6
        else:
            np.testing.assert_array_equal(raw, np.zeros(6))
    rows = report["contours"]
    np.testing.assert_array_equal([row["s"] for row in rows], grid)
    for row in rows:
        coarse = row["coarse"]
        for level, n in ((coarse, 16), (row, 32)):
            assert level["subdivisions"] == n and level["points"] == n * row["trace_points"]
            assert 0 <= level["flux_error"] < 1e-12
            assert 0 < level["Bmin"] < level["B"] < np.sqrt(level["B2"]) < level["Bmax"]
        for key in (*probe.SAUTER_RTOL, "Bmax"):
            change = coarse[key] / row[key] - 1
            assert row["refinement_relative_error"][key] == pytest.approx(change, abs=1e-15)
            assert abs(change) < 5e-8

    # Align all seven interior samples by physical s, keeping failed samples.
    indices = [np.flatnonzero(s == x).item() for x in grid]
    ordered = {}
    assert probe.SAUTER_RTOL["fc"] == 5e-5
    assert record["qualified"] is False
    assert record["failed"] == record["field_failed"]["fc"]
    for key, rtol in probe.SAUTER_RTOL.items():
        raw = np.asarray(record[key], float)
        assert raw.shape == s.shape and np.isfinite(raw).all()
        ordered[key] = raw[indices]
        reference = np.array([row[key] for row in rows])
        error = ordered[key] / reference - 1
        relative = record["relative_error"][key]
        np.testing.assert_array_equal([x is None for x in relative], endpoint)
        np.testing.assert_allclose(np.asarray(relative, float)[indices], error, rtol=0, atol=1e-15)
        failed = endpoint.copy()
        failed[indices] = np.abs(error) > rtol
        np.testing.assert_array_equal(record["field_failed"][key], failed)
        if axis_first:
            assert failed.all()
        elif key != "fc":
            np.testing.assert_allclose(ordered[key], reference, rtol=rtol, atol=0, equal_nan=False)

    fc_error = np.asarray(record["relative_error"]["fc"], float)
    if axis_first:
        assert np.all((0.53 < fc_error[indices]) & (fc_error[indices] < 1.33))
        return ordered

    # Reproducing this OFT 26.9 discrepancy is a regression check. The
    # 50 ppm qualification fails and the cause is not established here.
    mismatch = s == 3 / 8
    np.testing.assert_array_equal(record["failed"], endpoint | mismatch)
    ppm = 1e6 * fc_error[mismatch].item()
    assert ppm == pytest.approx(82.21 if s[0] < s[-1] else 81.71, abs=0.05)
    return ordered


native = pytest.mark.skipif(
    os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1",
    reason="Set VAFT_RUN_OFT_DIVERTED=1 for native OFT 26.9",
)


@native
@pytest.mark.slow
@pytest.mark.parametrize("convention", [0, 1])
@pytest.mark.parametrize("case", probe.SAUTER_AXIS_CASES + probe.SAUTER_LCFS_CASES)
def test_native_26_9_axis_order_effect(convention, case):
    fc = _checked_sauter(convention, case)["fc"]
    if _expected_psi(convention, case)[0] == convention:
        np.testing.assert_allclose(fc, 0.999759, rtol=0, atol=1e-6)
    else:
        assert np.all((0.431 < fc) & (fc < 0.653))


@native
@pytest.mark.slow
def test_native_26_9_reproduces_fc_discrepancy_interior_and_matched_padding():
    results = []
    for convention in (0, 1):
        explicit = _checked_sauter(convention, "sauter_interior")
        padded = _checked_sauter(convention, "sauter_padded")
        for key in explicit:
            np.testing.assert_allclose(explicit[key], padded[key], rtol=1e-10, atol=0)
        results.append(explicit)

    # Opposite native tracing orders differ by up to 3.99e-5 in fc and
    # 1.60e-6 in the accompanying moments on this mesh.
    for key in results[0]:
        rtol = 5e-5 if key == "fc" else 5e-6
        np.testing.assert_allclose(results[0][key], results[1][key], rtol=rtol, atol=0)
