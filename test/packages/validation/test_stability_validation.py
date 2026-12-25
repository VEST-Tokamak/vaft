"""Verification of DCON/RDCON/STRIDE results in the validation layer.

Real GPEC output (the DCON reference fixtures and the RDCON fixture), plus
copies altered to break exactly one rule each.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from vaft.code.gpec import read_dcon_output, read_pest3_matching_output
from vaft.validation.model import ValidationStatus
from vaft.validation.registry import CHECKS
from vaft.validation.stability import STABILITY_CHECKS, validate_stability

DATA = Path(__file__).resolve().parents[2] / "data" / "gpec"
PASS, WARN, FAIL = "pass", "warn", "fail"
INDETERMINATE, NOT_AVAILABLE = "indeterminate", "not_available"


@pytest.fixture(scope="module")
def full():
    return read_dcon_output(DATA / "dcon_edge_792" / "full_edge", mode=1)


@pytest.fixture(scope="module")
def truncated():
    return read_dcon_output(DATA / "dcon_edge_792" / "peak_dw_truncated", mode=1)


@pytest.fixture(scope="module")
def rdcon():
    return read_pest3_matching_output(DATA / "rdcon_39915_319_n1", solver="rdcon", mode=1)


def test_real_dcon_runs_verify(full, truncated):
    for out in (full, truncated):
        checks = validate_stability(dcon=out)["verification"]
        assert checks["dcon_energies"]["status"] == PASS
        assert checks["dcon_imaginary_part"]["status"] == PASS
        assert checks["dcon_local_criteria"]["status"] == PASS
        assert checks["dcon_edge"]["status"] == PASS
        # The trimmed fixture carries no W_t matrix, and there is no second run.
        assert checks["dcon_hermiticity"]["status"] == NOT_AVAILABLE
        assert checks["dcon_hermiticity"].get("requested", True)  # missing evidence, still counted
        assert checks["dcon_resolution"]["status"] == NOT_AVAILABLE
        assert checks["dcon_resolution"]["requested"] is False


def test_real_rdcon_run_verifies(rdcon):
    report = validate_stability(matching=rdcon)
    checks = report["verification"]
    assert checks["matching_matrices"]["status"] == PASS and checks["matching_matrices"]["msing"] == 9
    assert checks["matching_surfaces"]["status"] == PASS
    assert checks["matching_resolution"]["status"] == NOT_AVAILABLE
    assert report["provenance"]["matching_solver"] == "rdcon"


def test_report_shape_and_vocabulary(full, rdcon):
    report = validate_stability(dcon=full, matching=rdcon)
    assert report["schema_version"] == 1 and set(report["summary"]) == {"dcon", "matching"}
    statuses = {c["status"] for c in report["verification"].values()} | set(report["summary"].values()) | {report["status"]}
    assert statuses <= {s.value for s in ValidationStatus}
    # The trimmed fixture lacks the W_t matrix: requested evidence that is
    # missing is never a pass. An unrequested check run does not count.
    assert report["summary"]["dcon"] == INDETERMINATE
    assert report["summary"]["matching"] == PASS
    json.dumps(report, allow_nan=False)


def test_only_the_given_blocks_and_requested_checks_aggregate(full, rdcon):
    a = np.diag([1.0, 2.0, 3.0]).astype(complex)
    complete = dataclasses.replace(full, W_t=a)
    assert validate_stability(dcon=complete)["status"] == PASS
    assert validate_stability(matching=rdcon)["status"] == PASS
    # The packaged bal_flag=f: ballooning not asked for is not a missing result.
    no_bal = dataclasses.replace(complete, evaluation=dataclasses.replace(full.evaluation, bal_flag=False))
    assert validate_stability(dcon=no_bal)["status"] == PASS


def test_the_report_is_strict_json(full):
    zero = dataclasses.replace(full, W_t_eigenvalue=np.asarray(full.W_t_eigenvalue) * 0 + 1j)
    report = validate_stability(dcon=zero)
    assert report["verification"]["dcon_imaginary_part"]["imag_over_real"] is None
    json.dumps(report, allow_nan=False)


def test_every_check_is_described_and_stays_out_of_the_equilibrium_registry(full, rdcon):
    report = validate_stability(dcon=full, matching=rdcon)
    keys = {f"verification.{name}" for name in report["verification"]}
    assert keys == set(STABILITY_CHECKS)
    assert not keys & set(CHECKS)
    for spec in STABILITY_CHECKS.values():
        assert spec.measure == "rule" and spec.tolerance is None


def test_a_dominant_imaginary_part_warns(full):
    bad = dataclasses.replace(full, W_t_eigenvalue=np.asarray(full.W_t_eigenvalue) + 1j * 10 * abs(full.total1.real))
    assert validate_stability(dcon=bad)["verification"]["dcon_imaginary_part"]["status"] == WARN


def test_a_non_hermitian_matrix_warns_and_a_hermitian_one_passes(full):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    h, k = a + a.conj().T, a - a.conj().T
    check = lambda w: validate_stability(dcon=dataclasses.replace(full, W_t=w))["verification"]["dcon_hermiticity"]
    assert check(h)["status"] == PASS and check(h)["anti_over_hermitian"] == pytest.approx(0)
    assert check(k)["status"] == WARN
    # The boundary is the anti-Hermitian part equal to the Hermitian part.
    assert check(h + 0.9 * k * np.linalg.norm(h) / np.linalg.norm(k))["status"] == PASS
    assert check(h + 1.1 * k * np.linalg.norm(h) / np.linalg.norm(k))["status"] == WARN
    nan = h.copy()
    nan[0, 0] = np.nan
    assert check(nan)["status"] == FAIL


def test_local_criteria_follow_what_the_namelist_asked_for(full):
    local = lambda out: validate_stability(dcon=out)["verification"]["dcon_local_criteria"]
    with_flags = lambda **kw: dataclasses.replace(full, evaluation=dataclasses.replace(full.evaluation, **kw))
    assert local(with_flags(bal_flag=False))["status"] == PASS
    both_off = local(with_flags(mer_flag=False, bal_flag=False))
    assert both_off["status"] == NOT_AVAILABLE and both_off["requested"] is False
    unknown = local(with_flags(mer_flag=None))
    assert unknown["status"] == NOT_AVAILABLE and unknown.get("requested", True)
    assert local(dataclasses.replace(full, ca1=None))["status"] == FAIL
    di = np.asarray(full.di, dtype=float).copy()
    di[3] = np.nan
    assert local(dataclasses.replace(full, di=di))["status"] == FAIL


def test_a_truncated_run_off_its_peak_fails(truncated):
    moved = dataclasses.replace(truncated, psilim=float(truncated.psilim) - 0.01)
    check = validate_stability(dcon=moved)["verification"]["dcon_edge"]
    assert check["status"] == FAIL and check["psi_n_at_dW_peak"] == pytest.approx(truncated.psilim)


def test_the_requested_psiedge_must_agree_with_the_edge_scan(full, truncated):
    edge = lambda out: validate_stability(dcon=out)["verification"]["dcon_edge"]
    asked = dataclasses.replace(full, evaluation=dataclasses.replace(full.evaluation, psiedge=0.95))
    assert edge(asked)["status"] == FAIL  # truncation asked for, none happened
    unasked = edge(dataclasses.replace(truncated, evaluation=dataclasses.replace(truncated.evaluation, psiedge=1.0)))
    assert unasked["status"] == FAIL and unasked["reason"] == "edge scan present although psiedge asked for none"


def test_the_peak_search_skips_the_pre_edge_entries_as_dcon_does(truncated):
    # sing.f:226-238 on this run: q(0.95) = 8.807, nominal grid 8 + i/20, so the
    # first 17 entries are pre-edge; they are filled but never searched.
    edge = validate_stability(dcon=truncated)["verification"]["dcon_edge"]
    assert edge["status"] == PASS and edge["peak_search_start"] == 17
    dw = np.asarray(truncated.edge_scan.dW).copy()
    dw[0] = 10 * abs(dw.real).max()  # a pre-edge entry above the true peak
    raised = dataclasses.replace(truncated, edge_scan=dataclasses.replace(truncated.edge_scan, dW=dw))
    assert validate_stability(dcon=raised)["verification"]["dcon_edge"]["status"] == PASS


def _scan_truncated_at(truncated, psiedge: float, nperq: int = 20):
    """The edge scan DCON would write for ``psiedge`` on the reference profile.

    The nominal grid is ``INT(q(psiedge)) + i/(nperq*n)`` (sing.f:226-238),
    with q(psiedge) from DCON's cubic ``sq`` spline; every entry is filled, the
    pre-edge ones on the first steps past psiedge. Re dW is monotone with its
    peak on the first entry DCON searches, and ``psilim`` is that entry's psi_N
    (dcon.F:253-258). Returns the run and DCON's own 0-based ``pre_edge - 1``.
    """
    from scipy.interpolate import CubicSpline

    psi, q = np.asarray(truncated.psi_n, float), np.asarray(truncated.q, float)
    n = int(truncated.n_tor)
    q_edge = float(CubicSpline(psi, q)(psiedge))
    qstart = int(q_edge)
    size = int(np.ceil((q[-1] - qstart) * n * nperq))
    nominal = qstart + np.arange(size) / (nperq * n)
    pre_edge = int(np.count_nonzero(nominal < q_edge))
    psi_scan = np.interp(nominal, q, psi)
    psi_scan[:pre_edge] = psiedge + 1e-4 * np.arange(pre_edge)
    dw = -np.linspace(1.0, 2.0, size) + 0j
    dw[pre_edge] = 5.0
    scan = dataclasses.replace(truncated.edge_scan, psi_n=psi_scan, q=nominal.copy(), dW=dw)
    run = dataclasses.replace(truncated, evaluation=dataclasses.replace(truncated.evaluation, psiedge=psiedge),
                              edge_scan=scan, psilim=float(psi_scan[pre_edge]))
    return run, pre_edge


def test_q_at_psiedge_is_the_cubic_spline_and_a_straddled_nominal_point_is_indeterminate(truncated):
    # psiedge 0.92617 on this profile: linear q 7.80113, cubic q 7.79946, the
    # nominal point 7.80 between them, so the linear count starts one entry
    # late and misses the peak DCON truncated at. Cold review 0.8.0 stability F1.
    psi, q = np.asarray(truncated.psi_n, float), np.asarray(truncated.q, float)
    run, pre_edge = _scan_truncated_at(truncated, 0.92617)
    assert pre_edge == 16 and int(np.count_nonzero(7 + np.arange(run.edge_scan.psi_n.size) / 20 < np.interp(0.92617, psi, q))) == 17
    edge = validate_stability(dcon=run)["verification"]["dcon_edge"]
    assert edge["status"] == INDETERMINATE
    assert edge["q_at_psiedge"] < 7.80 < np.interp(0.92617, psi, q)
    assert edge["q_at_psiedge"] == pytest.approx(7.7996, abs=1e-4)
    assert edge["peak_search_start"] == 16 and edge["peak_search_start_bracket"] == [16, 17]
    assert edge["psi_n_at_dW_peak"][0] == pytest.approx(run.psilim)


def test_a_clear_search_start_still_passes_or_fails(truncated):
    run, pre_edge = _scan_truncated_at(truncated, 0.93)
    edge = validate_stability(dcon=run)["verification"]["dcon_edge"]
    assert edge["status"] == PASS and edge["peak_search_start"] == pre_edge and "peak_search_start_bracket" not in edge
    off = dataclasses.replace(run, psilim=float(run.edge_scan.psi_n[pre_edge + 1]))
    edge = validate_stability(dcon=off)["verification"]["dcon_edge"]
    assert edge["status"] == FAIL and edge["psi_n_at_dW_peak"] == pytest.approx(run.psilim)


def test_vac_flag_off_means_no_energies_were_requested(full):
    off = dataclasses.replace(full, evaluation=dataclasses.replace(full.evaluation, vac_flag=False),
                              W_t_eigenvalue=None, W_p_eigenvalue=None, W_v_eigenvalue=None)
    checks = validate_stability(dcon=off)["verification"]
    assert all(checks[name]["requested"] is False for name in
               ("dcon_energies", "dcon_imaginary_part", "dcon_hermiticity", "dcon_resolution"))


def test_an_exactly_zero_w_t_is_indeterminate(full):
    zero = dataclasses.replace(full, W_t_eigenvalue=np.zeros_like(np.asarray(full.W_t_eigenvalue)))
    assert validate_stability(dcon=zero)["verification"]["dcon_imaginary_part"]["status"] == INDETERMINATE


def test_resolution_sign_agreement(full):
    flipped = dataclasses.replace(full, W_t_eigenvalue=-np.asarray(full.W_t_eigenvalue))
    assert validate_stability(dcon=full, dcon_check=full)["verification"]["dcon_resolution"]["status"] == PASS
    assert validate_stability(dcon=full, dcon_check=flipped)["verification"]["dcon_resolution"]["status"] == INDETERMINATE
    # A check run at another n is not a resolution check (cold review 0.8.0 stability F2);
    # it fails as _matching_resolution does, not pass by a coincidental sign.
    other_n = dataclasses.replace(full, n_tor=2)
    report = validate_stability(dcon=full, dcon_check=other_n)
    assert report["verification"]["dcon_resolution"]["status"] == FAIL
    assert report["verification"]["dcon_resolution"]["n_tor"] == [1, 2]
    assert report["summary"]["dcon"] == FAIL


def test_a_misassigned_surface_fails(rdcon):
    q = np.asarray(rdcon.q_rational, dtype=float).copy()
    q[2] += 0.7  # n*q no longer rounds to its m
    bad = dataclasses.replace(rdcon, q_rational=q)
    check = validate_stability(matching=bad)["verification"]["matching_surfaces"]
    assert check["status"] == FAIL and check["misassigned_m"] == [int(rdcon.m[2])]
    # Off by less than half a mode: it still rounds to m, and is still wrong.
    q = np.asarray(rdcon.q_rational, dtype=float).copy()
    q[2] += 0.3 / rdcon.n_tor
    check = validate_stability(matching=dataclasses.replace(rdcon, q_rational=q))["verification"]["matching_surfaces"]
    assert check["status"] == FAIL and check["misassigned_m"] == [int(rdcon.m[2])]


def test_surface_arrays_of_different_lengths_fail(rdcon):
    short = dataclasses.replace(rdcon, q_rational=np.asarray(rdcon.q_rational)[:-1])
    assert validate_stability(matching=short)["verification"]["matching_surfaces"]["status"] == FAIL


def test_a_non_finite_or_misshapen_delta_prime_fails(rdcon):
    dp = np.asarray(rdcon.Delta_prime).copy()
    dp[0, 0] = np.nan
    assert validate_stability(matching=dataclasses.replace(rdcon, Delta_prime=dp))["verification"]["matching_matrices"]["status"] == FAIL
    assert validate_stability(matching=dataclasses.replace(rdcon, Delta_prime=dp[:-1]))["verification"]["matching_matrices"]["status"] == FAIL


def test_matching_resolution_is_indeterminate_when_a_surface_moves(rdcon):
    dp = np.asarray(rdcon.Delta_prime).copy()
    dp[4, 4] = -3 * dp[4, 4]
    changed = dataclasses.replace(rdcon, Delta_prime=dp)
    same = validate_stability(matching=rdcon, matching_check=rdcon)["verification"]["matching_resolution"]
    moved = validate_stability(matching=rdcon, matching_check=changed)["verification"]["matching_resolution"]
    assert same["status"] == PASS and same["consistent"] == 9
    assert moved["status"] == INDETERMINATE and moved["inconsistent"] == 1


def test_matching_resolution_survives_a_misshapen_delta_prime(rdcon):
    misshapen = dataclasses.replace(rdcon, Delta_prime=np.asarray(rdcon.Delta_prime)[:-1])
    check = validate_stability(matching=rdcon, matching_check=misshapen)["verification"]["matching_resolution"]
    assert check["status"] == INDETERMINATE and check["unusable"] == ["check"]
    # A surface found only in the check run is unresolved, not ignored.
    fewer = dataclasses.replace(rdcon, m=np.asarray(rdcon.m)[:-1], q_rational=np.asarray(rdcon.q_rational)[:-1],
                                psi_n_rational=np.asarray(rdcon.psi_n_rational)[:-1],
                                Delta_prime=np.asarray(rdcon.Delta_prime)[:-1, :-1])
    one_sided = validate_stability(matching=fewer, matching_check=rdcon)["verification"]["matching_resolution"]
    assert one_sided["status"] == INDETERMINATE and one_sided["unmatched"] == 1
    other_n = dataclasses.replace(rdcon, n_tor=rdcon.n_tor + 1)
    assert validate_stability(matching=rdcon, matching_check=other_n)["verification"]["matching_resolution"]["status"] == FAIL


def test_no_runs_at_all_is_not_available():
    report = validate_stability()
    assert report["status"] == NOT_AVAILABLE
    assert all(c["status"] == NOT_AVAILABLE for c in report["verification"].values())
