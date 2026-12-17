"""The ramp-up ladder (#2582/#2583 two-phase rule, #2546 mechanics): acceptance, positivity, selection,
installation and provenance, without EFIT."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from vaft.code.efit.presets import DEFAULT_PRESET, RAMPUP_LADDER
from vaft.code.efit.rampup_ladder import (
    LadderAcceptance,
    candidate_outcome,
    converged_by_time,
    gfile_profile_checks,
    kfile_plasma_current,
    restore_primary,
    run_rampup_ladder,
    select_two_phase,
    slice_acceptance,
)

REPOSITORY = Path(__file__).resolve().parents[1]
SHOT = 42962


def _converged(t):
    return (f" r=  0 t=   {t} it=  1 chi2=2.07E+02 zm= 5.96E-08 err=4.273E+00\n"
            f" r=  0 t=   {t} it=  2 chi2=7.44E+01 zm= 1.70E-07 err=8.523E-05\n"
            f"WARNING in fit at r=  0, t=   {t}: iconvr=2 satisfied, exiting\n")


def _exhausted(t):
    return (f" r=  0 t=   {t} it=  1 chi2=2.07E+02 zm= 5.96E-08 err=4.273E+00\n"
            f" r=  0 t=   {t} it=  2 chi2=1.41E+02 zm= 1.66E-07 err=6.815E-01\n"
            f"WARNING in fit at r=  0, t=   {t}: not converged, reached max iterations\n")


def _kfile(directory: Path, t: int, ip: float) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"k0{SHOT}.00{t}"
    path.write_text(f" &IN1\n ISHOT = {SHOT}\n PLASMA = {ip}\n KPPCUR = 2\n /\n", encoding="utf-8")
    return path


GOOD_A = {"ipmhd": 95e3, "ipmeas": 100e3, "rcntr": 35.0, "li": 0.3, "betap": 0.0}
GOOD_M = {"saimpi": [2.0, 4.0, 0.0], "fwtmp2": [1.0, 1.0, 0.0], "saisil": [1.0, 3.0], "fwtsi": [1.0, 1.0],
          "fwtdia": [1.0], "diamag": [1.0e-4], "cdflux": [0.9e-4], "sigdia": [0.2e-4]}


def test_kfile_plasma_current_reads_the_last_assignment(tmp_path):
    path = tmp_path / "k"
    path.write_text(" &IN1\n PLASMA = 1.0E+05\n PLASMA= 1.2D+05\n /\n")
    assert kfile_plasma_current(path) == pytest.approx(1.2e5)


def test_converged_by_time_keys_by_millisecond_and_drops_ambiguous_times():
    log = _converged(329) + _exhausted(330) + _converged(331) + _exhausted(331)
    verdicts = converged_by_time(log)
    assert verdicts[329]["converged"] and verdicts[329]["exit_path"] == "iconvr=2"
    assert not verdicts[330]["converged"]
    assert 331 not in verdicts  # printed twice: cannot be matched to a k-file


def test_acceptance_passes_a_good_inboard_solution():
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M)
    assert judged["accepted"], judged["reasons"]
    assert judged["metrics"]["rcntr_m"] == pytest.approx(0.35)
    assert judged["metrics"]["probe_reduced_chi2"] == pytest.approx(3.0)
    assert judged["metrics"]["diamagnetic_z"] == pytest.approx(0.5)


@pytest.mark.parametrize("change, reason", [
    ({"rcntr": 80.0}, "rcntr"),
    ({"rcntr": 9.0}, "rcntr"),
    ({"ipmhd": 40e3}, "Ip_EFIT"),
    ({"ipmhd": 160e3}, "Ip_EFIT"),
    ({"li": 1.6}, "li"),
    ({"betap": -0.05}, "beta_p"),
])
def test_acceptance_rejects_each_afile_rule(change, reason):
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars={**GOOD_A, **change}, mfile_variables=GOOD_M)
    assert not judged["accepted"] and any(r.startswith(reason) for r in judged["reasons"])


def test_acceptance_rejects_unconverged_poor_fit_and_missing_inputs():
    judged = slice_acceptance(verdict={"converged": False, "exit_path": "exhausted"},
                              afile_scalars=GOOD_A, mfile_variables={**GOOD_M, "saisil": [40.0, 40.0]})
    assert not judged["accepted"]
    assert any("not converged" in r for r in judged["reasons"])
    assert any("loop chi2/N" in r for r in judged["reasons"])
    missing = slice_acceptance(verdict={"converged": True}, afile_scalars=None, mfile_variables=None)
    assert not missing["accepted"] and len(missing["reasons"]) >= 4


def test_acceptance_admits_any_centre_between_the_limiters_and_a_wide_ip_ratio():
    for change in ({"rcntr": 55.0}, {"rcntr": 12.0}, {"ipmhd": 55e3}, {"ipmhd": 145e3}, {"li": 1.2}):
        judged = slice_acceptance(verdict={"converged": True}, afile_scalars={**GOOD_A, **change}, mfile_variables=GOOD_M)
        assert judged["accepted"], (change, judged["reasons"])


def test_acceptance_admits_the_rounding_of_a_force_free_beta_p():
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars={**GOOD_A, "betap": -2e-4},
                              mfile_variables=GOOD_M)
    assert judged["accepted"], judged["reasons"]


def test_the_rcntr_range_is_the_vest_limiter_faces():
    rows = [line.split() for line in (REPOSITORY / "vaft/data/efit/lim.dat").read_text().splitlines()[1:] if line.strip()]
    radii = [float(row[0]) for row in rows]
    assert LadderAcceptance().rcntr_range_m == (min(radii), max(radii))


def test_acceptance_ignores_an_unfitted_diamagnetic_loop():
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A,
                              mfile_variables={**GOOD_M, "fwtdia": [0.0], "diamag": [1.0]})
    assert judged["accepted"] and "diamagnetic_z" not in judged["metrics"]


PASS = {"chisq": 10.0, "rout": 0.70, "pmin": 0.2, "jmin": 0.1}


def _tree(tmp_path, times, ip=None):
    """A shot's primary files and the k-file stage's ladder k-files, all named by whole millisecond."""
    efit = tmp_path / "efit"
    ip = ip or {t: 100e3 + 10e3 * i for i, t in enumerate(times)}
    primary = [_kfile(efit / "kfile", t, ip[t]) for t in times]
    for preset in RAMPUP_LADDER:
        for t in times:
            _kfile(efit / "ladder" / preset / "kfile", t, ip[t])
    return efit, primary


def _write_outputs(directory, t, preset, spec, flat=False):
    """a-, m- and g-file of one solution; the g-file carries what the fake profile reader returns."""
    paths = []
    for kind in "amg":
        folder = directory if flat else directory / f"{kind}file"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{kind}0{SHOT}.00{t}"
        if kind == "a":
            path.write_text(json.dumps({"chisq": spec.get("chisq", 10.0), "rcntr": 35.0,
                                        "betap": spec.get("betap", 0.1), "li": 0.4}))
        elif kind == "g":
            path.write_text(json.dumps({"src": preset, "pmin": spec.get("pmin", 0.2),
                                        "jmin": spec.get("jmin", 0.1), "rout": spec.get("rout", 0.70)}))
        else:
            path.write_text(preset)
        paths.append(path)
    return paths


def _read_profile(gfile):
    data = json.loads(gfile.read_text())
    return {"p_min_frac": data["pmin"], "J_min_frac": data["jmin"], "rout_m": data["rout"]}


def _source(gfile):
    return json.loads(gfile.read_text())["src"]


def _ladder(efit, primary, outcome, read_virial=None, read_afile=None):
    """Run the ladder with ``outcome[preset][t]`` = a solution spec, or None (not converged).

    The STD row is the primary pass: its outputs are written into the shot's
    directories before the run.  Returns the record and the calls per preset.
    """
    times = [int(p.name.split(".")[-1]) for p in primary]
    log = ""
    for t in times:
        spec = outcome.get(DEFAULT_PRESET, {}).get(t)
        log += _converged(t) if spec is not None else _exhausted(t)
        if spec is not None:
            _write_outputs(efit, t, "primary", spec)
    calls = []

    def run_step(kfiles, step_dir):
        preset = step_dir.name
        ts = sorted(int(k.name.split(".")[-1]) for k in kfiles)
        calls.append((preset, ts))
        log, afiles, mfiles, gfiles = "", [], [], []
        for t in ts:
            spec = outcome.get(preset, {}).get(t)
            log += _converged(t) if spec is not None else _exhausted(t)
            a, m, g = _write_outputs(step_dir, t, preset, spec or {}, flat=True)
            afiles.append(a), mfiles.append(m), gfiles.append(g)
        return log, afiles, mfiles, gfiles

    record = run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary, primary_log=log, run_step=run_step,
        read_afile=read_afile or (lambda path: {**GOOD_A, **json.loads(path.read_text())}),
        read_mfile=lambda path: GOOD_M, read_virial=read_virial, read_profile=_read_profile,
    )
    return record, calls


def _slices(record):
    return {int(name.split(".")[-1]): entry for name, entry in record["slices"].items()}


H0W, H0T, H1W, H1T = "rampup_h0_wide", "rampup_h0_thin", "rampup_h1_wide", "rampup_h1_thin"


def _phase_walk_outcome():
    return {
        # 300: only phase 0 passes -> the lower-chi2 H0.
        # 301: H1 passes -> phase 1, the lower-chi2 H1 substitutes for STD.
        # 302: STD passes.  303: STD fails positivity, H1-wide substitutes.
        # 304: phase 1 has nothing; H0-wide is 2 cm from 303's R_out -> fallback.
        # 305: only an H0 25 cm away -> gap.  306: nothing passes.
        DEFAULT_PRESET: {300: None, 301: None, 302: {**PASS, "chisq": 50.0}, 303: {**PASS, "pmin": -0.1},
                         304: None, 305: None, 306: None},
        H1W: {300: None, 301: {**PASS, "chisq": 9.0}, 303: {**PASS, "chisq": 7.0, "rout": 0.71},
              304: None, 305: None, 306: None},
        H1T: {300: None, 301: {**PASS, "chisq": 8.0}, 303: {**PASS, "jmin": -0.2},
              304: None, 305: None, 306: None},
        H0W: {300: {**PASS, "chisq": 5.0}, 304: {**PASS, "rout": 0.73}, 305: None, 306: None},
        H0T: {300: {**PASS, "chisq": 3.0}, 304: {**PASS, "rout": 0.80, "chisq": 1.0},
              305: {**PASS, "rout": 0.45}, 306: None},
    }


def test_the_two_phase_walk_selects_installs_and_records_each_slice(tmp_path):
    times = [300, 301, 302, 303, 304, 305, 306]
    efit, primary = _tree(tmp_path, times)
    record, calls = _ladder(efit, primary, _phase_walk_outcome())
    # H1 only where STD fails; H0 before the first phase-1 pass (301) and where phase 1 has nothing.
    assert calls == [(H1W, [300, 301, 303, 304, 305, 306]), (H1T, [300, 301, 303, 304, 305, 306]),
                     (H0W, [300, 304, 305, 306]), (H0T, [300, 304, 305, 306])]
    slices = _slices(record)
    assert [slices[t]["selected"] for t in times] == [H0T, H1T, DEFAULT_PRESET, H1W, H0W, None, None]
    assert [slices[t]["phase"] for t in times] == [0, 1, 1, 1, 1, 1, 1]
    assert [slices[t]["status"] for t in times] == ["reconstructed", "reconstructed", "primary", "reconstructed",
                                                    "reconstructed", "gap", "undetermined"]
    assert slices[301]["flags"] == ["monotone_pressure_substitute"]
    assert slices[303]["flags"] == ["monotone_pressure_substitute"]
    # 304: H0-thin has the lower chi2 but is 9 cm from 303's R_out; H0-wide is 2 cm away.
    assert slices[304]["flags"] == ["previous_phase_fallback"]
    assert slices[305]["flags"] == ["review"] and slices[306]["flags"] == []
    assert record["gaps"] == [f"k0{SHOT}.00305"]
    assert record["selected"] == 5 and record["reconstructed"] == 4 and record["eligible"] == 7
    assert record["ladder_version"] == "two_phase_v1" and record["schema_version"] == 2
    # Each candidate's outcome is recorded; STD at 303 failed positivity only.
    outcomes = {step["preset"]: step["outcome"] for step in slices[303]["steps"]}
    assert outcomes == {DEFAULT_PRESET: "positivity_failure", H1W: "accepted", H1T: "positivity_failure"}
    assert {s["preset"] for s in slices[302]["steps"]} == {DEFAULT_PRESET}
    # Installed over the primary's; STD slices and unselected slices keep the primary's.
    assert _source(efit / "gfile" / f"g0{SHOT}.00300") == H0T
    assert _source(efit / "gfile" / f"g0{SHOT}.00303") == H1W
    assert _source(efit / "ladder/primary/gfile" / f"g0{SHOT}.00303") == "primary"
    assert _source(efit / "gfile" / f"g0{SHOT}.00302") == "primary"
    assert not (efit / "gfile" / f"g0{SHOT}.00305").exists()  # the primary never converged there
    assert record["runs"] == {H0W: 4, H0T: 4, DEFAULT_PRESET: 7, H1W: 6, H1T: 6}


def test_std_is_preferred_and_the_phase_never_goes_back():
    def row(**candidates):
        return {"candidates": {name: {"accepted": True, "chisq": c, "rout_m": r} for name, (c, r) in candidates.items()}}

    rows = [
        row(rampup_h0_wide=(4.0, 0.60), rampup_h0_thin=(2.0, 0.61)),
        row(vest_standard=(90.0, 0.70), rampup_h1_wide=(1.0, 0.70), rampup_h0_thin=(0.5, 0.70)),
        row(rampup_h0_wide=(0.1, 0.40)),  # phase 0 only, far from the last R_out: a gap, not a step back
        row(rampup_h0_wide=(0.1, 0.72)),  # within 5 cm of the last selection (0.70): fallback
    ]
    out = select_two_phase(rows)
    assert [o["preset"] for o in out] == ["rampup_h0_thin", "vest_standard", None, "rampup_h0_wide"]
    assert [o["phase"] for o in out] == [0, 1, 1, 1]
    assert out[1]["flags"] == [] and out[2]["flags"] == ["review"] and out[3]["flags"] == ["previous_phase_fallback"]
    # The previous rule (H0 -> H1 -> STD, three phases) is not what this is: STD and H1 share phase 1.
    out = select_two_phase([row(rampup_h1_thin=(3.0, 0.7)), row(vest_standard=(5.0, 0.7))])
    assert [o["preset"] for o in out] == ["rampup_h1_thin", "vest_standard"]
    assert out[0]["flags"] == ["monotone_pressure_substitute"]


def test_a_slice_with_nothing_passing_does_not_advance_or_count_as_a_gap():
    out = select_two_phase([{"candidates": {"vest_standard": {"accepted": False}}}, {"candidates": {}}])
    assert [(o["status"], o["phase"], o["flags"]) for o in out] == [("undetermined", 0, []), ("undetermined", 0, [])]


def test_positivity_is_part_of_the_acceptance():
    good = {"p_min_frac": 0.05, "J_min_frac": 0.02, "rout_m": 0.7}
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M,
                              profile=good)
    assert judged["accepted"] and judged["metrics"]["p_min_frac"] == 0.05
    for change in ({"p_min_frac": 0.0}, {"p_min_frac": -0.3}, {"J_min_frac": 0.0}, {"J_min_frac": None},
                   {"p_min_frac": None}):
        judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M,
                                  profile={**good, **change})
        assert not judged["accepted"] and all(r.startswith("positivity:") for r in judged["reasons"]), change
        assert candidate_outcome({"converged": True}, judged) == "positivity_failure"
    # p' = 0 bases have p = 0 by construction: only J is judged.
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M,
                              profile={**good, "p_min_frac": None}, pressure_free=True)
    assert judged["accepted"], judged["reasons"]
    # The tolerance is a knob, 0 by default.
    loose = LadderAcceptance(pressure_min_frac_tol=0.01)
    assert slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M,
                            profile={**good, "p_min_frac": -0.005}, criteria=loose)["accepted"]
    assert LadderAcceptance().pressure_min_frac_tol == LadderAcceptance().current_min_frac_tol == 0.0
    # Without a profile nothing is judged (callers that never had one).
    assert slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M)["accepted"]
    assert candidate_outcome({"converged": False}, {"accepted": False, "reasons": ["x"]}) == "not_converged"


def _synthetic_gfile(path, *, pres, pprime, ffprim, nw=65):
    """A circular equilibrium: psi_N = ((R - 0.4)^2 + Z^2) / 0.2^2, LCFS at psi_N = 1."""
    from vaft.data.eqdsk import write_geqdsk

    r = np.linspace(0.1, 0.7, nw)
    z = np.linspace(-0.3, 0.3, nw)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    psi = 0.01 * ((rr - 0.4) ** 2 + zz ** 2) / 0.04  # SIMAG 0, SIBRY 0.01
    theta = np.linspace(0, 2 * np.pi, 81)
    x = np.linspace(0, 1, nw)
    write_geqdsk({
        "CASE": "synthetic", "NW": nw, "NH": nw, "RDIM": 0.6, "ZDIM": 0.6, "RCENTR": 0.4, "RLEFT": 0.1,
        "ZMID": 0.0, "RMAXIS": 0.4, "ZMAXIS": 0.0, "SIMAG": 0.0, "SIBRY": 0.01, "BCENTR": 0.1, "CURRENT": 1e5,
        "FPOL": np.full(nw, 0.04), "PRES": pres(x), "FFPRIM": ffprim(x), "PPRIME": pprime(x),
        "PSIRZ": psi, "QPSI": np.ones(nw), "NBBBS": 81, "LIMITR": 5,
        "RBBBS": 0.4 + 0.2 * np.cos(theta), "ZBBBS": 0.2 * np.sin(theta),
        "RLIM": np.array([0.1, 0.7, 0.7, 0.1, 0.1]), "ZLIM": np.array([-0.3, -0.3, 0.3, 0.3, -0.3]),
    }, path)
    return path


def test_the_profile_checks_read_pressure_and_closed_region_current_from_a_gfile(tmp_path):
    flat = _synthetic_gfile(tmp_path / "g1", pres=lambda x: 100 * (1 - x), pprime=lambda x: -1e4 + 0 * x,
                            ffprim=lambda x: -0.01 * (1 - x ** 8))
    checks = gfile_profile_checks(flat)
    assert checks["rout_m"] == pytest.approx(0.6)
    assert checks["p_min_frac"] == pytest.approx(1 - 62 / 64)  # p at the last grid psi_N <= 0.98, over p(0)
    assert 0.0 < checks["J_min_frac"] < 1.0
    # The same equilibrium with the sign of every current flipped: the check follows the plasma current.
    flipped = _synthetic_gfile(tmp_path / "g2", pres=lambda x: 100 * (1 - x), pprime=lambda x: 1e4 + 0 * x,
                               ffprim=lambda x: 0.01 * (1 - x ** 8))
    assert gfile_profile_checks(flipped)["J_min_frac"] == pytest.approx(checks["J_min_frac"])
    # A hollow-to-reversed FF' gives J_phi < 0 inside the LCFS; a pressure dip below zero is caught too.
    reversed_ = _synthetic_gfile(tmp_path / "g3", pres=lambda x: 100 * (1 - x) - 20 * np.exp(-((x - 0.8) / 0.05) ** 2),
                                 pprime=lambda x: 0 * x, ffprim=lambda x: -0.01 * (1 - 3 * x ** 2))
    bad = gfile_profile_checks(reversed_)
    assert bad["J_min_frac"] < 0 and bad["p_min_frac"] < 0
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M, profile=bad)
    assert len([r for r in judged["reasons"] if r.startswith("positivity:")]) == 2
    # p = 0 everywhere (a p' = 0 basis): no pressure fraction to judge.
    assert gfile_profile_checks(_synthetic_gfile(tmp_path / "g4", pres=lambda x: 0 * x, pprime=lambda x: 0 * x,
                                                 ffprim=lambda x: -0.01 + 0 * x))["p_min_frac"] is None


def test_the_profile_checks_read_a_packaged_efit_gfile():
    checks = gfile_profile_checks(REPOSITORY / "vaft/data/efit/g039915.00319")
    assert 0.6 < checks["rout_m"] < 0.77
    assert checks["J_min_frac"] is not None and checks["p_min_frac"] is not None


def test_an_unaccepted_primary_judged_unphysical_is_withdrawn_when_nothing_replaces_it(tmp_path):
    """49302 (2026-12-04): a converged default slice with beta_p < 0 is a failure, wherever it lies."""
    efit, primary = _tree(tmp_path, [328, 329, 330])
    outcome = {DEFAULT_PRESET: {328: {**PASS, "betap": -0.2}, 329: {**PASS, "betap": -0.3}, 330: PASS},
               H0T: {328: PASS}}
    record, _calls = _ladder(efit, primary, outcome)
    slices = _slices(record)
    assert record["negative_beta_p"] == [328, 329]
    assert slices[328]["primary"]["negative_beta_p"] and slices[328]["selected"] == H0T
    assert slices[329]["status"] == "withdrawn_negative_beta_p" and slices[329]["selected"] is None
    assert record["withdrawn"] == [f"k0{SHOT}.00329"]
    for kind in "gam":
        assert not (efit / f"{kind}file" / f"{kind}0{SHOT}.00329").exists()
        assert (efit / "ladder/primary" / f"{kind}file" / f"{kind}0{SHOT}.00329").exists()
    assert (efit / "kfile" / f"k0{SHOT}.00329").exists()
    restore_primary(efit)
    assert json.loads((efit / "afile" / f"a0{SHOT}.00329").read_text())["betap"] == -0.3


def test_a_rise_slice_failing_the_virial_check_is_refused_and_withdrawn(tmp_path):
    """Before the Ip peak a converged default slice that disagrees with its own virial is unphysical."""
    efit, primary = _tree(tmp_path, [328, 329, 330], ip={328: 100e3, 329: 120e3, 330: 150e3})
    outcome = {DEFAULT_PRESET: {328: PASS, 329: PASS, 330: PASS}}

    def read_virial(gfile):
        src, t = _source(gfile), int(gfile.name.split(".")[-1])
        return {"beta_p": 0.1, "li": 5.0 if (src == "primary" and t == 328) else 0.4}

    record, _calls = _ladder(efit, primary, outcome, read_virial=read_virial)
    slices = _slices(record)
    assert record["virial_inconsistent"] == [328]
    assert any(r.startswith("li") for r in slices[328]["primary"]["virial_reasons"])
    assert slices[328]["status"] == "withdrawn_virial_inconsistent"
    std = next(step for step in slices[328]["steps"] if step["preset"] == DEFAULT_PRESET)
    assert any("virial" in r for r in std["reasons"])
    assert [slices[t]["status"] for t in (329, 330)] == ["primary", "primary"]


def test_a_failed_step_or_unreadable_output_rejects_slices_instead_of_raising(tmp_path):
    efit, primary = _tree(tmp_path, [328, 329])
    outcome = {H1W: {328: PASS, 329: PASS}, H1T: {328: PASS, 329: PASS}, H0W: {}, H0T: {}}

    def read_afile(path):
        if path.name.endswith("329") and "rampup_h1_thin" in str(path):
            raise ValueError("could not convert string to float: '****************'")
        return {**GOOD_A, **json.loads(path.read_text())}

    record, _calls = _ladder(efit, primary, outcome, read_afile=read_afile)
    slices = _slices(record)
    h1t_329 = next(s for s in slices[329]["steps"] if s["preset"] == H1T)
    assert any("a-file unreadable" in r for r in h1t_329["reasons"])
    assert slices[329]["selected"] == H1W


def test_a_step_that_raises_rejects_its_slices(tmp_path):
    efit, primary = _tree(tmp_path, [328])
    _write_outputs(efit, 328, "primary", PASS)

    def run_step(kfiles, step_dir):
        raise RuntimeError("EFIT timed out")

    record = run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary, primary_log=_exhausted(328), run_step=run_step,
        read_afile=lambda p: {**GOOD_A, **json.loads(p.read_text())}, read_mfile=lambda p: GOOD_M,
        read_profile=_read_profile)
    entry = _slices(record)[328]
    # Nothing selected: the slice is left empty, the primary's output withdrawn.
    assert entry["selection"] == "undetermined" and entry["status"] == "withdrawn_unaccepted"
    assert not (efit / "gfile" / f"g0{SHOT}.00328").exists()
    assert record["withdrawn"] == [f"k0{SHOT}.00328"]
    others = [step for step in entry["steps"] if step["preset"] != DEFAULT_PRESET]
    assert len(others) == 4 and all(any("step failed" in r for r in step["reasons"]) for step in others)


def test_restore_primary_undoes_an_install_so_a_rerun_starts_from_the_default(tmp_path):
    efit, primary = _tree(tmp_path, [328, 329])
    original = (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    (efit / "kfile" / f"k0{SHOT}.00328").write_text(original + "! primary marker\n")
    outcome = {DEFAULT_PRESET: {328: {**PASS, "pmin": -1.0}, 329: {**PASS, "pmin": -1.0}},
               H1W: {328: PASS, 329: PASS}}
    _ladder(efit, primary, outcome)
    assert _source(efit / "gfile" / f"g0{SHOT}.00328") == H1W
    assert "primary marker" not in (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    _ladder(efit, primary, outcome)  # a second install without a restore keeps the primary's copy
    assert "primary marker" in (efit / "ladder/primary/kfile" / f"k0{SHOT}.00328").read_text()
    assert restore_primary(efit) == 16  # k, g, a, m for 328 and 329: 8 installs removed, 8 moved back
    assert "primary marker" in (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    assert _source(efit / "gfile" / f"g0{SHOT}.00328") == "primary"
    assert not (efit / "ladder/primary").exists() and restore_primary(efit) == 0


def test_restore_primary_removes_installs_where_the_primary_wrote_nothing(tmp_path):
    efit, primary = _tree(tmp_path, [328, 329])
    record, _ = _ladder(efit, primary, {H0W: {328: PASS, 329: PASS}})
    assert record["reconstructed"] == 2
    assert restore_primary(efit) == 10  # 8 installs removed, the primary's 2 k-files back
    assert sorted(p.name for p in (efit / "gfile").iterdir()) == []
    assert "PLASMA" in (efit / "kfile" / f"k0{SHOT}.00328").read_text()


def test_an_nc_mfile_is_installed_under_its_own_name_and_the_primary_copy_moved_aside(tmp_path):
    efit, primary = _tree(tmp_path, [328])
    outcome = {DEFAULT_PRESET: {328: {**PASS, "jmin": -0.5}}, H1W: {328: PASS}}
    # Write the primary first, then rename its m-file the way the current EFIT names it.
    _write_outputs(efit, 328, "primary", outcome[DEFAULT_PRESET][328])
    (efit / "mfile" / f"m0{SHOT}.00328").rename(efit / "mfile" / f"m0{SHOT}.00328.nc")
    log = _converged(328)

    def run_step(kfiles, step_dir):
        afiles, mfiles, gfiles, text = [], [], [], ""
        for k in kfiles:
            t = int(k.name.split(".")[-1])
            spec = outcome.get(step_dir.name, {}).get(t)
            text += _converged(t) if spec else _exhausted(t)
            a, m, g = _write_outputs(step_dir, t, step_dir.name, spec or {}, flat=True)
            m = m.rename(m.with_name(m.name + ".nc"))
            afiles.append(a), mfiles.append(m), gfiles.append(g)
        return text, afiles, mfiles, gfiles

    run_rampup_ladder(efit_dir=efit, primary_kfiles=primary, primary_log=log, run_step=run_step,
                      read_afile=lambda p: {**GOOD_A, **json.loads(p.read_text())}, read_mfile=lambda p: GOOD_M,
                      read_profile=_read_profile)
    assert sorted(p.name for p in (efit / "mfile").iterdir()) == [f"m0{SHOT}.00328.nc"]
    assert (efit / "mfile" / f"m0{SHOT}.00328.nc").read_text() == H1W
    restore_primary(efit)
    assert (efit / "mfile" / f"m0{SHOT}.00328.nc").read_text() == "primary"


def test_the_ladder_is_skipped_off_a_whole_millisecond_grid(tmp_path):
    efit, primary = _tree(tmp_path, [328, 329])
    half = primary[0].with_name(f"k0{SHOT}.00328_500")
    half.write_text(primary[0].read_text())
    calls = []
    record = run_rampup_ladder(efit_dir=efit, primary_kfiles=[*primary, half], primary_log="",
                               run_step=lambda k, d: calls.append(d) or ("", [], [], []),
                               read_afile=lambda p: {}, read_mfile=lambda p: {})
    assert calls == [] and record["eligible"] == 0 and "whole-millisecond" in record["skipped"]


def _generate_efit_ods_module():
    path = REPOSITORY / "workflow/automatic_pipeline_1_routine_data_processing/generate_efit_ods.py"
    spec = importlib.util.spec_from_file_location("pipeline1_generate_efit_ods", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_collection_stamps_the_ladder_preset_per_slice():
    from vaft.code.efit.presets import efit_preset
    from vaft.code.efit.status import EFITSliceStatus

    module = _generate_efit_ods_module()

    def status(ms):
        return EFITSliceStatus(shot=SHOT, time=ms / 1e3, runtime_ok=True, output_ok=True, numerical_ok=True,
                               physical_ok=True, overall_status="usable",
                               provenance={"case": f"0{SHOT}.{ms}",
                                           "configuration": {"scientific_sha256": "primary"}})

    ladder = {"ladder_version": "two_phase_v1", "slices": {
        f"k0{SHOT}.00329": {"preset": "rampup_h1_wide", "selected": "rampup_h1_wide", "status": "reconstructed",
                            "phase": 1, "flags": ["monotone_pressure_substitute"], "steps": [{"preset": "x"}]},
        f"k0{SHOT}.00330": {"preset": None, "selected": "vest_standard", "status": "primary", "phase": 1,
                            "flags": [], "steps": []},
        f"k0{SHOT}.00331": {"preset": "rampup_force_free", "status": "reconstructed", "steps": []},
    }}
    out = module.apply_ladder_provenance([status(329), status(330), status(331), status(400)], ladder)
    h1 = efit_preset("rampup_h1_wide")
    configuration = out[0].provenance["configuration"]
    assert configuration["efit_preset"] == "rampup_h1_wide"
    assert configuration["scientific_sha256"] == h1.scientific.sha256
    assert configuration["in1_overrides"] == h1.overrides and configuration["in1_overrides"]["KPPCUR"] == 1
    ladder_info = out[0].provenance["rampup_ladder"]
    assert ladder_info["status"] == "reconstructed" and ladder_info["phase"] == 1
    assert ladder_info["flags"] == ["monotone_pressure_substitute"] and ladder_info["ladder_version"] == "two_phase_v1"
    # STD selected: the primary's configuration stays, the ladder's verdict is stamped.
    assert out[1].provenance["configuration"] == {"scientific_sha256": "primary"}
    assert out[1].provenance["rampup_ladder"]["selected"] == "vest_standard"
    # A schema-1 record (FE/FF) still reads.
    assert out[2].provenance["configuration"]["efit_preset"] == "rampup_force_free"
    assert "in1_overrides" not in out[2].provenance["configuration"]
    assert out[3] == status(400)
    payload = json.loads(module.efit_collection_parameters(
        status="ok", slice_statuses=out, mapping_diagnostics=(), artifact_hashes={}, artifact_manifest={},
        rampup_ladder=module._ladder_summary({**ladder, "eligible": 3, "reconstructed": 2, "selected": 3,
                                              "gaps": []})))
    summary = payload["efit_collection"]["rampup_ladder"]
    assert summary["slice_presets"] == {f"k0{SHOT}.00329": "rampup_h1_wide", f"k0{SHOT}.00330": None,
                                        f"k0{SHOT}.00331": "rampup_force_free"}
    assert summary["ladder_version"] == "two_phase_v1" and summary["selected"] == 3
    assert module.apply_ladder_provenance([status(329)], None)[0] == status(329)


def test_mfile_fit_variables_unwraps_the_parsed_mfile():
    import numpy as np

    from vaft.code.efit.rampup_ladder import mfile_fit_variables
    from vaft.data.meqdsk import MEQDSK, MVariable

    m = MEQDSK(variables={"saimpi": MVariable(np.array([[2.0, 4.0]]), ("time", "magpri")),
                          "fwtmp2": MVariable(np.array([[1.0, 1.0]]), ("time", "magpri"))},
               dimensions={"time": 1}, attributes={})
    out = mfile_fit_variables(m)
    assert set(out) == {"saimpi", "fwtmp2"}
    judged = slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=out)
    assert judged["metrics"]["probe_reduced_chi2"] == 3.0


def _run_script(monkeypatch, tmp_path, primary_gfiles, installed):
    spec = importlib.util.spec_from_file_location(
        "run_efit_reconstruction_ladder_test",
        REPOSITORY / "workflow/automatic_pipeline_1_routine_data_processing/run_efit_reconstruction.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    efit = tmp_path / "efit"
    kfile = _kfile(efit / "kfile", 328, 150e3)
    (efit / "ladder" / RAMPUP_LADDER[0]).mkdir(parents=True)
    manifest = efit / "input" / "kfiles.txt"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(f"{kfile}\n", encoding="utf-8")
    executable = tmp_path / "efit.exe"
    executable.write_text("")

    class Result:
        returncode, stdout, stderr, parse_errors = 0, _exhausted(328), "", ()
        gfiles = tuple(primary_gfiles)
        afiles = mfiles = ()

    calls = []
    monkeypatch.setattr(module, "run_efit", lambda inputs, config: Result())
    def ladder(*a, **k):  # installs its g-files, as the real ladder does
        calls.append(a)
        for path in installed:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("installed")
        return tuple(installed)

    monkeypatch.setattr(module, "_ladder", ladder)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "run_efit_reconstruction.py", "--shot", str(SHOT), "--kfile-manifest", str(manifest),
        "--gfile-manifest", str(out / "gfiles.txt"), "--status", str(out / "status.txt"),
        "--artifact-manifest", str(out / "artifacts.json"), "--run", "true",
        "--executable", str(executable), "--rampup-ladder", "true"])
    out.mkdir()
    assert module.main() == 0
    return calls, (out / "status.txt").read_text(), (out / "gfiles.txt").read_text()


def test_the_run_stage_runs_the_ladder_when_the_default_converged_nowhere(monkeypatch, tmp_path):
    installed = tmp_path / "efit" / "gfile" / f"g0{SHOT}.00328"
    calls, status, gfiles = _run_script(monkeypatch, tmp_path, [], [installed])
    assert len(calls) == 1
    assert status.startswith("completed: returncode=0; gfiles=1")
    assert gfiles.strip() == str(installed)


def test_the_run_stage_reports_no_gfiles_when_the_ladder_recovers_nothing(monkeypatch, tmp_path):
    calls, status, gfiles = _run_script(monkeypatch, tmp_path, [], [])
    assert len(calls) == 1
    assert status.startswith("completed_no_gfiles")
    assert gfiles == ""


def test_virial_mismatch_flags_beta_p_or_li_beyond_the_tolerances():
    from vaft.code.efit.rampup_ladder import virial_mismatch

    assert virial_mismatch({"betap": 0.2, "li": 0.4}, {"beta_p": 0.21, "li": 0.39})["reasons"] == []
    reasons = virial_mismatch({"betap": -1.2, "li": 7.0}, {"beta_p": 0.15, "li": 0.4})["reasons"]
    assert len(reasons) == 2 and reasons[0].startswith("beta_p") and reasons[1].startswith("li")
    # A missing or non-finite value is not judged.
    assert virial_mismatch({"betap": 0.2}, {"beta_p": float("nan"), "li": 0.4})["reasons"] == []


def test_gfile_virial_reads_a_packaged_equilibrium():
    from vaft.code.efit.rampup_ladder import gfile_virial

    virial = gfile_virial(REPOSITORY / "vaft/data/efit/g039915.00319")
    assert 0.2 < virial["beta_p"] < 0.35 and 0.6 < virial["li"] < 0.8




def test_a_converged_primary_that_fails_the_acceptance_is_withdrawn_when_nothing_replaces_it(tmp_path):
    """#2583 section 1.3: a slice with no selection is left empty, whatever refused the primary."""
    efit, primary = _tree(tmp_path, [328, 329])
    reversed_current = {**PASS, "jmin": -0.2}
    outcome = {DEFAULT_PRESET: {328: reversed_current, 329: PASS}, H1W: {}, H1T: {}, H0W: {}, H0T: {}}
    record, _calls = _ladder(efit, primary, outcome)
    slices = _slices(record)
    assert slices[328]["selected"] is None and slices[328]["selection"] in ("gap", "undetermined")
    assert slices[328]["status"] == "withdrawn_unaccepted"
    assert not (efit / "gfile" / f"g0{SHOT}.00328").exists()
    assert (efit / "ladder/primary/gfile" / f"g0{SHOT}.00328").exists()
    assert slices[329]["status"] == "primary" and (efit / "gfile" / f"g0{SHOT}.00329").exists()
    restore_primary(efit)
    assert (efit / "gfile" / f"g0{SHOT}.00328").exists()
