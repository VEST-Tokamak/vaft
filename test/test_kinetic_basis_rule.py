"""The kinetic basis rule (#2583 section 2): candidate order, fallback, pressure floor, R_out guard, twin."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from omas import ODS

import vaft.code.efit.kinetic as kinetic
import vaft.omas.vest_upstream as vu
from vaft.code.efit.presets import (
    DEFAULT_PRESET,
    H0_THIN_IN1,
    H0_WIDE_IN1,
    KINETIC_BASIS_FALLBACK,
    KINETIC_BASIS_ORDER,
    KINETIC_BASIS_VERSION,
    efit_preset,
)
from vaft.code.efit.rampup_ladder import slice_acceptance

GOOD_A = {"ipmhd": 95e3, "ipmeas": 100e3, "rcntr": 35.0, "li": 0.3, "betap": 0.0}
GOOD_M = {"saimpi": [2.0, 4.0, 0.0], "fwtmp2": [1.0, 1.0, 0.0], "saisil": [1.0, 3.0], "fwtsi": [1.0, 1.0],
          "fwtdia": [1.0], "diamag": [1.0e-4], "cdflux": [0.9e-4], "sigdia": [0.2e-4]}


# --- presets ---------------------------------------------------------------------------------

def test_the_candidate_order_is_the_decided_one():
    assert KINETIC_BASIS_ORDER == ("kinetic_p3f2", "rampup_h2_wide", "rampup_h2_thin", DEFAULT_PRESET)
    assert KINETIC_BASIS_FALLBACK == ("rampup_h1_wide", "rampup_h1_thin")
    assert KINETIC_BASIS_VERSION == "kinetic_basis_v1"


def test_every_candidate_is_an_in1_override_of_the_default_with_a_pressure_basis():
    base = efit_preset(DEFAULT_PRESET).scientific
    for name in (*KINETIC_BASIS_ORDER, *KINETIC_BASIS_FALLBACK):
        preset = efit_preset(name)
        assert preset.scientific == base, name
        assert not preset.pressure_free and preset.kppcur > 0, name


def test_p3f2_keeps_both_edge_zeros():
    assert dict(efit_preset("kinetic_p3f2").overrides) == {"KPPCUR": 3, "KFFCUR": 2, "PCURBD": 1, "FCURBD": 1}


@pytest.mark.parametrize("name, h0", [("rampup_h2_wide", H0_WIDE_IN1), ("rampup_h2_thin", H0_THIN_IN1)])
def test_h2_is_the_h0_taper_with_the_standard_pressure_basis(name, h0):
    overrides = dict(efit_preset(name).overrides)
    expected = {**dict(h0), "KPPCUR": 2, "PCURBD": 1}
    assert overrides == expected


# --- selection -------------------------------------------------------------------------------

def _judge(accepting):
    seen = []

    def judge(preset):
        seen.append(preset)
        return {"accepted": preset in accepting, "outcome": "accepted" if preset in accepting else "rejected"}
    return judge, seen


def test_the_first_accepted_candidate_is_kept_and_later_ones_are_not_run():
    judge, seen = _judge({"rampup_h2_thin", DEFAULT_PRESET})
    chosen = kinetic.select_kinetic_basis(judge)
    assert chosen["preset"] == "rampup_h2_thin" and chosen["flags"] == []
    assert seen == ["kinetic_p3f2", "rampup_h2_wide", "rampup_h2_thin"]
    assert [c["preset"] for c in chosen["candidates"]] == seen


def test_an_h1_selection_is_flagged_fallback():
    judge, seen = _judge({"rampup_h1_thin"})
    chosen = kinetic.select_kinetic_basis(judge)
    assert chosen["preset"] == "rampup_h1_thin" and chosen["flags"] == ["fallback"]
    assert seen == [*KINETIC_BASIS_ORDER, *KINETIC_BASIS_FALLBACK]


def test_nothing_passing_selects_nothing():
    judge, seen = _judge(set())
    chosen = kinetic.select_kinetic_basis(judge)
    assert chosen["preset"] is None and chosen["flags"] == [] and len(chosen["candidates"]) == 6


# --- acceptance: the pressure floor ----------------------------------------------------------

def test_the_edge_anchor_sigma_is_the_floor():
    points = SimpleNamespace(rpress=[0.3, 0.5, -1.0], pressr=[100.0, 80.0, 0.0], sigpre=[10.0, 8.0, 7.5])
    assert kinetic.edge_anchor_sigma(points) == 7.5
    assert kinetic.edge_anchor_sigma(SimpleNamespace(rpress=[0.3], pressr=[100.0], sigpre=[10.0])) is None
    assert kinetic.edge_anchor_sigma(None) is None


def test_the_pressure_may_go_down_to_minus_the_floor():
    profile = {"p_min_frac": -0.01, "p_max_pa": 1000.0, "J_min_frac": 0.05, "rout_m": 0.7}  # p_min = -10 Pa

    def accepted(**kw):
        return slice_acceptance(verdict={"converged": True}, afile_scalars=GOOD_A, mfile_variables=GOOD_M,
                                profile=profile, **kw)
    assert not accepted()["accepted"]                      # the magnetic rule: no negative pressure
    judged = accepted(pressure_floor_pa=50.0)
    assert judged["accepted"], judged["reasons"]
    assert judged["metrics"]["p_min_pa"] == pytest.approx(-10.0)
    judged = accepted(pressure_floor_pa=5.0)
    assert not judged["accepted"] and judged["reasons"][0].startswith("positivity: p min")
    # The floor relaxes only the pressure: a reversed current still fails.
    profile["J_min_frac"] = -0.1
    assert not accepted(pressure_floor_pa=50.0)["accepted"]


# --- the ladder run --------------------------------------------------------------------------

BASE_KFILE = " &IN1\n  KPPCUR = 2\n  KFFCUR = 2\n  PCURBD = 1\n  FCURBD = 1\n  ICONVR = 2\n /\n"


def _ladder_run(tmp_path, monkeypatch, verdicts, *, rout=None):
    """run_kinetic_basis_ladder with EFIT replaced: `verdicts` maps a preset to accepted True/False."""
    points = SimpleNamespace(rpress=[0.3, -1.0], pressr=[100.0, 0.0], sigpre=[10.0, 5.0])
    monkeypatch.setattr(kinetic, "build_kinetic_core_profiles", lambda ods, geq, time_ms, **kw: ods)
    monkeypatch.setattr(kinetic, "_resolve_efit_executable", lambda config: Path("/bin/efit"))
    monkeypatch.setattr(kinetic, "prepare_kinetic_efit_inputs", lambda ods, geq, config: kinetic.KineticEFITInputs(
        workdir=Path(config.workdir), base_kfile_text=BASE_KFILE, points=points,
        kfiles=(Path(config.workdir) / "k039915.00315",)))
    monkeypatch.setattr(kinetic, "inject_pressure_constraint", lambda text, pts, encoding: text + "PRESSURE\n")
    runs = []

    def run(text, workdir, kname, config, exe):
        runs.append((workdir.name, text, kname))
        return SimpleNamespace(name=workdir.name)

    def judge(efit_result, *, preset, pressure_floor_pa, criteria=None):
        twin = efit_result.name.endswith("_twin")
        ok = True if twin else verdicts.get(preset, False)
        return {"accepted": ok, "outcome": "accepted" if ok else "rejected", "reasons": [] if ok else ["x"],
                "metrics": {"rout_m": (rout or {}).get(preset, 0.70), "chisq": 3.0, "beta_p": 0.2},
                "gfile": str(tmp_path / f"g_{efit_result.name}"), "floor": pressure_floor_pa}

    monkeypatch.setattr(kinetic, "_run_kfile_text", run)
    monkeypatch.setattr(kinetic, "judge_kinetic_solution", judge)
    config = kinetic.KineticEFITConfig(workdir=tmp_path, shot=39915, time_ms=315.0, efit_preset="routine")
    return runs, config


def test_each_candidate_runs_its_overrides_with_the_pressure_rows(tmp_path, monkeypatch):
    runs, config = _ladder_run(tmp_path, monkeypatch, {"rampup_h2_wide": True})
    chain = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=config, magnetic_rout_m=0.71)
    basis = chain["basis"]
    assert basis["preset"] == "rampup_h2_wide" and basis["flags"] == []
    assert basis["pressure_floor_pa"] == 5.0 and basis["version"] == KINETIC_BASIS_VERSION
    assert [r[0] for r in runs] == ["kinetic_p3f2", "rampup_h2_wide", "rampup_h2_wide_twin"]
    p3f2_text, h2_text, twin_text = (r[1] for r in runs)
    assert p3f2_text == efit_preset("kinetic_p3f2").kfile_text(BASE_KFILE) + "PRESSURE\n"
    assert h2_text == efit_preset("rampup_h2_wide").kfile_text(BASE_KFILE) + "PRESSURE\n"
    # The twin is the same preset without the pressure rows.
    assert twin_text == efit_preset("rampup_h2_wide").kfile_text(BASE_KFILE)
    assert basis["twin"]["preset"] == "rampup_h2_wide" and basis["twin"]["accepted"]
    assert all(r[2] == "k039915.00315" for r in runs)
    result = chain["kinetic_efit"]
    assert result.converged and result.scale == 1.0 and result.gfile == tmp_path / "g_rampup_h2_wide"
    assert [c["preset"] for c in basis["candidates"]] == ["kinetic_p3f2", "rampup_h2_wide"]
    assert all("gfile" not in c for c in basis["candidates"])


def test_a_kinetic_rout_far_from_the_magnetic_one_is_flagged_review(tmp_path, monkeypatch):
    _, config = _ladder_run(tmp_path, monkeypatch, {"rampup_h1_wide": True}, rout={"rampup_h1_wide": 0.62})
    basis = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=config, magnetic_rout_m=0.70)["basis"]
    assert basis["preset"] == "rampup_h1_wide" and basis["flags"] == ["fallback", "review"]
    assert basis["rout_m"] == 0.62 and basis["magnetic_rout_m"] == 0.70


def test_within_the_guard_there_is_no_review(tmp_path, monkeypatch):
    _, config = _ladder_run(tmp_path, monkeypatch, {DEFAULT_PRESET: True}, rout={DEFAULT_PRESET: 0.66})
    basis = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=config, magnetic_rout_m=0.70)["basis"]
    assert basis["preset"] == DEFAULT_PRESET and basis["flags"] == []


def test_no_passing_candidate_is_an_unconverged_result_with_every_verdict(tmp_path, monkeypatch):
    runs, config = _ladder_run(tmp_path, monkeypatch, {})
    chain = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=config, twin=True)
    assert not chain["kinetic_efit"].converged and chain["kinetic_efit"].gfile is None
    assert chain["basis"]["preset"] is None and len(chain["basis"]["candidates"]) == 6
    assert not any(name.endswith("_twin") for name, _, _ in runs)


def test_a_crashing_candidate_is_rejected_and_the_next_is_tried(tmp_path, monkeypatch):
    _, config = _ladder_run(tmp_path, monkeypatch, {"rampup_h2_wide": True})
    original = kinetic._run_kfile_text

    def run(text, workdir, kname, config, exe):
        if workdir.name == "kinetic_p3f2":
            raise OSError("disk")
        return original(text, workdir, kname, config, exe)

    monkeypatch.setattr(kinetic, "_run_kfile_text", run)
    basis = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=config)["basis"]
    assert basis["preset"] == "rampup_h2_wide"
    assert basis["candidates"][0]["outcome"] == "not_converged" and "disk" in basis["candidates"][0]["reasons"][0]


def test_without_an_executable_the_ladder_is_skipped(tmp_path, monkeypatch):
    _ladder_run(tmp_path, monkeypatch, {})
    monkeypatch.setattr(kinetic, "_resolve_efit_executable", lambda config: None)
    chain = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=kinetic.KineticEFITConfig(
        workdir=tmp_path, shot=1, time_ms=315.0))
    assert chain["kinetic_efit"].status == "skipped" and chain["basis"]["preset"] is None


# --- the stage -------------------------------------------------------------------------------

def _stage(tmp_path, monkeypatch, basis):
    import vaft.data.eqdsk as eqdsk
    import vaft.process.equilibrium as process_equilibrium

    paths = {name: tmp_path / f"{name}.json" for name in ("core_profiles", "constraints", "efit")}
    for path in paths.values():
        path.write_text("{}")
    profiles = ODS(consistency_check=False)
    profiles["core_profiles.time"] = np.array([0.315])
    profiles["thomson_scattering.time"] = np.array([0.315])
    constraints = ODS(consistency_check=False)
    constraints["equilibrium.time"] = np.array([0.315])
    solution = ODS(consistency_check=False)
    solution["equilibrium.time"] = np.array([0.315])
    solution["equilibrium.time_slice.0.global_quantities.ip"] = 1.0
    solution["equilibrium.code.parameters"] = json.dumps({"efit_collection": {"slice_statuses": [
        {"time": 0.315, "overall_status": "usable",
         "provenance": {"configuration": {"efit_preset": "rampup_h1_thin"}}}]}})
    products = {str(paths["core_profiles"]): profiles, str(paths["constraints"]): constraints,
                str(paths["efit"]): solution}
    monkeypatch.setattr(vu, "load_ods", lambda path: (products[str(path)], {}))
    monkeypatch.setattr(process_equilibrium, "as_equilibrium", lambda sol, time_index: time_index)
    monkeypatch.setattr(eqdsk, "from_equilibrium", lambda index: {"RBBBS": np.array([0.2, 0.69, np.nan])})
    monkeypatch.setattr(eqdsk, "to_omas", lambda geq, ods: ods)
    monkeypatch.setattr(vu, "read_geqdsk_file", lambda path: path)
    seen = {}

    def fake_ladder(ods, geq, time_ms, *, efit_config, magnetic_rout_m):
        seen.update(efit_preset=efit_config.efit_preset, magnetic_rout_m=magnetic_rout_m)
        converged = basis["preset"] is not None
        return {"kinetic_efit": SimpleNamespace(status="ok", converged=converged, scale=1.0, chi2=2.0,
                                                reason="" if converged else "no kinetic basis passed the acceptance",
                                                gfile="g" if converged else None),
                "basis": basis}

    def no_chain(*args, **kwargs):
        raise AssertionError("the ladder must not fall back to the single-run chain")

    monkeypatch.setattr(kinetic, "run_kinetic_basis_ladder", fake_ladder)
    monkeypatch.setattr(kinetic, "run_kinetic_chain", no_chain)
    kwargs = dict(shot=39915, stage="electron_efit", core_profiles_product=paths["core_profiles"],
                  constraints_product=paths["constraints"], efit_product=paths["efit"],
                  workdir=tmp_path / "work", dilution="none")
    return kwargs, seen


def test_the_stage_defaults_to_the_basis_rule_and_records_all_three_presets(tmp_path, monkeypatch):
    basis = {"version": KINETIC_BASIS_VERSION, "preset": "kinetic_p3f2", "flags": ["review"],
             "candidates": [{"preset": "kinetic_p3f2", "accepted": True}], "rout_m": 0.62,
             "magnetic_rout_m": 0.69, "pressure_floor_pa": 5.0,
             "twin": {"preset": "kinetic_p3f2", "accepted": True, "metrics": {"beta_p": 0.1}}}
    kwargs, seen = _stage(tmp_path, monkeypatch, basis)
    out, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert manifest["status"] == "success", manifest.get("error")
    assert seen == {"efit_preset": None, "magnetic_rout_m": 0.69}
    configuration = manifest["configuration"]
    assert configuration["kinetic_basis_rule"] == "ladder"
    assert configuration["magnetic_efit_preset"] == "rampup_h1_thin"
    assert configuration["efit_preset"]["name"] == "kinetic_p3f2"
    assert configuration["kinetic_basis"] == basis
    recorded = json.loads(str(out["equilibrium.code.parameters"]))["kinetic_efit"]
    assert recorded["efit_preset"]["name"] == "kinetic_p3f2"
    assert recorded["kinetic_basis"]["magnetic_preset"] == "rampup_h1_thin"
    assert recorded["kinetic_basis"]["kinetic_preset"] == "kinetic_p3f2"
    assert recorded["kinetic_basis"]["twin"]["preset"] == "kinetic_p3f2"
    assert recorded["kinetic_basis"]["flags"] == ["review"]


def test_the_stage_records_no_output_when_no_basis_passes(tmp_path, monkeypatch):
    basis = {"version": KINETIC_BASIS_VERSION, "preset": None, "flags": [], "candidates": []}
    kwargs, _ = _stage(tmp_path, monkeypatch, basis)
    _, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert manifest["status"] == "no_output"
    assert manifest["error"] == "no kinetic basis passed the acceptance"
    assert manifest["configuration"]["efit_preset"] is None  # nothing chosen


def test_a_named_preset_with_the_basis_rule_is_refused():
    with pytest.raises(ValueError, match="kinetic_basis='magnetic'"):
        vu.build_kinetic_efit_ods(shot=1, stage="kinetic_efit", core_profiles_product="a", constraints_product="b",
                                  efit_product="c", efit_preset="routine")
    with pytest.raises(ValueError, match="needs encoding='raw6'"):
        vu.build_kinetic_efit_ods(shot=1, stage="kinetic_efit", core_profiles_product="a", constraints_product="b",
                                  efit_product="c", encoding="spline")
    with pytest.raises(ValueError, match="kinetic_basis must be one of"):
        vu.build_kinetic_efit_ods(shot=1, stage="kinetic_efit", core_profiles_product="a", constraints_product="b",
                                  efit_product="c", kinetic_basis="both")


def test_an_unrecorded_magnetic_preset_is_recorded_as_none(tmp_path, monkeypatch):
    basis = {"version": KINETIC_BASIS_VERSION, "preset": DEFAULT_PRESET, "flags": [], "candidates": []}
    kwargs, _ = _stage(tmp_path, monkeypatch, basis)

    def load(path, _load=vu.load_ods):
        ods, meta = _load(path)
        if "equilibrium.code.parameters" in ods:
            ods["equilibrium.code.parameters"] = json.dumps({"efit_collection": {"slice_statuses": [
                {"time": 0.315, "overall_status": "usable"}]}})
        return ods, meta

    monkeypatch.setattr(vu, "load_ods", load)
    out, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert manifest["status"] == "success", manifest.get("error")
    recorded = json.loads(str(out["equilibrium.code.parameters"]))["kinetic_efit"]["kinetic_basis"]
    assert recorded["magnetic_preset"] is None and recorded["kinetic_preset"] == DEFAULT_PRESET


def test_a_candidate_whose_kfile_cannot_be_built_is_rejected_not_raised(tmp_path, monkeypatch):
    _, config = _ladder_run(tmp_path, monkeypatch, {"rampup_h2_wide": True})

    def inject(text, pts, encoding):
        if "KPPCUR = 3" in text:
            raise RuntimeError("no &IN1 block")
        return text + "PRESSURE\n"

    monkeypatch.setattr(kinetic, "inject_pressure_constraint", inject)
    basis = kinetic.run_kinetic_basis_ladder(ODS(), {}, 315.0, efit_config=config)["basis"]
    assert basis["preset"] == "rampup_h2_wide"
    assert "k-file not built" in basis["candidates"][0]["reasons"][0]
    assert basis["candidates"][0]["outcome"] == "kfile_failed"


def test_the_magnetic_rout_is_the_boundary_s_max_r():
    assert vu._boundary_rout_m({"RBBBS": np.array([0.2, 0.69, np.nan])}) == pytest.approx(0.69)
    assert vu._boundary_rout_m({}) is None
    assert vu._boundary_rout_m({"RBBBS": np.array([np.nan])}) is None


def test_the_judge_reads_the_real_efit_outputs():
    """judge_kinetic_solution on a packaged a-/g-file pair: convergence, metrics and the floor reach the verdict."""
    data = Path(vu.__file__).resolve().parents[1] / "data" / "efit"
    log = (" r=  0 t=   319 it=  1 chi2=2.07E+02 zm= 5.96E-08 err=4.273E+00\n"
           " r=  0 t=   319 it=  2 chi2=7.44E+01 zm= 1.70E-07 err=8.523E-05\n"
           "WARNING in fit at r=  0, t=   319: iconvr=2 satisfied, exiting\n")
    run = SimpleNamespace(stdout=log, stderr="", gfiles=[data / "g039915.00319"], afiles=[data / "a039915.00319"],
                          mfiles=[])
    judged = kinetic.judge_kinetic_solution(run, preset=DEFAULT_PRESET, pressure_floor_pa=1.0e9)
    metrics = judged["metrics"]
    assert judged["exit_path"] is not None and judged["gfile"].endswith("g039915.00319")
    assert 0.6 < metrics["rout_m"] < 0.77 and metrics["chisq"] is not None
    assert metrics["p_min_pa"] is not None  # the floor path was taken
    # No m-file: the probe/loop fit cannot be judged, so the candidate is refused, not crashed.
    assert not judged["accepted"] and any("probe chi2" in r for r in judged["reasons"])
    assert not any(r.startswith("positivity: p min") for r in judged["reasons"])  # within a huge floor
    # Two g-files cannot be matched to one candidate: refused.
    run.gfiles = [data / "g039915.00319", data / "g039915.00317"]
    assert "no g-file" in kinetic.judge_kinetic_solution(run, preset=DEFAULT_PRESET, pressure_floor_pa=None)["reasons"]
