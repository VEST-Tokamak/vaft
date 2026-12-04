"""The current-ramp ladder (#2546): eligibility, acceptance, installation and provenance, without EFIT."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from vaft.code.efit.presets import RAMPUP_LADDER
from vaft.code.efit.rampup_ladder import (
    LadderAcceptance,
    converged_by_time,
    kfile_plasma_current,
    ladder_eligible,
    restore_primary,
    run_rampup_ladder,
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


def test_eligibility_is_unconverged_and_no_later_than_the_peak_plus_4_ms(tmp_path):
    ip = {320: 50e3, 325: 120e3, 328: 150e3, 330: 160e3, 334: 158e3, 335: 155e3, 340: 120e3}
    kfiles = [_kfile(tmp_path, t, i) for t, i in ip.items()]
    verdicts = converged_by_time(_converged(325) + _exhausted(328) + _exhausted(334) + _exhausted(335))
    eligible = [int(p.name.split(".")[-1]) for p in ladder_eligible(kfiles, verdicts)]
    # 325 converged; 335 and 340 are past 330 + 4 ms; 320 and 330 have no verdict (unconverged).
    assert eligible == [320, 328, 330, 334]


def test_eligibility_runs_to_where_the_default_first_converges_after_the_peak(tmp_path):
    """42962: peak at 325 ms, the default converges from 332 ms, so 330 and 331 are eligible; 337 is ramp-down."""
    ip = {319: 25e3, 325: 202e3, 329: 187e3, 330: 188e3, 331: 163e3, 332: 129e3, 336: 73e3, 337: 44e3}
    kfiles = [_kfile(tmp_path, t, i) for t, i in ip.items()]
    log = (_exhausted(319) + _exhausted(325) + _exhausted(329) + _exhausted(330) + _exhausted(331)
           + _converged(332) + _converged(336) + _exhausted(337))
    eligible = [int(p.name.split(".")[-1]) for p in ladder_eligible(kfiles, converged_by_time(log))]
    assert eligible == [319, 325, 329, 330, 331]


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


def _ladder_tree(tmp_path):
    efit = tmp_path / "efit"
    ip = {328: 150e3, 329: 155e3, 330: 160e3, 340: 120e3}
    primary = [_kfile(efit / "kfile", t, i) for t, i in ip.items()]
    for kind in "gam":
        (efit / f"{kind}file").mkdir(parents=True)
        for t in ip:
            (efit / f"{kind}file" / f"{kind}0{SHOT}.00{t}").write_text("primary")
    for preset in RAMPUP_LADDER:
        for t, i in ip.items():
            _kfile(efit / "ladder" / preset / "kfile", t, i)
    return efit, primary


def test_the_ladder_installs_the_first_accepted_step_and_records_the_rest(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    primary_log = _exhausted(328) + _exhausted(329) + _exhausted(330) + _exhausted(340)
    # Step 1 converges 328 inboard and 329 outside the limiters; step 2 converges 329 inboard; 330 never converges.
    outcome = {
        "rampup_free_edge": {328: ("conv", 35.0), 329: ("conv", 80.0), 330: ("exh", 35.0)},
        "rampup_force_free": {329: ("conv", 34.0), 330: ("exh", 35.0)},
    }
    calls = []

    def run_step(kfiles, step_dir):
        preset = step_dir.name
        calls.append((preset, sorted(int(k.name.split(".")[-1]) for k in kfiles)))
        log, afiles, mfiles, gfiles = "", [], [], []
        for k in kfiles:
            t = int(k.name.split(".")[-1])
            state, rc = outcome[preset][t]
            log += _converged(t) if state == "conv" else _exhausted(t)
            for kind, bucket in (("a", afiles), ("m", mfiles), ("g", gfiles)):
                path = step_dir / f"{kind}0{SHOT}.00{t}"
                path.write_text(json.dumps({"rcntr": rc}) if kind == "a" else preset)
                bucket.append(path)
        return log, afiles, mfiles, gfiles

    record = run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary, primary_log=primary_log, run_step=run_step,
        read_afile=lambda p: {**GOOD_A, **json.loads(p.read_text())},
        read_mfile=lambda p: GOOD_M,
    )
    # 340 is past the peak (330) + 4 ms: never tried.
    assert calls == [("rampup_free_edge", [328, 329, 330]), ("rampup_force_free", [329, 330])]
    slices = {int(name.split(".")[-1]): entry for name, entry in record["slices"].items()}
    assert slices[328]["preset"] == "rampup_free_edge"
    assert slices[329]["preset"] == "rampup_force_free"
    assert [s["preset"] for s in slices[329]["steps"]] == ["rampup_free_edge", "rampup_force_free"]
    assert any("rcntr" in r for r in slices[329]["steps"][0]["reasons"])
    assert slices[330]["preset"] is None and slices[330]["status"] == "undetermined"
    assert record["eligible"] == 3 and record["reconstructed"] == 2
    # Installed over the primary's, the primary's kept aside.
    assert (efit / "gfile" / f"g0{SHOT}.00329").read_text() == "rampup_force_free"
    assert (efit / "ladder" / "primary" / "gfile" / f"g0{SHOT}.00329").read_text() == "primary"
    assert (efit / "gfile" / f"g0{SHOT}.00330").read_text() == "primary"
    assert "PLASMA" in (efit / "kfile" / f"k0{SHOT}.00328").read_text()


def _always_converging_step(rc=35.0):
    def run_step(kfiles, step_dir):
        log, afiles, mfiles, gfiles = "", [], [], []
        for k in kfiles:
            t = int(k.name.split(".")[-1])
            log += _converged(t)
            for kind, bucket in (("a", afiles), ("m", mfiles), ("g", gfiles)):
                path = step_dir / f"{kind}0{SHOT}.00{t}"
                path.write_text(json.dumps({"rcntr": rc}) if kind == "a" else step_dir.name)
                bucket.append(path)
        return log, afiles, mfiles, gfiles
    return run_step


def _run(efit, primary, run_step, read_afile=None):
    return run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary,
        primary_log=_exhausted(328) + _exhausted(329) + _exhausted(330) + _exhausted(340),
        run_step=run_step, read_afile=read_afile or (lambda p: {**GOOD_A, **json.loads(p.read_text())}),
        read_mfile=lambda p: GOOD_M,
    )


def test_restore_primary_undoes_an_earlier_install_so_a_rerun_starts_from_the_default(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    original = (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    (efit / "kfile" / f"k0{SHOT}.00328").write_text(original + "! primary marker\n")
    _run(efit, primary, _always_converging_step())
    assert (efit / "gfile" / f"g0{SHOT}.00328").read_text() == "rampup_free_edge"
    assert "primary marker" not in (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    # A second install of the same slice (no restore in between) keeps the primary's copy.
    _run(efit, primary, _always_converging_step())
    assert "primary marker" in (efit / "ladder/primary/kfile" / f"k0{SHOT}.00328").read_text()
    assert restore_primary(efit) == 24  # k, g, a, m for 328, 329, 330: 12 installs removed, 12 moved back
    assert "primary marker" in (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    assert (efit / "gfile" / f"g0{SHOT}.00328").read_text() == "primary"
    assert not (efit / "ladder/primary").exists()
    assert restore_primary(efit) == 0


def test_a_failed_step_or_unreadable_output_rejects_slices_instead_of_raising(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    good = _always_converging_step()

    def run_step(kfiles, step_dir):
        if step_dir.name == "rampup_free_edge":
            raise RuntimeError("EFIT timed out")
        return good(kfiles, step_dir)

    def read_afile(path):
        if path.name.endswith("329"):
            raise ValueError("could not convert string to float: '****************'")
        return {**GOOD_A, **json.loads(path.read_text())}

    record = _run(efit, primary, run_step, read_afile)
    slices = {int(name.split(".")[-1]): entry for name, entry in record["slices"].items()}
    assert all("step failed" in s["steps"][0]["reasons"][0] for s in slices.values())
    assert slices[328]["preset"] == slices[330]["preset"] == "rampup_force_free"
    assert slices[329]["preset"] is None
    assert any("a-file unreadable" in r for r in slices[329]["steps"][1]["reasons"])
    assert (efit / "gfile" / f"g0{SHOT}.00329").read_text() == "primary"


def test_the_ladder_is_skipped_off_a_whole_millisecond_grid(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    half = primary[0].with_name(f"k0{SHOT}.00328_500")
    half.write_text(primary[0].read_text())
    calls = []
    record = _run(efit, [*primary, half], lambda k, d: calls.append(d) or ("", [], [], []))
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

    ladder = {"slices": {
        f"k0{SHOT}.00329": {"preset": "rampup_force_free", "status": "reconstructed", "steps": [{"preset": "x"}]},
        f"k0{SHOT}.00330": {"preset": None, "status": "undetermined", "steps": []},
    }}
    out = module.apply_ladder_provenance([status(329), status(330), status(400)], ladder)
    force_free = efit_preset("rampup_force_free").scientific
    assert out[0].provenance["configuration"]["efit_preset"] == "rampup_force_free"
    assert out[0].provenance["configuration"]["scientific_sha256"] == force_free.sha256
    assert out[0].provenance["rampup_ladder"]["status"] == "reconstructed"
    assert out[1].provenance["configuration"]["scientific_sha256"] == "primary"
    assert out[1].provenance["rampup_ladder"]["status"] == "undetermined"
    assert out[2] == status(400)
    payload = json.loads(module.efit_collection_parameters(
        status="ok", slice_statuses=out, mapping_diagnostics=(), artifact_hashes={}, artifact_manifest={},
        rampup_ladder=module._ladder_summary({**ladder, "eligible": 2, "reconstructed": 1})))
    presets = payload["efit_collection"]["rampup_ladder"]["slice_presets"]
    assert presets == {f"k0{SHOT}.00329": "rampup_force_free", f"k0{SHOT}.00330": None}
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


def test_restore_primary_removes_installs_where_the_primary_wrote_nothing(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    for kind in "gam":  # the default converged nowhere: no g-, a- or m-files
        for path in (efit / f"{kind}file").iterdir():
            path.unlink()
    record = _run(efit, primary, _always_converging_step())
    assert record["reconstructed"] == 3
    assert (efit / "gfile" / f"g0{SHOT}.00328").read_text() == "rampup_free_edge"
    _run(efit, primary, _always_converging_step())  # a second install keeps the primary's k-files
    assert restore_primary(efit) == 15  # 12 installs removed, the primary's 3 k-files back
    assert sorted(p.name for p in (efit / "gfile").iterdir()) == []
    assert sorted(p.name for p in (efit / "afile").iterdir()) == []
    assert "PLASMA" in (efit / "kfile" / f"k0{SHOT}.00328").read_text()
    assert not (efit / "ladder/primary").exists()


def _run_script(monkeypatch, tmp_path, primary_gfiles, installed):
    spec = importlib.util.spec_from_file_location(
        "run_efit_reconstruction_ladder_test",
        REPOSITORY / "workflow/automatic_pipeline_1_routine_data_processing/run_efit_reconstruction.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    efit = tmp_path / "efit"
    kfile = _kfile(efit / "kfile", 328, 150e3)
    (efit / "ladder" / "rampup_free_edge").mkdir(parents=True)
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


def test_an_nc_mfile_is_installed_under_its_own_name_and_the_primary_copy_moved_aside(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    for path in (efit / "mfile").iterdir():  # the current EFIT writes m0SHOT.0TTTT.nc
        path.rename(path.with_name(path.name + ".nc"))
    step = _always_converging_step()

    def run_step(kfiles, step_dir):
        log, afiles, mfiles, gfiles = step(kfiles, step_dir)
        renamed = []
        for path in mfiles:
            path.rename(path.with_name(path.name + ".nc"))
            renamed.append(path.with_name(path.name + ".nc"))
        return log, afiles, renamed, gfiles

    _run(efit, primary, run_step)
    names = sorted(p.name for p in (efit / "mfile").iterdir())
    assert names == [f"m0{SHOT}.00{t}.nc" for t in (328, 329, 330, 340)]  # one file per case
    assert (efit / "mfile" / f"m0{SHOT}.00328.nc").read_text() == "rampup_free_edge"
    assert restore_primary(efit) == 24
    assert all((efit / "mfile" / name).read_text() == "primary" for name in names)


def test_a_converged_primary_with_negative_beta_p_goes_to_the_ladder_or_is_withdrawn(tmp_path):
    """49302 (2026-12-04): a converged default slice with beta_p < 0 is a failure, wherever it lies."""
    efit, primary = _ladder_tree(tmp_path)
    for t, betap in ((328, -0.2), (329, 0.1), (330, 0.1), (340, -0.3)):
        (efit / "afile" / f"a0{SHOT}.00{t}").write_text(json.dumps({"betap": betap}))
    primary_log = _converged(328) + _converged(329) + _converged(330) + _converged(340)
    calls = []

    def run_step(kfiles, step_dir):
        times = sorted(int(k.name.split(".")[-1]) for k in kfiles)
        calls.append((step_dir.name, times))
        log, afiles, mfiles, gfiles = "", [], [], []
        for t in times:
            log += _converged(t) if t == 328 else _exhausted(t)
            for kind, bucket in (("a", afiles), ("m", mfiles), ("g", gfiles)):
                path = step_dir / f"{kind}0{SHOT}.00{t}"
                path.write_text(json.dumps({"betap": 0.0}) if kind == "a" else step_dir.name)
                bucket.append(path)
        return log, afiles, mfiles, gfiles

    record = run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary, primary_log=primary_log, run_step=run_step,
        read_afile=lambda p: {**GOOD_A, **json.loads(p.read_text())}, read_mfile=lambda p: GOOD_M,
    )
    # 340 is past the peak window but still eligible: its beta_p is negative.
    assert calls == [("rampup_free_edge", [328, 340]), ("rampup_force_free", [340])]
    assert record["negative_beta_p"] == [328, 340]
    slices = {int(name.split(".")[-1]): entry for name, entry in record["slices"].items()}
    assert slices[328]["primary"]["negative_beta_p"] and slices[328]["preset"] == "rampup_free_edge"
    assert slices[340]["status"] == "withdrawn_negative_beta_p"
    assert record["withdrawn"] == [f"k0{SHOT}.00340"]
    # The withdrawn slice has no g-, a- or m-file for the collection; its k-file stays.
    for kind in "gam":
        assert not (efit / f"{kind}file" / f"{kind}0{SHOT}.00340").exists()
        assert (efit / "ladder/primary" / f"{kind}file" / f"{kind}0{SHOT}.00340").exists()
    assert (efit / "kfile" / f"k0{SHOT}.00340").exists()
    assert (efit / "gfile" / f"g0{SHOT}.00329").read_text() == "primary"
    restore_primary(efit)
    assert json.loads((efit / "afile" / f"a0{SHOT}.00340").read_text()) == {"betap": -0.3}
    assert (efit / "gfile" / f"g0{SHOT}.00340").read_text() == "primary"


def test_a_negative_beta_p_slice_keeps_the_window_it_ends_and_rounding_is_not_negative(tmp_path):
    """Cold review: marking the slice unconverged must not move the eligibility window."""
    efit, primary = _ladder_tree(tmp_path)
    # Peak at 330 (unconverged); 340 converged with beta_p < 0; 329 converged at rounding.
    for t, betap in ((328, 0.1), (329, -2e-4), (330, 0.1), (340, -0.3)):
        (efit / "afile" / f"a0{SHOT}.00{t}").write_text(json.dumps({"betap": betap}))
    primary_log = _exhausted(328) + _converged(329) + _exhausted(330) + _converged(340)
    calls = []

    def run_step(kfiles, step_dir):
        calls.append((step_dir.name, sorted(int(k.name.split(".")[-1]) for k in kfiles)))
        return "", [], [], []

    record = run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary, primary_log=primary_log, run_step=run_step,
        read_afile=lambda p: {**GOOD_A, **json.loads(p.read_text())}, read_mfile=lambda p: GOOD_M,
    )
    # The window ends at 340, the first slice EFIT reported converged after the peak (330);
    # 329 (beta_p -2e-4, force-free rounding) is not negative and stays converged.
    assert calls[0] == ("rampup_free_edge", [328, 330, 340])
    assert record["negative_beta_p"] == [340]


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


def test_a_rise_slice_failing_the_virial_check_goes_to_the_ladder_or_is_withdrawn(tmp_path):
    """2026-12-04: before the Ip peak, a converged default slice that disagrees with its own virial is unphysical."""
    efit, primary = _ladder_tree(tmp_path)  # Ip peak at 330
    for t in (328, 329, 330, 340):
        (efit / "afile" / f"a0{SHOT}.00{t}").write_text(json.dumps({"betap": 0.2, "li": 0.4}))
    # The primary g-files' virial: 328 and 329 inconsistent, 340 too (but after the peak).
    virial_of = {"primary": {328: (0.2, 5.0), 329: (1.5, 0.4), 330: (0.2, 0.4), 340: (0.2, 5.0)}}
    primary_log = _converged(328) + _converged(329) + _exhausted(330) + _converged(340)
    calls = []

    def run_step(kfiles, step_dir):
        times = sorted(int(k.name.split(".")[-1]) for k in kfiles)
        calls.append((step_dir.name, times))
        log, afiles, mfiles, gfiles = "", [], [], []
        for t in times:
            log += _converged(t)
            for kind, bucket in (("a", afiles), ("m", mfiles), ("g", gfiles)):
                path = step_dir / f"{kind}0{SHOT}.00{t}"
                path.write_text(json.dumps({"betap": 0.0, "li": 0.3}) if kind == "a" else step_dir.name)
                bucket.append(path)
        return log, afiles, mfiles, gfiles

    def read_virial(gfile):
        t = int(gfile.name.split(".")[-1])
        source = gfile.read_text()
        if source == "primary":
            bp, li = virial_of["primary"][t]
        elif source == "rampup_free_edge":
            bp, li = (0.0, 0.3) if t in (328, 330) else (0.0, 2.0)  # 329's free-edge solution is itself inconsistent
        else:
            bp, li = (0.0, 2.0)
        return {"beta_p": bp, "li": li}

    record = run_rampup_ladder(
        efit_dir=efit, primary_kfiles=primary, primary_log=primary_log, run_step=run_step,
        read_afile=lambda p: {**GOOD_A, **json.loads(p.read_text())}, read_mfile=lambda p: GOOD_M,
        read_virial=read_virial,
    )
    assert record["virial_check"] and record["virial_inconsistent"] == [328, 329]
    assert calls == [("rampup_free_edge", [328, 329, 330]), ("rampup_force_free", [329])]
    slices = {int(name.split(".")[-1]): entry for name, entry in record["slices"].items()}
    assert slices[328]["primary"]["virial_inconsistent"] and slices[328]["preset"] == "rampup_free_edge"
    assert any(r.startswith("li") for r in slices[328]["primary"]["virial_reasons"])
    assert any("virial" in r for r in slices[329]["steps"][0]["reasons"])
    assert slices[329]["status"] == "withdrawn_virial_inconsistent"
    assert not (efit / "gfile" / f"g0{SHOT}.00329").exists()
    # 330 was unconverged, not judged by the virial: undetermined, kept as before.
    assert slices[330]["preset"] == "rampup_free_edge"
    # 340 is after the peak: not judged, not touched.
    assert f"k0{SHOT}.00340" not in record["slices"]
    assert (efit / "gfile" / f"g0{SHOT}.00340").read_text() == "primary"


def test_without_a_virial_reader_the_ladder_does_not_judge_the_virial(tmp_path):
    efit, primary = _ladder_tree(tmp_path)
    record = _run(efit, primary, _always_converging_step())
    assert record["virial_check"] is False and record["virial_inconsistent"] == []
