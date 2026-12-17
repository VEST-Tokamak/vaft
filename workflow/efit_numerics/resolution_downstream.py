"""Run a #2596 downstream stage using the existing VAFT atlas entry points."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from qualify_resolution import SMOKE_TIMES, write_report
from resolution_compare import status_rows, usable
from vaft.omas import load, save
from vaft.omas.vest_upstream import build_core_profiles_ods, write_stage_product

WORKFLOW = Path(__file__).resolve().parents[1]
PIPELINE = WORKFLOW / "automatic_pipeline_1_routine_data_processing"
TRANSPORT = WORKFLOW / "transport_atlas"


def stage(case, shot, inputs, output):
    report = json.loads((case / "report.json").read_text())
    statuses = status_rows(report)
    with (inputs / "atlas/v1/state.csv").open(newline="") as stream:
        selected = {
            round(float(row["time_efit_s"]) * 1000): row["efit_quality"]
            for row in csv.DictReader(stream)
            if int(row["shot"]) == shot and row["efit_lineage"] == "magnetics"
        }
    rows = []
    for time in SMOKE_TIMES[shot]:
        quality = selected.get(time)
        status = statuses.get(time, {})
        ready = quality in {"good", "admissible"} and usable(status)
        rows.append({
            "shot": shot, "time_ms": time, "label": quality if ready else None,
            "status": "eligible" if ready else status.get("overall_status", "missing"),
            "failure_codes": status.get("failure_codes", []),
        })
    write_report(output / "eligibility.json", rows)
    write_report(output / "labels.json", {"labels": [row for row in rows if row["label"]]})
    if not any(row["label"] for row in rows):
        return
    eq_path = case / "equilibrium.h5"
    filedb = output / "filedb/omas"
    eq_root = filedb / "efit/magnetic" / str(shot)
    equilibrium = load(eq_path)
    native_slices = "equilibrium.code.parameters.time_slice"
    if native_slices in equilibrium:
        del equilibrium[native_slices]
    save(equilibrium, eq_root / "output/efit.json.gz")
    profiles, manifest = build_core_profiles_ods(
        shot=shot, efit_product=eq_path, equilibrium_tolerance_ms=0.5,
        thomson_product=inputs / f"filedb/omas/thomson/{shot}/output/thomson.json.gz",
    )
    profile_root = filedb / "core_profiles" / str(shot)
    write_stage_product(
        profiles, manifest, output=profile_root / "output/core_profiles.json.gz",
        metadata=profile_root / "metadata/manifest.json",
    )


def transport(stage_name, shot, output, reference, kinetic, memory_mb):
    if kinetic == "fixed" and reference is None:
        raise ValueError("fixed kinetics requires --reference pointing to the staged 129x129 case")
    cp = reference if kinetic == "fixed" else output
    cp_product = cp / "filedb/omas/core_profiles" / str(shot) / "output/core_profiles.json.gz"
    labels = json.loads((output / "labels.json").read_text())["labels"]
    if not labels or not cp_product.is_file():
        status = {"status": "unavailable", "reason": "no eligible time or kinetic product"}
        write_report(output / f"{stage_name}-{kinetic}-unavailable.json", status)
        return 0
    profiles = output / f"profiles-{kinetic}"
    profiles.mkdir(exist_ok=True)
    link = profiles / f"{shot}.json.gz"
    try:
        link.symlink_to(cp_product.resolve())
    except FileExistsError:
        if link.resolve() != cp_product.resolve():
            raise ValueError(f"{link} belongs to a different kinetic input") from None
    driver = [
        sys.executable, str(TRANSPORT / f"run_{stage_name}.py"),
        "--filedb", str(output / "filedb"), "--core-profiles-dir", str(profiles),
        "--labels", str(output / "labels.json"), "--out", str(output / kinetic / stage_name),
        "--shots", str(shot), "--lineages", "magnetics", "--workers", "1",
        "--mem-mb", str(memory_mb), "--ti-te-ratio", "1.0",
        "--times-ms", *(str(t) for t in SMOKE_TIMES[shot]),
    ]
    if stage_name == "tglf":
        driver.extend(("--sat-rule", "3", "--field-model", "em-bper"))
    return subprocess.run(driver, check=False).returncode


def stability(args, case, output):
    sys.path.insert(0, str(WORKFLOW / "stability_atlas"))
    from run_batch import ATLAS_VARIANTS, gfile_name, refine
    from scan_controls import Equilibrium, materialize_templates, run_job

    row = {"shot": args.shot, "time_ms": args.time_ms, "efit_lineage": "magnetics-only"}
    work = output / f"stability/{args.time_ms}"
    work.mkdir(parents=True, exist_ok=True)
    status = status_rows(json.loads((case / "report.json").read_text())).get(args.time_ms, {})
    source = case / "run" / gfile_name(row)
    if not usable(status) or not source.is_file():
        write_report(work / "upstream.json", {"status": "unavailable", "efit": status})
        return 0
    if args.stage == "chease":
        source_dir = work / "source"
        source_dir.mkdir(exist_ok=True)
        link = source_dir / source.name
        if not link.exists():
            link.symlink_to(source.resolve())
        result = refine(row, work, args.chease, args.timeout)
        write_report(work / "chease.json", result)
        return 0 if result["status"] == "ok" else 1

    refined = work / "chease" / source.name
    if not refined.is_file():
        write_report(work / f"{args.stage}-unavailable.json", {"reason": "CHEASE output missing"})
        return 0
    if args.stage == "gpec":
        job = work / f"gpec-n{args.mode}"
        job.mkdir(exist_ok=True)
        manifest = job / "refined.txt"
        manifest.write_text(f"{refined}\n")
        command = [
            sys.executable, str(PIPELINE / "run_gpec_suite.py"), "--shot", str(args.shot),
            "--refined-gfile-manifest", str(manifest), "--output", str(job / "run.json"),
            "--status", str(job / "status"), "--workdir", str(job), "--run-mode", "strict",
            "--modules", "dcon,gpec", "--modes", str(args.mode), "--timeout", str(args.timeout),
        ]
        return subprocess.run(command, check=False).returncode

    variant = next((variant for variant in ATLAS_VARIANTS if variant.name == args.variant), None)
    if variant is None:
        raise ValueError(f"unknown stability atlas variant {args.variant!r}")
    templates = materialize_templates(variant, work / f"templates-n{args.mode}")
    equilibrium = Equilibrium(args.shot, args.time_ms, refined)
    report = run_job(equilibrium, variant, args.mode, templates, work, args.timeout)
    return 1 if report["status"] == "failed" else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage", "neo", "tglf", "chease", "stability", "gpec"))
    parser.add_argument("--shot", type=int, choices=SMOKE_TIMES, required=True)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--kinetic", choices=("fixed", "refit"), default="refit")
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--time-ms", type=int)
    parser.add_argument("--mode", type=int, default=1)
    parser.add_argument("--variant", default="dcon_mpsi256")
    parser.add_argument("--timeout", type=float, default=2400)
    parser.add_argument("--chease", default="")
    args = parser.parse_args()
    case, output = args.case.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "stage":
        if args.inputs is None:
            parser.error("stage requires --inputs")
        stage(case, args.shot, args.inputs, output)
        return 0
    if args.stage in {"neo", "tglf"}:
        return transport(args.stage, args.shot, output, args.reference, args.kinetic, args.memory_mb)
    if args.time_ms not in SMOKE_TIMES[args.shot]:
        parser.error("select one of the shot's frozen representative times with --time-ms")
    return stability(args, case, output)


if __name__ == "__main__":
    raise SystemExit(main())
