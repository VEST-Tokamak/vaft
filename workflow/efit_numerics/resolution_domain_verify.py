"""Compare a fully reconstructed box and run its downstream verification."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shlex import join
import sys

from qualify_resolution import SMOKE_TIMES, write_report
from resolution_compare import compare
from resolution_submit_full import peak_mib, request_mib, submit
from resolution_submit_physics import cohort, submit_group
from vaft.omas import load

LCFS_RMS_TOLERANCE_MM = 1.0


def native_compare(root, box, grid):
    rows = {}
    for shot in SMOKE_TIMES:
        before = root / f"full/{shot}/{grid}"
        after = box / f"full/{shot}/{grid}"
        rows[str(shot)] = compare(
            json.loads((before / "report.json").read_text()),
            json.loads((after / "report.json").read_text()),
            before / "equilibrium.h5", after / "equilibrium.h5", grid,
            load(root / f"input/filedb/omas/diagnostics/{shot}/output/diagnostics.json.gz"),
        )
    return rows


def set_physics_env(root):
    home = Path.home()
    os.environ.update({
        "VAFT_2596_CHEASE": str(home / "git/CHEASE/vaft-install/bin/chease"),
        "GPECHOME": str(home / "git/GPEC-upstream/vaft-install"),
        "GACODEHOME": str(home / "git/gacode"),
        "GACODE_PLATFORM": "TDST_GNU",
        "VAFT_2596_REFERENCE_PHYSICS": str(root / "physics"),
        "PATH": "/APP/libraries/gnu/14.2.0/openmpi-5.0.10/bin:" + os.environ["PATH"],
        "LD_LIBRARY_PATH": str(home / "opt/gpec-deps/lib"),
    })


def connect_inputs(root, box):
    for name in ("vaft", "input"):
        link = box / name
        if not link.exists():
            link.symlink_to(root / name, target_is_directory=True)
        elif link.resolve() != (root / name).resolve():
            raise RuntimeError(f"{link} belongs to a different campaign")
    (box / "logs").mkdir(exist_ok=True)


def check_box(root, box, grid, *, launch):
    result_path = box / "verification.json"
    if result_path.is_file():
        report = json.loads(result_path.read_text())
        if report.get("physics_launcher"):
            return
    else:
        results = native_compare(root, box, grid)
        write_report(box / "comparison.json", results)
        counts = sum(len(row["paired_usable_ms"]) for row in results.values())
        lcfs = [
            entry["geometry"]["lcfs_mm"]["rms"]
            for row in results.values()
            for entry in row["common_flux_profile_differences"].values()
            if "lcfs_mm" in entry["geometry"]
        ]
        lost = {shot: row["new_unusable_ms"] for shot, row in results.items() if row["new_unusable_ms"]}
        worst = max(lcfs, default=None)
        good = not lost and len(lcfs) == counts and counts > 0 and worst < LCFS_RMS_TOLERANCE_MM
        report = {
            "grid": grid, "lost_usable_ms": lost, "paired_slices": counts, "lcfs_pairs": len(lcfs),
            "lcfs_rms_tolerance_mm": LCFS_RMS_TOLERANCE_MM, "worst_lcfs_rms_mm": worst,
            "state": "native_gate_passed" if good else "native_gate_failed",
        }
        write_report(result_path, report)
    if not (report["state"] == "native_gate_passed" and launch):
        return

    set_physics_env(root)
    connect_inputs(root, box)
    baseline = json.loads((root / "full-submission.json").read_text())
    jobs = {}
    for stage, count in (("stage", 9), ("chease", 18)):
        job = baseline[f"physics_{stage}"]["job"]
        observed = [peak_mib(root / "logs", f"{job}_{index}")[0] for index in range(count)]
        memory = request_mib(max(observed), 0, 0)
        tasks = [
            f"{stage} {grid} {shot} {ms} 1 dcon_mpsi256 refit"
            for shot in SMOKE_TIMES for ms in (SMOKE_TIMES[shot] if stage == "chease" else ("-",))
        ]
        jobs[stage] = {"job": submit_group(box, f"{box.name}-{stage}", tasks, memory), "memory_mib": memory}
    parents = ":".join(row["job"] for row in jobs.values())
    args = [sys.executable, str(Path(__file__).resolve()), str(root), box.name, "--physics"]
    report["preparation"] = jobs
    report["physics_launcher"] = submit([
        "--partition=lowpri-short", f"--job-name=2596-{box.name}-physics",
        "--cpus-per-task=1", "--mem=768M", "--time=15", f"--dependency=afterany:{parents}",
        f"--chdir={box}", f"--output={box}/logs/%x-%j.out", f"--wrap={join(args)}",
    ])
    write_report(result_path, report)


def run_physics(root, box, grid):
    set_physics_env(root)
    ledger = json.loads((root / "physics-submission.json").read_text())
    grouped, missing = cohort(box, (grid,), compare_fixed_reference=True)
    results = {"missing": missing, "groups": {}}
    for group, tasks in grouped.items():
        baseline = ledger.get(f"remainder-{group}")
        if baseline is None:
            results["groups"][group] = {"status": "no_baseline_measurement"}
            continue
        memory = baseline["memory_mib"]
        results["groups"][group] = {
            "job": submit_group(box, f"{box.name}-{group}", tasks, memory), "memory_mib": memory,
            "tasks": tasks,
        }
    parents = [row["job"] for row in results["groups"].values() if "job" in row]
    dependency = [f"--dependency=afterany:{':'.join(parents)}"] if parents else []
    args = [
        sys.executable, str(Path(__file__).with_name("resolution_physics_compare.py").resolve()),
        str(box / "physics"), str(box / "physics-comparison.json"),
        "--reference-physics", str(root / "physics"), "--grid", grid,
    ]
    results["comparison"] = submit([
        "--partition=lowpri-short", f"--job-name=2596-{box.name}-physics-compare",
        "--cpus-per-task=1", "--mem=2048M", "--time=30", *dependency,
        f"--chdir={box}", f"--output={box}/logs/%x-%j.out", f"--wrap={join(args)}",
    ])
    write_report(box / "physics-submission.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("candidate")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--physics", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    box = root / "box" / args.candidate
    screened = json.loads((box / "screen.json").read_text())
    if screened["status"] != "passed_usable_slice_gate":
        parser.error("box must pass the full-discharge screen")
    if args.physics:
        run_physics(root, box, screened["grid"])
    else:
        check_box(root, box, screened["grid"], launch=args.launch)
