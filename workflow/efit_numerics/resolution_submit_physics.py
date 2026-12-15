"""Submit downstream solver arrays from measured memory on representative cases."""

from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import itertools
import json
from pathlib import Path
from shlex import join
import subprocess
import sys

from qualify_resolution import GRIDS, SMOKE_TIMES, write_report
from resolution_submit_full import peak_mib, request_mib, submit

DCON = ("dcon_mpsi256", "dcon_mpsi512", "dcon_trunc_mpsi256", "dcon_trunc_mpsi512")
RDCON = ("rdcon_mpsi256", "rdcon_mpsi512")
# Starting requests for one measured task in each solver group, based on the
# existing stability atlas (#1460) and transport workflow's resource ranges.
PILOT_MEMORY_MIB = {
    "dcon-1": 3072, "dcon-2": 4096, "rdcon-1": 10240, "rdcon-2": 32768,
    "gpec": 8192, "neo": 2048, "tglf": 2048,
}


def cohort(root, grids=GRIDS, *, compare_fixed_reference=False):
    grouped = defaultdict(list)
    missing = []
    for shot, grid in itertools.product(SMOKE_TIMES, grids):
        case = root / f"physics/{shot}/{grid}"
        eligibility_file = case / "eligibility.json"
        if not eligibility_file.is_file():
            missing.append({"shot": shot, "grid": grid, "stage": "kinetic", "reason": "no eligibility report"})
        elif any(row["label"] for row in json.loads(eligibility_file.read_text())):
            for stage, kinetic in itertools.product(("neo", "tglf"), ("refit", "fixed")):
                if grid == "129x129" and kinetic == "fixed" and not compare_fixed_reference:
                    continue  # at 129x129 both arms use the same fitted input
                grouped[stage].append(f"{stage} {grid} {shot} - 1 - {kinetic}")
        for ms in SMOKE_TIMES[shot]:
            status = case / f"stability/{ms}/chease.json"
            ok = status.is_file() and json.loads(status.read_text())["status"] == "ok"
            if not ok:
                missing.append({"shot": shot, "grid": grid, "time_ms": ms, "stage": "chease", "reason": "no verified CHEASE output"})
                continue
            for mode in (1, 2):
                for variant in DCON + RDCON:
                    group = f"{variant.split('_')[0]}-{mode}"
                    grouped[group].append(f"stability {grid} {shot} {ms} {mode} {variant} -")
            grouped["gpec"].append(f"gpec {grid} {shot} {ms} 1 - -")
    return grouped, missing


def representative(tasks):
    # Prefer a 512-poloidal-point full-edge case, high-current shot and 129²
    # upstream grid. Native grids remain distinct inputs at refinement.
    def rank(task):
        _, grid, shot, _, _, variant, kinetic = task.split()
        return (variant.endswith("_mpsi512") and "trunc" not in variant,
                grid == "129x129", shot == "42929", kinetic == "refit")
    return max(tasks, key=rank)


def submit_group(root, key, tasks, memory):
    task_file = root / f"tasks-{key}.tsv"
    task_file.write_text("\n".join(tasks) + "\n")
    worker = root / "vaft/workflow/efit_numerics/resolution_physics_3dst.sh"
    return submit([
        "--partition=lowpri-short", f"--job-name=2596-{key}", "--cpus-per-task=1",
        f"--mem={memory}M", "--time=02:00:00", f"--array=0-{len(tasks)-1}%3",
        f"--output={root}/logs/%x-%A_%a.out", f"--chdir={root}",
        str(worker), str(task_file), str(root),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("wave", choices=("pilot", "remainder"))
    parser.add_argument("--group", action="append", choices=PILOT_MEMORY_MIB)
    args = parser.parse_args()
    if args.group and args.wave != "remainder":
        parser.error("--group is only for releasing completed pilot groups")
    root = args.root.resolve()
    ledger_path = root / "physics-submission.json"
    with (root / "physics-submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {}
        grouped, missing = cohort(root)
        ledger["ineligible"] = missing
        write_report(ledger_path, ledger)
        for group, tasks in grouped.items():
            if args.group and group not in args.group:
                continue
            pilot_key = f"pilot-{group}"
            key = f"{args.wave}-{group}"
            if key in ledger:
                continue
            if args.wave == "pilot":
                tasks = [representative(tasks)]
                memory = PILOT_MEMORY_MIB[group]
                resource = {"memory_mib": memory, "source": "atlas_pilot_prior"}
            else:
                pilot = ledger[pilot_key]
                tasks = [task for task in tasks if task not in pilot["tasks"]]
                if not tasks:
                    continue
                task_id = f"{pilot['job']}_0"
                outcome = subprocess.run(
                    ["sacct", "-j", task_id, "-nPX", "-o", "State"],
                    text=True, capture_output=True, check=True,
                ).stdout.strip()
                if outcome != "COMPLETED":
                    ledger[f"blocked-{group}"] = {"pilot_task": task_id, "state": outcome or "unknown"}
                    write_report(ledger_path, ledger)
                    continue
                peak, source = peak_mib(root / "logs", task_id)
                resource = {"memory_mib": request_mib(peak, 0, 0), "measured_peak_mib": peak, "source": source}
            job = submit_group(root, key, tasks, resource["memory_mib"])
            ledger[key] = {**resource, "job": job, "tasks": tasks}
            write_report(ledger_path, ledger)
            print(key, job, resource, flush=True)
        if args.wave == "pilot" and grouped and "launcher" not in ledger:
            parents = [row["job"] for key, row in ledger.items() if key.startswith("pilot-")]
            command = [sys.executable, str(Path(__file__).resolve()), str(root), "remainder"]
            job = submit([
                "--partition=lowpri-short", "--job-name=2596-physics-remainder", "--cpus-per-task=1",
                "--mem=768M", "--time=10", f"--dependency=afterany:{':'.join(parents)}",
                f"--output={root}/logs/%x-%j.out",
                f"--chdir={root}", f"--wrap={join(command)}",
            ])
            ledger["launcher"] = {"job": job, "afterany": parents}
            write_report(ledger_path, ledger)
        if args.wave == "remainder" and not args.group and "comparison" not in ledger:
            parents = [
                row["job"] for key, row in ledger.items() if key.startswith(("pilot-", "remainder-"))
            ]
            command = [
                sys.executable, str(Path(__file__).with_name("resolution_physics_compare.py").resolve()),
                str(root / "physics"), str(root / "physics-comparison.json"),
            ]
            dependency = [f"--dependency=afterany:{':'.join(parents)}"] if parents else []
            job = submit([
                "--partition=lowpri-short", "--job-name=2596-physics-compare", "--cpus-per-task=1",
                "--mem=2048M", "--time=30", *dependency, f"--output={root}/logs/%x-%j.out",
                f"--chdir={root}", f"--wrap={join(command)}",
            ])
            ledger["comparison"] = {"job": job, "afterany": parents}
            write_report(ledger_path, ledger)
        if args.wave == "remainder" and not args.group and "domain_launcher" not in ledger:
            full = json.loads((root / "full-submission.json").read_text())
            parents = [full["comparison"]["job"], ledger["comparison"]["job"]]
            command = [
                sys.executable, str(Path(__file__).with_name("resolution_submit_domain.py").resolve()),
                str(root), "--submit",
            ]
            job = submit([
                "--partition=lowpri-short", "--job-name=2596-domain-launch", "--cpus-per-task=1",
                "--mem=2048M", "--time=45", f"--dependency=afterok:{':'.join(parents)}",
                "--kill-on-invalid-dep=yes", f"--output={root}/logs/%x-%j.out", f"--chdir={root}",
                f"--wrap={join(command)}",
            ])
            ledger["domain_launcher"] = {"job": job, "afterok": parents}
            write_report(ledger_path, ledger)


if __name__ == "__main__":
    main()
