"""Submit the next EFIT array after checking upstream outputs and peak memory."""

from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
from shlex import join
import subprocess
import sys

import h5py

from domain_grid import ROUTINE_DOMAIN
from qualify_resolution import GRIDS, SMOKE_TIMES, write_report

MIB = 1024 ** 2
SLURM_SIZE = re.compile(r"([0-9.]+)([KMGT]?)i?B?", re.IGNORECASE)


def accounting_mib(value):
    match = SLURM_SIZE.fullmatch(value.strip())
    if match is None:
        return 0
    amount, unit = match.groups()
    return float(amount) * {"": 1 / MIB, "K": 1 / 1024, "M": 1, "G": 1024, "T": MIB}[unit.upper()]


def peak_mib(logs, task):
    peak_file = logs / f"{task}.peak-bytes"
    if peak_file.is_file():
        amount, pathname = peak_file.read_text().split(maxsplit=1)
        # A host-level memory peak does not belong to this job.
        if re.search(r"/job[_-]\d+", pathname) and int(amount) > 0:
            return int(amount) / MIB, "slurm_job_cgroup"
    output = subprocess.run(
        ["sacct", "-j", task, "-nP", "-o", "MaxRSS"], text=True, capture_output=True, check=True,
    ).stdout
    observations = [(accounting_mib(line), "sacct_MaxRSS") for line in output.splitlines()]
    time_file = logs / f"{task}.time"
    if time_file.is_file():
        match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", time_file.read_text())
        if match is not None:
            observations.append((int(match[1]) / 1024, "gnu_time_MaxRSS"))
    peak, source = max(observations, default=(0, ""), key=lambda row: row[0])
    if peak <= 0:
        raise RuntimeError(f"{task} has no usable measured memory")
    return peak, source


def native_payload_per_slice(path, slices):
    total = 0
    with h5py.File(path, "r") as product:
        def sum_dataset(_, value):
            nonlocal total
            if isinstance(value, h5py.Dataset):
                total += value.nbytes
        product.visititems(sum_dataset)
    return total / max(1, slices)


def request_mib(peak, per_slice, extra_slices):
    # Validation, downsampling and HDF5 verification can keep multiple copies.
    growth = extra_slices * (4 * MIB + 8 * per_slice) / MIB
    return 256 * math.ceil((peak + growth) * 1.25 / 256)


def read_report(path, grid, *, smoke=False):
    report = json.loads((path / "report.json").read_text())
    if report["status"] != "completed" or not report["requested_ms"]:
        raise RuntimeError(f"{path} lacks a complete reconstruction attempt")
    if smoke and (report["parsed_grid_sizes"] != [list(GRIDS[grid])] or not report["products"].get(grid)):
        raise RuntimeError(f"{path} lacks a verified native {grid} product")
    return report


def submit(arguments):
    result = subprocess.run(["sbatch", "--parsable", *arguments], text=True, capture_output=True, check=True)
    job = result.stdout.strip().split(";", 1)[0]
    if not job.isdecimal():
        raise RuntimeError(f"unexpected sbatch response {result.stdout!r}")
    return job


def groups(root, rows, wave, submit_memory, ledger):
    batches = defaultdict(list)
    for row in rows:
        batches[row["memory_mib"], row["time_minutes"]].append(row)
    jobs = []
    for memory, minutes in sorted(batches):
        key = f"{wave}-{memory}-{minutes}"
        if key in ledger:
            jobs.append(ledger[key]["job"])
            continue
        items = batches[memory, minutes]
        task_file = root / f"tasks-full-{key}.tsv"
        task_file.write_text("".join(
            f'{row["grid"]} {row["shot"]} {root}/full/{row["shot"]}/{row["grid"]} '
            + " ".join(str(edge) for edge in ROUTINE_DOMAIN) + "\n"
            for row in items
        ))
        if submit_memory:
            worker = root / "vaft/workflow/efit_numerics/resolution_3dst.sh"
            job = submit([
                f'--partition={"lowpri-short" if minutes <= 360 else "g1"}',
                f"--job-name=2596-{key}", "--cpus-per-task=1", f"--mem={memory}M",
                f"--time={minutes}", f"--array=0-{len(items)-1}%2",
                f"--output={root}/logs/%x-%A_%a.out", f"--chdir={root}",
                str(worker), "full", str(task_file), str(root),
            ])
            ledger[key] = {"job": job, "items": items}
            write_report(root / "full-submission.json", ledger)
            jobs.append(job)
        print(key, memory, minutes, [(row["shot"], row["grid"]) for row in items], flush=True)
    return jobs


def estimate(root, grid, measured_path, task, n_shot, *, smoke=False):
    report = read_report(measured_path, grid, smoke=smoke)
    count = len(report["requested_ms"])
    peak, source = peak_mib(root / "logs", task)
    product = measured_path / "equilibrium.h5"
    payload = native_payload_per_slice(product, count) if product.is_file() else 0
    memory = request_mib(peak, payload, max(0, n_shot - count))
    native_seconds = report["run"]["seconds"] * max(1, n_shot / count)
    minutes = max(30, math.ceil((3 * native_seconds + 900) / 1800) * 30)
    if minutes > 2880:
        raise RuntimeError(f"{grid} estimate exceeds the g1 wall limit")
    return {
        "memory_mib": memory, "measured_peak_mib": peak, "peak_source": source,
        "task": task, "measured_slices": count, "expected_slices": n_shot,
        "uncompressed_payload_bytes_per_slice": payload, "time_minutes": minutes,
    }


def requested_counts(root):
    # The campaign's actual requested cohort includes its unsuccessful slices.
    counts = {}
    for shot in SMOKE_TIMES:
        path = root / f"input/filedb/omas/efit/magnetic/{shot}/metadata/manifest.json"
        count = len(json.loads(path.read_text())["slice_statuses"])
        if count < len(SMOKE_TIMES[shot]):
            raise RuntimeError(f"invalid campaign slice count for {shot}")
        counts[shot] = count
    return counts


def queue_downstream(root, ledger, dependency):
    """Launch independent downstream input stages and the full-grid comparison."""
    code = root / "vaft/workflow/efit_numerics"
    home = Path.home()
    env = {
        "VAFT_2596_CHEASE": str(home / "git/CHEASE/vaft-install/bin/chease"),
        "GPECHOME": str(home / "git/GPEC-upstream/vaft-install"),
        "GACODEHOME": str(home / "git/gacode"),
        "GACODE_PLATFORM": "TDST_GNU",
        "PATH": "/APP/libraries/gnu/14.2.0/openmpi-5.0.10/bin:" + os.environ["PATH"],
        # The EFIT netCDF installation is different from the GPEC build.
        "LD_LIBRARY_PATH": str(home / "opt/gpec-deps/lib"),
    }
    os.environ.update(env)
    common = [
        "--partition=lowpri-short", "--cpus-per-task=1", "--mem=2048M", "--time=45",
        f"--dependency=afterok:{':'.join(dependency)}", "--kill-on-invalid-dep=yes",
        f"--chdir={root}",
    ]
    ledger_path = root / "full-submission.json"
    for stage in ("stage", "chease"):
        key = f"physics_{stage}"
        if key in ledger:
            continue
        rows = [
            f"{stage} {grid} {shot} {ms} 1 dcon_mpsi256 refit"
            for shot in SMOKE_TIMES for grid in GRIDS
            for ms in (SMOKE_TIMES[shot] if stage == "chease" else ("-",))
        ]
        tasks = root / f"tasks-{key}.tsv"
        tasks.write_text("\n".join(rows) + "\n")
        job = submit([
            *common, f"--job-name=2596-{stage}", f"--array=0-{len(rows)-1}%3",
            f"--output={root}/logs/%x-%A_%a.out",
            str(code / "resolution_physics_3dst.sh"), str(tasks), str(root),
        ])
        ledger[key] = {"job": job, "afterok": dependency}
        write_report(ledger_path, ledger)
    if "comparison" not in ledger:
        command = [
            sys.executable, str(code / "resolution_compare.py"),
            str(root / "full"), str(root / "full-comparison.json"), "--inputs", str(root / "input"),
        ]
        job = submit([
            *common, "--job-name=2596-compare", f"--output={root}/logs/%x-%j.out",
            f"--wrap={join(command)}",
        ])
        ledger["comparison"] = {"job": job, "afterok": dependency}
        write_report(ledger_path, ledger)
    if "physics_launcher" not in ledger:
        prerequisites = [ledger[f"physics_{stage}"]["job"] for stage in ("stage", "chease")]
        command = [sys.executable, str(code / "resolution_submit_physics.py"), str(root), "pilot"]
        job = submit([
            "--partition=lowpri-short", "--job-name=2596-physics-pilot", "--cpus-per-task=1",
            "--mem=768M", "--time=10", f"--dependency=afterany:{':'.join(prerequisites)}",
            f"--output={root}/logs/%x-%j.out", f"--chdir={root}", f"--wrap={join(command)}",
        ])
        ledger["physics_launcher"] = {"job": job, "afterany": prerequisites}
        write_report(ledger_path, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("smoke_job")
    parser.add_argument("wave", choices=("pilot", "remainder"))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    with (root / "full-submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger_path = root / "full-submission.json"
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {}
        counts = requested_counts(root)
        pilot_shot = max(counts, key=counts.get)
        rows = []
        for index, grid in enumerate(GRIDS):
            if args.wave == "pilot":
                sizing = estimate(
                    root, grid, root / f"smoke/39916/{grid}",
                    f"{args.smoke_job}_{index}", counts[pilot_shot], smoke=True,
                )
                rows.append({**sizing, "shot": pilot_shot, "grid": grid})
            else:
                pilot_task = next(
                    f"{entry['job']}_{index}"
                    for key, entry in ledger.items() if key.startswith("pilot-")
                    for index, row in enumerate(entry["items"]) if row["grid"] == grid
                )
                for shot in counts:
                    if shot != pilot_shot:
                        sizing = estimate(
                            root, grid, root / f"full/{pilot_shot}/{grid}", pilot_task, counts[shot],
                        )
                        rows.append({**sizing, "shot": shot, "grid": grid})
        jobs = groups(root, rows, args.wave, args.submit, ledger)
        if args.wave == "pilot" and args.submit and "remainder_launcher" not in ledger:
            dependency = ":".join(jobs)
            command = [
                sys.executable, str(Path(__file__).resolve()), str(root), args.smoke_job, "remainder", "--submit",
            ]
            job = submit([
                "--partition=lowpri-short", "--job-name=2596-full-remainder", "--cpus-per-task=1",
                "--mem=768M", "--time=10", f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes",
                f"--output={root}/logs/%x-%j.out", f"--chdir={root}", f"--wrap={join(command)}",
            ])
            ledger["remainder_launcher"] = {"job": job, "afterok": jobs}
            write_report(ledger_path, ledger)
            print("remainder launcher", job, flush=True)
        if args.wave == "remainder" and args.submit:
            queue_downstream(root, ledger, jobs)


if __name__ == "__main__":
    main()
