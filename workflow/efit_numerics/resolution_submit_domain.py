"""Start domain requalification when the grid decision is supported by evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from shlex import join
import subprocess
import sys

import numpy as np

from qualify_resolution import ERA, GRIDS, SMOKE_TIMES, write_report
from domain_grid import ROUTINE_DOMAIN
from resolution_compare import compare, status_rows, usable
from resolution_domains import domain_candidates, era_geometry
from resolution_submit_full import peak_mib, request_mib, submit
from vaft.omas import load
from vaft.omas.vest_upstream import build_static_ods


def justified_grid(root):
    """Two hard full-discharge failures suffice to retain the operational grid."""
    decision = root / "grid-decision.json"
    if decision.is_file():
        payload = json.loads(decision.read_text())
        return payload["grid"], payload["reason"]
    comparison = json.loads((root / "full-comparison.json").read_text())
    rejected = {
        grid for grid in GRIDS if grid != "129x129"
        and any(result.get(grid, {}).get("new_unusable_ms") for result in comparison.values())
    }
    if rejected == {"65x129", "65x65"}:
        return "129x129", "Both reduced grids lost usable reference slices in the full-discharge comparison."
    return None, "The usable-slice gate did not exclude both reduced grids. Resolve downstream qualification before selecting the domain grid."


def positions(root, grid):
    samples = []
    coverage = {}
    for shot in SMOKE_TIMES:
        case = root / f"full/{shot}/{grid}"
        report = json.loads((case / "report.json").read_text())
        good = {time for time, row in status_rows(report).items() if usable(row)}
        coverage[shot] = []
        if not good:
            continue
        ods = load(case / "equilibrium.h5")
        for item in ods["equilibrium.time_slice"].values():
            if "time" not in item:
                continue
            time = round(item["time"] * 1000)
            if time not in good:
                continue
            if all(key in item for key in ("global_quantities.magnetic_axis.r", "global_quantities.magnetic_axis.z",
                                           "boundary.outline.r", "boundary.outline.z")):
                samples.append((item["global_quantities.magnetic_axis.r"], item["global_quantities.magnetic_axis.z"]))
                samples.extend(zip(item["boundary.outline.r"], item["boundary.outline.z"]))
                coverage[shot].append(time)
    finite = np.asarray(samples, dtype=float).reshape(-1, 2)
    return finite[np.isfinite(finite).all(axis=1)], coverage


def native_environment():
    os.environ.pop("LD_LIBRARY_PATH", None)


def post_table(root, report, manifest_path):
    if report.get("smoke_job"):
        return
    grid = report["grid"]
    code = root / "vaft/workflow/efit_numerics"
    target = root / "box/b00"
    table = target / "table"
    gate = subprocess.run([
        sys.executable, str(code / "resolution_vacuum.py"),
        str(root / "tables" / grid), grid, str(table), grid, str(target / "vacuum.json"),
    ], check=False)
    report["vacuum_status"] = "pass" if gate.returncode == 0 else "fail"
    write_report(manifest_path, report)
    if report["vacuum_status"] != "pass":
        return
    smoke_job = json.loads((root / "active-jobs.json").read_text())["smoke"]
    source = f"{smoke_job}_{tuple(GRIDS).index(grid)}"
    peak, peak_source = peak_mib(root / "logs", source)
    memory = request_mib(peak, 0, 0)
    tasks = target / "smoke.tsv"
    edges = " ".join(f"{edge:.12g}" for edge in report["first_candidate"]["box"])
    tasks.write_text("".join(
        f"{grid} {shot} {target}/smoke/{shot} {edges} {table}\n" for shot in SMOKE_TIMES
    ))
    native_environment()
    worker = code / "resolution_3dst.sh"
    job = submit([
        "--partition=lowpri-short", "--job-name=2596-domain-smoke", "--cpus-per-task=1",
        f"--mem={memory}M", "--time=30", "--array=0-2%2", f"--output={root}/logs/%x-%A_%a.out",
        f"--chdir={root}", str(worker), "smoke", str(tasks), str(root),
    ])
    report.update(smoke_job=job, smoke_memory_mib=memory, smoke_measured_peak_mib=peak, smoke_peak_source=peak_source)
    write_report(manifest_path, report)
    next_job = queue_step(root, "domain-full-launch", "--post-smoke", [job], memory=768)
    report["full_launcher"] = next_job
    write_report(manifest_path, report)
    print("domain smoke", grid, job, f"{memory} MiB", "full launcher", next_job, flush=True)


def queue_step(root, label, flag, jobs, *, memory):
    command = [sys.executable, str(Path(__file__).resolve()), str(root), flag]
    return submit([
        "--partition=lowpri-short", f"--job-name=2596-{label}", "--cpus-per-task=1",
        f"--mem={memory}M", "--time=30", f"--dependency=afterok:{':'.join(jobs)}",
        "--kill-on-invalid-dep=yes", f"--output={root}/logs/%x-%j.out",
        f"--chdir={root}", f"--wrap={join(command)}",
    ])


def post_smoke(root, report, manifest_path):
    target = root / "box/b00"
    grid = report["grid"]
    for shot in SMOKE_TIMES:
        data = json.loads((target / f"smoke/{shot}/report.json").read_text())
        if data["parsed_grid_sizes"] != [list(GRIDS[grid])] or not data["products"].get(grid):
            raise RuntimeError(f"box b00 smoke did not produce a verified {grid} product for {shot}")
    full = json.loads((root / "full-submission.json").read_text())
    measurements = {
        row["shot"]: f"{entry['job']}_{index}"
        for key, entry in full.items() if key.startswith(("pilot-", "remainder-"))
        for index, row in enumerate(entry["items"]) if row["grid"] == grid
    }
    groups = {}
    report.setdefault("full_jobs", {})
    for shot, task_id in measurements.items():
        peak, source = peak_mib(root / "logs", task_id)
        memory = request_mib(peak, 0, 0)
        groups.setdefault(memory, []).append({"shot": shot, "peak_mib": peak, "source": source})
    edges = " ".join(f"{edge:.12g}" for edge in report["first_candidate"]["box"])
    table = target / "table"
    worker = root / "vaft/workflow/efit_numerics/resolution_3dst.sh"
    native_environment()
    for memory, rows in groups.items():
        key = str(memory)
        if key in report["full_jobs"]:
            continue
        tasks = target / f"full-{memory}.tsv"
        tasks.write_text("".join(
            f"{grid} {row['shot']} {target}/full/{row['shot']}/{grid} {edges} {table}\n" for row in rows
        ))
        job = submit([
            "--partition=lowpri-short", f"--job-name=2596-domain-full-{memory}", "--cpus-per-task=1",
            f"--mem={memory}M", "--time=30", f"--array=0-{len(rows)-1}%2",
            f"--output={root}/logs/%x-%A_%a.out", f"--chdir={root}",
            str(worker), "full", str(tasks), str(root),
        ])
        report["full_jobs"][key] = {"job": job, "items": rows}
        write_report(manifest_path, report)
    if not report.get("comparison_job"):
        jobs = [row["job"] for row in report["full_jobs"].values()]
        report["comparison_job"] = queue_step(root, "domain-compare", "--compare-domain", jobs, memory=2048)
        write_report(manifest_path, report)


def compare_domain(root, report, manifest_path):
    grid = report["grid"]
    target = root / "box/b00"
    rows = {}
    for shot in SMOKE_TIMES:
        baseline = root / f"full/{shot}/{grid}"
        candidate = target / f"full/{shot}/{grid}"
        diagnostic = load(root / f"input/filedb/omas/diagnostics/{shot}/output/diagnostics.json.gz")
        rows[str(shot)] = compare(
            json.loads((baseline / "report.json").read_text()),
            json.loads((candidate / "report.json").read_text()),
            baseline / "equilibrium.h5", candidate / "equilibrium.h5", grid, diagnostic,
        )
    path = target / "comparison.json"
    write_report(path, rows)
    lost = {shot: row["new_unusable_ms"] for shot, row in rows.items() if row["new_unusable_ms"]}
    report.update(comparison_path=str(path), lost_reference_slices_ms=lost,
                  full_gate="rejected" if lost else "no_new_unusable_slices")
    write_report(manifest_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--efund-job")
    parser.add_argument("--submit", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--post-table", action="store_true")
    stage.add_argument("--post-smoke", action="store_true")
    stage.add_argument("--compare-domain", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    manifest_path = root / "domain-preflight.json"
    if args.post_table or args.post_smoke or args.compare_domain:
        operation = post_table if args.post_table else post_smoke if args.post_smoke else compare_domain
        operation(root, json.loads(manifest_path.read_text()), manifest_path)
        return
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("job"):
        return
    grid, evidence = justified_grid(root)
    report = {"grid": grid, "grid_evidence": evidence}
    if grid is None:
        write_report(manifest_path, report)
        return
    if grid not in GRIDS:
        parser.error(f"invalid domain grid {grid}")
    points, coverage = positions(root, grid)
    static, _ = build_static_ods(ERA)
    limiter = static["wall.description_2d.0.limiter.unit.0.outline"]
    rows = domain_candidates(GRIDS[grid], (limiter["r"], limiter["z"]), points)
    report.update(coverage_ms=coverage, geometry=era_geometry(), candidates=rows)
    first = next((row for row in rows if not row["geometric_rejections"]
                  and not np.allclose(row["box"], ROUTINE_DOMAIN, rtol=0, atol=1e-12)), None)
    if first is not None:
        report["first_candidate"] = first
    write_report(manifest_path, report)
    if not (first and args.submit):
        return
    efund_job = args.efund_job or json.loads((root / "active-jobs.json").read_text())["tables"]
    source = f"{efund_job}_{tuple(GRIDS).index(grid)}"
    peak, peak_source = peak_mib(root / "logs", source)
    memory = request_mib(peak, 0, 0)
    target = root / "box/b00"
    target.mkdir(parents=True, exist_ok=True)
    tasks = target / "table.tsv"
    tasks.write_text(
        f"{grid} - {target}/table " + " ".join(f"{edge:.12g}" for edge in first["box"]) + "\n"
    )
    worker = root / "vaft/workflow/efit_numerics/resolution_3dst.sh"
    native_environment()
    job = submit([
        "--partition=lowpri-short", "--job-name=2596-domain-table", "--cpus-per-task=1",
        f"--mem={memory}M", "--time=60", "--array=0", f"--output={root}/logs/%x-%A_%a.out",
        f"--chdir={root}", str(worker), "tables", str(tasks), str(root),
    ])
    report.update(job=job, memory_mib=memory, measured_peak_mib=peak, peak_source=peak_source)
    write_report(manifest_path, report)
    command = [sys.executable, str(Path(__file__).resolve()), str(root), "--post-table"]
    vacuum_job = submit([
        "--partition=lowpri-short", "--job-name=2596-domain-vacuum", "--cpus-per-task=1",
        "--mem=1024M", "--time=15", f"--dependency=afterok:{job}", "--kill-on-invalid-dep=yes",
        f"--output={root}/logs/%x-%j.out", f"--chdir={root}", f"--wrap={join(command)}",
    ])
    report["vacuum_job"] = vacuum_job
    write_report(manifest_path, report)
    print("domain table", grid, job, f"{memory} MiB", "vacuum gate", vacuum_job, flush=True)


if __name__ == "__main__":
    main()
