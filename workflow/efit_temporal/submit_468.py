"""Size the eight confirmation jobs from their matching full-discharge pilots."""

from collections import defaultdict
import fcntl
import json
import math
from pathlib import Path
from shlex import join
import sys

from qualify_468 import BOXES, write_report
from resolution_submit_full import peak_mib, request_mib, submit


def main(root):
    with (root / "full-submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        submit_full(root)


def submit_full(root):
    job = (root / "pilot.job").read_text().strip().split(";")[0]
    record = root / "full-submission.json"
    ledger = json.loads(record.read_text()) if record.exists() else {}
    groups = defaultdict(list)
    for i, (box, dt) in enumerate((box, dt) for box in BOXES for dt in (1000, 200)):
        case = root / "pilot" / f"{box}-{dt}"
        report = json.loads((case / "report.json").read_text())
        if report["returncode"] != 0 or not report.get("storage"):
            raise RuntimeError(f"pilot case {box}-{dt} lacks a verified result")
        task = f"{job}_{i}"
        peak, source = peak_mib(root / "logs", task)
        memory = request_mib(peak, 0, 0)
        minutes = max(15, math.ceil((sum(report["seconds"].values()) * 3 + 300) / 900) * 15)
        for shot in (42929, 42962):
            groups[memory, minutes].append({
                "shot": shot, "box": box, "interval_us": dt, "pilot_task": task,
                "peak_mib": peak, "source": source,
            })
    code = root / "vaft/workflow/efit_temporal"
    for (memory, minutes), rows in sorted(groups.items()):
        key = f"{memory}-{minutes}"
        if key in ledger:
            continue
        file = root / f"full-{key}.tsv"
        file.write_text("".join(
            f'{row["shot"]} {row["box"]} {row["interval_us"]} '
            f'{root}/full/{row["shot"]}/{row["box"]}-{row["interval_us"]}\n'
            for row in rows
        ))
        array = submit([
            f'--partition={"lowpri-short" if minutes <= 360 else "g1"}',
            f"--job-name=468-full-{key}", "--cpus-per-task=1", f"--mem={memory}M", f"--time={minutes}",
            f"--array=0-{len(rows)-1}%2", f"--output={root}/logs/%x-%A_%a.out", f"--chdir={root}",
            str(code / "cadence_3dst.sh"), str(root), str(file),
        ])
        ledger[key] = {"job": array, "memory_mib": memory, "tasks": rows}
        write_report(record, ledger)
    if "comparison" not in ledger:
        parents = ":".join(group["job"] for group in ledger.values())
        command = [sys.executable, str(code / "compare_468.py"), str(root)]
        comparison = submit([
            "--partition=lowpri-short", "--job-name=468-compare", "--cpus-per-task=1", "--mem=1536M",
            "--time=20", f"--dependency=afterok:{parents}", "--kill-on-invalid-dep=yes",
            f"--output={root}/logs/%x-%j.out", f"--chdir={root}", f"--wrap={join(command)}",
        ])
        ledger["comparison"] = {"job": comparison}
        write_report(record, ledger)
    print({key: val["job"] for key, val in ledger.items()}, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
