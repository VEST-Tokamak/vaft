"""Screen ranked smaller EFIT domains and keep the first hard failure per box."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from domain_grid import ROUTINE_DOMAIN
from qualify_resolution import write_report
from resolution_compare import status_rows, usable

CODE = Path(__file__).resolve().parent
SHOTS = (42962, 39916, 42929)  # The first box lost 42962 at 330 ms.


def smaller_domains(preflight):
    routine_area = (ROUTINE_DOMAIN[1] - ROUTINE_DOMAIN[0]) * (ROUTINE_DOMAIN[3] - ROUTINE_DOMAIN[2])
    return [
        row for row in preflight["candidates"]
        if not row["geometric_rejections"] and row["area_m2"] < routine_area - 1e-9
    ]


def run(command):
    subprocess.run([sys.executable, *map(str, command)], check=True)


def screen(root, index):
    preflight = json.loads((root / "domain-preflight.json").read_text())
    row = smaller_domains(preflight)[index]
    grid = preflight["grid"]
    nw, nh = grid.split("x")
    target = root / f"box/b{index:02d}"
    target.mkdir(parents=True, exist_ok=True)
    output = target / "screen.json"
    if output.is_file():
        return
    edges = [f"{edge:.12g}" for edge in row["box"]]
    table = target / "table"
    if not (table / "efund_table_manifest.json").is_file():
        run([
            CODE.parent / "efit_tables/regenerate_legacy_table.py",
            "--efund", os.environ["VAFT_2596_EFUND"], "--output", table,
            "--nw", nw, "--nh", nh,
            *(f"--{name}={value}" for name, value in zip(("rleft", "rright", "zbotto", "ztop"), edges)),
        ])
    test = subprocess.run([
        sys.executable, str(CODE / "resolution_vacuum.py"), str(root / "tables" / grid), grid,
        str(table), grid, str(target / "vacuum.json"),
    ], check=False)
    result = {"index": index, "grid": grid, "box": row["box"], "area_m2": row["area_m2"], "shots": {}}
    if test.returncode:
        result["status"] = "vacuum_gate_failed"
        write_report(output, result)
        return
    for shot in SHOTS:
        candidate = target / f"full/{shot}/{grid}"
        complete = candidate / "validation.json"
        if not complete.is_file():
            if (candidate / "report.json").exists():
                raise RuntimeError(f"{candidate} contains an incomplete prior attempt")
            run([
                CODE / "qualify_resolution.py", "--efit", os.environ["VAFT_2596_EFIT"],
                "--eddy", root / f"input/filedb/omas/eddy/{shot}/output/eddy.json.gz",
                "--table", table, "--domain", *edges, "--grid", grid, "--shot", shot,
                "--output", candidate,
            ])
        reference = root / f"full/{shot}/{grid}"
        before, after = (
            status_rows(json.loads((path / "report.json").read_text())) for path in (reference, candidate)
        )
        if before.keys() != after.keys():
            raise RuntimeError(f"changed cohort for box {index:02d}, shot {shot}")
        lost = [time for time in before if usable(before[time]) and not usable(after[time])]
        result["shots"][shot] = {"requested": len(before), "lost_usable_ms": lost}
        if lost:
            result["status"] = "new_unusable_slices"
            write_report(output, result)
            return
    result["status"] = "passed_usable_slice_gate"
    write_report(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    if args.index <= 0:
        parser.error("the first candidate is managed by the domain pilot")
    screen(args.root.resolve(), args.index)
