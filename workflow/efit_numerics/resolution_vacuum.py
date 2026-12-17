"""Check the fixed-location vacuum diagnostic responses in regenerated EFUND tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qualify_resolution import GRIDS, write_report
from vaft.code.efit.efund import read_fortran_arrays, read_table_manifest

RESPONSE_RECORDS = ("flux_loop", "poloidal_probe")
# Previous #459 regeneration agreed at 2e-9 relative. Use a record-scale
# absolute tolerance so rounding of nominally zero channels is well-defined.
RESPONSE_TOLERANCE = 2e-9


def read_responses(directory, grid):
    nw, nh = GRIDS[grid]
    blocks = {
        "pf": read_fortran_arrays(directory / "rfcoil.ddd"),
        "passive": read_fortran_arrays(directory / f"rv{nw}{nh}.ddd"),
    }
    return {
        f"{source}_{detector}": records[index]
        for source, records in blocks.items()
        for index, detector in enumerate(RESPONSE_RECORDS)
    }


def compare_response(reference, candidate):
    ref = np.asarray(reference, dtype=float)
    got = np.asarray(candidate, dtype=float)
    if ref.shape != got.shape:
        return {"status": "shape_mismatch", "reference_shape": ref.shape, "candidate_shape": got.shape}
    if not ref.size or not (np.isfinite(ref).all() and np.isfinite(got).all()):
        return {"status": "no_finite_response"}
    scale = float(np.max(np.abs(ref)))
    max_error = float(np.max(np.abs(got - ref)))
    bound = RESPONSE_TOLERANCE * scale
    return {
        "status": "pass" if max_error <= bound else "fail",
        "samples": int(ref.size), "reference_scale": scale, "max_abs_error": max_error,
        "abs_tolerance": bound,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reference_grid", choices=GRIDS)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("candidate_grid", choices=GRIDS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before = read_table_manifest(args.reference)
    after = read_table_manifest(args.candidate)
    if before is None or after is None or before["machine"]["era"] != after["machine"]["era"]:
        parser.error("both manifests must identify the same machine era")
    reference = read_responses(args.reference, args.reference_grid)
    candidate = read_responses(args.candidate, args.candidate_grid)
    rows = {name: compare_response(value, candidate[name]) for name, value in reference.items()}
    passed = all(row["status"] == "pass" for row in rows.values())
    write_report(args.output, {
        "status": "pass" if passed else "fail",
        "reference": before["table"]["identity"],
        "candidate": after["table"]["identity"],
        "responses": rows,
    })
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
