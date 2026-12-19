#!/usr/bin/env python3
"""Fill missing standard EFIT scalars after verifying a completed main snapshot."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from repair_acquisition_times import writer_guard
from vaft.database import summary
from vaft.database._equilibrium_scalars import EQUILIBRIUM_SCALARS, patch_legacy_equilibrium_scalars
from vaft.database.history import read_history_snapshot
from vaft.database.metadata import _journal
from vaft.database.ods import _source_revision


def candidate_rows(archived, current):
    """Use only explicitly derived values matching both observations."""
    if current.empty or current.eq_index.duplicated().any():
        return []
    current_records = current.attrs["provenance"].table
    valid = current_records.loc[
        current_records.status.isin(("computed", "fallback")) & current_records.step.ne("")
    ]
    qualified = set(zip(valid.eq_index, valid.column))
    actual = current.set_index("eq_index")
    candidates = []
    for row in archived.itertuples(index=False):
        index = int(row.eq_index)
        if index not in actual.index or not np.isclose(row.time_s, actual.at[index, "time_s"], atol=1e-9, rtol=0):
            continue
        candidate = {"eq_index": index, "time_s": float(row.time_s)}
        for field in EQUILIBRIUM_SCALARS:
            value = float(actual.at[index, field])
            original = float(getattr(row, field))
            if (index, field) in qualified and np.isfinite(value) and np.isclose(value, original, rtol=1e-9, atol=1e-12):
                candidate[field] = value
        if len(candidate) > 2:
            candidates.append(candidate)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--shots", nargs="+", type=int, help="Explicit canary or batch selection")
    parser.add_argument("--apply", action="store_true", help="Write missing scalar cells after verification")
    args = parser.parse_args()
    tables, manifest = read_history_snapshot(args.snapshot)
    if manifest["source"] != "main" or "overview" not in tables:
        parser.error("a completed main scientific snapshot is required")
    archived = tables["equilibrium_global"]
    if archived.duplicated(["shot", "eq_index"]).any():
        parser.error("snapshot has duplicate equilibrium slice identities")
    if args.shots:
        archived = archived.loc[archived.shot.isin(args.shots)]
    digest = hashlib.sha256((args.snapshot / "manifest.json").read_bytes()).hexdigest()
    for shot, group in archived.groupby("shot", sort=True):
        shot = int(shot)
        writer_guard()
        revision, domains = _source_revision("main", shot)
        if "equilibrium.h5" not in domains:
            _journal(args.journal, {"shot": shot, "status": "equilibrium_no_longer_available"})
            continue
        # Inspect the small target arrays before paying for another full
        # equilibrium extraction. Archived values are screening inputs only.
        try:
            screen = patch_legacy_equilibrium_scalars(
                shot,
                group[["eq_index", "time_s", *EQUILIBRIUM_SCALARS]].to_dict("records"),
                source="main",
                expected_revision=revision,
                evidence={"manifest_sha256": digest, "stage": "snapshot_screen_only"},
                journal=args.journal,
            )
        except ValueError as error:
            _journal(args.journal, {"shot": shot, "status": "snapshot_screen_unverified", "reason": str(error)})
            continue
        if screen["status"] != "would_fill":
            print(shot, screen["status"], 0, flush=True)
            continue
        current = summary(shots=[shot], source="main", preset="equilibrium_global", provenance=True)
        if _source_revision("main", shot)[0] != revision:
            _journal(args.journal, {"shot": shot, "status": "source_changed_during_extraction"})
            continue
        candidates = candidate_rows(group, current)
        if not candidates:
            _journal(args.journal, {"shot": shot, "status": "no_matching_derived_values"})
            continue
        writer_guard()
        result = patch_legacy_equilibrium_scalars(
            shot,
            candidates,
            source="main",
            expected_revision=revision,
            evidence={"manifest_sha256": digest, "method": "matching fresh canonical extraction"},
            journal=args.journal,
            dry_run=not args.apply,
        )
        print(shot, result["status"], sum(len(item["indices"]) for item in result["updates"].values()), flush=True)


if __name__ == "__main__":
    main()
