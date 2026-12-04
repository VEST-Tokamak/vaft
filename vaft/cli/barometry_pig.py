"""Archive VEST in-situ Penning gauge (PIG) exports and apply them as barometry.gauge.1.

The PIG is recorded on an oscilloscope only on some shots, so it reaches VAFT
through the corrective path, in two steps::

    python -m vaft.cli barometry-pig archive <files-or-dirs> --filedb ROOT [--summary pig_summary.csv]
    python -m vaft.cli barometry-pig update --filedb ROOT [--shot N ...] [--replicate]

``archive`` copies each export, byte for byte, into
``legacy/barometry_pig/{shot}/`` and records its sha256, format and origin in
``provenance.json``.  Two formats are recognised:

* ``{shot}.csv`` -- the Tektronix MDO3014 export itself (21 header rows; CH1 is
  the shunt voltage).  Its header gives the CH1 full-scale level.
* ``pig_raw_{shot}.csv`` -- the share-package CSV (``time_s``,
  ``pig_shunt_voltage_V``, ``pig_current_A``), already on the VEST time base.
  Its full-scale level comes from the package's ``pig_summary.csv``
  (``ch1_screen_top_V``) when ``--summary`` is given.

A file whose archived bytes differ is replaced and the earlier bytes kept under
``superseded/``.  Re-archiving an unchanged file touches nothing.

The archive, lookup and update logic is the generic
:mod:`vaft.database.external_archive` API with the ``barometry_pig``
registration (:mod:`vaft.machine_mapping.external_archives`); this command
only parses arguments. ``vaft external-archive ... barometry_pig`` reaches the
same API.

``update`` adds the archived PIG to each shot's existing diagnostics product
(:func:`vaft.database.barometry_update.update_diagnostics_barometry`) and, with
``--replicate``, rewrites only ``barometry.h5`` of that shot on HSDS ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterable

from vaft.database import external_archive as ea
from vaft.database.filedb import FileDB

ARCHIVE = "barometry_pig"
PROVENANCE_NAME = ea.PROVENANCE_NAME
SUPERSEDED_DIR = ea.SUPERSEDED_DIR


def discover(sources: Iterable[Path]) -> list[tuple[Path, int, str]]:
    """PIG files among ``sources`` (files, or directories searched recursively)."""
    return [(c.path, c.shot, c.format.name) for c in ea.discover(ARCHIVE, sources)]


def read_summary(path: Path | None) -> dict[int, float]:
    """``shot -> ch1_screen_top_V`` from a share package's ``pig_summary.csv``."""
    from vaft.machine_mapping.external_archives import read_pig_summary

    return read_pig_summary(path)


def archive_file(
    filedb: FileDB,
    path: Path,
    shot: int,
    file_format: str,
    *,
    full_scale: float | None = None,
) -> dict[str, Any]:
    """Archive one PIG export into ``legacy/barometry_pig/{shot}/``; return its record."""
    from vaft.machine_mapping.external_archives import pig_summary_provenance

    spec = ea.external_archive(ARCHIVE)
    fmt = spec.format(file_format)
    summary = {} if full_scale is None else {int(shot): full_scale}
    extra = pig_summary_provenance(summary)(ea.ArchiveCandidate(Path(path), int(shot), fmt))
    return ea.archive_file(filedb, spec, Path(path), int(shot), fmt, provenance=extra)


def _filedb(value: str | None) -> FileDB:
    root = value or os.environ.get(FileDB.canonical_environment_variable)
    if not root:
        raise SystemExit("Give --filedb or set VAFT_FILEDB_DIR")
    return FileDB(root)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m vaft.cli barometry-pig", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    archive = sub.add_parser("archive", help="copy PIG exports into legacy/barometry_pig/{shot}/")
    archive.add_argument("sources", nargs="+", type=Path, help="PIG CSV files or directories holding them")
    archive.add_argument("--filedb", help="FileDB root (default: $VAFT_FILEDB_DIR)")
    archive.add_argument("--summary", type=Path, help="share package pig_summary.csv (full-scale levels)")

    update = sub.add_parser("update", help="add the archived PIG to existing diagnostics products")
    update.add_argument("--filedb", help="FileDB root (default: $VAFT_FILEDB_DIR)")
    update.add_argument("--shot", type=int, action="append", help="shot to update (default: every archived shot)")
    update.add_argument("--dry-run", action="store_true", help="check, write nothing")
    update.add_argument(
        "--replicate",
        action="store_true",
        help="after updating, rewrite only barometry.h5 of the shot on HSDS main",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    filedb = _filedb(args.filedb)
    if args.command == "archive":
        from vaft.machine_mapping.external_archives import pig_summary_provenance

        records = ea.archive_files(
            filedb, ARCHIVE, args.sources, provenance=pig_summary_provenance(read_summary(args.summary))
        )
        if not records:
            print("no PIG files found", file=sys.stderr)
            return 1
        for record in records:
            print(json.dumps(record, sort_keys=True))
        return 1 if any(record["action"] == "failed" for record in records) else 0

    failed = 0
    for result in ea.update_shots(filedb, ARCHIVE, args.shot, dry_run=args.dry_run, replicate=args.replicate):
        failed += ea.update_failed(result)
        if result.get("status") == "failed" and "reason" in result:
            print(json.dumps(result, sort_keys=True))
            continue
        result["pig"] = {k: v for k, v in result.get("pig", {}).items() if k != "clipped_intervals_s"}
        print(json.dumps(result, sort_keys=True, default=str))
    return 1 if failed else 0


__all__ = ["archive_file", "discover", "main", "read_summary"]


if __name__ == "__main__":
    raise SystemExit(main())
