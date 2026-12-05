"""Pack a soft X-ray archive's digitizer CSVs into lossless HDF5 containers.

Walks ``{root}/{shot}/digitizer_{daq}_{shot}.csv`` -- the layout of
``legacy/soft_x_rays`` in a FileDB -- and writes ``digitizer_{daq}_{shot}.h5``
beside each CSV (see :mod:`vaft.database.digitizer_hdf5`). A container is only
renamed into place after it regenerates the CSV byte for byte, so the CSV can
be removed with ``--delete-csv``; without it both are kept and the mapper reads
the container. A CSV that does not follow the writer's exact text format, or
does not parse (ragged rows), is logged and left alone.

Each shot's ``provenance.json`` gains a ``containers`` entry recording the
source CSV's size and sha256, which is what still identifies the original once
the CSV is gone.

Restartable: a shot whose CSV already has a container is re-verified against
that CSV (not re-packed) and, with ``--delete-csv``, only then removed. Every
outcome is appended to ``--log`` (JSON lines).

The walk, lock, log and provenance logic is the generic
:func:`vaft.database.external_archive.convert_tree` with the ``soft_x_rays``
registration (:mod:`vaft.machine_mapping.external_archives`); this command
only parses arguments. ``vaft external-archive convert soft_x_rays`` reaches
the same API.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Iterable

from vaft.database import external_archive as ea

ARCHIVE = "soft_x_rays"
PROVENANCE_NAME = ea.PROVENANCE_NAME
LOCK_NAME = ".sxr_pack.lock"


def _record_provenance(shot_dir: Path, entries: dict[str, dict[str, Any]]) -> None:
    """Merge ``entries`` into the shot's ``provenance.json`` ``containers``."""
    ea.update_provenance(shot_dir, lambda payload: payload.setdefault("containers", {}).update(entries))


def _pack_shot(shot_dir: Path, delete_csv: bool, dry_run: bool) -> list[dict[str, Any]]:
    """Pack every digitizer CSV of one shot."""
    return ea.convert_shot(shot_dir, ARCHIVE, delete_source=delete_csv, dry_run=dry_run)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaft sxr-pack", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, required=True,
                        help="The soft X-ray tree: {root}/{shot}/digitizer_*.csv "
                             "(e.g. $VAFT_FILEDB_DIR/legacy/soft_x_rays).")
    parser.add_argument("--first-shot", type=int, default=None)
    parser.add_argument("--last-shot", type=int, default=None)
    parser.add_argument("--jobs", type=int, default=1, help="Worker processes (one shot each).")
    parser.add_argument("--delete-csv", action="store_true",
                        help="Remove each CSV once its container regenerates it byte for byte.")
    parser.add_argument("--dry-run", action="store_true", help="Report without writing.")
    parser.add_argument("--log", type=Path, default=None,
                        help="JSON-lines outcome log (default: {root}/_sxr_pack_log.jsonl).")
    return parser


def _report_failure(record: dict[str, Any]) -> None:
    if record["status"] == "failed":
        print(f"FAILED {record['shot']} {record['csv']}: {record['error']}", file=sys.stderr)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    root = args.root.expanduser()
    if not root.is_dir():
        raise SystemExit(f"{root} is not a directory")
    try:
        report = ea.convert_tree(
            root, ARCHIVE,
            first=args.first_shot, last=args.last_shot, jobs=args.jobs,
            delete_source=args.delete_csv, dry_run=args.dry_run,
            log_path=args.log, lock_name=LOCK_NAME, on_outcome=_report_failure,
        )
    except ea.ArchiveLockedError as error:
        raise SystemExit(f"Another sxr-pack run holds {root / LOCK_NAME}") from error

    summary = ", ".join(f"{key}={value}" for key, value in sorted(report.counts.items()))
    print(f"{report.shots} shot directories: {summary or 'nothing to do'}")
    if report.source_bytes:
        before, after = report.source_bytes, report.container_bytes
        print(f"CSV {before / 1e9:.2f} GB -> HDF5 {after / 1e9:.2f} GB ({after / before:.1%})")
    return 1 if report.failed else 0


__all__ = ["main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
