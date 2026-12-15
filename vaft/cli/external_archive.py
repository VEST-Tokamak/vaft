"""Archive, look up, convert and apply externally recorded diagnostics.

Every diagnostic that reaches VAFT as per-shot files outside the DAQ is a
registered external archive under FileDB ``legacy/{tree}/{shot}/``
(:mod:`vaft.database.external_archive`; VEST registrations in
:mod:`vaft.machine_mapping.external_archives`)::

    vaft external-archive list
    vaft external-archive status  NAME --shot N [--filedb ROOT]
    vaft external-archive archive NAME FILES-OR-DIRS... [--filedb ROOT]
    vaft external-archive convert NAME [--filedb ROOT | --root TREE] [--first-shot N] [--last-shot N]
                                  [--jobs N] [--delete-source] [--dry-run] [--log PATH]
    vaft external-archive update  NAME [--filedb ROOT] [--shot N ...] [--dry-run] [--replicate]

Each prints one JSON object per line. ``barometry-pig`` and ``sxr-pack`` are
the same operations with their historical arguments.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Iterable

from vaft.database import external_archive as ea
from vaft.database.filedb import FileDB


def _filedb(value: str | None) -> FileDB:
    root = value or os.environ.get(FileDB.canonical_environment_variable)
    if not root:
        raise SystemExit("Give --filedb or set VAFT_FILEDB_DIR")
    return FileDB(root)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vaft external-archive", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="registered archives and what each supports")

    status = sub.add_parser("status", help="what the archive holds for one shot")
    status.add_argument("name")
    status.add_argument("--shot", type=int, action="append", required=True)
    status.add_argument("--filedb", help="FileDB root (default: $VAFT_FILEDB_DIR)")

    archive = sub.add_parser("archive", help="copy files into legacy/{tree}/{shot}/ with provenance")
    archive.add_argument("name")
    archive.add_argument("sources", nargs="+", type=Path, help="files or directories holding them")
    archive.add_argument("--filedb", help="FileDB root (default: $VAFT_FILEDB_DIR)")

    convert = sub.add_parser("convert", help="convert archived files into their verified container")
    convert.add_argument("name")
    convert.add_argument("--filedb", help="FileDB root (default: $VAFT_FILEDB_DIR)")
    convert.add_argument("--root", type=Path, help="the archive tree itself, instead of --filedb")
    convert.add_argument("--first-shot", type=int)
    convert.add_argument("--last-shot", type=int)
    convert.add_argument("--jobs", type=int, default=1, help="worker processes (one shot each)")
    convert.add_argument("--delete-source", action="store_true",
                         help="remove each source once its container is verified and recorded")
    convert.add_argument("--dry-run", action="store_true", help="report without writing")
    convert.add_argument("--log", type=Path, help="JSON-lines outcome log (default: in the tree)")

    update = sub.add_parser("update", help="apply the archive to existing stage products")
    update.add_argument("name")
    update.add_argument("--filedb", help="FileDB root (default: $VAFT_FILEDB_DIR)")
    update.add_argument("--shot", type=int, action="append", help="shot to update (default: every archived shot)")
    update.add_argument("--dry-run", action="store_true", help="check, write nothing")
    update.add_argument("--replicate", action="store_true",
                        help="after updating, rewrite only the archive's IDS on the remote")
    return parser


def _emit(record: dict) -> None:
    print(json.dumps(record, sort_keys=True, default=str))


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "list":
        for spec in ea.external_archives().values():
            _emit({
                "name": spec.name,
                "tree": f"legacy/{spec.tree}",
                "description": spec.description,
                "formats": [fmt.name for fmt in spec.formats],
                "convert": spec.converter is not None,
                "update": spec.updater is not None,
                "replicate": list(spec.replicate[1]) if spec.replicate else [],
            })
        return 0

    try:
        spec = ea.external_archive(args.name)
    except KeyError as error:
        raise SystemExit(str(error.args[0])) from None

    if args.command == "status":
        filedb = _filedb(args.filedb)
        archived = True
        for shot in args.shot:
            status = ea.archive_status(filedb, spec, shot)
            archived &= status["archived"]
            _emit(status)
        return 0 if archived else 1

    if args.command == "archive":
        if not spec.formats:
            raise SystemExit(f"{spec.name} accepts no files for archiving")
        records = ea.archive_files(_filedb(args.filedb), spec, args.sources)
        if not records:
            print(f"no {spec.name} files found", file=sys.stderr)
            return 1
        for record in records:
            _emit(record)
        return 1 if any(record["action"] == "failed" for record in records) else 0

    if args.command == "convert":
        if spec.converter is None:
            raise SystemExit(f"{spec.name} has no converter")
        root = args.root.expanduser() if args.root else ea.archive_root(_filedb(args.filedb), spec)
        try:
            report = ea.convert_tree(
                root, spec.name,
                first=args.first_shot, last=args.last_shot, jobs=args.jobs,
                delete_source=args.delete_source, dry_run=args.dry_run, log_path=args.log,
                on_outcome=_emit,
            )
        except ea.ExternalArchiveError as error:
            raise SystemExit(str(error)) from None
        _emit({"shots": report.shots, "counts": report.counts,
               "source_bytes": report.source_bytes, "container_bytes": report.container_bytes})
        return 1 if report.failed else 0

    if spec.updater is None:
        raise SystemExit(f"{spec.name} has no updater")
    if args.replicate and not args.dry_run and spec.replicate is None:
        raise SystemExit(f"{spec.name} declares no replication target")
    failed = 0
    for result in ea.update_shots(_filedb(args.filedb), spec, args.shot,
                                  dry_run=args.dry_run, replicate=args.replicate):
        failed += ea.update_failed(result)
        _emit(result)
    return 1 if failed else 0


__all__ = ["main"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
