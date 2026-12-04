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

``update`` adds the archived PIG to each shot's existing diagnostics product
(:func:`vaft.database.barometry_update.update_diagnostics_barometry`) and, with
``--replicate``, rewrites only ``barometry.h5`` of that shot on HSDS ``main``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Iterable

from vaft.database.filedb import FileDB

PROVENANCE_NAME = "provenance.json"
SUPERSEDED_DIR = "superseded"
_SCOPE = re.compile(r"^(?P<shot>\d{5,6})\.csv$")
_SHARE = re.compile(r"^pig_raw_(?P<shot>\d{5,6})\.csv$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _classify(path: Path) -> tuple[int, str] | None:
    from vaft.machine_mapping.barometry import PIG_FORMAT_SCOPE, PIG_FORMAT_SHARE

    for pattern, file_format in ((_SCOPE, PIG_FORMAT_SCOPE), (_SHARE, PIG_FORMAT_SHARE)):
        match = pattern.match(path.name)
        if match:
            return int(match.group("shot")), file_format
    return None


def discover(sources: Iterable[Path]) -> list[tuple[Path, int, str]]:
    """PIG files among ``sources`` (files, or directories searched recursively)."""
    found: list[tuple[Path, int, str]] = []
    for source in sources:
        paths = [source] if source.is_file() else sorted(p for p in source.rglob("*.csv") if p.is_file())
        for path in paths:
            if path.name.startswith("._"):
                continue  # exFAT AppleDouble sidecar
            kind = _classify(path)
            if kind is not None:
                found.append((path, *kind))
    return found


def read_summary(path: Path | None) -> dict[int, float]:
    """``shot -> ch1_screen_top_V`` from a share package's ``pig_summary.csv``."""
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            int(row["shot"]): float(row["ch1_screen_top_V"])
            for row in csv.DictReader(handle)
            if row.get("shot") and row.get("ch1_screen_top_V")
        }


def _check_file(path: Path, file_format: str) -> float | None:
    """Refuse a file that is not the format its name claims; return its full scale."""
    from vaft.machine_mapping.barometry import PIG_FORMAT_SCOPE, _scope_full_scale, read_scope_csv

    text = path.read_text(encoding="utf-8-sig")
    if file_format == PIG_FORMAT_SCOPE:
        header, _ = read_scope_csv(text)
        full_scale = _scope_full_scale(header)
        if full_scale is None:
            raise ValueError(f"{path}: no Vertical Scale/Position in the scope header")
        return full_scale
    columns = [name.strip() for name in next(csv.reader(io.StringIO(text.split("\n", 1)[0])), [])]
    if "time_s" not in columns or "pig_shunt_voltage_V" not in columns:
        raise ValueError(f"{path}: not a PIG share CSV (needs time_s and pig_shunt_voltage_V)")
    return None


def _verified_copy(source: Path, destination: Path, expected: str, *, keep: Path | None = None) -> None:
    """Copy ``source`` to ``destination`` through a checked temporary.

    With ``keep``, the existing ``destination`` is moved there only once the
    new copy is verified, so a failed copy leaves the archived file in place.
    """
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        shutil.copy2(source, temporary)
        if _sha256(temporary) != expected:
            raise OSError(f"copy of {source} does not match its sha256")
        if keep is not None:
            keep.parent.mkdir(parents=True, exist_ok=True)
            os.replace(destination, keep)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def archive_file(
    filedb: FileDB,
    path: Path,
    shot: int,
    file_format: str,
    *,
    full_scale: float | None = None,
) -> dict[str, Any]:
    """Archive one PIG export into ``legacy/barometry_pig/{shot}/``; return its record."""
    from vaft.machine_mapping.barometry import PIG_FORMAT_SCOPE, PIG_TREE

    header_full_scale = _check_file(path, file_format)
    if file_format == PIG_FORMAT_SCOPE:
        full_scale, scale_source = header_full_scale, "scope header (5 div - position) * V/div"
    else:
        scale_source = "pig_summary.csv ch1_screen_top_V" if full_scale is not None else None
    directory = filedb.legacy(PIG_TREE, shot)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / path.name
    sha256 = _sha256(path)
    action = "unchanged"
    if destination.exists():
        previous = _sha256(destination)
        if previous != sha256:
            kept = directory / SUPERSEDED_DIR / f"{destination.stem}.sha-{previous[:8]}{destination.suffix}"
            _verified_copy(path, destination, sha256, keep=kept)
            action = "replaced"
    else:
        _verified_copy(path, destination, sha256)
        action = "archived"

    provenance_path = directory / PROVENANCE_NAME
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    provenance.setdefault("shot", shot)
    provenance.setdefault("diagnostic", "barometry_pig")
    files = provenance.setdefault("files", {})
    entry = files.get(path.name, {})
    if action != "unchanged" or not entry:
        entry = {
            "sha256": sha256,
            "size": path.stat().st_size,
            "format": file_format,
            "origin": str(path.resolve()),
            "archived_at": _now(),
        }
        files[path.name] = entry
    if full_scale is not None:
        provenance["ch1_full_scale_V"] = float(full_scale)
        provenance["ch1_full_scale_source"] = scale_source
    elif action == "replaced":
        # The earlier file's level does not describe the new bytes.
        provenance.pop("ch1_full_scale_V", None)
        provenance.pop("ch1_full_scale_source", None)
    if file_format != PIG_FORMAT_SCOPE:
        provenance.setdefault(
            "note",
            "Share-package CSV derived from the Tektronix export (time shifted to the VEST "
            "clock, CH1 kept); the original scope export was not supplied.",
        )
    temporary = provenance_path.with_name(f".{PROVENANCE_NAME}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, provenance_path)
    return {"shot": shot, "file": path.name, "format": file_format, "action": action, "sha256": sha256}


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
        summary = read_summary(args.summary)
        found = discover(args.sources)
        if not found:
            print("no PIG files found", file=sys.stderr)
            return 1
        failed = 0
        for path, shot, file_format in found:
            try:
                record = archive_file(filedb, path, shot, file_format, full_scale=summary.get(shot))
            except (OSError, ValueError) as error:
                failed += 1
                record = {"shot": shot, "file": path.name, "action": "failed", "error": str(error)}
            print(json.dumps(record, sort_keys=True))
        return 1 if failed else 0

    from vaft.database.barometry_update import BarometryUpdateError, update_diagnostics_barometry
    from vaft.machine_mapping.barometry import PIG_TREE

    tree = filedb.root / "legacy" / PIG_TREE
    if args.shot:
        shots = list(args.shot)
    elif tree.is_dir():
        shots = sorted(int(p.name) for p in tree.iterdir() if p.is_dir() and p.name.isdigit())
    else:
        shots = []
    failed = 0
    for shot in shots:
        try:
            result = update_diagnostics_barometry(filedb, shot, dry_run=args.dry_run).to_dict()
        except BarometryUpdateError as error:
            failed += 1
            print(json.dumps({"shot": shot, "status": "failed", "reason": str(error)}, sort_keys=True))
            continue
        if args.replicate and not args.dry_run and result["status"] in ("success", "unchanged"):
            from vaft.database.replication import replicate_stage

            try:
                record = replicate_stage("diagnostics", shot, filedb=filedb, ids=("barometry",))
            except Exception as error:  # noqa: BLE001 -- report per shot, carry on with the batch
                failed += 1
                result["replication"] = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
            else:
                result["replication"] = {"state": record.state, "ids": list(record.ids), "remote": record.remote_uri}
                if record.state == "failed":
                    failed += 1
        result["pig"] = {k: v for k, v in result.get("pig", {}).items() if k != "clipped_intervals_s"}
        print(json.dumps(result, sort_keys=True, default=str))
    return 1 if failed else 0


__all__ = ["archive_file", "discover", "main", "read_summary"]


if __name__ == "__main__":
    raise SystemExit(main())
