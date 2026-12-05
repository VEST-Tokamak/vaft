#!/usr/bin/env python3
"""Validate one shot's LID MAT uploads and write its corrective stage product."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from omas import ODS

from vaft.database.filedb import FileDB
from vaft.machine_mapping.interferometer import (
    CODE_VERSION,
    LID_TOKENS,
    interferometer,
    interferometer_94ghz,
    interferometer_282ghz,
    interferometer_uploads,
)
from vaft.machine_mapping.dataset_description import dataset_description
from vaft.omas.vest_upstream import sha256_file, write_manifest, write_stage_product

LOGGER = logging.getLogger(__name__)
BUILDERS = {"94ghz": interferometer_94ghz, "282ghz": interferometer_282ghz}


def _previous_manifest(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _archived_source(legacy: Path, record: dict) -> Path:
    path = (legacy / record["archive"]).resolve()
    if not path.is_relative_to(legacy.resolve()) or not path.is_file():
        raise ValueError(f"Missing or invalid archived LID input: {path}")
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Archived LID input differs from its recorded SHA-256: {path}")
    return path


def _copy_upload(source: Path, snapshot: Path) -> str:
    before = source.stat()
    shutil.copyfile(source, snapshot)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_ino
    ):
        raise ValueError(f"LID upload changed while being copied: {source}")
    return sha256_file(snapshot)


def _shot_ods(shot: int) -> ODS:
    ods = ODS(imas_version="3.41.0")
    dataset_description(ods, shot, {
        "source_type": "shot", "run": 1, "machine": "VEST", "user": "vaft",
        "description": "VEST interferometer line-integrated electron density",
    })
    return ods


def generate(
    shot: int, data_root: str, filedb_root: Path, output: Path, metadata: Path,
) -> dict:
    """Validate both inputs before replacing the current product or archiving uploads."""
    legacy = FileDB(filedb_root).legacy("interferometer", shot)
    previous = _previous_manifest(metadata)
    uploaded = interferometer_uploads(shot, data_root) if data_root else {}
    manifest = {"schema_version": 1, "stage": "interferometer", "shot": shot}
    if previous.get("backfill") is not None:
        manifest["backfill"] = previous["backfill"]
    elif previous.get("kind") == "mat" or ("products" in previous and "sources" in previous):
        manifest["backfill"] = previous
    ods = _shot_ods(shot)
    try:
        with ExitStack() as stack:
            previous_sources = (previous.get("input") or {}).get("sources", {})
            files = {}
            sources = {}
            pending = []
            for system, token in LID_TOKENS.items():
                name = f"{shot}_{token}_LID.mat"
                canonical = legacy / name
                if system in uploaded:
                    source = uploaded[system]
                    legacy.mkdir(parents=True, exist_ok=True)
                    temporary = Path(stack.enter_context(TemporaryDirectory(dir=legacy)))
                    snapshot = temporary / name
                    digest = _copy_upload(source, snapshot)
                    if canonical.is_file() and sha256_file(canonical) == digest:
                        archive = canonical
                    else:
                        archive = legacy / "versions" / digest / name
                        pending.append((snapshot, archive, digest))
                    files[system] = snapshot
                    sources[system] = {
                        "source": source.resolve().as_uri(), "sha256": digest,
                        "archive": archive.relative_to(legacy).as_posix(),
                    }
                elif system in previous_sources:
                    files[system] = _archived_source(legacy, previous_sources[system])
                    sources[system] = previous_sources[system]
                elif canonical.is_file():
                    files[system] = canonical
                    sources[system] = {
                        "source": canonical.resolve().as_uri(), "sha256": sha256_file(canonical),
                        "archive": name,
                    }

            manifest["input"] = {"sources": sources}
            manifest["mapping_version"] = CODE_VERSION
            if not files:
                manifest["status"] = "unavailable"
                manifest["reason"] = "No interferometer LID MAT was available for the shot"
            else:
                if (
                    previous.get("status") == "success"
                    and previous.get("input") == manifest["input"]
                    and previous.get("mapping_version") == CODE_VERSION
                    and all(archive.is_file() and sha256_file(archive) == digest
                            for _, archive, digest in pending)
                    and output.is_file()
                    and sha256_file(output) == (previous.get("output") or {}).get("sha256")
                ):
                    return previous

                if len(files) == 2:
                    interferometer(ods, shot, mat_file_94ghz=files["94ghz"], mat_file_282ghz=files["282ghz"])
                else:
                    system, path = next(iter(files.items()))
                    BUILDERS[system](ods, shot, mat_file=path)

                provenance = "interferometer.ids_properties.provenance.node.0"
                ods[f"{provenance}.path"] = "channel(:)/n_e_line"
                ods[f"{provenance}.sources"] = [
                    f"{source['source']} sha256={source['sha256']} ({system}; line_den, m^-2)"
                    for system, source in sources.items()
                ]
                manifest["status"] = "success"
                manifest["channels"] = len(ods["interferometer.channel"])
                manifest["systems"] = list(files)
                manifest["time_unit"] = "s"
                manifest["line_density_unit"] = "m^-2"
                for snapshot, archive, digest in pending:
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(snapshot, archive)
                    except FileExistsError:
                        if sha256_file(archive) != digest:
                            raise ValueError(f"Existing LID archive differs: {archive}")
    except Exception as error:  # report malformed uploads through the worker's retry contract
        LOGGER.exception("Interferometer stage failed for shot %s", shot)
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        manifest.pop("channels", None)
        manifest.pop("systems", None)
        manifest["input"] = (previous.get("input") or {}) if output.is_file() else {"sources": {}}
        ods = _shot_ods(shot)

    if manifest["status"] != "success" and output.is_file():
        manifest["output"] = {"name": output.name, "sha256": sha256_file(output)}
        write_manifest(manifest, metadata)
    else:
        write_stage_product(ods, manifest, output=output, metadata=metadata, compression="gzip")
    return _previous_manifest(metadata)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--data-root", default="")
    parser.add_argument("--filedb-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    manifest = generate(args.shot, args.data_root, args.filedb_root, args.output, args.metadata)
    LOGGER.info("Interferometer product %s (%s)", args.output, manifest["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
