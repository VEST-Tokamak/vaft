#!/usr/bin/env python3
"""Validate one shot's LID MAT uploads and write its corrective stage product."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from omas import ODS

from vaft.database import replication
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
from vaft.omas import _replace_with_retry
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


def _snapshot_input(source: Path, legacy: Path, name: str, stack: ExitStack) -> tuple[Path, str]:
    snapshot = Path(stack.enter_context(TemporaryDirectory(dir=legacy))) / name
    before = source.stat()
    shutil.copyfile(source, snapshot)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_ino
    ):
        raise ValueError(f"LID input changed while being copied: {source}")
    return snapshot, sha256_file(snapshot)


def _shot_ods(shot: int) -> ODS:
    ods = ODS(imas_version="3.41.0")
    dataset_description(ods, shot, {
        "source_type": "shot", "run": 1, "machine": "VEST", "user": "vaft",
        "description": "VEST interferometer line-integrated electron density",
    })
    return ods


def _reusable_output(previous: dict, shot: int, output: Path, metadata: Path, saved: ODS) -> bool:
    try:
        replication._check_interferometer_provenance(saved, previous, shot)
        current = replication._interferometer_manifest(metadata)
        digest = previous["output"]["sha256"]
        return current == previous and replication._interferometer_sha256(current, shot, output) == digest
    except (OSError, RuntimeError, ValueError, TypeError, LookupError, AttributeError):
        # A damaged or mismatched product can be rebuilt from verified inputs.
        return False


def _recovery_sources(previous: dict, shot: int, output: Path, recorded: dict) -> tuple[dict | None, ODS | None]:
    """Return required inputs and any digest-bound snapshot eligible for reuse checks."""
    from vaft.omas import load

    if not output.is_file():
        return None, None
    bound = False
    try:
        if previous.get("status") == "success":
            # Bind coverage and reuse checks to the same private bytes.
            with TemporaryDirectory(prefix="vaft-lid-") as workdir:
                snapshot = Path(workdir) / output.name
                shutil.copyfile(output, snapshot)
                try:
                    replication._interferometer_sha256(previous, shot, snapshot)
                    bound = True
                except replication.ProductNotEligibleError:
                    pass  # Split publication. Only embedded sources are authoritative.
                saved = load(snapshot)
        else:
            # Failed attempts also hash the retained product, even with stale inputs.
            saved = load(output)
        if "interferometer" not in saved and previous.get("status") in ("failed", "unavailable"):
            return {}, None
        embedded = {}
        for line in saved.get("interferometer.ids_properties.provenance.node.0.sources", ()):
            match = re.fullmatch(r"(\S+) sha256=(\S+) \((\w+); line_den, m\^-2\)", line)
            if not match:
                raise ValueError("Unrecognized LID provenance")
            uri, digest, system = match.groups()
            embedded[system] = {"source": uri, "sha256": digest}
        replication._check_interferometer_provenance(saved, {"input": {"sources": embedded}}, shot)
        # A truncated source list must not silently discard measured channels.
        channels = sum({"94ghz": 5, "282ghz": 1}[system] for system in embedded)
        if len(saved.get("interferometer.channel", ())) != channels:
            return dict.fromkeys(LID_TOKENS), None
    except (OSError, RuntimeError, ValueError, TypeError, LookupError, AttributeError):
        # Bound records can still repair an unreadable or wrong-shot product.
        if bound and recorded:
            return None, None
        # Unknown coverage requires explicit replacements for both systems.
        return dict.fromkeys(LID_TOKENS), None

    # A swap can change a source digest. Trust bound repair records only when
    # they cover every measured system, regardless of the manifest summary.
    if bound and embedded.keys() <= recorded.keys():
        return None, saved
    return embedded, None


def _matches_source(record: dict, expected: dict | None) -> bool:
    return isinstance(record, dict) and expected is not None and all(
        record.get(key) == value for key, value in expected.items()
    )


def _check_mapped_data(mapped: ODS, saved: ODS) -> None:
    channels = len(mapped.get("interferometer.channel", ()))
    if len(saved.get("interferometer.channel", ())) != channels:
        raise ValueError("Saved interferometer channel count differs from mapping")

    # Compare both time locations, including the absence of the unused axis.
    paths = ["interferometer.ids_properties.homogeneous_time", "interferometer.time"]
    for index in range(channels):
        prefix = f"interferometer.channel.{index}"
        paths.extend((f"{prefix}.name", f"{prefix}.identifier"))
        for signal in ("n_e_line", "n_e_line_average"):
            paths.extend((f"{prefix}.{signal}.data", f"{prefix}.{signal}.time"))
        for point in ("first_point", "second_point", "third_point"):
            paths.extend(f"{prefix}.line_of_sight.{point}.{coord}" for coord in ("r", "phi", "z"))

        wavelengths = f"{prefix}.wavelength"
        count = len(mapped.get(wavelengths, ()))
        if len(saved.get(wavelengths, ())) != count:
            raise ValueError(f"Saved {wavelengths} count differs from mapping")
        for wave in range(count):
            paths.extend((f"{wavelengths}.{wave}.value", f"{wavelengths}.{wave}.phase_to_n_e_line"))
    for path in paths:
        if not np.array_equal(saved.get(path), mapped.get(path)):
            raise ValueError(f"Saved {path} differs from mapping")


def _publish_output(ods: ODS, manifest: dict, output: Path, metadata: Path) -> None:
    """Replace the product only after checking the serialized candidate."""
    from vaft.omas import load

    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workdir, TemporaryDirectory(dir=metadata.parent) as metadir:
        candidate = Path(workdir) / output.name
        staged_metadata = Path(metadir) / metadata.name
        # Keep the reference independent even if serialization mutates its inputs.
        write_stage_product(
            deepcopy(ods), deepcopy(manifest), output=candidate, metadata=staged_metadata, compression="gzip"
        )
        saved = load(candidate)
        shot = manifest["shot"]
        replication._check_interferometer_provenance(saved, manifest, shot)
        _check_mapped_data(ods, saved)
        staged = replication._interferometer_manifest(staged_metadata)
        digest = replication._interferometer_sha256(staged, shot, candidate)
        binding = {"name": output.name, "sha256": digest}
        # Compare JSON types too: Python equality conflates true, 1 and 1.0.
        expected = dict(manifest, output=binding)
        if json.dumps(staged, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError("Staged interferometer manifest differs from mapping")
        # Each rename is atomic separately. Record when the prior file is gone.
        _replace_with_retry(candidate, output)
        manifest["output"] = binding
        _replace_with_retry(staged_metadata, metadata)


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
    previous_sources = {}
    try:
        with ExitStack() as stack:
            recorded = (previous.get("input") or {}).get("sources", {})
            required, saved = _recovery_sources(previous, shot, output, recorded)
            previous_sources = {
                system: record for system, record in recorded.items()
                if required is None or _matches_source(record, required.get(system))
            }
            files = {}
            sources = {}
            pending = {}
            for system, token in LID_TOKENS.items():
                name = f"{shot}_{token}_LID.mat"
                canonical = legacy / name
                if system in uploaded:
                    source = uploaded[system]
                    legacy.mkdir(parents=True, exist_ok=True)
                    snapshot, digest = _snapshot_input(source, legacy, name, stack)
                    if canonical.is_file() and sha256_file(canonical) == digest:
                        archive = canonical
                    else:
                        archive = legacy / "versions" / digest / name
                        if not archive.is_file():
                            pending[system] = (snapshot, archive, digest)
                        elif sha256_file(archive) != digest:
                            raise ValueError(f"Existing LID archive differs: {archive}")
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

            for system, expected in (required or {}).items():
                if system not in uploaded and not _matches_source(sources.get(system, {}), expected):
                    raise ValueError(
                        f"Cannot verify {system} against the current interferometer product. "
                        f"Restore matching input records or upload {shot}_{LID_TOKENS[system]}_LID.mat"
                    )

            manifest["input"] = {"sources": sources}
            manifest["mapping_version"] = CODE_VERSION
            if not files:
                manifest["status"] = "unavailable"
                manifest["reason"] = "No interferometer LID MAT was available for the shot"
            else:
                if (
                    previous.get("status") == "success"
                    and previous.get("archive_snapshot_verified") is True
                    and previous.get("input") == manifest["input"]
                    and previous.get("mapping_version") == CODE_VERSION
                    and not pending
                    and output.is_file()
                    and "systems" in previous
                    and saved is not None
                    and _reusable_output(previous, shot, output, metadata, saved)
                ):
                    return previous

                # Only rebuilds need private copies of the already hashed archives.
                for system, path in files.items():
                    if system not in uploaded:
                        name = f"{shot}_{LID_TOKENS[system]}_LID.mat"
                        snapshot, digest = _snapshot_input(path, legacy, name, stack)
                        if digest != sources[system]["sha256"]:
                            raise ValueError(f"Archived LID input differs from its recorded SHA-256: {path}")
                        files[system] = snapshot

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
                # Check every reused archive before linking even the first new upload.
                for system, record in sources.items():
                    if system not in pending:
                        _archived_source(legacy, record)

                manifest["status"] = "success"
                manifest["channels"] = len(ods["interferometer.channel"])
                manifest["systems"] = list(files)
                manifest["time_unit"] = "s"
                manifest["line_density_unit"] = "m^-2"
                for snapshot, archive, digest in pending.values():
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(snapshot, archive)
                    except FileExistsError:
                        if sha256_file(archive) != digest:
                            raise ValueError(f"Existing LID archive differs: {archive}")
                # Only builds from verified private snapshots may be reused by the no-op path.
                manifest["archive_snapshot_verified"] = True
        if manifest["status"] == "success":
            _publish_output(ods, manifest, output, metadata)
            return manifest
    except Exception as error:
        if "output" in manifest:
            # A metadata or cleanup error after replacement cannot retain the prior input.
            raise
        LOGGER.exception("Interferometer stage failed for shot %s", shot)
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        manifest.pop("channels", None)
        manifest.pop("systems", None)
        manifest.pop("archive_snapshot_verified", None)
        manifest["input"] = {"sources": previous_sources if output.is_file() else {}}
        ods = _shot_ods(shot)

    if output.is_file():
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
