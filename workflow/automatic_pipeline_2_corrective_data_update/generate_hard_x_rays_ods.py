#!/usr/bin/env python3
"""Build one shot's local HXR archive product and manifest."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import traceback
from copy import deepcopy
from pathlib import Path, PurePath
from tempfile import TemporaryDirectory

import numpy as np
from omas import ODS

from vaft.machine_mapping.dataset_description import dataset_description
from vaft.machine_mapping.hard_x_rays import HXR_DAQ_LABEL
from vaft.omas import _replace_with_retry, load
from vaft.omas.vest_upstream import (
    build_hard_x_rays_ods,
    sha256_file,
    write_manifest,
    write_stage_product,
)


class _InvalidStage(ValueError):
    """A serialized candidate failed verification before publication."""


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate HXR manifest key")
    return obj


def _reject_constant(value: str):
    raise ValueError(f"Invalid JSON constant: {value}")


def _read_manifest(path: Path):
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def _valid_input(record: object, shot: int) -> bool:
    """Check the archive's complete input set without accessing any recorded path."""
    if not isinstance(record, dict) or set(record) != {"format", "sha256"}:
        return False
    hashes = record["sha256"]
    if not isinstance(hashes, dict) or not hashes:
        return False
    if any(
        "\x00" in path or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        for path, digest in hashes.items()
    ):
        return False

    directory = PurePath(next(iter(hashes))).parent
    if record["format"] == "historical_shot_csv":
        names = [f"{shot}HXR.csv", "provenance.json"]
    elif record["format"] == "digitizer_eflux":
        names = [f"digitizer_hxr_Eflux_{HXR_DAQ_LABEL}_{shot}.csv"]
    else:
        return False
    return set(hashes) == {str(directory / name) for name in names}


def _retained_input(metadata: Path, shot: int, output: dict[str, str]) -> dict | None:
    """Carry forward only the successful input associated with these output bytes."""
    try:
        previous = _read_manifest(metadata)
    except (OSError, ValueError, RecursionError):
        return None
    if (
        not isinstance(previous, dict)
        or type(previous.get("schema_version")) is not int
        or previous["schema_version"] != 1
        or previous.get("stage") != "hard_x_rays"
        or type(previous.get("shot")) is not int
        or previous["shot"] != shot
        or previous.get("output") != output
    ):
        return None

    status = previous.get("status")
    if status == "success":
        record = previous.get("input")
    elif status in ("failed", "unavailable"):
        record = previous.get("retained_input")
    else:
        return None
    return record if _valid_input(record, shot) else None


def _check_mapped(mapped, saved, path: str = "") -> None:
    # Walking actual keys also checks empty historical bands and absent axes.
    # A leaf-only comparison would lose the uncalibrated band structures.
    if isinstance(mapped, ODS):
        keys = mapped.keys()
        if not isinstance(saved, ODS) or set(saved.keys()) != set(keys):
            raise ValueError(f"Saved HXR structure differs at {path or 'root'}")
        for key in keys:
            _check_mapped(mapped.getraw(key), saved.getraw(key), f"{path}.{key}" if path else str(key))
        return
    if isinstance(saved, ODS):
        raise TypeError(f"Expected a leaf at {path}")

    # Compare Python and NumPy scalars alike and preserve string-array shape.
    # OMAS JSON round-trips binary64 values, so even a one-ULP change matters.
    expected, actual = np.asarray(mapped), np.asarray(saved)
    if expected.dtype.kind != actual.dtype.kind or not np.array_equal(expected, actual):
        raise ValueError(f"Saved {path} differs from mapping")


def _check_manifest(path: Path, expected: dict) -> None:
    # Compare JSON types too: Python equality conflates true, 1 and 1.0.
    if json.dumps(_read_manifest(path), sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Staged HXR manifest differs from mapping")


def _publish_product(ods: ODS, manifest: dict, output: Path, metadata: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as workdir, TemporaryDirectory(dir=metadata.parent) as metadir:
        candidate = Path(workdir) / output.name
        staged = Path(metadir) / metadata.name
        # Keep the reference independent even if serialization mutates its inputs.
        write_stage_product(deepcopy(ods), deepcopy(manifest), output=candidate, metadata=staged)
        try:
            saved = load(candidate, imas_version=ods.imas_version)
            _check_mapped(ods, saved)
            shot = manifest["shot"]
            if saved.get("dataset_description.data_entry.pulse") != shot:
                raise ValueError("Staged HXR shot differs from manifest")
            if manifest["status"] == "success" and not _valid_input(manifest["input"], shot):
                raise ValueError("Invalid HXR archive input")
            binding = {"name": output.name, "sha256": sha256_file(candidate)}
            _check_manifest(staged, dict(manifest, output=binding))
        except gzip.BadGzipFile as error:
            raise _InvalidStage(f"Invalid HXR gzip product: {error}") from error
        except OSError:
            raise
        except Exception as error:
            raise _InvalidStage(f"HXR verification failed: {error}") from error

        # Each replacement is atomic separately. Publication errors must propagate.
        _replace_with_retry(candidate, output)
        _replace_with_retry(staged, metadata)


def _publish_manifest(manifest: dict, metadata: Path) -> None:
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=metadata.parent) as metadir:
        staged = Path(metadir) / metadata.name
        write_manifest(manifest, staged)
        _check_manifest(staged, manifest)
        _replace_with_retry(staged, metadata)


def _failed_stage(shot: int, error: Exception) -> tuple[ODS, dict]:
    logging.getLogger(__name__).exception("HXR stage failed for shot %s", shot)
    ods = ODS()
    dataset_description(ods, shot, {
        "source_type": "shot", "run": 1, "machine": "VEST", "user": "vaft",
        "description": "VEST hard X-rays",
    })
    return ods, {
        "schema_version": 1,
        "stage": "hard_x_rays",
        "shot": shot,
        "status": "failed",
        "input": {},
        "error": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exc(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", required=True, type=int)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    try:
        ods, manifest = build_hard_x_rays_ods(shot=args.shot, data_root=args.data_root)
    except Exception as error:  # noqa: BLE001 - pipeline 2 records failures in the stage manifest
        ods, manifest = _failed_stage(args.shot, error)
    manifest.pop("retained_input", None)
    if manifest["status"] == "success":
        try:
            _publish_product(ods, manifest, args.output, args.metadata)
            return 0
        except _InvalidStage as error:
            ods, manifest = _failed_stage(args.shot, error)

    if args.output.is_file():
        manifest["output"] = {"name": args.output.name, "sha256": sha256_file(args.output)}
        retained = _retained_input(args.metadata, args.shot, manifest["output"])
        if retained is not None:
            manifest["retained_input"] = retained
    else:
        try:
            _publish_product(ods, manifest, args.output, args.metadata)
            return 0
        except _InvalidStage as error:
            # Even a first-run placeholder must be readable before publication.
            _, manifest = _failed_stage(args.shot, error)
    _publish_manifest(manifest, args.metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
