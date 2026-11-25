"""The reference-sample catalog as a deterministic snapshot for the documentation site.

``python -m vaft.data.sample_catalog --output docs/_data/reference_samples.yml``
writes what ``/reference/samples/`` renders. The snapshot is built from the
registered sample manifests, the packaged wheel projection and the release lock
(:mod:`vaft.data.sample_release`), never from a hand-written list. It only reads
files; it downloads nothing and does not contact GitHub, so it can never claim
that an asset is downloadable. Only entries the lock records as ``published``
carry a download link, and only the publishing tool sets that status after
verifying the uploaded bytes.

Server paths (``source.filedb_root``) are maintainer provenance and are not
published.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any, Iterable

import yaml

from . import sample_release

__all__ = ["SCHEMA_VERSION", "catalog", "main"]

SCHEMA_VERSION = 1
_GENERATOR = "python -m vaft.data.sample_catalog --output docs/_data/reference_samples.yml"
_DATA_ROOT = Path(__file__).resolve().parent
_PACKAGE_ROOT = _DATA_ROOT.parents[1]


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(_PACKAGE_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_kind(manifest: dict[str, Any]) -> str:
    source = manifest.get("source")
    if isinstance(source, dict) and source.get("kind"):
        return str(source["kind"])
    return "not recorded"


def _commit(manifest: dict[str, Any]) -> str:
    for block in ("source", "pipeline"):
        section = manifest.get(block)
        if isinstance(section, dict):
            for key in ("git_commit", "vaft_commit"):
                if section.get(key):
                    return str(section[key])
    return "not recorded"


def catalog(data_root: Path | None = None) -> dict[str, Any]:
    """The snapshot ``/reference/samples/`` renders."""
    root = data_root or _DATA_ROOT
    lock_file = sample_release.lock_path(root)
    lock = sample_release.load_lock(lock_file)
    tag = lock.get("release_tag", sample_release.RELEASE_TAG)
    repository = lock.get("repository", sample_release.REPOSITORY)
    sources: list[dict[str, str]] = [
        {"path": _relative(lock_file), "sha256": _sha256(sample_release._read(lock_file))}
    ]
    references = []
    for entry in lock.get("references", []):
        manifest_path = root / entry["manifest"]
        manifest: dict[str, Any] = {}
        if entry.get("current", True):
            data = sample_release._read(manifest_path)
            manifest = yaml.safe_load(data) or {}
            sources.append({"path": _relative(manifest_path), "sha256": _sha256(data)})
        published = entry.get("status") == "published"
        representations = {
            name: record for name, record in (manifest.get("representations") or {}).items()
            if isinstance(record, dict)
        }
        references.append(
            {
                "reference_id": entry["reference_id"],
                "shot": entry.get("shot"),
                "current": bool(entry.get("current", True)),
                "status": entry.get("status", "pending"),
                "machine": manifest.get("machine", "not recorded"),
                "imas_dd_version": manifest.get("imas_dd_version", "not recorded"),
                "source_kind": _source_kind(manifest),
                "generated_at_commit": _commit(manifest),
                "representations": sorted(representations),
                "manifest": f"vaft/data/{entry['manifest']}",
                "total_bytes": sum(a["size"] for a in entry.get("assets", [])),
                "assets": [
                    {
                        "path": asset["path"],
                        "name": asset["asset"],
                        "size": asset["size"],
                        "sha256": asset["sha256"],
                        "url": sample_release.asset_url(asset["asset"], tag=tag, repository=repository)
                        if published
                        else None,
                    }
                    for asset in entry.get("assets", [])
                ],
            }
        )
    packaged = []
    for manifest_path in sorted((root / "wheel_samples").glob("*/manifest.yaml")):
        data = sample_release._read(manifest_path)
        manifest = yaml.safe_load(data) or {}
        sources.append({"path": _relative(manifest_path), "sha256": _sha256(data)})
        packaged.append(
            {
                "reference_id": manifest.get("reference_id", "not recorded"),
                "projection_of": manifest.get("projection_of", "not recorded"),
                "shot": manifest.get("shot"),
                "imas_dd_version": manifest.get("imas_dd_version", "not recorded"),
                "representations": ["omas"],
                "note": "Installed with the package as vaft/data/samples/<shot>; no download needed.",
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "generator": _GENERATOR,
        "release": {
            "repository": repository,
            "tag": tag,
            "page": f"https://github.com/{repository}/releases/tag/{tag}",
        },
        "counts": {
            "registered": sum(1 for r in references if r["current"]),
            "published": sum(1 for r in references if r["status"] == "published"),
            "pending": sum(1 for r in references if r["status"] != "published"),
            "packaged": len(packaged),
        },
        "references": references,
        "packaged": packaged,
        "sources": sources,
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vaft.data.sample_catalog", description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, required=True, help="YAML file to write")
    arguments = parser.parse_args(list(argv) if argv is not None else None)
    text = yaml.safe_dump(catalog(), sort_keys=False, width=100, allow_unicode=True)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(text, encoding="utf-8")
    print(f"wrote {arguments.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
