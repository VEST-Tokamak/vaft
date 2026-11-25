"""Release lock of the registered reference samples (#2328).

The large files of each registered reference sample are published as GitHub
Release assets, and ``vaft/data/samples/release_lock.yaml`` records them. That
lock is the one place where the resolver (#2329), the documentation catalog
and the publishing tool learn which bytes belong to which ``reference_id``.

Which files are published
-------------------------

For every ``vaft/data/samples/<shot>/manifest.yaml``, these files are released:

* every stored representation the manifest lists (``omas.json.gz``,
  ``imas.nc``);
* every file under ``source/`` of at least :data:`RELEASE_MIN_BYTES` (the
  pre-EFIT source products and DAQ dumps).

Manifests, small provenance records and per-shot stage products stay in Git
(storage policy, ``docs/architecture/data_assets/storage_policy.md``).

Immutability
------------

A ``reference_id`` names bytes, not a shot: once the lock records a SHA-256 for
an asset of a ``reference_id``, :func:`build_lock` refuses to record different
bytes under that id. Changed bytes need a new ``reference_id``. Two manifests
may also not give one ``reference_id`` different bytes: the packaged wheel
projection of 39915 carries its own id and names the reference it was
projected from (``projection_of``).

A ``reference_id`` that the lock records as ``published`` stays in the lock
after its manifest moves on (marked ``current: false``), so a pinned old
reference can still be fetched. An unpublished one that is no longer
registered is dropped.

Usage::

    python -m vaft.data.sample_release --check        # exit 1 if the lock is stale
    python -m vaft.data.sample_release --write        # regenerate the lock
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any, Iterable

import yaml

__all__ = [
    "LOCK_NAME",
    "LOCK_SCHEMA_VERSION",
    "RELEASE_MIN_BYTES",
    "RELEASE_TAG",
    "REPOSITORY",
    "ReferenceLockError",
    "asset_name",
    "asset_url",
    "build_lock",
    "check_lock",
    "load_lock",
    "lock_path",
    "main",
    "release_files",
    "write_lock",
]

LOCK_NAME = "release_lock.yaml"
LOCK_SCHEMA_VERSION = 1
REPOSITORY = "VEST-Tokamak/vaft"
#: The Release that carries the current reference samples. Separate from the
#: ``v*`` package releases and from ``docs-media``. A new tag is needed only
#: if the asset layout itself changes; new references are added to this one.
RELEASE_TAG = "samples-v1"
#: ``source/`` files at least this large are released; smaller ones stay in Git.
RELEASE_MIN_BYTES = 1024 * 1024

_DATA_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _DATA_ROOT.parents[1]
_SAMPLE_MANIFEST = re.compile(r"\d{5}/manifest\.yaml")
_GENERATOR = "python -m vaft.data.sample_release --write"


class ReferenceLockError(ValueError):
    """The registered samples and the lock disagree in a way only a new id can fix."""


@dataclass(frozen=True)
class ReleaseFile:
    """One file of a sample that is published as a Release asset."""

    path: str  # relative to the sample directory
    size: int
    sha256: str


def lock_path(data_root: Path | None = None) -> Path:
    return (data_root or _DATA_ROOT) / "samples" / LOCK_NAME


_ASSET_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]")


def asset_name(reference_id: str, path: str) -> str:
    """``<reference_id>__<path with / as __>``: unique per reference, flat for GitHub.

    Only ``[A-Za-z0-9._-]`` is used, because GitHub silently renames asset files
    with other characters, and the link would then point nowhere.
    """
    name = f"{reference_id}__{path.replace('/', '__')}"
    if not _ASSET_NAME.fullmatch(name):
        raise ReferenceLockError(f"{name!r} is not a safe Release asset name")
    return name


def asset_url(asset: str, *, tag: str = RELEASE_TAG, repository: str = REPOSITORY) -> str:
    return f"https://github.com/{repository}/releases/download/{tag}/{asset}"


# -- reading the registered samples ----------------------------------------
def _read(path: Path) -> bytes:
    """File bytes from the working tree, else from Git ``HEAD`` (sparse checkouts)."""
    if path.is_file():
        return path.read_bytes()
    try:
        relative = path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        raise FileNotFoundError(f"{path} does not exist") from None
    try:
        return subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "show", f"HEAD:{relative}"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise FileNotFoundError(f"{relative} is neither on disk nor in Git HEAD") from error


def _listing(directory: Path) -> list[tuple[str, int]]:
    """``(relative path, size)`` of every file under ``directory``, on disk or in Git."""
    found: dict[str, int] = {}
    if directory.is_dir():
        for item in directory.rglob("*"):
            if item.is_file():
                found[item.relative_to(directory).as_posix()] = item.stat().st_size
    try:
        relative = directory.resolve().relative_to(_REPO_ROOT).as_posix()
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "ls-tree", "-r", "-l", "HEAD", "--", relative],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout.decode()
    except (OSError, ValueError, subprocess.CalledProcessError):
        out = ""
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        size = meta.split()[3]
        found.setdefault(PurePosixPath(path).relative_to(relative).as_posix(), int(size))
    return sorted(found.items())


def _manifests(data_root: Path) -> list[Path]:
    """Registered sample manifests, on disk or (sparse checkout) in Git ``HEAD``."""
    root = data_root / "samples"
    found = {p for p in root.glob("*/manifest.yaml")}
    try:
        relative = root.resolve().relative_to(_REPO_ROOT).as_posix()
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "ls-tree", "-r", "--name-only", "HEAD", "--", relative],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout.decode()
    except (OSError, ValueError, subprocess.CalledProcessError):
        out = ""
    for name in out.splitlines():
        found.add(_REPO_ROOT / name)
    return sorted(p for p in found if _SAMPLE_MANIFEST.fullmatch(p.relative_to(root).as_posix()))


def release_files(sample_dir: Path, manifest: dict[str, Any]) -> list[ReleaseFile]:
    """The files of one sample that are published (see the module docstring)."""
    listing = dict(_listing(sample_dir))
    wanted = []
    for record in (manifest.get("representations") or {}).values():
        if isinstance(record, dict) and record.get("path"):
            wanted.append(str(record["path"]))
    wanted += [
        path for path, size in listing.items()
        if path.startswith("source/") and size >= RELEASE_MIN_BYTES
    ]
    files = []
    for path in sorted(set(wanted)):
        if path not in listing:
            raise ReferenceLockError(f"{sample_dir.name}: manifest names {path}, which is not stored")
        data = _read(sample_dir / path)
        files.append(ReleaseFile(path, len(data), hashlib.sha256(data).hexdigest()))
    pinned = _pinned_sha256(manifest)
    for item in files:
        expected = pinned.get(item.path)
        if expected is not None and expected != item.sha256:
            raise ReferenceLockError(
                f"{sample_dir.name}/{item.path} hashes to {item.sha256[:12]} but its manifest pins "
                f"{expected[:12]}"
            )
    return files


def _pinned_sha256(manifest: Any) -> dict[str, str]:
    """``path -> sha256`` for every pin of a manifest (both pin shapes)."""
    pins: dict[str, str] = {}

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("path"), str) and isinstance(node.get("sha256"), str):
                pins[node["path"]] = node["sha256"]
            for key, value in node.items():
                key = str(key)
                if key.endswith("_sha256") and isinstance(value, str) and not key.startswith("previous"):
                    base = key[: -len("_sha256")]
                    for candidate in (base, f"{base}_source"):
                        if isinstance(node.get(candidate), str):
                            pins[node[candidate]] = value
                            break
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(manifest)
    return pins


# -- the lock --------------------------------------------------------------
def load_lock(path: Path | None = None) -> dict[str, Any]:
    """The committed lock, or an empty one."""
    target = path or lock_path()
    try:
        data = yaml.safe_load(_read(target)) or {}
    except FileNotFoundError:
        data = {}
    data.setdefault("references", [])
    return data


def _wheel_ids(data_root: Path) -> dict[str, dict[str, Any]]:
    """``reference_id -> manifest`` of the packaged wheel projections."""
    found = {}
    for path in sorted((data_root / "wheel_samples").glob("*/manifest.yaml")):
        manifest = yaml.safe_load(_read(path)) or {}
        if manifest.get("reference_id"):
            found[manifest["reference_id"]] = manifest
    return found


def build_lock(data_root: Path | None = None, previous: dict[str, Any] | None = None) -> dict[str, Any]:
    """The lock the registered samples imply, keeping what ``previous`` published.

    Raises
    ------
    ReferenceLockError
        A ``reference_id`` would name different bytes than ``previous`` records,
        or two manifests give one ``reference_id`` different bytes.
    """
    root = data_root or _DATA_ROOT
    previous = previous if previous is not None else load_lock(lock_path(root))
    before = {entry["reference_id"]: entry for entry in previous.get("references", [])}
    current: dict[str, dict[str, Any]] = {}
    for manifest_path in _manifests(root):
        manifest = yaml.safe_load(_read(manifest_path)) or {}
        reference_id = manifest.get("reference_id")
        if not reference_id:
            raise ReferenceLockError(f"{manifest_path} has no reference_id")
        if reference_id in current:
            raise ReferenceLockError(f"two registered samples share reference_id {reference_id!r}")
        files = release_files(manifest_path.parent, manifest)
        entry = {
            "reference_id": reference_id,
            "shot": manifest.get("shot"),
            "manifest": manifest_path.relative_to(root).as_posix(),
            "current": True,
            "status": "pending",
            "assets": [
                {
                    "path": item.path,
                    "asset": asset_name(reference_id, item.path),
                    "size": item.size,
                    "sha256": item.sha256,
                }
                for item in files
            ],
        }
        old = before.get(reference_id)
        if old is not None:
            recorded = {a["path"]: a["sha256"] for a in old.get("assets", [])}
            for asset in entry["assets"]:
                if asset["path"] in recorded and recorded[asset["path"]] != asset["sha256"]:
                    raise ReferenceLockError(
                        f"{reference_id}: {asset['path']} changed ({recorded[asset['path']][:12]} -> "
                        f"{asset['sha256'][:12]}); changed bytes need a new reference_id"
                    )
            if old.get("status") == "published":
                missing = sorted(set(recorded) - {a["path"] for a in entry["assets"]})
                if missing:
                    raise ReferenceLockError(
                        f"{reference_id} is published with {', '.join(missing)}, which the sample no "
                        "longer stores; a different file set needs a new reference_id"
                    )
                if {a["path"] for a in entry["assets"]} == set(recorded):
                    entry["status"] = "published"
        current[reference_id] = entry

    for reference_id, manifest in _wheel_ids(root).items():
        if reference_id in current:
            raise ReferenceLockError(
                f"the wheel projection reuses reference_id {reference_id!r} of a registered sample "
                "with different bytes; give it its own id and set projection_of"
            )
        origin = manifest.get("projection_of")
        if origin is not None and origin not in current and origin not in before:
            raise ReferenceLockError(f"wheel projection {reference_id!r} names unknown projection_of {origin!r}")

    kept = [
        {**entry, "current": False}
        for reference_id, entry in before.items()
        if reference_id not in current and entry.get("status") == "published"
    ]
    references = sorted([*current.values(), *kept], key=lambda e: (e["shot"] or 0, e["reference_id"]))
    return {
        "schema_version": LOCK_SCHEMA_VERSION,
        "generator": _GENERATOR,
        "repository": REPOSITORY,
        "release_tag": RELEASE_TAG,
        "release_min_bytes": RELEASE_MIN_BYTES,
        "references": references,
    }


def dump_lock(lock: dict[str, Any]) -> str:
    header = (
        "# Generated by `python -m vaft.data.sample_release --write`; do not edit by hand.\n"
        "# status: pending = not yet uploaded; published = uploaded and verified by\n"
        "# workflow/reference_samples/publish_release.py. A published reference_id never\n"
        "# changes its bytes.\n"
    )
    return header + yaml.safe_dump(lock, sort_keys=False, width=100)


def write_lock(data_root: Path | None = None) -> Path:
    target = lock_path(data_root)
    target.write_text(dump_lock(build_lock(data_root)), encoding="utf-8")
    return target


def check_lock(data_root: Path | None = None) -> list[str]:
    """Differences between the committed lock and the one the samples imply (empty if none)."""
    target = lock_path(data_root)
    try:
        committed = _read(target).decode("utf-8")
    except FileNotFoundError:
        return [f"{target} does not exist; run {_GENERATOR}"]
    expected = dump_lock(build_lock(data_root, yaml.safe_load(committed) or {}))
    if committed == expected:
        return []
    return [f"{target} is stale; run {_GENERATOR} and commit it"]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vaft.data.sample_release", description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="regenerate the lock")
    group.add_argument("--check", action="store_true", help="exit 1 if the lock is stale")
    arguments = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if arguments.write:
            print(f"wrote {write_lock()}")
            return 0
        problems = check_lock()
    except ReferenceLockError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
