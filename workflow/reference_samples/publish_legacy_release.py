#!/usr/bin/env python3
"""Publish the ``vaft/data/legacy`` references the legacy release lock records (#2598).

The counterpart of ``publish_release.py`` for
``vaft/data/samples/legacy_release_lock.yaml`` (:mod:`vaft.data.legacy_release`), on
the same ``samples-v1`` Release and with the same rules. Dry run by default: it
compares the lock with the assets already on the Release and prints the plan.

With ``--execute`` it:

1. uploads each missing asset from ``vaft/data/legacy/`` or, for an asset that
   is not in the tree (the #1186 SXR containers), from ``--source-dir``; every
   file is hashed against the lock before upload and streamed from disk;
2. downloads every asset of a reference again and checks its size and SHA-256;
3. only then marks that reference ``published`` in the lock, which you commit.

It never creates the Release (publish the samples first) and never overwrites
an asset: an existing asset with another size is a conflict. Uses ``gh``.

``--verify-published`` is the read-only check CI runs, as in ``publish_release.py``.

Usage::

    python workflow/reference_samples/publish_legacy_release.py --source-dir DIR            # plan
    python workflow/reference_samples/publish_legacy_release.py --source-dir DIR --execute  # publish
    python workflow/reference_samples/publish_legacy_release.py --verify-published [--base origin/develop]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import publish_release as samples  # noqa: E402

from vaft.data import legacy_release  # noqa: E402

LEGACY_DIR = REPO_ROOT / "vaft" / "data" / "legacy"


def source_of(asset: dict, source_dir: Path | None) -> Path:
    """The local file holding ``asset``'s bytes, checked against the lock."""
    candidates = [LEGACY_DIR / asset["path"]]
    if source_dir is not None:
        candidates.append(source_dir / asset["path"])
    for path in candidates:
        if path.is_file():
            size = path.stat().st_size
            digest = samples._sha256(path)
            if size != asset["size"] or digest != asset["sha256"]:
                raise RuntimeError(
                    f"{path}: {size} bytes / {digest[:12]}, lock says {asset['size']} / {asset['sha256'][:12]}"
                )
            return path
    raise FileNotFoundError(f"{asset['path']} is neither in {LEGACY_DIR} nor in --source-dir")


def upload(repository: str, tag: str, path: Path, attempts: int = 3) -> None:
    """``gh release upload`` with retries; GitHub drops single uploads now and then.

    A retry first checks whether the failed attempt landed anyway, since a
    second upload of an existing name would fail. That check is by size only;
    the re-download that follows checks the SHA-256 before anything is marked
    published, and a bad asset must then be deleted by hand (see
    ``publish_release.py``).
    """
    for attempt in range(1, attempts + 1):
        result = samples.gh("release", "upload", tag, str(path), "-R", repository, check=False)
        if result.returncode == 0:
            return
        present = (samples.existing_assets(repository, tag) or {}).get(path.name)
        if present == path.stat().st_size:
            return
        print(f"  retry {attempt}/{attempts} {path.name}: {result.stderr.strip()}", file=sys.stderr)
        time.sleep(5 * attempt)
    raise RuntimeError(f"upload of {path.name} failed {attempts} times")


def verify_published(base: str | None) -> int:
    lock = legacy_release.load_lock()
    if base:
        selected = set(legacy_release.newly_published(lock, legacy_release.base_lock(base)))
    else:
        selected = {e["reference_id"] for e in lock["references"] if e.get("status") == "published"}
    if not selected:
        print("No published legacy references to verify.")
        return 0
    assets = samples.existing_assets(lock["repository"], lock["release_tag"])
    problems = []
    for entry in lock["references"]:
        if entry["reference_id"] in selected:
            for asset in entry["assets"]:
                size = None if assets is None else assets.get(asset["asset"])
                if size != asset["size"]:
                    problems.append(f"{asset['asset']}: release has {size}, lock {asset['size']}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(f"Verified {len(selected)} published legacy reference(s); {len(problems)} problem(s).")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="upload, verify and update the lock")
    parser.add_argument("--source-dir", type=Path, help="directory with assets that are not in the tree")
    parser.add_argument("--reference", action="append", help="only these reference_ids (repeatable)")
    parser.add_argument("--verify-published", action="store_true", help="read-only Release check")
    parser.add_argument("--base", help="with --verify-published: only references newly published since this revision")
    arguments = parser.parse_args(argv)
    if arguments.verify_published:
        return verify_published(arguments.base)

    problems = legacy_release.check_lock()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    lock_file = legacy_release.lock_path()
    lock = legacy_release.load_lock(lock_file)
    repository, tag = lock["repository"], lock["release_tag"]
    selected = [
        e for e in lock["references"]
        if e.get("current", True) and (not arguments.reference or e["reference_id"] in arguments.reference)
    ]
    if arguments.reference:
        unknown = sorted(set(arguments.reference) - {e["reference_id"] for e in selected})
        if unknown:
            print(f"error: not in the lock as current: {', '.join(unknown)}", file=sys.stderr)
            return 2

    assets = samples.existing_assets(repository, tag)
    if assets is None:
        print(f"error: release {tag} does not exist; publish the samples first", file=sys.stderr)
        return 1
    uploads, conflicts = samples.plan({"references": selected}, assets)
    sources = {}
    for _, asset in uploads:
        sources[asset["asset"]] = source_of(asset, arguments.source_dir)
    print(f"Release {repository}@{tag}: {len(assets)} asset(s)")
    for _, asset in uploads:
        print(f"  upload  {asset['asset']}  ({asset['size']} bytes)")
    for conflict in conflicts:
        print(f"  CONFLICT {conflict}")
    total = sum(asset["size"] for _, asset in uploads)
    print(f"{len(uploads)} upload(s), {total} bytes ({total / 2**20:.2f} MiB); {len(conflicts)} conflict(s).")
    if conflicts:
        print("error: an existing asset disagrees with the lock; it is never overwritten", file=sys.stderr)
        return 1
    if not arguments.execute:
        print("Dry run: nothing was uploaded. Pass --execute to publish.")
        return 0

    with tempfile.TemporaryDirectory(prefix="vaft-legacy-") as scratch:
        directory = Path(scratch)
        for _, asset in uploads:
            # gh names the asset after the file: link it under the asset name.
            staged = directory / asset["asset"]
            staged.symlink_to(sources[asset["asset"]].resolve())
            upload(repository, tag, staged)
            staged.unlink()
            print(f"  uploaded {asset['asset']}")
        uploaded = {reference_id for reference_id, _ in uploads}
        for entry in selected:
            # An already published reference with nothing new was verified when
            # it was published; re-downloading it would only cost bandwidth.
            if entry.get("status") == "published" and entry["reference_id"] not in uploaded:
                continue
            samples.verify_reference(repository, tag, entry, directory)
            entry["status"] = "published"
            print(f"  verified {entry['reference_id']}")
    by_id = {e["reference_id"]: e for e in selected}
    for entry in lock["references"]:
        if entry["reference_id"] in by_id:
            entry["status"] = by_id[entry["reference_id"]]["status"]
    with open(lock_file, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(legacy_release.dump_lock(lock))
    print(f"Updated {lock_file.relative_to(REPO_ROOT)}; commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
