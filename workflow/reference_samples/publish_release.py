#!/usr/bin/env python3
"""Publish the reference-sample assets the release lock records (#2328).

Dry run by default: it compares ``vaft/data/samples/release_lock.yaml`` with
the assets already on the GitHub Release and prints the plan. Nothing is
created, uploaded or changed unless ``--execute`` is given, and publishing is a
step the repository owner approves separately (#2304 section 9).

With ``--execute`` it:

1. creates the Release (a pre-release named "Reference samples (not a code
   release)", never marked latest) if it does not exist;
2. uploads each missing asset from the repository (the working tree, or Git
   ``HEAD`` in a sparse checkout);
3. downloads every asset of a reference again and checks its size and SHA-256
   against the lock;
4. only then marks that reference ``published`` in the lock, which you commit.

An asset that already exists with a different size is never overwritten: a
published ``reference_id`` names fixed bytes. Uses the ``gh`` CLI and its
authentication.

If verification fails, the lock is left unchanged and the tool stops. The
uploaded asset stays on the Release, and a rerun would skip it (same size) or
report a conflict (other size), so delete that asset by hand first
(``gh release delete-asset samples-v1 <asset> -R VEST-Tokamak/vaft``) once you
know why its bytes differ. Never delete an asset of a reference the lock
already records as ``published``.

``--verify-published`` is the read-only check CI runs: every reference the lock
marks ``published`` (with ``--base``, only those newly marked relative to that
revision) must have each asset on the Release with exactly the recorded size.

Usage::

    python workflow/reference_samples/publish_release.py            # plan only
    python workflow/reference_samples/publish_release.py --execute  # upload and verify
    python workflow/reference_samples/publish_release.py --verify-published [--base origin/develop]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import yaml  # noqa: E402

from vaft.data import sample_release  # noqa: E402

TITLE = "Reference samples (not a code release)"
NOTES = (
    "Large files of the registered VAFT reference samples, published outside Git history (#2304, #2328).\n\n"
    "Which asset belongs to which `reference_id`, with its size and SHA-256, is recorded in "
    "`vaft/data/samples/release_lock.yaml`; the catalog is at /reference/samples/ in the documentation. "
    "Assets are immutable: changed bytes get a new `reference_id`."
)


def gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=check, capture_output=True, text=True)


def existing_assets(repository: str, tag: str) -> dict[str, int] | None:
    """``asset name -> size`` on the Release, or ``None`` if it does not exist."""
    result = gh("api", f"repos/{repository}/releases/tags/{tag}", check=False)
    if result.returncode != 0:
        if "Not Found" in result.stderr or "404" in result.stderr:
            return None
        raise RuntimeError(f"cannot read release {tag}: {result.stderr.strip()}")
    release = json.loads(result.stdout)
    assets: dict[str, int] = {}
    page = 1
    while True:
        listing = gh("api", f"repos/{repository}/releases/{release['id']}/assets?per_page=100&page={page}")
        batch = json.loads(listing.stdout)
        if not batch:
            break
        assets.update({item["name"]: item["size"] for item in batch})
        page += 1
    return assets


def plan(lock: dict[str, Any], assets: dict[str, int] | None) -> tuple[list[tuple[str, dict]], list[str]]:
    """``(uploads, conflicts)``: what to upload, and assets whose size disagrees."""
    uploads, conflicts = [], []
    for entry in lock["references"]:
        for asset in entry["assets"]:
            present = None if assets is None else assets.get(asset["asset"])
            if present is None:
                uploads.append((entry["reference_id"], asset))
            elif present != asset["size"]:
                conflicts.append(f"{asset['asset']}: release has {present} bytes, lock {asset['size']}")
    return uploads, conflicts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _materialize(entry: dict, asset: dict, directory: Path) -> Path:
    """The asset's bytes under its asset name, checked against the lock."""
    sample_dir = sample_release._DATA_ROOT / Path(entry["manifest"]).parent
    data = sample_release._read(sample_dir / asset["path"])
    if hashlib.sha256(data).hexdigest() != asset["sha256"]:
        raise RuntimeError(f"{asset['path']} of {entry['reference_id']} no longer matches the lock")
    target = directory / asset["asset"]
    target.write_bytes(data)
    return target


def verify_reference(repository: str, tag: str, entry: dict, directory: Path) -> None:
    """Download every asset of ``entry`` again and compare size and SHA-256."""
    for asset in entry["assets"]:
        destination = directory / f"verify-{asset['asset']}"
        gh("release", "download", tag, "-R", repository, "-p", asset["asset"], "-O", str(destination), "--clobber")
        size = destination.stat().st_size
        digest = _sha256(destination)
        destination.unlink()
        if size != asset["size"] or digest != asset["sha256"]:
            raise RuntimeError(
                f"{asset['asset']}: downloaded {size} bytes / {digest[:12]}, lock says "
                f"{asset['size']} / {asset['sha256'][:12]}"
            )


def verify_published(base: str | None) -> int:
    """Every (newly) published asset exists on the Release with its recorded size."""
    lock = sample_release.load_lock()
    if base:
        selected = set(sample_release.newly_published(lock, sample_release.base_lock(base)))
    else:
        selected = {e["reference_id"] for e in lock["references"] if e.get("status") == "published"}
    if not selected:
        print("No published references to verify.")
        return 0
    assets = existing_assets(lock["repository"], lock["release_tag"])
    problems = []
    for entry in lock["references"]:
        if entry["reference_id"] not in selected:
            continue
        for asset in entry["assets"]:
            size = None if assets is None else assets.get(asset["asset"])
            if size != asset["size"]:
                problems.append(f"{asset['asset']}: release has {size}, lock {asset['size']}")
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(f"Verified {len(selected)} published reference(s); {len(problems)} problem(s).")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="create, upload, verify and update the lock")
    parser.add_argument("--reference", action="append", help="only these reference_ids (repeatable)")
    parser.add_argument(
        "--verify-published", action="store_true",
        help="read-only: check that published assets exist on the Release with their sizes",
    )
    parser.add_argument("--base", help="with --verify-published: only references newly published since this revision")
    arguments = parser.parse_args(argv)
    if arguments.verify_published:
        return verify_published(arguments.base)

    lock_file = sample_release.lock_path()
    lock = sample_release.load_lock(lock_file)
    problems = sample_release.check_lock()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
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

    assets = existing_assets(repository, tag)
    uploads, conflicts = plan({"references": selected}, assets)
    print(f"Release {repository}@{tag}: {'does not exist yet' if assets is None else f'{len(assets)} asset(s)'}")
    for reference_id, asset in uploads:
        print(f"  upload  {asset['asset']}  ({asset['size'] / 2**20:.1f} MiB)")
    for conflict in conflicts:
        print(f"  CONFLICT {conflict}")
    total = sum(asset["size"] for _, asset in uploads)
    print(f"{len(uploads)} upload(s), {total / 2**20:.1f} MiB; {len(conflicts)} conflict(s).")
    if conflicts:
        print("error: an existing asset disagrees with the lock; it is never overwritten", file=sys.stderr)
        return 1
    if not arguments.execute:
        print("Dry run: nothing was created or uploaded. Pass --execute to publish.")
        return 0

    if assets is None:
        gh("release", "create", tag, "-R", repository, "--title", TITLE, "--notes", NOTES,
           "--prerelease", "--latest=false", "--target", "develop")
    with tempfile.TemporaryDirectory(prefix="vaft-samples-") as scratch:
        directory = Path(scratch)
        by_id = {e["reference_id"]: e for e in selected}
        for reference_id, asset in uploads:
            path = _materialize(by_id[reference_id], asset, directory)
            gh("release", "upload", tag, str(path), "-R", repository)
            path.unlink()
            print(f"  uploaded {asset['asset']}")
        for entry in selected:
            verify_reference(repository, tag, entry, directory)
            entry["status"] = "published"
            print(f"  verified {entry['reference_id']}")
    by_id = {e["reference_id"]: e for e in selected}
    for entry in lock["references"]:
        if entry["reference_id"] in by_id:
            entry["status"] = by_id[entry["reference_id"]]["status"]
    with open(lock_file, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(sample_release.dump_lock(lock))
    print(f"Updated {lock_file.relative_to(REPO_ROOT)}; commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
