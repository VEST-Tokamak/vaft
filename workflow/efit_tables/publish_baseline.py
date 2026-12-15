#!/usr/bin/env python3
"""Publish the EFIT Green-table baseline the lock records (#2330).

Dry run by default: it compares ``vaft/data/efit/baseline_lock.yaml`` with the
assets already on the ``efit-baseline-v1`` Release and prints the plan. Nothing
is created, uploaded or changed unless ``--execute`` is given, and publishing
is a step the repository owner approves separately (#2304).

With ``--execute`` it:

1. checks the lock against the checkout (every file hashes to its locked
   SHA-256, which equals the Git LFS object);
2. creates the Release (a pre-release named "EFIT Green-table baseline (not a
   code release)", never marked latest) if it does not exist;
3. uploads each missing asset from ``vaft/data/efit``;
4. downloads every asset again and checks its size and SHA-256 against the lock;
5. only then sets the lock's ``status`` to ``published``, which you commit.

An asset that already exists with a different size is never overwritten. If
verification fails the lock is left unchanged; delete the uploaded asset by
hand (``gh release delete-asset efit-baseline-v1 <asset> -R VEST-Tokamak/vaft``)
once you know why its bytes differ. Uses the ``gh`` CLI and its authentication.

``--verify-published`` is the read-only check: when the lock says
``published``, every asset must exist on the Release with its recorded size.

Usage::

    python workflow/efit_tables/publish_baseline.py                     # plan only
    python workflow/efit_tables/publish_baseline.py --execute           # upload and verify
    python workflow/efit_tables/publish_baseline.py --verify-published
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from vaft.code.efit import tables  # noqa: E402

TITLE = "EFIT Green-table baseline (not a code release)"
NOTES = (
    "The single published EFIT Green-table baseline for VEST (#2304, #2330): the EFUND tables of "
    "machine era vest-pre-43017-pf1906 on the 129x129 grid, byte for byte the former Git LFS objects.\n\n"
    "Sizes, SHA-256 values and the calculation identity are recorded in `vaft/data/efit/baseline_lock.yaml`; "
    "`vaft.code.efit.tables.resolve_green_table` downloads and verifies them on demand. "
    "Tables for any other identity are generated locally with EFUND and are never published."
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
    listing = gh("api", f"repos/{repository}/releases/{release['id']}/assets?per_page=100")
    return {item["name"]: item["size"] for item in json.loads(listing.stdout)}


def plan(lock: dict[str, Any], assets: dict[str, int] | None) -> tuple[list[dict], list[str]]:
    """``(uploads, conflicts)``: what to upload, and assets whose size disagrees."""
    uploads, conflicts = [], []
    for asset in lock["baseline"]["assets"]:
        present = None if assets is None else assets.get(asset["asset"])
        if present is None:
            uploads.append(asset)
        elif present != asset["size"]:
            conflicts.append(f"{asset['asset']}: release has {present} bytes, lock {asset['size']}")
    return uploads, conflicts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_download(repository: str, tag: str, lock: dict[str, Any], directory: Path) -> None:
    """Download every asset again and compare size and SHA-256 with the lock."""
    for asset in lock["baseline"]["assets"]:
        destination = directory / f"verify-{asset['asset']}"
        gh("release", "download", tag, "-R", repository, "-p", asset["asset"], "-O", str(destination), "--clobber")
        size, digest = destination.stat().st_size, _sha256(destination)
        destination.unlink()
        if size != asset["size"] or digest != asset["sha256"]:
            raise RuntimeError(
                f"{asset['asset']}: downloaded {size} bytes / {digest[:12]}, lock says "
                f"{asset['size']} / {asset['sha256'][:12]}"
            )


def verify_published() -> int:
    lock = tables.load_baseline_lock()
    if lock["baseline"].get("status") != "published":
        print("The baseline is not marked published; nothing to verify.")
        return 0
    assets = existing_assets(lock["repository"], lock["release_tag"])
    problems = [
        f"{a['asset']}: release has {None if assets is None else assets.get(a['asset'])}, lock {a['size']}"
        for a in lock["baseline"]["assets"]
        if (None if assets is None else assets.get(a["asset"])) != a["size"]
    ]
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(f"Verified the published baseline; {len(problems)} problem(s).")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--execute", action="store_true", help="create, upload, verify and update the lock")
    parser.add_argument("--verify-published", action="store_true", help="read-only check of a published baseline")
    arguments = parser.parse_args(argv)
    if arguments.verify_published:
        return verify_published()

    problems = tables.check_baseline_lock()
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    lock_file = tables.lock_path()
    lock = tables.load_baseline_lock(lock_file)
    repository, tag = lock["repository"], lock["release_tag"]
    baseline = lock["baseline"]
    print(f"Baseline {baseline['label']}: identity {baseline['calculation_identity'][:16]}..., "
          f"table digest {baseline['table_digest'][:12]}, status {baseline['status']}")

    assets = existing_assets(repository, tag)
    uploads, conflicts = plan(lock, assets)
    print(f"Release {repository}@{tag}: {'does not exist yet' if assets is None else f'{len(assets)} asset(s)'}")
    for asset in uploads:
        print(f"  upload  {asset['asset']}  ({asset['size'] / 2**20:.1f} MiB, sha256 {asset['sha256'][:12]})")
    for conflict in conflicts:
        print(f"  CONFLICT {conflict}")
    total = sum(asset["size"] for asset in uploads)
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
    source = tables.packaged_table_dir()
    with tempfile.TemporaryDirectory(prefix="vaft-efit-baseline-") as scratch:
        directory = Path(scratch)
        for asset in uploads:
            origin = source / asset["path"]
            if _sha256(origin) != asset["sha256"]:
                raise RuntimeError(f"{origin} no longer matches the lock")
            staged = directory / asset["asset"]
            shutil.copyfile(origin, staged)
            gh("release", "upload", tag, str(staged), "-R", repository)
            staged.unlink()
            print(f"  uploaded {asset['asset']}")
        verify_download(repository, tag, lock, directory)
    baseline["status"] = "published"
    with open(lock_file, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(tables.dump_baseline_lock(lock))
    print(f"Verified every asset; updated {lock_file.relative_to(REPO_ROOT)}; commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
