#!/usr/bin/env python3
"""Publish the #207 history archive that ``archive_lock.yaml`` records.

The counterpart of ``workflow/reference_samples/publish_release.py`` for the
history-only blobs the owner decided to archive before the rewrite (#207,
2026-12-08). The bytes exist only in Git history, so they are read from a
repository with full history (``--repo``, normally a ``--mirror`` clone) with
``git cat-file``, hashed against the lock, and streamed to the upload from a
scratch file. Dry run by default: it compares the lock with the Release and
prints the plan.

With ``--execute`` it:

1. creates the Release ``history-archive-v1`` if it does not exist: a
   pre-release titled "History archive (not a code release)", never latest;
2. uploads each missing asset (retried; an existing asset is never overwritten,
   and one with another size is a conflict);
3. downloads every asset of a reference again and checks its size and SHA-256;
4. only then marks that reference ``published`` in the lock, which you commit.
   ``purge_candidates.py`` then reports its blobs as ``archived`` (scenario A).

Publishing is a separate owner approval (#2304 section 9): never run
``--execute`` without it. ``--verify-published`` is the read-only check: every
asset the lock marks ``published`` (with ``--base``, only those newly marked
since that revision) is on the Release with its recorded size; with
``--download`` it is downloaded again and its SHA-256 checked, which the runbook
requires right before the purge.

Usage::

    python workflow/data_asset_audit/publish_history_archive.py --repo /scratch/vaft.git            # plan
    python workflow/data_asset_audit/publish_history_archive.py --repo /scratch/vaft.git --execute  # publish
    python workflow/data_asset_audit/publish_history_archive.py --verify-published [--base origin/develop]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT / "workflow" / "reference_samples"))

import history_archive
import publish_legacy_release as legacy  # upload with retries
import publish_release as samples  # gh, release listing, plan, re-download check

TITLE = "History archive (not a code release)"
NOTES = (
    "Archived history-only data of VEST-Tokamak/vaft: retired data layouts, superseded wheel "
    "projections and superseded sample bytes that the #207 history rewrite removes from Git "
    f"(owner decision {history_archive.DECISION}).\n\n"
    "Each asset is one former Git blob. Its blob id, every path it had, its first commit, size and "
    "SHA-256 are recorded in `docs/architecture/data_assets/history_rewrite/archive_lock.yaml`. "
    "Commits are pre-rewrite SHAs; the rewrite's commit-map translates them. Assets are immutable."
)


def stage_blob(repo: Path, asset: dict[str, Any], directory: Path) -> Path:
    """Write the blob under its asset name, streamed, and check size and SHA-256."""
    target = directory / asset["asset"]
    digest = hashlib.sha256()
    with open(target, "wb") as out:
        proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "blob", asset["blob"]], stdout=subprocess.PIPE)
        assert proc.stdout
        for block in iter(lambda: proc.stdout.read(1 << 20), b""):
            digest.update(block)
            out.write(block)
        if proc.wait() != 0:
            raise RuntimeError(f"{asset['blob']} is not in {repo}")
    size = target.stat().st_size
    if size != asset["size"] or digest.hexdigest() != asset["sha256"]:
        target.unlink()
        raise RuntimeError(
            f"{asset['asset']}: blob gives {size} bytes / {digest.hexdigest()[:12]}, lock says "
            f"{asset['size']} / {asset['sha256'][:12]}"
        )
    return target


def base_lock(base: str) -> dict[str, Any]:
    path = history_archive.LOCK.relative_to(REPO_ROOT).as_posix()
    result = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{base}:{path}"],
                            capture_output=True, text=True, check=False)
    return yaml.safe_load(result.stdout) if result.returncode == 0 else {}


def verify_published(base: str | None, download: bool = False) -> int:
    """Every (newly) published asset is on the Release with its size; with ``download``, its SHA-256 too."""
    lock = history_archive.load() or {"references": []}
    published = [(e, a) for e in lock["references"] for a in e["assets"] if a.get("status") == "published"]
    if base:
        before = {a["asset"] for e in (base_lock(base) or {}).get("references", []) for a in e.get("assets", [])
                  if a.get("status") == "published"}
        published = [(e, a) for e, a in published if a["asset"] not in before]
    if not published:
        print("No published history-archive assets to verify.")
        return 0
    assets = samples.existing_assets(lock["repository"], lock["release_tag"])
    problems = []
    for _, asset in published:
        size = None if assets is None else assets.get(asset["asset"])
        if size != asset["size"]:
            problems.append(f"{asset['asset']}: release has {size}, lock {asset['size']}")
    if download and not problems:
        with tempfile.TemporaryDirectory(prefix="vaft-history-archive-") as scratch:
            for _, asset in published:
                try:
                    samples.verify_reference(lock["repository"], lock["release_tag"], {"assets": [asset]}, Path(scratch))
                except RuntimeError as exc:
                    problems.append(str(exc))
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(f"Verified {len(published)} published history-archive asset(s)"
          f"{' (downloaded, SHA-256)' if download else ' (sizes)'}; {len(problems)} problem(s).")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", type=Path, help="git directory with full history (a --mirror clone)")
    parser.add_argument("--execute", action="store_true", help="create, upload, verify and update the lock")
    parser.add_argument("--verify-published", action="store_true", help="read-only Release check")
    parser.add_argument("--base", help="with --verify-published: only assets newly published since this revision")
    parser.add_argument("--download", action="store_true",
                        help="with --verify-published: download every asset and check its SHA-256 (run before the purge)")
    args = parser.parse_args(argv)
    if args.verify_published:
        return verify_published(args.base, args.download)
    if args.repo is None:
        parser.error("--repo is required to publish")

    # One snapshot of the candidate list for the whole run: the write-back must rebuild
    # exactly the lock that was checked and published.
    candidates = history_archive.json.loads(history_archive.CANDIDATES.read_text())
    lock = history_archive.load()
    if history_archive.LOCK.read_text() != history_archive.dump(history_archive.build(candidates, lock)):
        print("error: archive_lock.yaml is stale; run history_archive.py --write", file=sys.stderr)
        return 1
    repository, tag = lock["repository"], lock["release_tag"]
    assets = samples.existing_assets(repository, tag)
    uploads, conflicts = samples.plan(lock, assets)
    print(f"Release {repository}@{tag}: {'does not exist yet' if assets is None else f'{len(assets)} asset(s)'}")
    for _, asset in uploads:
        print(f"  upload  {asset['asset']}  ({asset['size'] / 2**20:.1f} MiB)")
    for conflict in conflicts:
        print(f"  CONFLICT {conflict}")
    total = sum(asset["size"] for _, asset in uploads)
    print(f"{len(uploads)} upload(s), {total} bytes ({total / 2**20:.1f} MiB); {len(conflicts)} conflict(s).")
    if conflicts:
        print("error: an existing asset disagrees with the lock; it is never overwritten", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="vaft-history-archive-") as scratch:
        directory = Path(scratch)
        # Check every blob against the lock before anything is created or uploaded.
        for _, asset in uploads:
            stage_blob(args.repo, asset, directory).unlink()
        if not args.execute:
            print("Dry run: every blob matches the lock; nothing was created or uploaded. Pass --execute to publish.")
            return 0
        if assets is None:
            samples.gh("release", "create", tag, "-R", repository, "--title", TITLE, "--notes", NOTES,
                       "--prerelease", "--latest=false", "--target", "develop")
        for _, asset in uploads:
            path = stage_blob(args.repo, asset, directory)
            legacy.upload(repository, tag, path)
            path.unlink()
            print(f"  uploaded {asset['asset']}")
        uploaded = {rid for rid, _ in uploads}
        for entry in lock["references"]:
            if entry.get("status") == "published" and entry["reference_id"] not in uploaded:
                continue
            # Every asset of the reference is downloaded again and hashed before any is marked.
            samples.verify_reference(repository, tag, entry, directory)
            for asset in entry["assets"]:
                asset["status"] = "published"
            print(f"  verified {entry['reference_id']}")
    history_archive.LOCK.write_text(history_archive.dump(history_archive.build(candidates, lock)),
                                    encoding="utf-8", newline="\n")
    print(f"Updated {history_archive.LOCK.relative_to(REPO_ROOT)}; commit it, then regenerate purge_candidates.json.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
