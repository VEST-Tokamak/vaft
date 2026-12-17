#!/usr/bin/env python3
"""Rehearse the #207 history rewrite on a disposable mirror copy. Never pushes.

One scenario per call. The mirror is copied (APFS clone where available, so the
copy costs no space until it is repacked); the copy is rewritten with
``git filter-repo --commit-callback`` that turns every change writing one of
the scenario's blob ids (``purge_candidates.py --list``) into a deletion of that
path (``--strip-blobs-with-ids`` would let an older version reappear), then expired and repacked
exactly as a maintainer would before pushing, and measured:

* packed size of the rewritten repository (``git count-objects -v``);
* size of a fresh ``git clone --no-local --no-checkout`` of it (the clone scope:
  branches and tags, no ``refs/pull``);
* the largest blobs still reachable;
* the tree diff of ``develop`` and ``main``: only paths that held a purged blob
  may disappear, nothing may change or appear;
* the commit-map and ref-map ``filter-repo`` writes, and which branches, tags and
  pull-request refs changed;
* the same numbers for an unfiltered control copy (``--scenario control``) so the
  effect of ``gc --aggressive`` alone is not credited to the purge.

Nothing is pushed: the script has no push step, every copy gets
``remote.origin.pushurl = no-push`` and ``remote.origin.mirror = false`` before
``filter-repo`` touches it, and ``filter-repo`` then removes the ``origin`` remote.

Use a private work directory disjoint from the source mirror. Each scenario
needs fresh <label>.git, <label>-clone and (except for control) <label>-blob-ids.txt
paths. Use a new work directory for reruns. Only the temporary clone is removed.

Usage::

    python workflow/data_asset_audit/rehearse_history_rewrite.py \\
        --mirror /scratch/vaft.git --candidates purge_candidates.json \\
        --scenario A --workdir /scratch/rehearsal --output result-A.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import purge_candidates

#: Refs scenario B drops (gh-pages backups; #2117 retention decision, not approved).
GH_PAGES_BACKUP_REFS = ("refs/heads/backup/gh-pages-20261021", "refs/tags/archive/gh-pages-develop")
#: Memory bounds for the repack on a shared 16 GB machine.
REPACK_CONFIG = ("-c", "pack.windowMemory=256m", "-c", "pack.threads=4", "-c", "core.bigFileThreshold=64m")


#: Turn every change that writes a purged blob into a deletion of that path.
#: ``--strip-blobs-with-ids`` is NOT used: it drops the change, so the path keeps
#: its parent's version and an older (superseded) file reappears in the tree.
DELETE_CALLBACK = """
ids = globals().setdefault("_purge_ids", set(open({ids!r}, "rb").read().split()))
for i, change in enumerate(commit.file_changes):
    if change.type == b"M" and change.blob_id in ids:
        commit.file_changes[i] = FileChange(b"D", change.filename)
"""


def tree_diff(old_repo: Path, old: str, new_repo: Path, new: str, ids: set[str]) -> dict[str, Any]:
    """Compare a tip before and after: only paths holding purged blobs may disappear."""
    def tree(repo: Path, rev: str) -> dict[str, str]:
        out = git(repo, "ls-tree", "-r", "-z", rev)
        rows = {}
        for entry in out.split("\0"):
            if entry:
                meta, path = entry.split("\t", 1)
                rows[path] = meta.split()[2]
        return rows

    a, b = tree(old_repo, old), tree(new_repo, new)
    deleted = sorted(p for p in a if p not in b)
    return {
        "deleted": len(deleted),
        "deleted_not_purged": [p for p in deleted if a[p] not in ids],
        "modified": sorted(p for p in a if p in b and a[p] != b[p]),
        "added": sorted(p for p in b if p not in a),
        "deleted_paths": deleted,
    }


def run(*cmd: str, cwd: Path | None = None, capture: bool = True) -> str:
    out = subprocess.run(cmd, cwd=cwd, check=True, text=True,
                         stdout=subprocess.PIPE if capture else None)
    return out.stdout if capture else ""


def git(repo: Path, *args: str) -> str:
    return run("git", "-C", str(repo), *args)


def refs(repo: Path) -> dict[str, str]:
    out = git(repo, "for-each-ref", "--format=%(refname) %(objectname)")
    return dict(line.split(" ", 1) for line in out.splitlines() if line)


def size_pack_kib(repo: Path) -> int:
    for line in git(repo, "count-objects", "-v").splitlines():
        if line.startswith("size-pack:"):
            return int(line.split()[1])
    raise RuntimeError("no size-pack")


def largest_blobs(repo: Path, n: int = 15) -> list[dict[str, Any]]:
    objs = git(repo, "rev-list", "--objects", "--all")
    names = {}
    for line in objs.splitlines():
        oid, _, path = line.partition(" ")
        names.setdefault(oid, path)
    out = subprocess.run(
        ["git", "-C", str(repo), "cat-file",
         "--batch-check=%(objectname) %(objecttype) %(objectsize) %(objectsize:disk)"],
        input="\n".join(names) + "\n", text=True, check=True, stdout=subprocess.PIPE,
    ).stdout
    rows = []
    for line in out.splitlines():
        oid, kind, raw, disk = line.split()
        if kind == "blob":
            rows.append((int(disk), int(raw), names[oid], oid))
    rows.sort(reverse=True)
    return [{"path": p, "blob": o, "raw_bytes": r, "packed_bytes": d} for d, r, p, o in rows[:n]]


def _require_fresh(path: Path) -> None:
    try:
        path.lstat()  # A dangling symlink also occupies the name.
    except FileNotFoundError:
        return
    raise FileExistsError(f"rehearsal requires a fresh path: {path}")


def _check_disjoint(src: Path, target: Path) -> None:
    if not src.is_dir():
        raise NotADirectoryError(src)
    # Compare existing ancestors by identity too, e.g. on case-insensitive APFS.
    for root, child in ((src, target), (target, src)):
        if root.exists() and any(p.exists() and root.samefile(p) for p in (child, *child.parents)):
            raise ValueError(f"source mirror and rehearsal path overlap: {src} and {target}")


def copy_mirror(src: Path, dst: Path) -> None:
    dst = dst.parent.resolve(strict=True) / dst.name
    _require_fresh(dst)
    src = src.resolve(strict=True)
    _check_disjoint(src, dst)
    dst.mkdir()
    try:  # APFS clonefile: no extra space until objects are rewritten
        run("cp", "-c", "-R", f"{src}/.", str(dst))
    except subprocess.CalledProcessError:
        if any(dst.iterdir()):
            raise  # Do not merge a partial copy.
        shutil.copytree(src, dst, dirs_exist_ok=True)
    git(dst, "config", "remote.origin.pushurl", "no-push")
    git(dst, "config", "remote.origin.mirror", "false")


def _measure_clone(repo: Path, clone: Path) -> tuple[int, int]:
    clone.mkdir()  # Claim the empty directory exclusively, even after preflight.
    owned = clone.lstat()
    try:
        run("git", "clone", "--quiet", "--no-local", "--no-checkout", str(repo), str(clone), capture=False)
        return size_pack_kib(clone), len(git(clone, "for-each-ref").splitlines())
    finally:
        with suppress(FileNotFoundError):
            if os.path.samestat(owned, clone.lstat()):
                shutil.rmtree(clone)


def classify_ref_changes(before: dict[str, str], after: dict[str, str]) -> dict[str, Any]:
    kinds: dict[str, dict[str, list[str]]] = {}
    for name in sorted(set(before) | set(after)):
        kind = ("pull" if name.startswith("refs/pull/") else
                "tag" if name.startswith("refs/tags/") else
                "branch" if name.startswith("refs/heads/") else "other")
        if before.get(name) == after.get(name):
            state = "unchanged"
        elif name not in after:
            state = "deleted"
        elif name not in before:
            state = "added"
        else:
            state = "rewritten"
        kinds.setdefault(kind, {}).setdefault(state, []).append(name)
    summary = {k: {s: len(v) for s, v in d.items()} for k, d in kinds.items()}
    detail = {
        k: {s: v for s, v in d.items() if s != "unchanged" or k in ("branch", "tag")}
        for k, d in kinds.items() if k != "pull"
    }
    pull_changed = sorted({n.split("/")[2] for n in kinds.get("pull", {}).get("rewritten", [])}, key=int)
    return {"summary": summary, "branches_and_tags": detail, "pull_requests_rewritten": pull_changed}


def rehearse(args: argparse.Namespace) -> dict[str, Any]:
    for component in (args.scenario, *args.exclude_decision):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", component):
            raise ValueError(f"unsafe rehearsal label component: {component!r}")
    label = args.scenario + "".join(f"-without-{d}" for d in args.exclude_decision)
    src = Path(args.mirror).resolve(strict=True)
    work = Path(args.workdir).resolve()
    _check_disjoint(src, work)
    repo = work / f"{label}.git"
    clone = work / f"{label}-clone"
    ids_file = work / f"{label}-blob-ids.txt"
    _require_fresh(repo)
    _require_fresh(clone)
    if args.scenario != "control":
        _require_fresh(ids_file)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    copy_mirror(src, repo)
    before = refs(repo)
    result: dict[str, Any] = {
        "scenario": args.scenario,
        "excluded_decisions": args.exclude_decision,
        "mirror_refs": len(before),
        "mirror_size_pack_kib": size_pack_kib(src),
        "filter_repo_version": run(args.filter_repo, "--version").strip(),
        "git_version": run("git", "--version").strip(),
    }
    if args.scenario != "control":
        ids = purge_candidates.list_ids(Path(args.candidates), args.scenario, args.exclude_decision)
        with ids_file.open("x") as stream:
            stream.write("\n".join(ids) + "\n")
        result["stripped_blob_ids"] = len(ids)
        if args.scenario == "B":
            dropped = [r for r in GH_PAGES_BACKUP_REFS if r in before]
            for r in dropped:
                git(repo, "update-ref", "-d", r)
            result["dropped_refs"] = dropped
        t = time.time()
        run(args.filter_repo, "--force", "--commit-callback", DELETE_CALLBACK.format(ids=str(ids_file)),
            cwd=repo, capture=False)
        result["filter_repo_seconds"] = round(time.time() - t, 1)
        meta = repo / "filter-repo"
        commit_map = [l.split() for l in (meta / "commit-map").read_text().splitlines()[1:] if l.strip()]
        changed = [(o, n) for o, n in commit_map if o != n]
        result["commit_map"] = {
            "commits": len(commit_map),
            "rewritten": len(changed),
            "unchanged": len(commit_map) - len(changed),
            "pruned_to_null": sum(set(n) == {"0"} for _, n in changed),
        }
        if args.keep_maps:
            dst = Path(args.keep_maps)
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(meta / "commit-map", dst / f"commit-map-{label}.txt")
            shutil.copy(meta / "ref-map", dst / f"ref-map-{label}.txt")
    after = refs(repo)
    result["refs"] = classify_ref_changes(before, after)
    t = time.time()
    git(repo, "reflog", "expire", "--expire=now", "--all")
    run("git", "-C", str(repo), *REPACK_CONFIG, "gc", "--prune=now", "--aggressive", "--quiet", capture=False)
    result["gc_seconds"] = round(time.time() - t, 1)
    result["size_pack_kib"] = size_pack_kib(repo)
    result["fresh_clone_size_pack_kib"], result["fresh_clone_refs"] = _measure_clone(repo, clone)
    result["largest_blobs"] = largest_blobs(repo)
    for tip in ("develop", "main"):
        new = git(repo, "rev-parse", f"refs/heads/{tip}").strip()
        result[tip] = {"old": before[f"refs/heads/{tip}"], "new": new}
        if args.scenario != "control":
            result[tip]["tree"] = tree_diff(src, before[f"refs/heads/{tip}"], repo, new, set(ids))
    if args.scenario != "control":
        out = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "--batch-check=%(objectname)"],
            input="\n".join(ids) + "\n", text=True, check=True, stdout=subprocess.PIPE,
        ).stdout
        result["stripped_ids_still_present"] = sum(not l.endswith("missing") for l in out.splitlines())
    result["seconds"] = round(time.time() - t0, 1)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mirror", required=True)
    p.add_argument("--candidates", required=True)
    p.add_argument("--scenario", choices=("control", "A", "B"), required=True)
    p.add_argument("--exclude-decision", action="append", default=[],
                   help="leave out the rows a retirement_decisions.yaml entry retired (repeatable): "
                        "the difference to the full scenario measures that decision on its own")
    p.add_argument("--workdir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--keep-maps", help="directory to copy commit-map/ref-map into")
    p.add_argument("--filter-repo", default=shutil.which("git-filter-repo") or "git-filter-repo")
    args = p.parse_args(argv)
    result = rehearse(args)
    Path(args.output).write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
