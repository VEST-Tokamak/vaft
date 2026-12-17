#!/usr/bin/env python3
"""List the commit SHAs that records in a tree cite, and map them through a commit-map.

A history rewrite gives every commit from the first purged blob onward a new
SHA. Records that cite an old SHA -- sample manifests (``vaft_commit``,
``git_commit``), release tags, documentation, products written to HSDS/FileDB
with ``code.commit`` -- keep the old one. This script shows how many of the
citations change, and that each resolves through the ``filter-repo``
commit-map, so the published map (and the archive bundle of the old history)
keeps them traceable.

Read-only; nothing is rewritten. Usage::

    python workflow/data_asset_audit/rewrite_provenance.py --repo OLD.git \\
        --ref refs/heads/develop --commit-map commit-map-B.txt --output provenance.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

FULL = re.compile(rb"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")
#: Abbreviated SHAs are only taken next to a commit-ish key, to avoid colour codes and hashes.
SHORT_KEYED = re.compile(
    rb"(?i)(?:commit|sha|rev|revision|merged|head|base)[\"'_ ]*[:=]?\s*[\"'`]?([0-9a-f]{7,12})(?![0-9a-f])"
)
TEXT_SUFFIXES = (".md", ".yaml", ".yml", ".json", ".txt", ".toml", ".cfg", ".py", ".rst")


def git(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], input=input, check=True,
                          stdout=subprocess.PIPE).stdout


def git_quiet(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    """``git`` with stderr dropped: ``^{commit}`` on a blob id is an expected miss."""
    return subprocess.run(["git", "-C", str(repo), *args], input=input, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def tree_text_files(repo: Path, ref: str) -> list[tuple[str, str]]:
    out = []
    for entry in git(repo, "ls-tree", "-r", "-z", "-l", ref).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        _, kind, oid, size = meta.split()
        name = path.decode()
        if kind == b"blob" and name.endswith(TEXT_SUFFIXES) and int(size) < 5_000_000:
            out.append((name, oid.decode()))
    return out


def resolve(repo: Path, names: list[str]) -> dict[str, str]:
    """``name -> full commit sha`` for names that are commits in ``repo``."""
    if not names:
        return {}
    out = git_quiet(repo, "cat-file", "--batch-check=%(objectname) %(objecttype)",
              input=("\n".join(f"{n}^{{commit}}" for n in names) + "\n").encode()).decode()
    result = {}
    for name, line in zip(names, out.splitlines()):
        parts = line.split()
        if len(parts) == 2 and parts[1] == "commit":
            result[name] = parts[0]
    return result


def scan(repo: Path, ref: str) -> dict[str, set[str]]:
    files = tree_text_files(repo, ref)
    proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    cites: dict[str, set[str]] = defaultdict(set)
    assert proc.stdin and proc.stdout
    for path, oid in files:
        proc.stdin.write(oid.encode() + b"\n")
        proc.stdin.flush()
        size = int(proc.stdout.readline().split()[2])
        data = proc.stdout.read(size)
        proc.stdout.read(1)
        for m in FULL.findall(data):
            cites[m.decode()].add(path)
        for m in SHORT_KEYED.findall(data):
            cites[m.decode()].add(path)
    proc.stdin.close()
    proc.wait()
    return cites


def area(path: str) -> str:
    if re.match(r"vaft/data/(samples|wheel_samples)/", path):
        return "sample manifests"
    return path.split("/", 1)[0]


def build(repo: Path, ref: str, commit_map: Path | None) -> dict[str, Any]:
    cites = scan(repo, ref)
    commits = resolve(repo, sorted(cites))
    mapping: dict[str, str] = {}
    if commit_map:
        for line in commit_map.read_text().splitlines()[1:]:
            old, new = line.split()
            mapping[old] = new
    rows = []
    for name, full in sorted(commits.items()):
        new = mapping.get(full)
        if new is not None and set(new) == {"0"}:
            new = "pruned"  # filter-repo dropped the commit (it became empty)
        rows.append({
            "cited_as": name,
            "commit": full,
            "rewritten_to": new if new and new != full else None,
            "in_commit_map": new is not None,
            "areas": sorted({area(p) for p in cites[name]}),
            "files": sorted(cites[name])[:5],
            "file_count": len(cites[name]),
        })
    by_area: dict[str, dict[str, int]] = defaultdict(lambda: {"cited": 0, "rewritten": 0, "unmapped": 0})
    for r in rows:
        for a in r["areas"]:
            by_area[a]["cited"] += 1
            by_area[a]["rewritten"] += bool(r["rewritten_to"])
            by_area[a]["unmapped"] += not r["in_commit_map"]
    tags = []
    for line in git(repo, "for-each-ref", "--format=%(refname:short) %(objectname) %(*objectname)",
                    "refs/tags").decode().splitlines():
        parts = line.split()
        name, target = parts[0], parts[-1]
        new = mapping.get(target)
        tags.append({"tag": name, "commit": target, "rewritten_to": new if new and new != target else None})
    return {
        "ref": ref,
        "ref_commit": git(repo, "rev-parse", ref).decode().strip(),
        "commit_map": str(commit_map) if commit_map else None,
        "summary": {
            "distinct_commits_cited": len(rows),
            "rewritten": sum(bool(r["rewritten_to"]) for r in rows),
            "unchanged": sum(r["in_commit_map"] and not r["rewritten_to"] for r in rows),
            "not_in_commit_map": sum(not r["in_commit_map"] for r in rows),
            "pruned": sum(r["rewritten_to"] == "pruned" for r in rows),
            # Tokens that look like SHAs but name no commit here (blob ids, other repos'
            # commits, ambiguous prefixes): not counted above.
            "unresolved_tokens": len(cites) - len(commits),
        },
        "by_area": dict(sorted(by_area.items())),
        "tags": tags,
        "citations": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", required=True, help="the repository BEFORE the rewrite")
    p.add_argument("--ref", default="refs/heads/develop")
    p.add_argument("--commit-map", type=Path)
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    Path(a.output).write_text(json.dumps(build(Path(a.repo), a.ref, a.commit_map), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
