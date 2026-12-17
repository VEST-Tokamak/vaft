#!/usr/bin/env python3
"""Generate the #207 history-rewrite purge candidate list from the policy records.

Read-only. Nothing here rewrites, pushes or deletes anything: the product is a
reviewable list of blobs, each with the archive status that decides whether a
history rewrite may remove it (storage policy section 4.2, "archive before
purge"). The list is generated, never hand-edited, from:

* ``vaft/data/samples/release_lock.yaml`` -- what ``samples-v1`` publishes
  (bytes by SHA-256), and the current wheel projection, which stays in Git;
* ``vaft/data/samples/legacy_release_lock.yaml`` -- the #2598 ``vaft/data/legacy``
  references and their status (an asset may be a container that ``restores`` the
  original file's bytes, recorded by SHA-256);
* ``vaft/data/efit/baseline_lock.yaml`` -- the #2330 EFIT baseline assets and status;
* ``docs/architecture/data_assets/legacy_registry.json`` -- the #2598
  per-file roles, owner questions and decisions for ``vaft/data/legacy/``;
* ``docs/architecture/data_assets/history_rewrite/archive_lock.yaml`` -- the
  ``history-archive-v1`` assets (``history_archive.py``); a published one makes its
  blob ``archived``;
* ``docs/architecture/data_assets/history_rewrite/retirement_decisions.yaml`` --
  owner retirements recorded on #207/#2330 (superseded sample ``reference_id``s,
  earlier EFIT table generations), each with the comment that records it;
* every sample ``manifest.yaml`` ever committed, to name the ``reference_id``
  that recorded a historical blob;
* the asset groups of ``audit_assets.py`` (reused, not copied), to say which
  group a historical path belongs to;
* the repository's history itself (``--repo``, normally a ``--mirror`` clone).

Statuses (``STATUSES``) and the rehearsal scenario each belongs to:

``published``           bytes are a ``samples-v1`` asset, or an EFIT baseline asset whose
                        lock says ``published`` (SHA-256 / LFS oid in the lock)          A
``retired``             retired by a recorded owner decision (no archive)               A
``archived``            bytes are a published ``history-archive-v1`` asset              A
``needs_archive``       superseded sample/projection bytes or a retired layout whose
                        bytes are not published: archive Release first (or record a
                        retirement on #207)                                             B
``blocked_owner``       ``vaft/data/legacy`` payload waiting on open owner questions    B
``efit_baseline``       EFUND table bytes/pointers waiting on the #2330 baseline lock
                        (current set) or on a decision (earlier generations)            B

Scenario A = what may go today; scenario B = A plus everything that becomes
removable once every pending archive and decision is done.

Never a candidate: blobs below ``release_min_bytes`` in the sample groups
(manifests, small source records), anything outside the candidate groups
(fixtures, notebooks, docs, code), and every blob that a protected tip
(``--keep-tip``, default develop and main) holds under a path that is not
itself a candidate -- this is what keeps the current wheel projection and the
lightweight fixtures, even if their bytes equal a purged blob.

Usage::

    git clone --mirror https://github.com/VEST-Tokamak/vaft.git /scratch/vaft.git
    python workflow/data_asset_audit/purge_candidates.py --repo /scratch/vaft.git \\
        --output docs/architecture/data_assets/history_rewrite/purge_candidates.json
    # blob ids for the rewrite callback (never --strip-blobs-with-ids, see the runbook)
    python workflow/data_asset_audit/purge_candidates.py --list \\
        docs/architecture/data_assets/history_rewrite/purge_candidates.json --scenario A
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import audit_assets

LOCK = "vaft/data/samples/release_lock.yaml"
LEGACY_LOCK = "vaft/data/samples/legacy_release_lock.yaml"
EFIT_LOCK = "vaft/data/efit/baseline_lock.yaml"
LEGACY_REGISTRY = "docs/architecture/data_assets/legacy_registry.json"
DECISIONS = "docs/architecture/data_assets/history_rewrite/retirement_decisions.yaml"
ARCHIVE_LOCK = "docs/architecture/data_assets/history_rewrite/archive_lock.yaml"
OUTPUT = "docs/architecture/data_assets/history_rewrite/purge_candidates.json"

STATUSES: dict[str, dict[str, str]] = {
    "published": {
        "scenario": "A",
        "meaning": (
            "Bytes are a published samples-v1 asset (SHA-256 in release_lock.yaml, or in "
            "legacy_release_lock.yaml directly or as the bytes a container asset restores), or an "
            "efit-baseline-v1 asset while baseline_lock.yaml says published."
        ),
    },
    "retired": {
        "scenario": "A",
        "meaning": (
            "Retired without an archive by a recorded owner decision: legacy_registry.json "
            "owner_questions, or an entry of retirement_decisions.yaml (row field 'decision')."
        ),
    },
    "archived": {
        "scenario": "A",
        "meaning": (
            "Archived: an asset of the history-archive-v1 Release (archive_lock.yaml, reference "
            "status published) holds these bytes (#207, owner decision 2026-12-08)."
        ),
    },
    "needs_archive": {
        "scenario": "B",
        "meaning": (
            "Not published: superseded sample or wheel-projection bytes, or a retired layout. "
            "Archive Release under a distinct tag first, or record a retirement on #207."
        ),
    },
    "blocked_owner": {
        "scenario": "B",
        "meaning": "vaft/data/legacy payload; its Release reference waits on open owner questions.",
    },
    "efit_baseline": {
        "scenario": "B",
        "meaning": (
            "EFUND table bytes or LFS pointers: the current set waits until baseline_lock.yaml "
            "says published (#2330); an earlier generation no decision retires waits on one."
        ),
    },
}

#: Groups whose large blobs are candidates, besides the legacy registry and EFIT.
SAMPLE_GROUPS = (
    "samples.shot.representations",
    "samples.shot.sources",
    "samples.wheel_projection",
    "history.retired_layouts",
)
EFIT_GROUPS = ("efit.green_tables_lfs", "efit.generated_tables_plain")
#: Groups whose files a rewrite removes even from a kept tip. The wheel projection is not
#: one: whatever a kept tip holds under wheel_samples/ is that branch's packaged sample.
PURGED_AT_TIP = (
    "samples.shot.representations",
    "samples.shot.sources",
    "history.retired_layouts",
    "efit.green_tables_lfs",
    "efit.generated_tables_plain",
    "legacy.raw_fixtures",
)
HISTORY_PATHSPECS = ("vaft/data", "packaging")
SAMPLE_MANIFEST = re.compile(
    r"(vaft/data/(samples|wheel_samples)|packaging/wheel_samples)/\d{5}/manifest\.yaml"
)


def git(repo: Path, *args: str, input: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input,
        check=True,
        stdout=subprocess.PIPE,
        env=audit_assets.GIT_ENV,
    ).stdout


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_id(path: str) -> str | None:
    group = audit_assets.group_of(path, audit_assets.HISTORY_ORDER)
    return group.id if group else None


def blob_occurrences(
    repo: Path, pathspecs: tuple[str, ...] = HISTORY_PATHSPECS, only: set[str] | None = None
) -> dict[str, dict[str, Any]]:
    """``blob -> {paths, first, last_removed}`` for blobs ever written under ``pathspecs``.

    ``first`` is the earliest commit (by committer time) that writes the blob to a path;
    ``last_removed`` the latest commit that replaces or deletes it on some path (a blob still
    at a tip may have been removed elsewhere, e.g. a moved file; with ``-m`` a merge's diff
    against an older second parent can also count). Every ref is read (``--all``), so
    pull-request refs of a mirror count. ``pathspecs=()`` walks every path; ``only``
    restricts the result to those blob ids. Output is parsed NUL-separated (``-z``), so
    quoted (non-ASCII) paths stay intact.
    """
    cmd = ["git", "-C", str(repo), "log", "--all", "-m", "--no-renames", "--raw", "--no-abbrev",
           "-z", "--format=@%H %ct"]
    if pathspecs:
        cmd += ["--", *pathspecs]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, env=audit_assets.GIT_ENV)
    assert proc.stdout
    occ: dict[str, dict[str, Any]] = {}
    removed: dict[str, tuple[str, int]] = {}
    commit, when = "", 0
    pending: str | None = None  # raw meta waiting for its path token
    buffer = b""
    while True:
        chunk = proc.stdout.read(1 << 20)
        if chunk:
            buffer += chunk
            *tokens, buffer = buffer.split(b"\0")
        else:
            tokens, buffer = ([buffer] if buffer else []), b""
        for raw in tokens:
            token = raw.decode("utf-8", "surrogateescape").lstrip("\n")
            if pending is not None:
                old, new = pending.split()[2:4]
                pending = None
                path = token
                if set(new) != {"0"} and (only is None or new in only):
                    rec = occ.setdefault(new, {"paths": set(), "first": None, "last_removed": None})
                    rec["paths"].add(path)
                    if rec["first"] is None or when < rec["first"][1]:
                        rec["first"] = (commit, when)
                if set(old) != {"0"} and old != new and (only is None or old in only):
                    # log runs newest first: record removals apart, join after the walk.
                    prev = removed.get(old)
                    if prev is None or when > prev[1]:
                        removed[old] = (commit, when)
            elif token.startswith("@"):
                commit, _, ts = token[1:].partition(" ")
                when = int(ts)
            elif token.startswith(":"):
                pending = token
        if not chunk:
            break
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    for blob, rec in occ.items():
        rec["last_removed"] = removed.get(blob)
    return occ


def tip_blobs(repo: Path, ref: str) -> dict[str, set[str]]:
    blobs: dict[str, set[str]] = defaultdict(set)
    for entry in git(repo, "ls-tree", "-r", "-z", ref).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        _, kind, oid = meta.split()
        if kind == b"blob":
            blobs[oid.decode()].add(path.decode())
    return blobs


def read_blobs(repo: Path, oids: list[str]):
    audit_assets.REPO_ROOT = repo
    return audit_assets.read_blobs(oids)


def batch_check(repo: Path, oids: list[str]):
    audit_assets.REPO_ROOT = repo
    return audit_assets.batch_check(oids)


def manifest_attribution(repo: Path, occ: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    """``content sha256 -> reference_ids`` from every sample manifest version in history."""
    blobs = [b for b, rec in occ.items() if any(SAMPLE_MANIFEST.fullmatch(p) for p in rec["paths"])]
    attribution: dict[str, set[str]] = defaultdict(set)
    for _, data in read_blobs(repo, blobs):
        if not data:
            continue
        try:
            manifest = yaml.safe_load(data) or {}
        except yaml.YAMLError:
            continue
        rid = manifest.get("reference_id")
        if not isinstance(rid, str):
            continue
        digests = []
        for record in (manifest.get("representations") or {}).values():
            if isinstance(record, dict):
                digests.append(record.get("sha256"))
        source = manifest.get("source") or {}
        generation = manifest.get("generation") or {}
        digests += [source.get("raw_sha256"), generation.get("canonical_sha256")]
        for digest in digests:
            if isinstance(digest, str) and len(digest) == 64:
                attribution[digest].add(rid)
    return attribution


def lfs_pointer(data: bytes | None) -> dict[str, Any] | None:
    return audit_assets.lfs_pointer(data)


def classify(
    repo: Path,
    lock: dict[str, Any],
    registry: dict[str, Any],
    keep_tips: list[str],
    efit_lock: dict[str, Any] | None = None,
    decisions: dict[str, Any] | None = None,
    legacy_lock: dict[str, Any] | None = None,
    archive_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    min_bytes = int(lock.get("release_min_bytes", 1_048_576))
    published = {
        a["sha256"]: (ref["reference_id"], a["asset"])
        for ref in lock.get("references", [])
        if ref.get("status") == "published"
        for a in ref.get("assets", [])
    }
    projection = {f["sha256"] for ref in lock.get("projections", []) for f in ref.get("files", [])}
    base = (efit_lock or {}).get("baseline") or {}
    baseline = {a["sha256"]: (a["asset"], base.get("status", "unknown")) for a in base.get("assets", [])}
    lock_sizes = {a["size"] for ref in lock.get("references", []) for a in ref.get("assets", [])}
    efit_tag = (efit_lock or {}).get("release_tag", "EFIT baseline")
    # "Earlier bytes of a reused id": only ids the lock publishes, and only bytes no lock entry
    # pins in any status -- a pending reference's bytes are its only copy.
    locked_ids = {ref["reference_id"] for ref in lock.get("references", []) if ref.get("status") == "published"}
    pinned = {a["sha256"] for ref in lock.get("references", []) for a in ref.get("assets", [])}

    # retirement_decisions.yaml: reference_id rules and EFIT LFS objects -> decision entry.
    sample_rules = []
    efit_retired: dict[str, dict[str, Any]] = {}
    for entry in (decisions or {}).get("decisions", []):
        if entry.get("reference_ids"):
            ids = set(entry["reference_ids"])
            if entry.get("include_unpinned_bytes_of_locked_ids"):
                ids |= locked_ids
            # Default: representations and sources only, never layouts or projections.
            rule_groups = set(entry.get("groups") or ("samples.shot.representations", "samples.shot.sources"))
            sample_rules.append((entry, ids, rule_groups))
        for oid in entry.get("efit_lfs_objects", []):
            if oid in baseline:
                raise ValueError(f"decision {entry['id']} retires current EFIT baseline object {oid}")
            efit_retired[oid] = entry

    # Blobs a decision retires by git blob id; never one whose bytes a current lock pins.
    blob_retired: dict[str, dict[str, Any]] = {}
    for entry in (decisions or {}).get("decisions", []):
        for blob in entry.get("git_blobs", []):
            blob_retired[blob] = entry
    # history-archive-v1: blob -> (sha256, reference_id, asset) of published references.
    # Asset-level status only: a published reference never vouches for an asset added later.
    archived: dict[str, tuple[str, str, str]] = {
        a["blob"]: (a["sha256"], ref["reference_id"], a["asset"])
        for ref in (archive_lock or {}).get("references", [])
        for a in ref.get("assets", [])
        if a.get("status") == "published"
    }
    in_archive_lock = {a["blob"] for ref in (archive_lock or {}).get("references", []) for a in ref.get("assets", [])}
    archive_tag = (archive_lock or {}).get("release_tag", "history archive")

    def decision_reason(entry: dict[str, Any]) -> str:
        return f"retired by owner decision {entry['id']} ({entry['decided']}): {entry['record']}"

    # Legacy references: published bytes, or the original bytes a published container restores.
    legacy_published: dict[str, tuple[str, str]] = {}
    for ref in (legacy_lock or {}).get("references", []):
        if ref.get("status") != "published":
            continue
        for a in ref.get("assets", []):
            legacy_published[a["sha256"]] = (ref["reference_id"], a["asset"])
            if isinstance(a.get("restores"), dict) and a["restores"].get("sha256"):
                legacy_published[a["restores"]["sha256"]] = (ref["reference_id"], f"{a['asset']} (restores {a['restores']['path']})")

    # Legacy registry: blob -> (status, reason, questions)
    decided = {q["id"]: q for q in registry.get("owner_questions", []) if q.get("status") == "decided"}
    legacy: dict[str, tuple[str, str, list[str]]] = {}
    keep_paths = {rec["path"] for rec in registry.get("files", []) if rec.get("retention") == "keep_in_git"}
    keep_in_git = {rec["git_blob"] for rec in registry.get("files", []) if rec.get("retention") == "keep_in_git"}
    def retired_by(qs: list[str]) -> bool:
        # Retired only when every cited question is decided AND its decision is a retirement
        # (policy 4.2: "retired by a recorded decision"); an "archive"/"Release" decision is not.
        return bool(qs) and all(
            q in decided and str(decided[q].get("decision", "")).lower().startswith("retire") for q in qs
        )

    for rec in registry.get("files", []):
        if rec.get("retention") == "keep_in_git":
            continue
        qs = rec.get("questions", [])
        open_q = [q for q in qs if q not in decided]
        if retired_by(qs):
            status = "retired"
            reason = "; ".join(decided[q]["decision"] for q in qs)
        elif rec.get("sha256") in legacy_published:
            rid, asset = legacy_published[rec["sha256"]]
            status, reason = "published", f"samples-v1 legacy asset {asset} ({rid})"
        else:
            # Decided towards a Release but not uploaded yet: the archive step is pending.
            status = "blocked_owner" if open_q else "needs_archive"
            reason = f"legacy {rec['role']} -> {rec.get('destination', 'Release reference')}"
        legacy[rec["git_blob"]] = (status, reason, qs)
    for rec in registry.get("history", []):
        if not rec.get("purge_candidate"):
            continue
        qs = rec.get("questions", [])
        legacy[rec["git_blob"]] = (
            "retired" if retired_by(qs) else "blocked_owner",
            ("; ".join(decided[q]["decision"] for q in qs if q in decided) or rec.get("proposal", "")),
            qs,
        )

    occ = blob_occurrences(repo)
    attribution = manifest_attribution(repo, occ)
    tips: dict[str, dict[str, set[str]]] = {}
    for ref in keep_tips:
        tips[ref] = tip_blobs(repo, ref)

    # Pre-select by group and size; read sizes first.
    groups = {b: {p: group_id(p) for p in rec["paths"]} for b, rec in occ.items()}
    pre = [
        b for b, gp in groups.items()
        if b in legacy or any(g in SAMPLE_GROUPS + EFIT_GROUPS for g in gp.values())
    ]
    info = batch_check(repo, pre)
    small = [b for b in pre if info.get(b) and info[b][1] < 1024]
    pointers = {b: lfs_pointer(d) for b, d in read_blobs(repo, small)}
    # Hash what could be a published asset (a lock asset may be below min_bytes, e.g. 48224).
    large = [
        b for b in pre
        if info.get(b) and (info[b][1] >= min_bytes or info[b][1] in lock_sizes) and b not in legacy
    ]
    digests = {b: hashlib.sha256(d).hexdigest() for b, d in read_blobs(repo, large) if d is not None}
    legacy_sha = {rec["git_blob"]: rec["sha256"] for rec in registry.get("files", []) + registry.get("history", [])}

    rows = []
    excluded = defaultdict(lambda: {"blobs": 0, "raw_bytes": 0})
    for blob in sorted(pre):
        meta = info.get(blob)
        if not meta or meta[0] != "blob":
            continue
        _, raw, packed = meta
        paths = sorted(occ[blob]["paths"])
        gids = sorted({g for g in groups[blob].values() if g})
        sha = digests.get(blob) or legacy_sha.get(blob)
        row: dict[str, Any] = {
            "blob": blob,
            "sha256": sha,
            "raw_bytes": raw,
            "packed_bytes": packed,
            "groups": gids,
            "paths": paths,
        }
        pointer = pointers.get(blob)
        if blob in keep_in_git:
            excluded["legacy_keep_in_git"]["blobs"] += 1
            excluded["legacy_keep_in_git"]["raw_bytes"] += raw
            continue
        if blob in legacy:
            status, reason, qs = legacy[blob]
            row.update(status=status, reason=reason, owner_questions=qs)
        elif any(g in EFIT_GROUPS for g in gids) and (pointer or raw >= min_bytes):
            if pointer:
                row["lfs_object"] = {"sha256": pointer["oid"].removeprefix("sha256:"), "bytes": pointer["size"]}
            obj = pointer["oid"].removeprefix("sha256:") if pointer else sha
            kind = "LFS pointer" if pointer else "plain Git"
            if pointer and obj in efit_retired:
                entry = efit_retired[obj]
                row.update(status="retired", reason=f"earlier EFUND generation ({kind}); "
                           + decision_reason(entry), decision=entry["id"])
            elif obj in baseline and baseline[obj][1] == "published":
                row.update(status="published", reason=f"{efit_tag} asset {baseline[obj][0]} ({kind})")
            elif obj in baseline:
                asset, state = baseline[obj]
                row.update(status="efit_baseline",
                           reason=f"current baseline ({kind}): {asset}, lock status {state}")
            else:
                row.update(status="efit_baseline",
                           reason=f"earlier EFUND generation ({kind}): no recorded decision (#2330)")
        elif sha in published:
            rid, asset = published[sha]
            row.update(status="published", reason=f"samples-v1 asset {asset}", reference_ids=[rid])
        elif raw < min_bytes:
            key = "below_release_min_bytes" if not pointer else "lfs_pointer_outside_efit"
            excluded[key]["blobs"] += 1
            excluded[key]["raw_bytes"] += raw
            continue
        elif sha in projection:
            excluded["current_wheel_projection"]["blobs"] += 1
            excluded["current_wheel_projection"]["raw_bytes"] += raw
            continue
        else:
            rids = sorted(attribution.get(sha, ()))
            kind = "retired layout" if "history.retired_layouts" in gids else "superseded sample bytes"
            if "samples.wheel_projection" in gids:
                kind = "superseded wheel projection"
            row.update(status="needs_archive", reason=kind, reference_ids=rids)
            # A decision retires bytes only if every group and every attributed id is covered;
            # unattributed bytes and retired layouts keep needs_archive.
            for entry, ids, rule_groups in sample_rules:
                if rids and sha not in pinned and set(gids) <= rule_groups and set(rids) <= ids:
                    row.update(status="retired", reason=f"{kind}; " + decision_reason(entry),
                               decision=entry["id"])
                    break
        if row["status"] in ("efit_baseline", "needs_archive") and blob in blob_retired:
            if sha in published or sha in baseline or sha in legacy_published or blob in in_archive_lock:
                raise ValueError(f"decision {blob_retired[blob]['id']} retires {blob}, whose bytes a lock pins")
            entry = blob_retired[blob]
            row.update(status="retired", reason=f"{row['reason']}; " + decision_reason(entry), decision=entry["id"])
        if row["status"] == "needs_archive" and blob in archived:
            digest, rid, asset = archived[blob]
            if digest != sha:
                raise ValueError(f"{blob}: archive lock SHA-256 {digest[:12]} != candidate {str(sha)[:12]}")
            row.update(status="archived", reason=f"{row['reason']}; {archive_tag} asset {asset} ({rid})")
        # Protection: a kept tip holds the blob under a path that is not a candidate path.
        held = []
        for ref, blobs in tips.items():
            for p in blobs.get(blob, ()):
                g = group_id(p)
                if g not in PURGED_AT_TIP or p in keep_paths:
                    held.append(f"{ref}:{p}")
        if held:
            row["protected_by"] = sorted(held)
            excluded["protected_by_kept_tip"]["blobs"] += 1
            excluded["protected_by_kept_tip"]["raw_bytes"] += raw
        row["at_tips"] = sorted(f"{ref}:{p}" for ref, blobs in tips.items() for p in blobs.get(blob, ()))
        first, removed = occ[blob]["first"], occ[blob]["last_removed"]
        row["first_commit"] = first[0] if first else None
        row["last_removed_commit"] = removed[0] if removed else None
        row["scenario"] = STATUSES[row["status"]]["scenario"]
        rows.append(row)

    matched = {r["blob"] for r in rows if r["blob"] in blob_retired and r.get("decision") == blob_retired[r["blob"]]["id"]}
    for blob in sorted(set(blob_retired) - matched):
        print(f"warning: decision {blob_retired[blob]['id']} names {blob}, which no candidate row matched",
              file=sys.stderr)
    # The rewrite deletes a candidate blob on EVERY path, not only under HISTORY_PATHSPECS
    # (e.g. the pre-2025 VEST/ layout): report every path and the true first/last commit.
    full = blob_occurrences(repo, pathspecs=(), only={r["blob"] for r in rows})
    for r in rows:
        rec = full.get(r["blob"])
        if rec:
            r["paths"] = sorted(rec["paths"])
            r["first_commit"] = rec["first"][0] if rec["first"] else None
            r["last_removed_commit"] = rec["last_removed"][0] if rec["last_removed"] else None
    rows.sort(key=lambda r: (r["scenario"], r["status"], r["paths"][0], r["blob"]))
    summary: dict[str, dict[str, int]] = defaultdict(lambda: {"blobs": 0, "raw_bytes": 0, "packed_bytes": 0})
    for r in rows:
        if r.get("protected_by"):
            continue
        keys = [f"status:{r['status']}", f"scenario:{r['scenario']}"]
        if r.get("decision"):
            keys.append(f"decision:{r['decision']}")
        for key in keys:
            summary[key]["blobs"] += 1
            summary[key]["raw_bytes"] += r["raw_bytes"]
            summary[key]["packed_bytes"] += r["packed_bytes"]
    b = summary["scenario:B"]
    a = summary["scenario:A"]
    summary["scenario:B_cumulative"] = {k: a[k] + b[k] for k in a}
    return {
        "rows": rows,
        "summary": dict(sorted(summary.items())),
        "excluded": dict(sorted(excluded.items())),
        "tips": {ref: git(repo, "rev-parse", ref).decode().strip() for ref in keep_tips},
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    lock_path = REPO_ROOT / LOCK
    registry_path = REPO_ROOT / LEGACY_REGISTRY
    lock = yaml.safe_load(lock_path.read_text())
    registry = json.loads(registry_path.read_text())
    efit_path = REPO_ROOT / EFIT_LOCK
    if args.efit_lock:
        efit_path = Path(args.efit_lock)
    efit_lock = yaml.safe_load(efit_path.read_text()) if efit_path.is_file() else None
    decisions_path = REPO_ROOT / DECISIONS
    decisions = yaml.safe_load(decisions_path.read_text()) if decisions_path.is_file() else None
    legacy_lock_path = REPO_ROOT / LEGACY_LOCK
    legacy_lock = yaml.safe_load(legacy_lock_path.read_text()) if legacy_lock_path.is_file() else None
    archive_path = REPO_ROOT / ARCHIVE_LOCK
    archive_lock = yaml.safe_load(archive_path.read_text()) if archive_path.is_file() else None
    result = classify(Path(args.repo), lock, registry, args.keep_tip, efit_lock, decisions, legacy_lock,
                      archive_lock)
    refs = git(Path(args.repo), "for-each-ref", "--format=%(refname)").decode().split()
    return {
        "_comment": [
            "Generated by `python workflow/data_asset_audit/purge_candidates.py`; do not edit by hand.",
            "Pre-rewrite blob ids and commit SHAs. Packed sizes depend on the scanned repository's packing.",
        ],
        "issue": "https://github.com/VEST-Tokamak/vaft/issues/207",
        "policy": "docs/architecture/data_assets/storage_policy.md#42-rules",
        "inputs": {
            LOCK: file_sha256(lock_path),
            LEGACY_REGISTRY: file_sha256(registry_path),
            LEGACY_LOCK: file_sha256(legacy_lock_path) if legacy_lock else None,
            EFIT_LOCK: file_sha256(efit_path) if efit_lock else None,
            DECISIONS: file_sha256(decisions_path) if decisions else None,
            ARCHIVE_LOCK: file_sha256(archive_path) if archive_lock else None,
        },
        "efit_lock_status": ((efit_lock or {}).get("baseline") or {}).get("status"),
        "scope": {
            "refs": len(refs),
            "pull_refs": sum(r.startswith("refs/pull/") for r in refs),
            "kept_tips": result["tips"],
            "release_min_bytes": int(lock.get("release_min_bytes", 1_048_576)),
            "candidate_groups": list(SAMPLE_GROUPS + EFIT_GROUPS) + ["legacy.raw_fixtures (registry)"],
        },
        "statuses": STATUSES,
        "summary": result["summary"],
        "excluded": result["excluded"],
        "candidates": result["rows"],
    }


def list_ids(path: Path, scenario: str, exclude_decisions: list[str] | tuple[str, ...] = ()) -> list[str]:
    data = json.loads(path.read_text())
    wanted = {"A": {"A"}, "B": {"A", "B"}}[scenario]
    return [
        r["blob"] for r in data["candidates"]
        if r["scenario"] in wanted and not r.get("protected_by") and r.get("decision") not in exclude_decisions
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", help="git directory with full history (a --mirror clone)")
    parser.add_argument("--keep-tip", action="append", default=None,
                        help="ref whose tree is protected (repeatable; default refs/heads/develop, refs/heads/main)")
    parser.add_argument("--output", default=None, help=f"write JSON here (default stdout); usual: {OUTPUT}")
    parser.add_argument("--efit-lock", help=f"read the EFIT lock from this file instead of {EFIT_LOCK}")
    parser.add_argument("--list", metavar="JSON", help="print blob ids of a generated list and exit")
    parser.add_argument("--scenario", choices=("A", "B"), default="A",
                        help="with --list: A = archive complete today; B = A + all pending")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(list_ids(Path(args.list), args.scenario)))
        return 0
    if not args.repo:
        parser.error("--repo is required")
    args.keep_tip = args.keep_tip or ["refs/heads/develop", "refs/heads/main"]
    text = json.dumps(build(args), indent=1, sort_keys=False) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
