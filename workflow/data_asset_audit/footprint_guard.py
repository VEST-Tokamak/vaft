#!/usr/bin/env python3
"""Repository-footprint guard: judge one diff against the storage policy (#207).

The prevention half of #207 (umbrella #2304). It reads a diff -- ``base..head``
in CI, or the staged index as a pre-commit hook -- and fails when the diff
would grow the repository in a way the storage policy
(``docs/architecture/data_assets/storage_policy.md`` §2) says needs a review:

``large-blob``
    An added or modified file whose new content is 5 MB (5,000,000 bytes) or
    more, unless an allow-list entry names the path with a ``max_bytes`` at
    least as large. A modified file counts like an added one: regenerating an
    already-tracked 10 MB sample stores another 10 MB in history. A pure
    rename (same blob) adds nothing and is not judged.
``lfs-pointer``
    An added or modified file whose new content is a Git LFS pointer. No
    exception: the policy admits no new LFS content.
``lfs-rule``
    A ``filter=lfs`` line in any ``.gitattributes`` that the base does not
    have at the same place.
``directory-growth``
    A directory (counted with its subdirectories) whose net growth -- new
    bytes minus removed bytes over the diff -- is 5 MB or more, after the
    files an allow-list entry covers are set aside. Only the deepest
    offending directories are reported.
``legacy``
    Under ``vaft/data/legacy/`` (the repository fixture directory, not the
    operational FileDB legacy layout) an added or modified file must be
    registered in ``legacy_text_registry.json`` as a lightweight text
    resource, stay under its ``max_bytes`` and be text. A file registered as
    a dataset, an unregistered file, or binary content is rejected regardless
    of its extension or size (#2598).

Only the diff is judged: what is already in the tree (legacy debt) never fails
an unrelated change, and deletions always pass. The allow-list and the legacy
registry are read from the *head* side, so a change that adds its own entry
shows that entry in the same diff for review; the guard lists such edits.

Standard library only, no ``vaft`` import, read-only. Exit status: 0 pass,
1 violation, 2 usage or git error.

Usage::

    # CI on a pull_request merge commit (fetch-depth 2 is enough):
    python workflow/data_asset_audit/footprint_guard.py --base HEAD^1 --head HEAD
    # any two refs (the merge base of the two is used):
    python workflow/data_asset_audit/footprint_guard.py --base origin/develop --head HEAD
    # pre-commit hook: judge what is staged
    python workflow/data_asset_audit/footprint_guard.py --staged
"""

from __future__ import annotations

import argparse
import json
import posixpath
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

THRESHOLD_BYTES = 5_000_000
ALLOWLIST_PATH = "workflow/data_asset_audit/footprint_allowlist.json"
LEGACY_REGISTRY_PATH = "workflow/data_asset_audit/legacy_text_registry.json"
LEGACY_DIR = "vaft/data/legacy/"
# Research notebooks have their own per-notebook output budget (#2597): a
# default ceiling below 5 MB plus reviewed exceptions, in the module below.
# Where the head tree carries that budget, the large-blob rule defers to it
# for notebooks/**/*.ipynb; directory growth still applies.
NOTEBOOK_BUDGET_MODULE = "notebooks/_clean_outputs.py"
NOTEBOOK_BUDGET_MARKER = b"NOTEBOOK_BUDGET_BYTES"
# The current spec line and the pre-1.0 one git-lfs still accepts.
LFS_SPECS = (
    b"version https://git-lfs.github.com/spec/v1",
    b"version https://hawser.github.com/spec/v1",
)
LFS_POINTER_MAX = 1024  # pointers are ~130 bytes; git-lfs caps them at 1024
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
ZERO_SHA = "0" * 40
TEXT_SNIFF_BYTES = 8000  # the window git itself uses to call a blob binary
# Magic numbers of formats that are binary even when their first 8000 bytes
# happen to contain no NUL (gzip, PNG, HDF5, zip, MAT v5 starts with text but
# carries NULs in its header, so the NUL test catches it).
BINARY_MAGIC = (
    b"\x1f\x8b",
    b"\x89PNG",
    b"\x89HDF",
    b"PK\x03\x04",
    b"\xff\xd8\xff",
    b"GIF8",
    b"%PDF",
)


class GuardError(RuntimeError):
    """A usage or git failure (exit 2), as opposed to a policy violation."""


@dataclass(frozen=True)
class Change:
    """One path the diff touches."""

    status: str  # A, M, D, R, T (C is reported as A by --no-renames copies)
    path: str  # new path (old path for D)
    old_path: str | None
    old_sha: str | None
    new_sha: str | None
    old_size: int = 0
    new_size: int = 0
    gitlink: bool = False  # head side is a submodule commit, not a blob

    @property
    def adds_content(self) -> bool:
        """True when the head side stores a blob the base side did not have.

        False for a pure rename and for a mode-only change (same blob), and
        for a gitlink, which stores no blob in this repository.
        """
        if self.new_sha is None or self.gitlink:
            return False
        return self.new_sha != self.old_sha


@dataclass
class Violation:
    rule: str
    path: str
    message: str

    def as_dict(self) -> dict:
        return {"rule": self.rule, "path": self.path, "message": self.message}


@dataclass
class Report:
    base: str
    head: str
    changes: int = 0
    violations: list[Violation] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


# --------------------------------------------------------------------------- git


def _git(repo: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input_bytes,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise GuardError(
            f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace').strip()}"
        )
    return proc.stdout


def _resolve(repo: Path, ref: str) -> str:
    return _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()


def _merge_base(repo: Path, base: str, head: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", base, head],
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0:
        return proc.stdout.decode().strip()
    # The common case in CI (base = HEAD^1 of a two-commit fetch) is settled
    # by --is-ancestor even where merge-base cannot walk a shallow history.
    if (
        subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", base, head],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    ):
        return base
    # Falling back to base itself would attribute the base branch's own recent
    # changes, reversed, to this diff; refuse instead.
    raise GuardError(
        f"no merge base of {base[:12]} and {head[:12]}: fetch more history "
        "(git fetch --unshallow) or pass a --base that is an ancestor of --head"
    )


def _parse_raw(raw: bytes) -> list[Change]:
    """Parse ``git diff --raw -z`` output."""
    tokens = raw.split(b"\0")
    changes: list[Change] = []
    i = 0
    while i < len(tokens):
        head = tokens[i].decode()
        if not head:
            i += 1
            continue
        if not head.startswith(":"):
            raise GuardError(f"unexpected diff line {head!r}")
        _old_mode, new_mode, old_sha, new_sha, status = head[1:].split(" ")
        letter = status[0]
        if letter in "RC":
            old_path, new_path = tokens[i + 1].decode(), tokens[i + 2].decode()
            i += 3
        else:
            old_path = new_path = tokens[i + 1].decode()
            i += 2
        old = None if old_sha == ZERO_SHA or _old_mode == "160000" else old_sha
        new = None if new_sha == ZERO_SHA else new_sha
        gitlink = new_mode == "160000"
        if gitlink and letter == "D":
            continue  # a removed submodule frees nothing here
        if _old_mode == "160000" and letter in "MT":
            letter, old_path = "A", None  # a submodule replaced by a file
        if letter == "C":
            letter, old_path, old = "A", None, None
        elif letter == "D":
            new = None
        elif letter == "A":
            old_path, old = None, None
        if old is None and new is None:
            continue
        changes.append(Change(letter, new_path, old_path, old, new, gitlink=gitlink))
    return changes


def _sizes(repo: Path, shas: set[str]) -> dict[str, int]:
    if not shas:
        return {}
    out = _git(
        repo,
        "cat-file",
        "--batch-check=%(objectname) %(objectsize)",
        input_bytes="\n".join(sorted(shas)).encode() + b"\n",
    )
    sizes: dict[str, int] = {}
    for line in out.decode().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            sizes[parts[0]] = int(parts[1])
        else:
            raise GuardError(f"cannot size blob: {line}")
    return sizes


def _blob(repo: Path, sha: str) -> bytes:
    return _git(repo, "cat-file", "blob", sha)


def _show(repo: Path, rev: str | None, path: str) -> bytes | None:
    """File content at ``rev`` (None = the index); None when absent."""
    spec = f":{path}" if rev is None else f"{rev}:{path}"
    proc = subprocess.run(
        ["git", "-C", str(repo), "show", spec], capture_output=True, check=False
    )
    return proc.stdout if proc.returncode == 0 else None


def collect_changes(
    repo: Path, base: str | None, head: str | None
) -> tuple[str, str, list[Change]]:
    """Changes from ``base`` to ``head``; ``head=None`` means the staged index."""
    if head is None:
        has_head = (
            subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "--verify", "HEAD"],
                capture_output=True,
                check=False,
            ).returncode
            == 0
        )
        base_sha = (
            _resolve(repo, base)
            if base
            else (_resolve(repo, "HEAD") if has_head else EMPTY_TREE)
        )
        raw = _git(
            repo, "diff", "--cached", "--raw", "-z", "-M", "--no-abbrev", base_sha
        )
        head_label = "index"
    else:
        head_sha = _resolve(repo, head)
        base_sha = (
            _merge_base(repo, _resolve(repo, base), head_sha) if base else EMPTY_TREE
        )
        raw = _git(repo, "diff", "--raw", "-z", "-M", "--no-abbrev", base_sha, head_sha)
        head_label = head_sha
    changes = _parse_raw(raw)
    blobs = {c.old_sha for c in changes if c.old_sha}
    blobs |= {c.new_sha for c in changes if c.new_sha and not c.gitlink}
    sizes = _sizes(repo, blobs)
    sized = [
        replace(
            c,
            old_size=sizes.get(c.old_sha, 0) if c.old_sha else 0,
            new_size=0 if c.gitlink else (sizes.get(c.new_sha, 0) if c.new_sha else 0),
        )
        for c in changes
    ]
    return base_sha, head_label, sized


# ---------------------------------------------------------------------- policy


def _load_json(repo: Path, rev: str | None, path: str, default: dict) -> dict:
    data = _show(repo, rev, path)
    if data is None:
        return default
    try:
        return json.loads(data)
    except json.JSONDecodeError as exc:
        raise GuardError(f"{path} is not valid JSON: {exc}") from exc


def _norm_dir(path: str) -> str:
    return path.rstrip("/") + "/"


def _is_lfs_pointer(repo: Path, change: Change) -> bool:
    if change.new_size > LFS_POINTER_MAX or change.new_sha is None:
        return False
    return _blob(repo, change.new_sha).startswith(LFS_SPECS)


def _budgeted_notebook(path: str) -> bool:
    return (
        path.startswith("notebooks/")
        and path.endswith(".ipynb")
        and ".ipynb_checkpoints/" not in path
    )


def _is_binary(data: bytes) -> bool:
    return b"\0" in data[:TEXT_SNIFF_BYTES] or data.startswith(BINARY_MAGIC)


def _lfs_rules(content: bytes | None) -> set[str]:
    rules: set[str] = set()
    for line in (content or b"").decode(errors="replace").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        if "filter=lfs" in text.split():
            rules.add(" ".join(text.split()))
    return rules


def _ancestors(path: str) -> list[str]:
    """``a/b/c.txt`` -> ``["a/b/", "a/", ""]`` (``""`` is the repository root)."""
    out = []
    parent = posixpath.dirname(path)
    while parent:
        out.append(parent + "/")
        parent = posixpath.dirname(parent)
    out.append("")
    return out


def judge(
    repo: Path, base: str | None, head: str | None, threshold: int = THRESHOLD_BYTES
) -> Report:
    base_sha, head_label, changes = collect_changes(repo, base, head)
    head_rev = None if head is None else head_label
    report = Report(base=base_sha, head=head_label, changes=len(changes))

    allow = _load_json(repo, head_rev, ALLOWLIST_PATH, {"files": [], "directories": []})
    file_allow = {e["path"]: e for e in allow.get("files", [])}
    dir_allow = {_norm_dir(e["path"]): e for e in allow.get("directories", [])}
    registry = _load_json(
        repo, head_rev, LEGACY_REGISTRY_PATH, {"resources": [], "datasets": []}
    )
    # The directory is fixed here, not read from the registry: a PR must not
    # be able to point the rule elsewhere from its own head-side registry.
    legacy_dir = LEGACY_DIR
    if _norm_dir(registry.get("directory", LEGACY_DIR)) != LEGACY_DIR:
        report.violations.append(
            Violation(
                "legacy",
                LEGACY_REGISTRY_PATH,
                f"registry 'directory' must be {LEGACY_DIR}",
            )
        )
    resources = {e["path"]: e for e in registry.get("resources", [])}
    datasets = {e["path"]: e for e in registry.get("datasets", [])}

    for c in changes:
        if c.path in (ALLOWLIST_PATH, LEGACY_REGISTRY_PATH):
            report.notices.append(f"{c.path} changed in this diff: review its entries")

    # large-blob and lfs-pointer
    flagged: set[str] = set()  # reported once; left out of directory growth
    module = _show(repo, head_rev, NOTEBOOK_BUDGET_MODULE)
    notebook_budget = module is not None and NOTEBOOK_BUDGET_MARKER in module
    for c in changes:
        if not c.adds_content:
            continue
        if _is_lfs_pointer(repo, c):
            report.violations.append(
                Violation(
                    "lfs-pointer",
                    c.path,
                    "new Git LFS content; the storage policy admits none (use a Release or FileDB/HSDS)",
                )
            )
            flagged.add(c.path)
            continue
        if c.new_size >= threshold and notebook_budget and _budgeted_notebook(c.path):
            report.notices.append(
                f"{c.path} ({_mb(c.new_size)}) is judged by the notebook output budget "
                f"({NOTEBOOK_BUDGET_MODULE}, #2597), not by the 5 MB rule"
            )
            continue
        if c.new_size >= threshold:
            entry = file_allow.get(c.path)
            if entry is None:
                report.violations.append(
                    Violation(
                        "large-blob",
                        c.path,
                        f"{_mb(c.new_size)} is at or above {_mb(threshold)} and the path is not allow-listed",
                    )
                )
                flagged.add(c.path)
            elif c.new_size > int(entry["max_bytes"]):
                report.violations.append(
                    Violation(
                        "large-blob",
                        c.path,
                        f"{_mb(c.new_size)} exceeds the allow-list max_bytes {int(entry['max_bytes'])} ({entry.get('issue', 'no issue')})",
                    )
                )

    # lfs-rule
    for c in changes:
        if posixpath.basename(c.path) != ".gitattributes" or c.new_sha is None:
            continue
        # A .gitattributes moved to another directory re-scopes every rule in
        # it, so its rules count as new there.
        same_dir = c.old_path is not None and posixpath.dirname(
            c.old_path
        ) == posixpath.dirname(c.path)
        old = _blob(repo, c.old_sha) if c.old_sha and same_dir else None
        for rule in sorted(_lfs_rules(_blob(repo, c.new_sha)) - _lfs_rules(old)):
            report.violations.append(
                Violation("lfs-rule", c.path, f"new LFS rule {rule!r}")
            )

    # directory-growth
    deltas: dict[str, int] = {}
    budget_used: dict[str, int] = {}
    for c in changes:
        if not c.adds_content and c.status != "D":
            continue  # pure rename: no new bytes anywhere
        contributions = []
        if c.new_sha is not None and c.path not in flagged:
            contributions.append((c.path, c.new_size))
        if c.old_sha is not None and (c.new_sha is None or c.path not in flagged):
            contributions.append((c.old_path or c.path, -c.old_size))
        for path, delta in contributions:
            if path in file_allow:
                continue
            covering = next((d for d in _ancestors(path) if d in dir_allow), None)
            if covering is not None:
                budget_used[covering] = budget_used.get(covering, 0) + delta
                continue
            for d in _ancestors(path):
                deltas[d] = deltas.get(d, 0) + delta
    for d, used in sorted(budget_used.items()):
        limit = int(dir_allow[d]["max_growth_bytes"])
        if used > limit:
            report.violations.append(
                Violation(
                    "directory-growth",
                    d,
                    f"net growth {_mb(used)} exceeds the allow-listed {_mb(limit)} ({dir_allow[d].get('issue', 'no issue')})",
                )
            )
    over = {d for d, v in deltas.items() if v >= threshold}
    for d in sorted(over):
        if any(o != d and o.startswith(d) for o in over):
            continue  # a deeper directory already explains it
        report.violations.append(
            Violation(
                "directory-growth",
                d or "./",
                f"net growth {_mb(deltas[d])} is at or above {_mb(threshold)} without an allow-list entry",
            )
        )

    # legacy
    for c in changes:
        # Judged even for a pure rename: moving a file *into* the directory
        # adds nothing to history but does put it under the text-only rule.
        if c.new_sha is None or not c.path.startswith(legacy_dir):
            continue
        if c.old_path == c.path and c.old_sha == c.new_sha:
            continue  # mode-only change in place: nothing new here
        if c.gitlink:
            report.violations.append(
                Violation(
                    "legacy",
                    c.path,
                    "a submodule; only registered text resources may live here",
                )
            )
            continue
        if c.path in datasets:
            role = datasets[c.path].get("role", "dataset")
            report.violations.append(
                Violation(
                    "legacy",
                    c.path,
                    f"registered as {role}: datasets leave {legacy_dir} through #2598, they are not edited in place",
                )
            )
            continue
        entry = resources.get(c.path)
        if entry is None:
            report.violations.append(
                Violation(
                    "legacy",
                    c.path,
                    f"not a registered lightweight text resource; register it in {LEGACY_REGISTRY_PATH} with a role, or place it elsewhere",
                )
            )
            continue
        if c.new_size > int(entry["max_bytes"]):
            report.violations.append(
                Violation(
                    "legacy",
                    c.path,
                    f"{c.new_size} bytes exceeds its registered max_bytes {int(entry['max_bytes'])}",
                )
            )
            continue
        if _is_binary(_blob(repo, c.new_sha)):
            report.violations.append(
                Violation(
                    "legacy",
                    c.path,
                    "binary content; only text resources may live here",
                )
            )
    return report


def _mb(n: int) -> str:
    return f"{n / 1e6:.2f} MB"


# ------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--repo", default=".", help="repository to inspect (default: current directory)"
    )
    parser.add_argument("--base", help="base ref; the merge base with --head is used")
    parser.add_argument("--head", help="head ref (omit with --staged)")
    parser.add_argument(
        "--staged",
        action="store_true",
        help="judge the staged index against HEAD (pre-commit)",
    )
    parser.add_argument("--threshold-bytes", type=int, default=THRESHOLD_BYTES)
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    if args.staged == bool(args.head):
        parser.error("give exactly one of --head or --staged")
    if args.head and not args.base:
        parser.error("--head needs --base")
    try:
        report = judge(
            Path(args.repo),
            args.base,
            None if args.staged else args.head,
            args.threshold_bytes,
        )
    except GuardError as exc:
        print(f"footprint guard: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {
                    "base": report.base,
                    "head": report.head,
                    "changes": report.changes,
                    "ok": report.ok,
                    "violations": [v.as_dict() for v in report.violations],
                    "notices": report.notices,
                },
                indent=2,
            )
        )
    else:
        print(
            f"footprint guard: {report.changes} changed path(s), {report.base[:12]}..{report.head[:12]}"
        )
        for note in report.notices:
            print(f"  note: {note}")
        for v in report.violations:
            print(f"  FAIL [{v.rule}] {v.path}: {v.message}")
        if report.ok:
            print("  ok: no new footprint beyond the storage policy")
        else:
            print(
                "  See docs/architecture/data_assets/footprint_guard.md for where large assets go and how to request an entry."
            )
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
