"""Delete the released reference-sample bytes from a working tree (#2331).

Every file the Release lock (``vaft/data/samples/release_lock.yaml``) records
for a current ``published`` reference is removed from ``vaft/data/samples/<shot>/``.
What is left is the checkout the history purge (#207) will produce: manifests,
small provenance records and everything that is not a Release asset. Tests and
tools must then obtain the large files through :mod:`vaft.data.reference_resolver`
(``vaft data fetch`` into ``$VAFT_CACHE_DIR``), which is what this proves.

CI runs it in the ``core-test`` workspace before the development-confidence
selection. Locally, in a scratch worktree (never a checkout with work in it)::

    python -m vaft.data.sample_release --check   # hashes the committed bytes first
    python workflow/reference_samples/drop_released_bytes.py
    python -m vaft.data.sample_release --check   # still valid without them
    VAFT_CACHE_DIR=/tmp/vaft-cache vaft data fetch
    VAFT_CACHE_DIR=/tmp/vaft-cache VAFT_OFFLINE=1 python -m pytest -q -m "core and not perf" -n 2
    git checkout -- vaft/data/samples        # put the bytes back

Only the lock is read, and only with PyYAML: the script does not import vaft,
so it acts on the tree it lives in whichever vaft is installed.
"""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import sys

import yaml

SAMPLES = Path(__file__).resolve().parents[2] / "vaft" / "data" / "samples"
LOCK = SAMPLES / "release_lock.yaml"


def released_files(lock_path: Path = LOCK) -> list[Path]:
    """Working-tree paths of every asset of a current, published reference.

    A superseded reference (``current: false``) keeps ``published`` in the lock
    but its shot directory now holds the bytes of its successor, which may still
    be pending and must stay. The directory is the one the entry's manifest
    names, relative to ``vaft/data``.
    """
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    data_root = lock_path.parent.parent
    paths = []
    for entry in lock.get("references") or []:
        if entry.get("status") != "published" or entry.get("current") is not True:
            continue
        directory = PurePosixPath(str(entry["manifest"])).parent
        for relative in [directory, *(PurePosixPath(str(a["path"])) for a in entry.get("assets") or [])]:
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe path in {lock_path}: {relative}")
        for asset in entry.get("assets") or []:
            relative = PurePosixPath(str(asset["path"]))
            paths.append(data_root / Path(*directory.parts) / Path(*relative.parts))
    return sorted(set(paths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="list what would be removed")
    arguments = parser.parse_args(argv)
    removed = total = 0
    for path in released_files():
        if not path.is_file():
            continue
        size = path.stat().st_size
        print(f"{'would remove' if arguments.dry_run else 'removed'}  {size:>11}  "
              f"{path.relative_to(SAMPLES.parents[2]).as_posix()}")
        if not arguments.dry_run:
            path.unlink()
        removed += 1
        total += size
    verb = "would remove" if arguments.dry_run else "removed"
    print(f"{verb} {removed} released file(s), {total / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
