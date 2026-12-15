"""Resolve EFIT Green tables by calculation identity (#2330).

A Green table is named by its **calculation identity**
(:func:`vaft.code.efit.efund.calculation_identity`): a hash of the inputs
EFUND reads. Exactly one identity has *published* bytes, the **baseline**,
recorded in ``vaft/data/efit/baseline_lock.yaml``. Every other identity is
generated locally with EFUND.

Resolution order (``docs/architecture/data_assets/storage_policy.md`` §5.2,
which refines #2330 §3.2 so that a regenerated table never silently replaces
the published one):

* **The baseline identity** -- the published bytes win:

  1. the checkout's ``vaft/data/efit`` when every baseline file there has the
     locked size and SHA-256 and its ``mhdin.dat`` has the baseline identity;
  2. a copy in ``references/efit-baseline/<key>/``, re-hashed against the lock
     on every use;
  3. a download of the Release assets into that namespace, verified by size
     and SHA-256 (on demand only; never at import, never when offline).

  Cache entries are never modified once written. The baseline entry holds the
  Green tables only; the inputs EFIT reads beside them
  (:data:`BASELINE_COMPANIONS`) follow the installed package, so the directory
  handed to EFIT is a *view* entry ``<key>-<companions digest>``: hard links to
  the tables plus copies of those inputs. Two checkouts with different
  ``lim.dat`` sharing one cache get two views and never rewrite each other's.

  EFUND is **not** used for the baseline: a regenerated table is a different
  generation (#695) and may stand in for it only after
  :func:`compare_green_tables` has passed with a stated tolerance.

* **Any other identity**:

  1. the checkout (or ``table_dir``) when its ``mhdin.dat`` has that identity
     *and* its manifest shows the tables were built from that very
     ``mhdin.dat`` (input hash) and still hash to its ``table.files``;
  2. ``generated/efund/<key>/`` holding that identity, checked the same way
     (sizes instead of hashes: VAFT wrote it);
  3. EFUND generation into that namespace, when an executable is configured
     and the request names the era (so the geometry is known). The generated
     ``mhdin.dat`` must reproduce the requested identity, or nothing is kept.

* Otherwise :class:`GreenTableUnavailable`, naming the requested and the
  baseline identity and how to install EFUND.

``<key>`` is the first :data:`ENTRY_KEY_CHARS` hex digits of the identity:
EFIT truncates ``TABLE_DIR`` at 100 characters, and the full identity is
checked against the entry record.

Offline
-------

``VAFT_OFFLINE=1`` (or ``true``/``yes``/``on``) forbids the download step; see
:func:`offline`, the same switch as the reference-sample resolver (#2329).

Callers
-------

Code that hands a table directory to EFIT asks :func:`green_table_dir`, never
``vaft/data/efit`` directly: since #2331 the Green tables are not in the Git
tree, only the inputs EFIT reads beside them, so that directory resolves to a
verified cache view. An explicit directory that holds its own tables is used
as given.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from vaft.data import storage

from .efund import (
    IDENTITY_EXCLUDED_FILES,
    MHDIN_NAME,
    TABLE_MANIFEST_NAME,
    EFUNDConfig,
    _table_digest,
    efund_config_from_manifest,
    read_fortran_arrays,
    read_table_manifest,
    table_calculation_identity,
)

__all__ = [
    "BASELINE_COMPANIONS",
    "BASELINE_NAMESPACE",
    "ENTRY_KEY_CHARS",
    "GENERATED_NAMESPACE",
    "LOCK_NAME",
    "OFFLINE_ENV",
    "SUBSTITUTION_TOLERANCE",
    "BaselineLockError",
    "GreenTableUnavailable",
    "ResolvedGreenTable",
    "asset_url",
    "baseline_identity",
    "build_baseline_lock",
    "check_baseline_lock",
    "compare_green_tables",
    "dump_baseline_lock",
    "entry_key",
    "green_table_dir",
    "load_baseline_lock",
    "lock_path",
    "main",
    "offline",
    "packaged_table_dir",
    "resolve_green_table",
    "write_baseline_lock",
]

LOCK_NAME = "baseline_lock.yaml"
LOCK_SCHEMA_VERSION = 1
REPOSITORY = "VEST-Tokamak/vaft"
#: The Release that carries the baseline: separate from the ``v*`` package
#: releases, from ``samples-v1`` and from the archive tag earlier table
#: generations will get (storage policy §4.2).
RELEASE_TAG = "efit-baseline-v1"
BASELINE_NAMESPACE = "references/efit-baseline"
GENERATED_NAMESPACE = "generated/efund"
OFFLINE_ENV = "VAFT_OFFLINE"
#: Hex digits of the identity used as the cache entry name (see module docstring).
ENTRY_KEY_CHARS = 16
#: Files EFIT reads from the table directory beside the Green tables that are
#: *not* part of the published baseline: ``mhdin.dat`` (its ``&incheck``
#: changes without changing the tables, #649), the limiter, the probe list and
#: the manifest. They follow the installed package (see the view entries in
#: the module docstring).
BASELINE_COMPANIONS = (MHDIN_NAME, "lim.dat", "dprobe.dat", TABLE_MANIFEST_NAME)
#: Table files whose first record is two ``integer*4`` (``mw, mh``).
_RECORD_FILES_INT32_FIRST = ("ec",)

_GENERATOR = "python -m vaft.code.efit.tables lock --write"
_LOCK_HEADER = (
    "# Generated by `python -m vaft.code.efit.tables lock --write`; do not edit by hand.\n"
    "# The single published EFIT Green-table baseline (#2330, storage policy section 5).\n"
    "# status: pending = not uploaded yet; published = uploaded, downloaded again and\n"
    "# verified by workflow/efit_tables/publish_baseline.py. The bytes never change.\n"
)

#: Tolerance under which a regenerated table may stand in for the baseline in a
#: regression test (storage policy §5.3). Per record, the largest absolute
#: difference divided by the record's largest baseline magnitude.
SUBSTITUTION_TOLERANCE = 1.0e-9


class BaselineLockError(ValueError):
    """The baseline lock and the packaged table disagree."""


class GreenTableUnavailable(LookupError):
    """No table with the requested identity can be found, fetched or generated."""


def offline() -> bool:
    """``True`` when ``VAFT_OFFLINE`` asks VAFT not to use the network.

    The reference-sample resolver's switch (#2329), so one variable governs
    every Release download.
    """
    from vaft.data.reference_resolver import offline as _offline

    return _offline()


def packaged_table_dir() -> Path:
    """``vaft/data/efit``: the checkout's table directory (absent from the wheel)."""
    from vaft.data.resources import data_path

    return data_path("efit")


def lock_path(table_dir: str | os.PathLike[str] | None = None) -> Path:
    return Path(table_dir).expanduser() / LOCK_NAME if table_dir else packaged_table_dir() / LOCK_NAME


def entry_key(identity: str) -> str:
    _check_identity(identity)
    return identity[:ENTRY_KEY_CHARS]


def asset_url(asset: str, *, tag: str = RELEASE_TAG, repository: str = REPOSITORY) -> str:
    return f"https://github.com/{repository}/releases/download/{tag}/{asset}"


def _check_identity(identity: str) -> None:
    if not isinstance(identity, str) or len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError(f"a calculation identity is 64 lowercase hex digits, got {identity!r}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# -- the baseline lock -----------------------------------------------------
def load_baseline_lock(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The committed baseline lock."""
    target = Path(path) if path else lock_path()
    data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if data.get("schema_version") != LOCK_SCHEMA_VERSION or "baseline" not in data:
        raise BaselineLockError(f"{target} is not a version-{LOCK_SCHEMA_VERSION} EFIT baseline lock")
    return data


def baseline_identity(lock: Mapping[str, Any] | None = None) -> str:
    """The calculation identity the published baseline has."""
    return str((lock or load_baseline_lock())["baseline"]["calculation_identity"])


def _asset_name(label: str, name: str) -> str:
    return f"{label}__{name}"


def build_baseline_lock(
    table_dir: str | os.PathLike[str] | None = None, previous: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The lock the packaged table implies.

    Checks, in order: every file of the manifest's ``table.files`` hashes to
    its recorded SHA-256 (the preservation contract, §5.3); those hashes
    reproduce the manifest's ``table.identity`` (``e28142c7...``); the
    ``mhdin.dat`` beside them gives a calculation identity; and a ``previous``
    lock, if any, records the same identity and bytes -- the baseline never
    changes, and ``status`` is carried over.

    Once ``previous`` is *published*, the tables are no longer in the tree
    (#2331): an absent file is then taken at the size and SHA-256 the
    manifest pins, which the comparison with ``previous`` holds to the
    published bytes. A file that is present is still hashed. Before
    publication every file must be present.
    """
    root = Path(table_dir).expanduser() if table_dir else packaged_table_dir()
    manifest = read_table_manifest(root)
    if manifest is None:
        raise BaselineLockError(f"{root} has no {TABLE_MANIFEST_NAME}")
    table = manifest.get("table") or {}
    recorded = table.get("files") or {}
    published = ((previous or {}).get("baseline") or {}).get("status") == "published"
    assets = []
    hashes = {}
    for name in sorted(recorded):
        path = root / name
        if not path.is_file():
            if not published:
                raise BaselineLockError(
                    f"{path} is missing; only a published baseline may leave the tree (#2331)"
                )
            size, digest = int(recorded[name]["size"]), str(recorded[name]["sha256"])
        else:
            size, digest = path.stat().st_size, _sha256(path)
        if size != recorded[name]["size"] or digest != recorded[name]["sha256"]:
            raise BaselineLockError(
                f"{name} is {size} bytes / {digest[:12]}, the manifest records "
                f"{recorded[name]['size']} / {recorded[name]['sha256'][:12]}"
                " (a Git LFS pointer instead of the object?)"
            )
        hashes[name] = digest
        assets.append(
            {"path": name, "asset": _asset_name(manifest["label"], name), "size": size, "sha256": digest}
        )
    if _table_digest(hashes) != table.get("identity"):
        raise BaselineLockError(
            f"the files reproduce table digest {_table_digest(hashes)[:12]}, the manifest records "
            f"{str(table.get('identity'))[:12]}"
        )
    identity = table_calculation_identity(root)
    if identity is None:
        raise BaselineLockError(f"{root} has no {MHDIN_NAME} to take the calculation identity from")
    config = (manifest.get("efund") or {}).get("config") or {}
    baseline = {
        "label": manifest["label"],
        "calculation_identity": identity,
        "table_digest": table["identity"],
        "era": (manifest.get("machine") or {}).get("era"),
        "efund_config": config,
        "status": "pending",
        "assets": assets,
    }
    if previous:
        old = previous.get("baseline") or {}
        for key in ("calculation_identity", "table_digest", "assets"):
            if old.get(key) is not None and old.get(key) != baseline[key]:
                raise BaselineLockError(
                    f"the baseline's {key} changed; the published baseline never changes "
                    "(a new table is a generated identity, not a new baseline)"
                )
        baseline["status"] = old.get("status", "pending")
    return {
        "schema_version": LOCK_SCHEMA_VERSION,
        "generator": _GENERATOR,
        "repository": REPOSITORY,
        "release_tag": RELEASE_TAG,
        "baseline": baseline,
    }


def dump_baseline_lock(lock: Mapping[str, Any]) -> str:
    return _LOCK_HEADER + yaml.safe_dump(dict(lock), sort_keys=False, width=100)


def write_baseline_lock(table_dir: str | os.PathLike[str] | None = None) -> Path:
    target = lock_path(table_dir)
    previous = load_baseline_lock(target) if target.is_file() else None
    text = dump_baseline_lock(build_baseline_lock(table_dir, previous))
    with open(target, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    return target


def check_baseline_lock(table_dir: str | os.PathLike[str] | None = None) -> list[str]:
    """Problems with the committed lock (empty when none)."""
    target = lock_path(table_dir)
    if not target.is_file():
        return [f"{target} does not exist; run {_GENERATOR}"]
    committed_text = target.read_text(encoding="utf-8")
    try:
        expected = dump_baseline_lock(build_baseline_lock(table_dir, yaml.safe_load(committed_text)))
    except BaselineLockError as error:
        return [str(error)]
    if committed_text != expected:
        return [f"{target} is stale; run {_GENERATOR} and commit it"]
    return []


# -- resolution ------------------------------------------------------------
@dataclass(frozen=True)
class ResolvedGreenTable:
    """A table directory and how it was found.

    ``source`` is ``"checkout"``, ``"baseline-cache"``, ``"baseline-download"``,
    ``"generated-cache"`` or ``"generated"``. ``missing`` lists files EFIT reads
    from ``TABLE_DIR`` that the directory lacks (a cached baseline outside a
    checkout has no ``mhdin.dat`` to copy); EFIT cannot run until they exist.
    """

    directory: Path
    identity: str
    source: str
    baseline: bool
    missing: tuple[str, ...] = ()
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def runnable(self) -> bool:
        return not self.missing


def _entry_record(entry: Path) -> dict[str, Any]:
    try:
        record = json.loads((entry / storage.ENTRY_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _baseline_files_match(directory: Path, assets: Sequence[Mapping[str, Any]], *, full: bool) -> bool:
    for asset in assets:
        path = directory / asset["path"]
        if not path.is_file() or path.stat().st_size != asset["size"]:
            return False
        if full and _sha256(path) != asset["sha256"]:
            return False
    return True


def _missing_companions(directory: Path) -> tuple[str, ...]:
    return tuple(name for name in (MHDIN_NAME, "lim.dat") if not (directory / name).is_file())


def _companion_files(source: Path | None) -> dict[str, Path]:
    if source is None or not source.is_dir():
        return {}
    return {name: source / name for name in BASELINE_COMPANIONS if (source / name).is_file()}


def _link_or_copy(origin: Path, target: Path) -> None:
    try:
        os.link(origin, target)
    except OSError:  # another filesystem, or links not allowed
        shutil.copyfile(origin, target)


def _baseline_view(
    entry: Path,
    assets: Sequence[Mapping[str, Any]],
    identity: str,
    companions: Mapping[str, Path],
    cache: str | os.PathLike[str] | None,
) -> Path:
    """The view entry: the verified tables of ``entry`` plus this package's companions."""
    hashes = {name: _sha256(path) for name, path in sorted(companions.items())}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    key = f"{entry.name}-{digest[:8]}"
    view = storage.entry_path(BASELINE_NAMESPACE, key, cache)
    if view is not None:
        record = _entry_record(view)
        if record.get("calculation_identity") == identity and record.get("companions") == hashes:
            for asset in assets:
                path = view / asset["path"]
                same = path.is_file() and os.path.samefile(path, entry / asset["path"])
                if not same and not _baseline_files_match(view, [asset], full=True):
                    raise GreenTableUnavailable(f"cache entry {view} does not hold the locked baseline files; "
                                                "remove it (`vaft cache`)")
            for name, value in hashes.items():
                if not (view / name).is_file() or _sha256(view / name) != value:
                    raise GreenTableUnavailable(f"cache entry {view} has a changed {name}; remove it (`vaft cache`)")
            storage.touch_entry(view)
            return view
        raise GreenTableUnavailable(f"cache entry {view} is not the expected view; remove it (`vaft cache`)")

    def populate(directory: Path) -> None:
        for asset in assets:
            _link_or_copy(entry / asset["path"], directory / asset["path"])
        for name, path in companions.items():
            shutil.copyfile(path, directory / name)

    record = {"calculation_identity": identity, "view_of": entry.name, "companions": hashes}
    return storage.publish_entry(BASELINE_NAMESPACE, key, populate, record=record, override=cache)


def _table_problem(directory: Path, identity: str, *, full: bool) -> str | None:
    """Why ``directory`` cannot serve as the table for ``identity`` (``None``: it can).

    ``mhdin.dat`` alone is not evidence: the tables beside it must have been
    built from it (the manifest's input hash, and its recorded calculation
    identity when present) and must still be the bytes the manifest lists.
    """
    if table_calculation_identity(directory) != identity:
        return f"its {MHDIN_NAME} does not have identity {identity}"
    manifest = read_table_manifest(directory)
    if manifest is None:
        return f"it has no {TABLE_MANIFEST_NAME}, so nothing shows its tables were built from its {MHDIN_NAME}"
    efund = manifest.get("efund") or {}
    if efund.get("calculation_identity") not in (None, identity):
        return f"its manifest records identity {efund.get('calculation_identity')}"
    if (efund.get("input") or {}).get("sha256") != _sha256(directory / MHDIN_NAME):
        return f"its tables were built from another {MHDIN_NAME} (the manifest's input hash differs)"
    table = manifest.get("table") or {}
    files = table.get("files") or {}
    if not files:
        return "its manifest lists no table files"
    hashes = {}
    for name, entry in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != entry.get("size"):
            return f"{name} is missing or not the size its manifest records"
        if full:
            hashes[name] = _sha256(path)
            if hashes[name] != entry.get("sha256"):
                return f"{name} does not hash to its manifest's sha256"
    if full and _table_digest(hashes) != table.get("identity"):
        return "its files do not reproduce the manifest's table digest"
    return None


def _download(url: str, destination: Path, size: int, sha256: str, *, timeout: float) -> None:
    digest = hashlib.sha256()
    written = 0
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, destination.open("wb") as stream:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                written += len(chunk)
                if written > size:
                    raise GreenTableUnavailable(f"{url} is larger than the locked {size} bytes")
                digest.update(chunk)
                stream.write(chunk)
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
        raise GreenTableUnavailable(f"cannot download {url}: {error}") from error
    if written != size or digest.hexdigest() != sha256:
        raise GreenTableUnavailable(
            f"{url}: downloaded {written} bytes / {digest.hexdigest()[:12]}, the lock says {size} / {sha256[:12]}"
        )


def _resolve_baseline(
    lock: Mapping[str, Any],
    identity: str,
    checkout: Path | None,
    *,
    download: bool,
    base_url: str | None,
    cache: str | os.PathLike[str] | None,
    timeout: float,
) -> ResolvedGreenTable:
    baseline = lock["baseline"]
    assets = baseline["assets"]
    # The checkout's mhdin.dat is what EFIT reads beside the tables, so it may
    # serve (or be copied into a cached entry) only when it describes the
    # baseline calculation; a hand-edited geometry would make EFIT read counts
    # that do not frame these tables.
    source = checkout if checkout is not None and table_calculation_identity(checkout) == identity else None
    if source is not None and _baseline_files_match(source, assets, full=True):
        return ResolvedGreenTable(source, identity, "checkout", True, _missing_companions(source))
    companions = _companion_files(source)

    def finish(entry: Path, how: str) -> ResolvedGreenTable:
        directory = _baseline_view(entry, assets, identity, companions, cache) if companions else entry
        return ResolvedGreenTable(
            directory, identity, how, True, _missing_companions(directory), _entry_record(entry)
        )

    key = entry_key(identity)
    entry = storage.entry_path(BASELINE_NAMESPACE, key, cache)
    if entry is not None:
        record = _entry_record(entry)
        if record.get("calculation_identity") != identity:
            raise GreenTableUnavailable(
                f"cache entry {entry} holds identity {record.get('calculation_identity')}, not {identity}; "
                "remove it (`vaft cache`)"
            )
        if not _baseline_files_match(entry, assets, full=True):
            # publish_entry would hand this entry back rather than replace it.
            raise GreenTableUnavailable(
                f"cache entry {entry} does not hold the locked baseline files; remove it (`vaft cache`)"
            )
        storage.touch_entry(entry)
        return finish(entry, "baseline-cache")

    reasons = []
    if not download:
        reasons.append("downloading was not allowed (download=False)")
    elif offline():
        reasons.append(f"{OFFLINE_ENV} is set")
    else:
        def populate(directory: Path) -> None:
            for asset in assets:
                url = (
                    base_url.rstrip("/") + "/" + asset["asset"]
                    if base_url
                    else asset_url(asset["asset"], tag=lock["release_tag"], repository=lock["repository"])
                )
                _download(url, directory / asset["path"], int(asset["size"]), asset["sha256"], timeout=timeout)

        record = {
            "calculation_identity": identity,
            "table_digest": baseline["table_digest"],
            "label": baseline["label"],
            "release_tag": lock["release_tag"],
        }
        entry = storage.publish_entry(BASELINE_NAMESPACE, key, populate, record=record, override=cache)
        return finish(entry, "baseline-download")
    raise GreenTableUnavailable(
        f"the EFIT baseline table (identity {identity[:16]}..., {baseline['label']}) is not in this checkout "
        f"or the cache, and {'; '.join(reasons)}. Unset {OFFLINE_ENV} to download it once from the "
        f"{lock['release_tag']} Release. A table regenerated with EFUND is not used in its place (#695)."
    )


def _efund_available(config: EFUNDConfig) -> bool:
    from vaft.compat import is_executable

    from .efund import _resolve_executable

    try:
        executable = _resolve_executable(config)
    except FileNotFoundError:
        return False
    return executable is not None and is_executable(executable)


def _generate(
    identity: str,
    era: str,
    config: EFUNDConfig,
    checkout: Path | None,
    cache: str | os.PathLike[str] | None,
) -> Path:
    from .efund import generate_era_table

    def populate(directory: Path) -> None:
        staging = directory / "table"
        result = generate_era_table(era, staging, config=config, base_table_dir=checkout)
        if not result.ok:
            tail = (result.stderr or result.stdout or "").strip()[-2000:]
            raise GreenTableUnavailable(
                f"EFUND failed for era {era}: {result.reason}" + (f"\n--- efund output (tail) ---\n{tail}" if tail else "")
            )
        for item in list(staging.iterdir()):
            os.replace(item, directory / item.name)
        staging.rmdir()
        for leftover in directory.glob(".table.lock"):
            leftover.unlink()
        produced = table_calculation_identity(directory)
        problem = _table_problem(directory, identity, full=True) if produced == identity else None
        if problem:
            raise GreenTableUnavailable(f"the table EFUND wrote for era {era} is inconsistent: {problem}")
        if produced != identity:
            raise GreenTableUnavailable(
                f"EFUND inputs for era {era} have identity {produced}, not the requested {identity}; "
                "the era's geometry or the configuration does not describe the requested table"
            )

    record = {"calculation_identity": identity, "era": era, "efund_config": config.to_dict()}
    return storage.publish_entry(GENERATED_NAMESPACE, entry_key(identity), populate, record=record, override=cache)


def _request_identity(era: str, config: EFUNDConfig) -> str:
    from vaft.machine_mapping.efund_geometry import efund_geometry_from_static
    from vaft.omas.vest_upstream import build_static_ods

    from .efund import geometry_calculation_identity

    ods, manifest = build_static_ods(era)
    return geometry_calculation_identity(efund_geometry_from_static(ods, manifest=manifest), config)


def resolve_green_table(
    identity: str | None = None,
    *,
    era: str | None = None,
    config: EFUNDConfig | None = None,
    table_dir: str | os.PathLike[str] | None = None,
    generate: bool = True,
    download: bool = True,
    base_url: str | None = None,
    baseline_cache: str | os.PathLike[str] | None = None,
    generated_cache: str | os.PathLike[str] | None = None,
    lock: Mapping[str, Any] | None = None,
    timeout: float = 60.0,
) -> ResolvedGreenTable:
    """The table directory for one calculation identity (see the module docstring).

    Parameters
    ----------
    identity
        The requested identity. Omitted: the identity of ``era``'s geometry
        under ``config`` when ``era`` is given, else the baseline identity.
    era
        A VEST machine era. Needed to *generate* a table; also checked against
        ``identity`` when both are given.
    config
        EFUND grid, flags and quadrature. Default: the baseline's.
    table_dir
        The local directory to try first. Default: the checkout's
        ``vaft/data/efit`` (when it exists).
    generate, download
        Allow the EFUND and the download step.
    base_url
        Where the baseline assets are fetched from instead of the Release
        (tests, mirrors).
    baseline_cache, generated_cache
        Namespace directory overrides (default: ``$VAFT_CACHE_DIR/...``).
    """
    lock = lock or load_baseline_lock()
    baseline = baseline_identity(lock)
    config = config or efund_config_from_manifest({"efund": {"config": lock["baseline"]["efund_config"]}})
    checkout = Path(table_dir).expanduser() if table_dir is not None else packaged_table_dir()
    if not checkout.is_dir():
        checkout = None
    if identity is None:
        identity = _request_identity(era, config) if era is not None else baseline
    elif era is not None:
        derived = _request_identity(era, config)
        if derived != identity:
            raise GreenTableUnavailable(f"era {era} under this configuration has identity {derived}, not {identity}")
    _check_identity(identity)

    if identity == baseline:
        return _resolve_baseline(
            lock, identity, checkout, download=download, base_url=base_url, cache=baseline_cache, timeout=timeout
        )

    local_problem = None
    if checkout is not None and table_calculation_identity(checkout) == identity:
        local_problem = _table_problem(checkout, identity, full=True)
        if local_problem is None:
            return ResolvedGreenTable(checkout, identity, "checkout", False, _missing_companions(checkout))
    entry = storage.entry_path(GENERATED_NAMESPACE, entry_key(identity), generated_cache)
    if entry is not None:
        record = _entry_record(entry)
        problem = (
            "its record names another identity"
            if record.get("calculation_identity") != identity
            else _table_problem(entry, identity, full=False)
        )
        if problem is None:
            storage.touch_entry(entry)
            return ResolvedGreenTable(entry, identity, "generated-cache", False, _missing_companions(entry), record)
        raise GreenTableUnavailable(
            f"cache entry {entry} does not hold identity {identity} ({problem}); remove it (`vaft cache`)"
        )

    from .toolchain import unconfigured_reason

    if generate and era is not None and _efund_available(config):
        entry = _generate(identity, era, config, checkout, generated_cache)
        return ResolvedGreenTable(
            entry, identity, "generated", False, _missing_companions(entry), _entry_record(entry)
        )
    if not generate:
        why = "generation was not allowed (generate=False)"
    elif era is None:
        why = "the request names no machine era, so EFUND has no geometry to generate it from"
    else:
        why = f"EFUND is not available: {unconfigured_reason('efund')}"
    raise GreenTableUnavailable(
        f"no EFIT Green table with identity {identity} is available: it is not the published baseline "
        f"({baseline}, {lock['baseline']['label']}, era {lock['baseline']['era']}), no local or cached "
        f"table has it, and {why}"
        + (f". The local table {checkout} has that {MHDIN_NAME} but was refused: {local_problem}" if local_problem else "")
    )


# -- regeneration vs baseline ----------------------------------------------
def _holds_tables(directory: Path) -> bool:
    """Whether ``directory`` carries its own Green tables (not only the inputs beside them).

    A manifested directory must hold every file its manifest's ``table.files``
    lists, at the recorded size (an LFS pointer or a stub does not count); a
    directory without a manifest -- a hand-made or legacy table -- counts when
    it has an ``ec*.ddd`` file, and is the caller's responsibility.
    """
    manifest = read_table_manifest(directory)
    files = ((manifest or {}).get("table") or {}).get("files") or {}
    if files:
        for name, entry in files.items():
            path = directory / name
            if not path.is_file() or path.stat().st_size != entry.get("size"):
                return False
        return True
    return manifest is None and any(directory.glob("ec*.ddd"))


def green_table_dir(
    table_dir: str | os.PathLike[str] | None = None,
    *,
    download: bool = True,
    base_url: str | None = None,
    baseline_cache: str | os.PathLike[str] | None = None,
    generated_cache: str | os.PathLike[str] | None = None,
    lock: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> str:
    """The ``TABLE_DIR`` text to give EFIT for ``table_dir`` (default: the packaged table).

    * A directory that holds its own Green tables (:func:`_holds_tables`) is
      used as given: an explicit user or era table keeps working unchanged.
    * Otherwise -- the packaged ``vaft/data/efit`` since #2331, or any copy of
      its inputs without the tables -- the tables are resolved for the
      identity of its ``mhdin.dat`` (:func:`resolve_green_table`): the
      baseline from the cache or the Release, anything else from the
      ``generated/efund`` cache.

    Returns the directory with a trailing separator, checked against EFIT's
    100-character field. Raises :class:`GreenTableUnavailable` when the
    tables cannot be had (for example offline with an empty cache) or the
    resolved directory still lacks an input EFIT reads.

    ``strict=False`` is for code that merely passes a caller's directory on
    (the k-file writer): ``table_dir`` comes back *unchanged* unless it is a
    directory whose ``mhdin.dat`` names a table it does not hold, so an
    explicit table, an empty string or a placeholder path is never rewritten.
    """
    from .efund import table_dir_text

    directory = Path(table_dir).expanduser() if table_dir is not None else packaged_table_dir()
    if not strict and (table_dir is None or not os.fspath(table_dir)):
        raise ValueError("strict=False needs the caller's table_dir")
    if not directory.is_dir():
        if not strict:
            return os.fspath(table_dir)
        raise GreenTableUnavailable(f"EFIT table directory {directory} does not exist")
    if _holds_tables(directory):
        return table_dir_text(directory) if strict else os.fspath(table_dir)
    if not strict and any(directory.glob("ec*.ddd")):
        # Tables of its own, if not every file its manifest lists (a user copy
        # without brzgfc.dat/mhdout.dat): the caller's to vouch for, as before.
        return os.fspath(table_dir)
    identity = table_calculation_identity(directory)
    if identity is None:
        if not strict:
            return os.fspath(table_dir)
        raise GreenTableUnavailable(
            f"{directory} holds neither Green tables nor a {MHDIN_NAME} naming the table it needs"
        )
    resolved = resolve_green_table(
        identity,
        table_dir=directory,
        generate=False,
        download=download,
        base_url=base_url,
        baseline_cache=baseline_cache,
        generated_cache=generated_cache,
        lock=lock,
    )
    if not resolved.runnable:
        raise GreenTableUnavailable(
            f"the resolved table {resolved.directory} lacks {', '.join(resolved.missing)}, which EFIT reads"
        )
    return table_dir_text(resolved.directory)


def _records(path: Path) -> list[np.ndarray]:
    first_int = path.name.startswith(_RECORD_FILES_INT32_FIRST) and path.suffix == ".ddd"
    return read_fortran_arrays(path, int32_records=(0,) if first_int else ())


def compare_green_tables(
    candidate: str | os.PathLike[str],
    reference: str | os.PathLike[str],
    *,
    tolerance: float = SUBSTITUTION_TOLERANCE,
    files: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Numerical comparison of a table against a reference table, record by record.

    For each record the metric is ``max|candidate - reference| /
    max|reference|`` (a scale-relative maximum error; integer records must be
    equal; a NaN anywhere fails and makes ``max_rel`` infinite). ``passed`` is
    true only when the candidate has every file of the compared set with the
    same record shapes and every metric is at most ``tolerance``; that, reported,
    is the condition for a regenerated table to stand in for the baseline
    (storage policy §5.3). The compared set is ``files``, by default the
    reference manifest's ``table.files`` minus the identity-excluded ones
    (``mhdout.dat``); files only the candidate has are not compared.
    """
    a, b = Path(candidate).expanduser(), Path(reference).expanduser()
    if files is None:
        manifest = read_table_manifest(b) or {}
        files = sorted(set((manifest.get("table") or {}).get("files") or {}) - IDENTITY_EXCLUDED_FILES)
        if not files:
            files = sorted(p.name for p in b.iterdir() if p.suffix == ".ddd" or p.name == "brzgfc.dat")
    report: dict[str, Any] = {
        "candidate": str(a),
        "reference": str(b),
        "metric": "max|candidate - reference| / max|reference| per record",
        "tolerance": float(tolerance),
        "files": {},
    }
    passed = True
    worst = 0.0
    for name in files:
        pa, pb = a / name, b / name
        if not pa.is_file() or not pb.is_file():
            report["files"][name] = {"present": [pa.is_file(), pb.is_file()], "passed": False}
            passed = False
            continue
        ra, rb = _records(pa), _records(pb)
        block: dict[str, Any] = {"identical_bytes": _sha256(pa) == _sha256(pb), "records": []}
        ok = len(ra) == len(rb)
        if not ok:
            block["record_count"] = [len(ra), len(rb)]
        for xa, xb in zip(ra, rb):
            item: dict[str, Any] = {"n": int(xb.size)}
            if xa.shape != xb.shape or xa.dtype.kind != xb.dtype.kind:
                item.update(shape=[list(xa.shape), list(xb.shape)], passed=False)
                ok = False
            elif xb.dtype.kind == "i":
                item.update(equal=bool(np.array_equal(xa, xb)), passed=bool(np.array_equal(xa, xb)))
                ok = ok and item["passed"]
            else:
                fa, fb = xa.astype(float), xb.astype(float)
                scale = float(np.max(np.abs(fb))) if fb.size else 0.0
                diff = float(np.max(np.abs(fa - fb))) if fb.size else 0.0
                relative = diff / scale if scale > 0 else (0.0 if diff == 0 else float("inf"))
                finite = bool(np.isfinite(relative))
                item.update(max_abs=diff, scale=scale, max_rel=relative, passed=finite and relative <= tolerance)
                worst = max(worst, relative) if finite else float("inf")
                ok = ok and item["passed"]
            block["records"].append(item)
        block["passed"] = ok
        passed = passed and ok
        report["files"][name] = block
    report["max_rel"] = worst
    report["passed"] = passed
    return report


# -- command line ----------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vaft.code.efit.tables", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    lock_cmd = commands.add_parser("lock", help="write or check vaft/data/efit/baseline_lock.yaml")
    group = lock_cmd.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    resolve_cmd = commands.add_parser("resolve", help="print the table directory for an identity")
    resolve_cmd.add_argument("--identity")
    resolve_cmd.add_argument("--era")
    resolve_cmd.add_argument("--no-download", action="store_true")
    resolve_cmd.add_argument("--no-generate", action="store_true")
    dir_cmd = commands.add_parser(
        "dir", help="print the TABLE_DIR EFIT gets for a directory (default: the packaged table); prefetches it"
    )
    dir_cmd.add_argument("table_dir", nargs="?", type=Path)
    compare_cmd = commands.add_parser("compare", help="compare a table against a reference table")
    compare_cmd.add_argument("candidate", type=Path)
    compare_cmd.add_argument("reference", type=Path)
    compare_cmd.add_argument("--tolerance", type=float, default=SUBSTITUTION_TOLERANCE)
    compare_cmd.add_argument("--json", type=Path, help="write the full report here")
    arguments = parser.parse_args(list(argv) if argv is not None else None)

    if arguments.command == "lock":
        if arguments.write:
            print(f"wrote {write_baseline_lock()}")
            return 0
        problems = check_baseline_lock()
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1 if problems else 0
    if arguments.command == "resolve":
        try:
            resolved = resolve_green_table(
                arguments.identity,
                era=arguments.era,
                download=not arguments.no_download,
                generate=not arguments.no_generate,
            )
        except (GreenTableUnavailable, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(json.dumps({**{k: str(v) if isinstance(v, Path) else v for k, v in resolved.__dict__.items()}}, indent=2))
        return 0
    if arguments.command == "dir":
        try:
            print(green_table_dir(arguments.table_dir))
        except (GreenTableUnavailable, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0
    report = compare_green_tables(arguments.candidate, arguments.reference, tolerance=arguments.tolerance)
    if arguments.json:
        arguments.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, block in report["files"].items():
        rels = [r.get("max_rel") for r in block.get("records", []) if r.get("max_rel") is not None]
        print(f"  {name}: {'pass' if block['passed'] else 'FAIL'}  max_rel {max(rels) if rels else 'n/a'}"
              f"{'  (identical bytes)' if block.get('identical_bytes') else ''}")
    print(f"max_rel {report['max_rel']:.3e} vs tolerance {report['tolerance']:.1e}: "
          f"{'PASSED' if report['passed'] else 'FAILED'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
