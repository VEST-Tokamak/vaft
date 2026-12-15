"""Resolve, fetch and verify the files of registered reference samples (#2329).

A registered reference sample (``vaft/data/samples/<shot>/manifest.yaml``)
names its files and their SHA-256. The large ones are published as Release
assets and recorded in ``vaft/data/samples/release_lock.yaml``
(:mod:`vaft.data.sample_release`, #2328). This module turns ``(shot, file)``
into a verified local path, in this order:

1. **Checkout or installed package** -- the file under ``vaft/data/samples``
   when its SHA-256 equals the expected one. Existing clones keep working.
2. **Cache** -- a verified copy in the ``references/samples`` namespace of the
   shared cache root (:mod:`vaft.data.storage`; ``$VAFT_CACHE_DIR`` or the
   platform cache). One cache entry holds one asset.
3. **Download** -- only for a lock entry whose status is ``published``: the
   asset URL from the lock, size and SHA-256 checked while streaming, then
   moved into the cache atomically (:func:`vaft.data.storage.publish_entry`).
4. Otherwise :class:`ReferenceUnavailableError`, which names the shot, the
   ``reference_id``, the expected SHA-256 and the command that fetches it.

The expected SHA-256 comes from the lock and, where the manifest pins the file,
from the manifest; the two must agree. A mismatch at any step raises
:class:`ReferenceIntegrityError`: a file is never replaced by another
``reference_id`` or by unverified bytes, and a corrupt cache entry is reported,
not silently downloaded again.

Network access happens only inside :func:`resolve` / :func:`fetch` when step 3
is reached, never at import time. ``VAFT_OFFLINE=1`` (also ``true``/``yes``/
``on``) disables it: step 3 then raises the explicit error instead. Concurrent
processes are safe: a download lands in a private ``.part`` directory and only
a complete, verified entry is renamed into place; if two processes download
the same asset, the first complete one wins.

Files a manifest does not pin and the lock does not list (small provenance
records, stage products) are looked up in the checkout only; they stay in Git.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import os
from pathlib import Path, PurePosixPath
import threading
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

__all__ = [
    "NAMESPACE",
    "OFFLINE_ENV",
    "ReferenceIntegrityError",
    "ReferenceUnavailableError",
    "Resolved",
    "expected_files",
    "fetch",
    "offline",
    "resolve",
    "verify",
    "where",
]

NAMESPACE = "references/samples"
OFFLINE_ENV = "VAFT_OFFLINE"
_TRUE = frozenset({"1", "true", "yes", "on"})
_CHUNK = 1 << 20
_TIMEOUT_S = 120.0
_FETCH_HINT = "vaft data fetch {shot}"


class ReferenceUnavailableError(FileNotFoundError):
    """A registered sample file is neither local nor downloadable right now.

    A :class:`FileNotFoundError`, so callers that handled a missing checkout
    file before #2329 keep working. ``reason`` says why: ``"not_released"``
    (the file is never a Release asset), ``"unpublished"`` (its asset is not
    uploaded yet), ``"offline"`` (downloads disabled), ``"network"`` (the
    download failed) or ``"cache"`` (the cache cannot be written).
    """

    def __init__(self, message: str, reason: str = "network") -> None:
        super().__init__(message)
        self.reason = reason


class ReferenceIntegrityError(ValueError):
    """Bytes were found or received, but they are not the registered ones."""


@dataclass(frozen=True)
class Expected:
    """What one registered sample file must be."""

    shot: int
    path: str  # relative to the sample directory
    reference_id: str
    sha256: str | None
    size: int | None
    asset: str | None  # Release asset name; None for files that are never released
    status: str | None  # lock status of the reference: pending/published/withdrawn
    url: str | None


@dataclass(frozen=True)
class Resolved:
    """A verified local file and where it came from."""

    path: Path
    source: str  # "checkout", "cache" or "download"
    shot: int
    relative_path: str
    reference_id: str
    sha256: str | None


def offline() -> bool:
    """True when ``$VAFT_OFFLINE`` forbids network access."""
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in _TRUE


# -- what is expected ------------------------------------------------------
def _resources():
    # Looked up at call time, so tests that monkeypatch ``resources.data_path``
    # (simulating an installed package) steer this module too.
    from vaft.data import resources

    return resources


_LOCKS: dict[tuple[str, int, int], dict[str, Any]] = {}


def _lock() -> dict[str, Any]:
    """The Release lock beside the samples (parsed once per file version)."""
    import yaml

    path = _resources().data_path("samples/release_lock.yaml")
    if not path.is_file():
        return {"references": [], "projections": []}
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    cached = _LOCKS.get(key)
    if cached is None:
        with path.open("r", encoding="utf-8") as handle:
            cached = yaml.safe_load(handle) or {}
        cached.setdefault("references", [])
        cached.setdefault("projections", [])
        _LOCKS[key] = cached
    return cached


def _clean_relative(path: str) -> str:
    text = str(path)
    pure = PurePosixPath(text)
    if "\\" in text or ":" in text or pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError(f"Sample file path must be relative to the sample directory: {path!r}")
    return pure.as_posix()


def expected_files(shot: int) -> list[Expected]:
    """Every file the lock or the manifest pins for the sample of ``shot``."""
    from vaft.data.sample_release import _pinned_sha256, asset_url

    shot = int(shot)
    manifest = _resources().sample_manifest(shot)
    reference_id = str(manifest.get("reference_id") or "")
    lock = _lock()
    tag = lock.get("release_tag")
    repository = lock.get("repository")

    # Each record carries the status and reference of the lock entry it comes
    # from: an installed package's projection releases nothing itself, but the
    # files it does not ship (e.g. ``source/`` raw dumps) are still assets of
    # the reference it projects.
    recorded: dict[str, dict[str, Any]] = {}

    def record(entry: dict[str, Any], items: list[dict[str, Any]], status: Any, *, fill: bool = False) -> None:
        for item in items:
            relative = _clean_relative(item["path"])
            if fill and relative in recorded:
                continue
            recorded[relative] = {**item, "_status": status, "_reference_id": entry.get("reference_id")}

    references = {entry.get("reference_id"): entry for entry in lock["references"]}
    if reference_id in references:
        entry = references[reference_id]
        record(entry, entry.get("assets", []), entry.get("status"))
    for entry in lock["projections"]:
        if entry.get("reference_id") == reference_id:
            # a projection ships in the wheel and is never released
            record(entry, entry.get("files", []), None)
            parent = references.get(entry.get("projection_of"))
            if parent is not None:
                record(parent, parent.get("assets", []), parent.get("status"), fill=True)

    # Manifests also pin files outside the sample directory (FileDB inputs,
    # executables, other package data); only pins of files that belong to the
    # sample directory -- released, or present in it -- are this module's.
    sample_dir = _resources().data_path(f"samples/{shot}")
    pins = {}
    for raw, digest in _pinned_sha256(manifest).items():
        pure = PurePosixPath(str(raw))
        if pure.is_absolute() or ".." in pure.parts or "$" in str(raw) or not pure.parts:
            continue
        relative = pure.as_posix()
        if relative in recorded or (sample_dir / relative).is_file():
            pins[relative] = digest

    files = []
    for path in sorted(set(pins) | set(recorded)):
        lock_record = recorded.get(path, {})
        lock_sha = lock_record.get("sha256")
        pin_sha = pins.get(path)
        if lock_sha and pin_sha and lock_sha != pin_sha:
            raise ReferenceIntegrityError(
                f"Sample {shot} ({lock_record.get('_reference_id') or reference_id}) {path}: "
                f"the manifest pins SHA-256 "
                f"{pin_sha} but the Release lock records {lock_sha}. Regenerate the lock "
                "with `python -m vaft.data.sample_release --write` or fix the manifest."
            )
        asset = lock_record.get("asset")
        url = (
            asset_url(asset, tag=tag, repository=repository)
            if asset and tag and repository
            else None
        )
        files.append(
            Expected(
                shot=shot,
                path=path,
                reference_id=str(lock_record.get("_reference_id") or reference_id),
                sha256=lock_sha or pin_sha,
                size=lock_record.get("size"),
                asset=asset,
                status=lock_record.get("_status") if asset else None,
                url=url,
            )
        )
    return files


def _expected(shot: int, relative: str) -> Expected:
    relative = _clean_relative(relative)
    for item in expected_files(shot):
        if item.path == relative:
            return item
    manifest = _resources().sample_manifest(shot)
    return Expected(
        shot=int(shot),
        path=relative,
        reference_id=str(manifest.get("reference_id") or ""),
        sha256=None,
        size=None,
        asset=None,
        status=None,
        url=None,
    )


# -- hashing ---------------------------------------------------------------
_HASHES: dict[tuple[str, int, int, int], str] = {}
_HASHES_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    """SHA-256 of ``path``, memoised per process on (path, inode, size, mtime)."""
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    with _HASHES_LOCK:
        known = _HASHES.get(key)
    if known is not None:
        return known
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
    value = digest.hexdigest()
    with _HASHES_LOCK:
        _HASHES[key] = value
    return value


def _check(path: Path, expected: Expected, where_: str) -> None:
    if expected.size is not None and path.stat().st_size != expected.size:
        raise ReferenceIntegrityError(
            f"Sample {expected.shot} ({expected.reference_id}) {expected.path} in the "
            f"{where_} has {path.stat().st_size} bytes, expected {expected.size}: {path}. "
            + _repair_hint(expected, where_)
        )
    if expected.sha256 is not None:
        actual = _sha256(path)
        if actual != expected.sha256:
            raise ReferenceIntegrityError(
                f"Sample {expected.shot} ({expected.reference_id}) {expected.path} in the "
                f"{where_} hashes to {actual}, expected {expected.sha256}: {path}. "
                + _repair_hint(expected, where_)
            )


def _repair_hint(expected: Expected, where_: str) -> str:
    if where_ == "cache":
        return (
            "Remove the corrupt entry with "
            f"`vaft cache clear --type references --entry {expected.asset}` and fetch again."
        )
    return (
        "The checkout copy differs from the registered reference: restore it "
        f"(`git checkout -- vaft/data/samples/{expected.shot}/{expected.path}`), or "
        "register changed bytes under a new reference_id."
    )


# -- the three places ------------------------------------------------------
def _checkout(expected: Expected) -> Path | None:
    path = _resources().data_path(f"samples/{expected.shot}/{expected.path}")
    if not path.is_file():
        return None
    _check(path, expected, "checkout")
    return path


def _cache(expected: Expected, cache: str | os.PathLike[str] | None) -> Path | None:
    if expected.asset is None:
        return None
    from vaft.data import storage

    entry = storage.entry_path(NAMESPACE, expected.asset, cache)
    if entry is None:
        return None
    path = entry / PurePosixPath(expected.path).name
    if not path.is_file():
        if not entry.is_dir():  # removed by `vaft cache clear` meanwhile: a plain miss
            return None
        raise ReferenceIntegrityError(
            f"Cache entry {entry} has no {path.name}. " + _repair_hint(expected, "cache")
        )
    _check(path, expected, "cache")
    storage.touch_entry(entry)
    return path


def _download(expected: Expected, cache: str | os.PathLike[str] | None, timeout: float) -> Path:
    from vaft.data import storage

    name = PurePosixPath(expected.path).name

    def populate(directory: Path) -> None:
        target = directory / name
        digest = hashlib.sha256()
        size = 0
        request = Request(expected.url, headers={"User-Agent": "vaft-reference-samples/1"})
        try:
            with urlopen(request, timeout=timeout) as response, target.open("wb") as out:
                status = getattr(response, "status", 200)
                if status != 200:
                    raise ReferenceUnavailableError(f"{expected.url} returned HTTP {status}")
                for block in iter(lambda: response.read(_CHUNK), b""):
                    size += len(block)
                    if expected.size is not None and size > expected.size:
                        break
                    digest.update(block)
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
        except (HTTPError, URLError, HTTPException, TimeoutError, OSError) as exc:
            if isinstance(exc, ReferenceUnavailableError):
                raise
            raise ReferenceUnavailableError(
                f"Could not download sample {expected.shot} ({expected.reference_id}) "
                f"{expected.path} from {expected.url}: {exc}"
            ) from exc
        actual = digest.hexdigest()
        if (expected.size is not None and size != expected.size) or actual != expected.sha256:
            raise ReferenceIntegrityError(
                f"{expected.url} delivered {size} bytes with SHA-256 {actual}; expected "
                f"{expected.size} bytes with {expected.sha256}. Nothing was cached."
            )

    try:
        entry = _publish(storage, expected, populate, cache)
    except (ReferenceUnavailableError, ReferenceIntegrityError):
        raise
    except (OSError, ValueError) as exc:
        raise ReferenceUnavailableError(
            f"Could not write sample {expected.shot} ({expected.reference_id}) {expected.path} "
            f"into the cache {_namespace_dir(cache)}: {exc}. Set VAFT_CACHE_DIR to a writable "
            "directory.",
            "cache",
        ) from exc
    path = entry / name
    _check(path, expected, "cache")
    return path


def _publish(storage, expected: Expected, populate, cache) -> Path:
    return storage.publish_entry(
        NAMESPACE,
        expected.asset,
        populate,
        record={
            "reference_id": expected.reference_id,
            "shot": expected.shot,
            "path": expected.path,
            "sha256": expected.sha256,
            "size": expected.size,
            "url": expected.url,
        },
        override=cache,
    )


def _unavailable(expected: Expected, why: str, reason: str) -> ReferenceUnavailableError:
    sha = expected.sha256 or "not pinned"
    return ReferenceUnavailableError(
        f"VAFT sample {expected.shot} file {expected.path} (reference_id "
        f"{expected.reference_id or 'unregistered'}, SHA-256 {sha}) is not available: {why}",
        reason,
    )


def resolve(
    shot: int,
    path: str,
    *,
    download: bool = True,
    cache: str | os.PathLike[str] | None = None,
    timeout: float = _TIMEOUT_S,
) -> Resolved:
    """Return a verified local copy of one file of the sample of ``shot``.

    Parameters
    ----------
    shot : int
        Registered sample shot [-].
    path : str
        File path relative to the sample directory, e.g. ``"omas.json.gz"`` or
        ``"source/pipeline-until-efit.json.gz"`` [path].
    download : bool, optional
        Allow step 3 (download). ``False``, like ``$VAFT_OFFLINE``, turns a
        cache miss into :class:`ReferenceUnavailableError` [-].
    cache : path-like or None, optional
        Explicit ``references/samples`` directory; default: the shared cache
        root (:func:`vaft.data.storage.namespace_path`) [path].
    timeout : float, optional
        Network timeout per request [s].

    Raises
    ------
    ReferenceUnavailableError
        Not local and not downloadable (offline, not yet published, unlisted).
    ReferenceIntegrityError
        Local or downloaded bytes differ from the registered SHA-256 or size.
    """
    expected = _expected(int(shot), path)
    found = _checkout(expected)
    if found is not None:
        return Resolved(found, "checkout", expected.shot, expected.path, expected.reference_id, expected.sha256)
    found = _cache(expected, cache)
    if found is not None:
        return Resolved(found, "cache", expected.shot, expected.path, expected.reference_id, expected.sha256)
    hint = _FETCH_HINT.format(shot=expected.shot)
    if expected.asset is None:
        raise _unavailable(
            expected,
            "it is not in this checkout or installation and is not a Release asset. "
            "Clone the VAFT GitHub repository to access it.",
            "not_released",
        )
    if expected.status != "published":
        raise _unavailable(
            expected,
            f"its Release asset {expected.asset} is {expected.status or 'not recorded'}, "
            "not published yet. Clone the VAFT GitHub repository to access it.",
            "unpublished",
        )
    if expected.url is None:
        raise _unavailable(
            expected,
            "the Release lock records it as published but names no repository or release tag.",
            "unpublished",
        )
    if offline() or not download:
        why = f"{OFFLINE_ENV} is set" if offline() else "downloading was disabled"
        raise _unavailable(
            expected,
            f"it is not in the cache and {why}. Run `{hint}` on a machine with network "
            f"access (cache: {_namespace_dir(cache)}).",
            "offline",
        )
    found = _download(expected, cache, timeout)
    return Resolved(found, "download", expected.shot, expected.path, expected.reference_id, expected.sha256)


def _namespace_dir(cache: str | os.PathLike[str] | None) -> Path:
    from vaft.data import storage

    return storage.namespace_path(NAMESPACE, cache)


# -- bulk operations (CLI) -------------------------------------------------
def _shots(shots: Iterable[int] | None) -> list[int]:
    return sorted({int(s) for s in shots}) if shots else list(_resources().available_samples())


def fetch(
    shots: Iterable[int] | None = None,
    *,
    cache: str | os.PathLike[str] | None = None,
    timeout: float = _TIMEOUT_S,
) -> list[Resolved | ReferenceUnavailableError]:
    """Make every released file of ``shots`` (default: all samples) local.

    Files already verified in the checkout or the cache are not downloaded.
    Unpublished assets come back as :class:`ReferenceUnavailableError` items
    rather than stopping the run; an integrity error always raises.
    """
    results: list[Resolved | ReferenceUnavailableError] = []
    for shot in _shots(shots):
        for item in expected_files(shot):
            if item.asset is None:
                continue
            try:
                results.append(resolve(shot, item.path, cache=cache, timeout=timeout))
            except ReferenceIntegrityError:
                raise
            except ReferenceUnavailableError as exc:
                results.append(exc)
    return results


@dataclass(frozen=True)
class Location:
    """Where one registered file is, without downloading anything."""

    shot: int
    path: str
    reference_id: str
    source: str  # "checkout", "cache" or "missing"
    local_path: Path | None
    status: str | None
    problem: str | None = None


def where(shot: int, *, cache: str | os.PathLike[str] | None = None, verify_hash: bool = True) -> list[Location]:
    """Locate every registered file of ``shot`` without network access."""
    from vaft.data import storage

    found = []
    for item in expected_files(shot):
        local = _resources().data_path(f"samples/{item.shot}/{item.path}")
        source, location, problem = "missing", None, None
        candidates = [("checkout", local)]
        if item.asset:
            entry = storage.entry_path(NAMESPACE, item.asset, cache)
            if entry is not None:
                candidates.append(("cache", entry / PurePosixPath(item.path).name))
        for name, candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                if verify_hash:
                    _check(candidate, item, name)
            except ReferenceIntegrityError as exc:
                problem = f"{problem} {exc}".strip() if problem else str(exc)
                continue
            source, location = name, candidate
            break
        found.append(Location(item.shot, item.path, item.reference_id, source, location, item.status, problem))
    return found


def verify(shots: Iterable[int] | None = None, *, cache: str | os.PathLike[str] | None = None) -> list[Location]:
    """Re-hash every local copy (checkout and cache) of ``shots``' registered files."""
    report = []
    for shot in _shots(shots):
        report.extend(where(shot, cache=cache, verify_hash=True))
    return report
