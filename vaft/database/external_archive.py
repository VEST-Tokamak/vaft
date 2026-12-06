"""Generic archive of externally recorded diagnostics under FileDB ``legacy/``.

Some diagnostics never pass through the DAQ: an oscilloscope export, a
digitizer run on its own PC, a file a collaborator sends. They reach VAFT on
the corrective path as per-shot files, and each needs the same four things:

1. **archive** -- copy the file byte for byte into ``legacy/{tree}/{shot}/``,
   verified by sha256, with what it is and where it came from recorded in that
   shot's ``provenance.json``; a changed file replaces the archived one and the
   earlier bytes are kept under ``superseded/``;
2. **look up** -- which shots are archived, and what each holds;
3. **convert** -- optionally turn an archived file into a better container
   (lossless, verified before anything is removed), resumably, under a lock,
   with every outcome in a JSON-lines log;
4. **update** -- optionally apply the archive to each shot's existing stage
   product, and replicate only the IDS it touched.

This module implements those once. A diagnostic is an :class:`ExternalArchive`
specification -- its tree, the filename patterns it accepts, an optional
converter and an optional updater -- registered with
:func:`register_external_archive`. The VEST registrations live in
:mod:`vaft.machine_mapping.external_archives`; the ``vaft external-archive``
command, and the older ``barometry-pig`` and ``sxr-pack`` commands, only parse
arguments and call into here.

Provenance files are JSON objects, written atomically (temporary file, fsync,
rename). Keys other than the ones a call sets are preserved, so a provenance
file written by another tool (e.g. the consolidation workflow) keeps its
content.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import IO, Any, Callable, Iterable, Iterator, Mapping, Sequence

from vaft.database.filedb import FileDB

if os.name == "nt":  # pragma: no cover - exercised on Windows CI only
    import msvcrt
else:
    import fcntl

PROVENANCE_NAME = "provenance.json"
SUPERSEDED_DIR = "superseded"
#: Filenames never archived: exFAT AppleDouble sidecars and desktop junk.
_IGNORED_PREFIXES = ("._",)
_IGNORED_NAMES = frozenset({".DS_Store", "Thumbs.db"})


class ExternalArchiveError(RuntimeError):
    """An external-archive request that cannot be carried out as asked."""


class ArchiveLockedError(ExternalArchiveError):
    """Another process holds the archive tree's lock."""


# ---------------------------------------------------------------- specification


@dataclass(frozen=True)
class ArchiveFormat:
    """One file format an archive accepts, recognised by its filename.

    ``pattern`` must match the whole filename and name the shot in a
    ``(?P<shot>...)`` group. ``inspect``, when given, reads the file, raises
    ``ValueError`` if it is not the format its name claims, and returns the
    top-level provenance fields the file itself determines (e.g. a recorder's
    full-scale level); ``derived_keys`` names every field it can return, so
    that replacing the file drops values that described the earlier bytes.
    ``note`` is recorded once (``setdefault``) for a shot archived in this
    format.
    """

    name: str
    pattern: re.Pattern[str]
    inspect: Callable[[Path], Mapping[str, Any]] | None = None
    derived_keys: tuple[str, ...] = ()
    note: str | None = None
    glob: str = "*"

    def shot(self, name: str) -> int | None:
        match = self.pattern.match(name)
        return int(match.group("shot")) if match else None


@dataclass(frozen=True)
class ConversionResult:
    """What a converter reports for one source file it converted."""

    source_sha256: str
    source_size: int
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArchiveConverter:
    """A lossless conversion of archived files into another container.

    ``convert(source, target)`` writes ``target`` and returns a
    :class:`ConversionResult`; it must leave nothing behind if it fails.
    ``verify(target, expected_sha256)`` proves an existing ``target`` against
    its source digest (raising if it does not reproduce it) and returns that
    digest. ``target_for`` names the container of a source. Each conversion
    is recorded under ``provenance.json[provenance_key][source name]`` with
    ``container``, ``source_size``, ``source_sha256``, ``converted_at`` and
    ``entry_fields``.
    """

    source_pattern: re.Pattern[str]
    target_for: Callable[[Path], Path]
    convert: Callable[[Path, Path], ConversionResult]
    verify: Callable[[Path, str], str]
    provenance_key: str = "containers"
    entry_fields: Mapping[str, Any] = field(default_factory=dict)
    timestamp_key: str = "converted_at"
    lock_name: str = ".external_archive_convert.lock"
    log_name: str = "_external_archive_convert_log.jsonl"


@dataclass(frozen=True)
class ExternalArchive:
    """An externally recorded diagnostic archived under ``legacy/{tree}/{shot}/``.

    ``updater`` is a ``"module:function"`` reference to
    ``function(filedb, shot, *, dry_run) -> result`` (a mapping or an object
    with ``to_dict()``) that applies the archive to the shot's existing stage
    product; ``update_errors`` are the exceptions that mean "this shot was
    refused" rather than a bug. ``replicate`` is ``(stage, ids)``: after a
    successful update, only those IDS of that stage are rewritten remotely.
    """

    name: str
    tree: str
    description: str
    formats: tuple[ArchiveFormat, ...] = ()
    converter: ArchiveConverter | None = None
    updater: str | None = None
    update_errors: tuple[type[BaseException], ...] = ()
    replicate: tuple[str, tuple[str, ...]] | None = None

    def classify(self, path: Path) -> tuple[int, ArchiveFormat] | None:
        """``(shot, format)`` for a filename this archive accepts, else ``None``."""
        for file_format in self.formats:
            shot = file_format.shot(path.name)
            if shot is not None:
                return shot, file_format
        return None

    def format(self, name: str) -> ArchiveFormat:
        for file_format in self.formats:
            if file_format.name == name:
                return file_format
        raise KeyError(f"{self.name} has no format {name!r}")


_REGISTRY: dict[str, ExternalArchive] = {}
_DEFAULTS_LOADED = False
#: Modules whose import registers the machine's archives.
DEFAULT_REGISTRATIONS = ("vaft.machine_mapping.external_archives",)


def register_external_archive(archive: ExternalArchive, *, replace: bool = False) -> ExternalArchive:
    """Register ``archive`` under its name; refuse a second, different one."""
    existing = _REGISTRY.get(archive.name)
    if existing is not None and existing != archive and not replace:
        raise ExternalArchiveError(f"an external archive named {archive.name!r} is already registered")
    _REGISTRY[archive.name] = archive
    return archive


def _load_defaults() -> None:
    global _DEFAULTS_LOADED
    if not _DEFAULTS_LOADED:
        for module in DEFAULT_REGISTRATIONS:
            importlib.import_module(module)
        # Only once every import succeeded: a failure must surface again, not
        # leave an empty registry that hides its cause.
        _DEFAULTS_LOADED = True


def external_archives() -> dict[str, ExternalArchive]:
    """Every registered archive, by name (the machine's defaults included)."""
    _load_defaults()
    return dict(sorted(_REGISTRY.items()))


def external_archive(name: str | ExternalArchive) -> ExternalArchive:
    """The registered archive ``name`` (an :class:`ExternalArchive` passes through)."""
    if isinstance(name, ExternalArchive):
        return name
    _load_defaults()
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"no external archive {name!r}; registered: {known}") from None


# ---------------------------------------------------------------- primitives


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | os.PathLike[str], *, block_size: int = 1 << 22) -> str:
    """Hex sha256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def fsync_path(path: str | os.PathLike[str]) -> None:
    """Force a file (or directory) to stable storage before anything depends on it.

    The digitizer container module's implementation (``F_FULLFSYNC`` on macOS,
    read-write descriptors on Windows, directories skipped there): a source is
    unlinked only after its digest record is durable.
    """
    from vaft.database.digitizer_hdf5 import fsync_path as _fsync

    _fsync(path)


def verified_copy(source: Path, destination: Path, expected_sha256: str, *, keep: Path | None = None) -> None:
    """Copy ``source`` to ``destination`` through a checked temporary.

    With ``keep``, the existing ``destination`` is moved there only once the
    new copy is verified, so a failed copy leaves the archived file in place.
    """
    temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    try:
        shutil.copy2(source, temporary)
        if sha256_file(temporary) != expected_sha256:
            raise OSError(f"copy of {source} does not match its sha256")
        if keep is not None:
            keep.parent.mkdir(parents=True, exist_ok=True)
            os.replace(destination, keep)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def read_provenance(directory: Path) -> dict[str, Any]:
    """A shot directory's ``provenance.json`` (``{}`` when absent).

    Raises ``ValueError`` when the file holds something other than a JSON
    object, so that it is never silently rewritten.
    """
    path = Path(directory) / PROVENANCE_NAME
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not hold a JSON object; not rewriting it")
    return payload


def update_provenance(directory: Path, mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Apply ``mutate`` to a shot's provenance and write it back atomically."""
    directory = Path(directory)
    payload = read_provenance(directory)
    mutate(payload)
    path = directory / PROVENANCE_NAME
    temporary = path.with_name(f".{PROVENANCE_NAME}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fsync_path(temporary)
    os.replace(temporary, path)
    fsync_path(directory)
    return payload


def _lock_nonblocking(handle: IO[str]) -> None:
    handle.seek(0)
    if os.name == "nt":  # pragma: no cover - Windows only
        # msvcrt locks bytes from the current position; an empty file cannot be locked.
        if not handle.read(1):
            handle.seek(0)
            handle.write("\0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(handle: IO[str]) -> None:
    if os.name == "nt":  # pragma: no cover - Windows only
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_lock(root: Path, name: str) -> Iterator[None]:
    """Hold ``root/name`` exclusively; raise :class:`ArchiveLockedError` if taken."""
    path = Path(root) / name
    with path.open("a+", encoding="utf-8") as handle:
        try:
            _lock_nonblocking(handle)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise ArchiveLockedError(f"Another run holds {path}") from error
        try:
            yield
        finally:
            _unlock(handle)


# ---------------------------------------------------------------- archive


def archive_root(filedb: FileDB, archive: str | ExternalArchive) -> Path:
    """``legacy/{tree}`` of ``archive`` in ``filedb``."""
    return Path(filedb.root) / "legacy" / external_archive(archive).tree


def _ignored(path: Path) -> bool:
    return path.name.startswith(_IGNORED_PREFIXES) or path.name in _IGNORED_NAMES


@dataclass(frozen=True)
class ArchiveCandidate:
    path: Path
    shot: int
    format: ArchiveFormat


def discover(archive: str | ExternalArchive, sources: Iterable[Path]) -> list[ArchiveCandidate]:
    """Files among ``sources`` (files, or directories searched recursively) the archive accepts."""
    spec = external_archive(archive)
    globs = sorted({file_format.glob for file_format in spec.formats}) or ["*"]
    found: list[ArchiveCandidate] = []
    for source in sources:
        source = Path(source)
        if source.is_file():
            paths = [source]
        else:
            paths = sorted({p for pattern in globs for p in source.rglob(pattern) if p.is_file()})
        for path in paths:
            if _ignored(path):
                continue
            kind = spec.classify(path)
            if kind is not None:
                found.append(ArchiveCandidate(path, *kind))
    return found


def archive_file(
    filedb: FileDB,
    archive: str | ExternalArchive,
    path: Path,
    shot: int,
    file_format: str | ArchiveFormat,
    *,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Archive one file into ``legacy/{tree}/{shot}/``; return its record.

    ``provenance`` adds top-level fields that the file does not carry itself
    (e.g. a level from a separate summary table); fields the format's
    ``inspect`` derives from the file take precedence. ``action`` in the
    record is ``archived``, ``replaced`` (earlier bytes kept under
    ``superseded/``) or ``unchanged`` (nothing copied).
    """
    spec = external_archive(archive)
    fmt = spec.format(file_format) if isinstance(file_format, str) else file_format
    path = Path(path)
    derived = dict(fmt.inspect(path)) if fmt.inspect is not None else {}
    supplied = {**dict(provenance or {}), **derived}

    directory = filedb.legacy(spec.tree, shot)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / path.name
    sha256 = sha256_file(path)
    action = "unchanged"
    if destination.exists():
        previous = sha256_file(destination)
        if previous != sha256:
            kept = directory / SUPERSEDED_DIR / f"{destination.stem}.sha-{previous[:8]}{destination.suffix}"
            verified_copy(path, destination, sha256, keep=kept)
            action = "replaced"
    else:
        verified_copy(path, destination, sha256)
        action = "archived"

    def mutate(payload: dict[str, Any]) -> None:
        payload.setdefault("shot", shot)
        payload.setdefault("diagnostic", spec.name)
        files = payload.setdefault("files", {})
        entry = files.get(path.name, {})
        if action != "unchanged" or not entry:
            files[path.name] = {
                "sha256": sha256,
                "size": path.stat().st_size,
                "format": fmt.name,
                "origin": str(path.resolve()),
                "archived_at": _now(),
            }
        if action == "replaced":
            # Values the earlier bytes determined do not describe the new ones.
            for key in fmt.derived_keys:
                if key not in supplied:
                    payload.pop(key, None)
        payload.update(supplied)
        if fmt.note:
            payload.setdefault("note", fmt.note)

    update_provenance(directory, mutate)
    return {"shot": shot, "file": path.name, "format": fmt.name, "action": action, "sha256": sha256}


def archive_files(
    filedb: FileDB,
    archive: str | ExternalArchive,
    sources: Iterable[Path],
    *,
    provenance: Callable[[ArchiveCandidate], Mapping[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """Archive every accepted file among ``sources``; one record per file.

    A file that fails (wrong format, copy mismatch) yields
    ``{"action": "failed", "error": ...}`` and the batch carries on.
    """
    spec = external_archive(archive)
    records = []
    for candidate in discover(spec, sources):
        try:
            extra = provenance(candidate) if provenance is not None else None
            record = archive_file(filedb, spec, candidate.path, candidate.shot, candidate.format, provenance=extra)
        except (OSError, ValueError) as error:
            record = {"shot": candidate.shot, "file": candidate.path.name, "action": "failed", "error": str(error)}
        records.append(record)
    return records


# ---------------------------------------------------------------- lookup


def _shot_directories(root: Path, first: int | None = None, last: int | None = None) -> list[Path]:
    if not root.is_dir():
        return []
    directories = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        shot = int(entry.name)
        if (first is not None and shot < first) or (last is not None and shot > last):
            continue
        directories.append(entry)
    return directories


def archived_shots(
    filedb: FileDB | Path,
    archive: str | ExternalArchive,
    *,
    first: int | None = None,
    last: int | None = None,
) -> list[int]:
    """Shots with a directory in the archive tree (``filedb`` may be the tree itself)."""
    root = Path(filedb) if isinstance(filedb, (str, os.PathLike)) else archive_root(filedb, archive)
    return [int(directory.name) for directory in _shot_directories(root, first, last)]


def archive_status(filedb: FileDB, archive: str | ExternalArchive, shot: int) -> dict[str, Any]:
    """What the archive holds for one shot: its files, their formats, and provenance."""
    spec = external_archive(archive)
    directory = filedb.legacy(spec.tree, shot)
    status: dict[str, Any] = {"archive": spec.name, "shot": int(shot), "directory": str(directory),
                              "archived": directory.is_dir()}
    if not directory.is_dir():
        return status
    files = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name == PROVENANCE_NAME or _ignored(path) or path.name.startswith("."):
            continue
        kind = spec.classify(path)
        files.append({"file": path.name, "size": path.stat().st_size,
                      "format": kind[1].name if kind else None})
    status["files"] = files
    try:
        status["provenance"] = read_provenance(directory)
    except ValueError as error:
        status["provenance_error"] = str(error)
    return status


# ---------------------------------------------------------------- convert


def convert_shot(
    shot_dir: Path,
    archive: str | ExternalArchive,
    *,
    delete_source: bool = False,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Convert every source file of one shot directory; one outcome per file.

    Each outcome names the source under ``csv`` and carries ``status``
    (``packed``, ``verified_existing``, ``would_pack``, ``would_verify`` or
    ``failed``), ``csv_size``, ``h5_size`` and ``sha256``: the keys of the
    soft X-ray pack log this generalises, kept so existing logs stay readable.

    A source whose container already exists is verified against it, never
    converted again. With ``delete_source``, a source is removed only after
    its container is verified and its digest is in ``provenance.json``.
    Safe to run in a worker process (``archive`` must then be registered by
    name in that process, as the defaults are).
    """
    spec = external_archive(archive)
    converter = spec.converter
    if converter is None:
        raise ExternalArchiveError(f"{spec.name} has no converter")
    shot_dir = Path(shot_dir)
    shot = int(shot_dir.name)
    outcomes: list[dict[str, Any]] = []
    entries: dict[str, dict[str, Any]] = {}
    key = converter.provenance_key

    def record_entries(batch: dict[str, dict[str, Any]]) -> None:
        update_provenance(shot_dir, lambda payload: payload.setdefault(key, {}).update(batch))

    for source in sorted(shot_dir.iterdir()):
        match = converter.source_pattern.match(source.name)
        if match is None or int(match["shot"]) != shot:
            continue
        target = converter.target_for(source)
        record: dict[str, Any] = {"shot": shot, "csv": source.name}
        try:
            if dry_run:
                record["status"] = "would_verify" if target.exists() else "would_pack"
                outcomes.append(record)
                continue
            if target.exists():
                # An earlier run converted it (and may have died before deleting
                # the source): prove the container against this source, never redo it.
                digest = converter.verify(target, sha256_file(source))
                record["status"] = "verified_existing"
                size = source.stat().st_size
            else:
                result = converter.convert(source, target)
                digest, size = result.source_sha256, result.source_size
                record.update({**dict(result.details), "status": "packed"})
            record.update(csv_size=size, h5_size=target.stat().st_size, sha256=digest)
            entries[source.name] = {
                "container": target.name,
                "source_size": size,
                "source_sha256": digest,
                **dict(converter.entry_fields),
                converter.timestamp_key: datetime.now(timezone.utc).isoformat(),
            }
            if delete_source:
                # Provenance first: once the source is gone its sha256 must
                # already be on disk somewhere other than inside the container.
                record_entries({source.name: entries.pop(source.name)})
                source.unlink()
                fsync_path(shot_dir)
                record["csv_deleted"] = True
        except Exception as exc:  # noqa: BLE001 -- one bad record must not stop the archive
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        outcomes.append(record)
    if entries and not dry_run:
        try:
            record_entries(entries)
        except Exception as exc:  # noqa: BLE001
            # The containers are in place and verified; only their digest record
            # is missing. No source was deleted on this path, so a rerun
            # re-verifies and records them.
            outcomes.append({"shot": shot, "csv": PROVENANCE_NAME, "status": "failed",
                             "error": f"{type(exc).__name__}: {exc}"})
    return outcomes


@dataclass
class ConversionReport:
    shots: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    source_bytes: int = 0
    container_bytes: int = 0
    outcomes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return self.counts.get("failed", 0)


def _convert_by_name(shot_dir: Path, name: str, delete_source: bool, dry_run: bool) -> list[dict[str, Any]]:
    return convert_shot(shot_dir, name, delete_source=delete_source, dry_run=dry_run)


def convert_tree(
    root: Path,
    archive: str | ExternalArchive,
    *,
    first: int | None = None,
    last: int | None = None,
    jobs: int = 1,
    delete_source: bool = False,
    dry_run: bool = False,
    log_path: Path | None = None,
    lock_name: str | None = None,
    on_outcome: Callable[[dict[str, Any]], None] | None = None,
) -> ConversionReport:
    """Convert every shot directory of an archive tree, restartably.

    Holds the tree's lock and appends each outcome to ``log_path`` (default
    ``{root}/{converter.log_name}``). A dry run takes no lock and writes no
    log, so it leaves the tree exactly as it found it. With ``jobs > 1`` one
    worker process handles one shot; a parallel run requires ``archive`` to be
    a registered name.
    """
    spec = external_archive(archive)
    if spec.converter is None:
        raise ExternalArchiveError(f"{spec.name} has no converter")
    root = Path(root)
    if not root.is_dir():
        raise ExternalArchiveError(f"{root} is not a directory")
    shot_dirs = _shot_directories(root, first, last)
    report = ConversionReport(shots=len(shot_dirs))

    with ExitStack() as stack:
        log = None
        if not dry_run:
            stack.enter_context(exclusive_lock(root, lock_name or spec.converter.lock_name))
            log = stack.enter_context((log_path or root / spec.converter.log_name).open("a", encoding="utf-8"))

        def consume(outcomes: Sequence[dict[str, Any]]) -> None:
            for record in outcomes:
                report.counts[record["status"]] = report.counts.get(record["status"], 0) + 1
                report.source_bytes += record.get("csv_size", 0)
                report.container_bytes += record.get("h5_size", 0)
                report.outcomes.append(record)
                if log is not None:
                    log.write(json.dumps(record) + "\n")
                if on_outcome is not None:
                    on_outcome(record)
            if log is not None:
                log.flush()

        if jobs <= 1:
            for shot_dir in shot_dirs:
                consume(convert_shot(shot_dir, spec, delete_source=delete_source, dry_run=dry_run))
        else:
            if external_archive(spec.name) is not spec:
                raise ExternalArchiveError("a parallel conversion needs a registered archive")
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(_convert_by_name, d, spec.name, delete_source, dry_run) for d in shot_dirs]
                for shot_dir, future in zip(shot_dirs, futures):
                    try:
                        outcomes = future.result()
                    except Exception as exc:  # noqa: BLE001 -- e.g. a worker killed for memory
                        outcomes = [{"shot": int(shot_dir.name), "csv": "*", "status": "failed",
                                     "error": f"{type(exc).__name__}: {exc}"}]
                    consume(outcomes)
    return report


# ---------------------------------------------------------------- update


def _resolve(reference: str) -> Callable[..., Any]:
    module, _, name = reference.partition(":")
    if not module or not name:
        raise ExternalArchiveError(f"updater {reference!r} is not 'module:function'")
    return getattr(importlib.import_module(module), name)


def update_shot(
    filedb: FileDB,
    archive: str | ExternalArchive,
    shot: int,
    *,
    dry_run: bool = False,
    replicate: bool = False,
) -> dict[str, Any]:
    """Apply the archive to one shot's existing product; optionally replicate.

    Returns the updater's result as a dict. A refusal (one of the archive's
    ``update_errors``) is returned as ``{"shot", "status": "failed",
    "reason"}``; a replication attempt is reported under ``replication``.
    :func:`update_failed` says whether either went wrong.
    """
    spec = external_archive(archive)
    if spec.updater is None:
        raise ExternalArchiveError(f"{spec.name} has no updater")
    updater = _resolve(spec.updater)
    try:
        outcome = updater(filedb, shot, dry_run=dry_run)
    except spec.update_errors as error:
        return {"shot": shot, "status": "failed", "reason": str(error)}
    result = dict(outcome.to_dict() if hasattr(outcome, "to_dict") else outcome)
    if replicate and not dry_run and result.get("status") in ("success", "unchanged"):
        if spec.replicate is None:
            raise ExternalArchiveError(f"{spec.name} declares no replication target")
        from vaft.database.replication import replicate_stage

        stage, ids = spec.replicate
        try:
            record = replicate_stage(stage, shot, filedb=filedb, ids=ids)
        except Exception as error:  # noqa: BLE001 -- report per shot, carry on with the batch
            result["replication"] = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
        else:
            result["replication"] = {"state": record.state, "ids": list(record.ids), "remote": record.remote_uri}
    return result


def update_failed(result: Mapping[str, Any]) -> bool:
    """Whether an :func:`update_shot` result is a refusal or a failed replication."""
    replication = result.get("replication") or {}
    return result.get("status") == "failed" or replication.get("state") == "failed"


def update_shots(
    filedb: FileDB,
    archive: str | ExternalArchive,
    shots: Iterable[int] | None = None,
    *,
    dry_run: bool = False,
    replicate: bool = False,
) -> Iterator[dict[str, Any]]:
    """:func:`update_shot` for ``shots`` (default: every archived shot), lazily."""
    spec = external_archive(archive)
    if spec.updater is None:
        raise ExternalArchiveError(f"{spec.name} has no updater")
    if replicate and not dry_run and spec.replicate is None:
        raise ExternalArchiveError(f"{spec.name} declares no replication target")
    for shot in (list(shots) if shots else archived_shots(filedb, spec)):
        yield update_shot(filedb, spec, shot, dry_run=dry_run, replicate=replicate)


__all__ = [
    "ArchiveCandidate",
    "ArchiveConverter",
    "ArchiveFormat",
    "ArchiveLockedError",
    "ConversionReport",
    "ConversionResult",
    "ExternalArchive",
    "ExternalArchiveError",
    "PROVENANCE_NAME",
    "SUPERSEDED_DIR",
    "archive_file",
    "archive_files",
    "archive_root",
    "archive_status",
    "archived_shots",
    "convert_shot",
    "convert_tree",
    "discover",
    "exclusive_lock",
    "external_archive",
    "external_archives",
    "fsync_path",
    "read_provenance",
    "register_external_archive",
    "sha256_file",
    "update_provenance",
    "update_shot",
    "update_failed",
    "update_shots",
    "verified_copy",
]
