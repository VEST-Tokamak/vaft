"""OMAS ODS access backed by IMAS HDF5 images stored in HSDS."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import hashlib
import json
import logging
from pathlib import Path
import time as wall_time
from datetime import datetime, timezone
from typing import Callable, Iterable, Literal, Optional, Union

import omas
import numpy as np
import h5pyd

from ..compat import reopenable_temporary_file, temporary_directory
from ..imas.omas_imas import load_omas_imas, save_omas_imas
from . import _occurrence_map
from .transport import run_hsget, run_hsload, verify_uploaded_image
from .h5image import is_derived_filename, publish_image
from .sources import resolve as resolve_source
from .staging import external_h5_links, requested_ids_from_paths, stage_imas_shot
from .utils import (
    _quiet_http_loggers,
    _require_h5pyd,
    ensure_imas_hdf5_userblock,
    exist_shot,
    ensure_shot_folder,
    is_connect,
    require_source_exists,
)

__all__ = [
    "MASTER_FILENAME",
    "exist_ts_file",
    "load",
    "load_ods",
    "save_ods",
    "upload_order",
]


_DERIVED_CACHE_SCHEMA = 1


def _text(value) -> str | None:
    if value is None:
        return None
    return (
        value.decode("utf-8", errors="replace")
        if isinstance(value, bytes)
        else str(value)
    )


def _source_revision(
    directory: str, shot: int
) -> tuple[str, dict[str, dict[str, str | None]]]:
    """Fingerprint canonical IMAS image revisions without reading their payloads."""
    _require_h5pyd()
    domains: dict[str, dict[str, str | None]] = {}
    names = sorted(
        name
        for name in h5pyd.Folder(f"/{directory}/{shot}/", mode="r")
        if name.endswith(".h5") and not is_derived_filename(name)
    )
    for name in names:
        with h5pyd.File(f"hdf5://{directory}/{shot}/{name}", "r") as domain:
            domains[name] = {
                "last_modified": _text(getattr(domain, "modified", None)),
                "backend_version": _text(domain.attrs.get("HDF5_BACKEND_VERSION")),
            }
    if any(record["last_modified"] is None for record in domains.values()):
        raise RuntimeError(
            "HSDS does not expose domain revision metadata; refusing to publish a stale-prone derived cache"
        )
    payload = json.dumps(domains, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), domains


def _manifest_bytes(manifest: dict) -> np.ndarray:
    return np.frombuffer(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(),
        dtype=np.uint8,
    )


def _read_derived_manifest(domain) -> dict | None:
    try:
        raw = np.asarray(domain["manifest"][:], dtype=np.uint8).tobytes()
        manifest = json.loads(raw.decode("utf-8"))
        return manifest if isinstance(manifest, dict) else None
    except Exception:
        return None


def _load_derived_omas_cache(
    directory: str, shot: int, consistency_check: bool
) -> omas.ODS | None:
    """Return a verified full-shot ODS cache, or ``None`` when stale/missing."""
    try:
        revision, _ = _source_revision(directory, shot)
        with h5pyd.File(f"hdf5://{directory}/{shot}.omas.h5", "r") as domain:
            manifest = _read_derived_manifest(domain)
            if manifest is None or manifest.get("source_revision") != revision:
                return None
            payload = np.asarray(domain["h5image"][:], dtype=np.uint8)
            expected = manifest.get("checksum")
            if expected != hashlib.sha256(payload.tobytes()).hexdigest():
                return None
        # `ODS.load` opens the path itself, which a still-open
        # NamedTemporaryFile forbids on Windows. Without this the load raises
        # PermissionError, the blanket `except Exception` below swallows it,
        # and the cache silently never hits.
        with reopenable_temporary_file(
            prefix="vaft-derived-omas-", suffix=".h5"
        ) as staging:
            staging.write_bytes(payload.tobytes())
            result = omas.ODS(consistency_check=consistency_check)
            result.load(str(staging), consistency_check=consistency_check)
            return result
    except Exception:
        return None


def _publish_derived_omas_cache(
    ods: omas.ODS,
    directory: str,
    shot: int,
    imas_version: str | None,
    *,
    settle_seconds: float = 0.0,
) -> str:
    """Publish a verified compressed full-ODS materialized view beside a shot."""
    _require_h5pyd()
    from ..version import __version__

    # hsload can return after the domain is readable but before HSDS has
    # finalized the domain's ``lastModified`` value.  Capture a revision only
    # after a short post-upload settling interval; otherwise a newly written
    # derived view can be incorrectly rejected as stale on its first read.
    if settle_seconds:
        wall_time.sleep(settle_seconds)
    revision, source_domains = _source_revision(directory, shot)
    # `ODS.save` opens the path itself; see the note in the reader above.
    with reopenable_temporary_file(
        prefix="vaft-derived-omas-", suffix=".h5"
    ) as staging:
        ods.save(str(staging))
        payload = np.frombuffer(staging.read_bytes(), dtype=np.uint8)
    manifest = {
        "schema_version": _DERIVED_CACHE_SCHEMA,
        "source_revision": revision,
        "source_domains": source_domains,
        "imas_version": imas_version,
        "omas_version": getattr(omas, "__version__", None),
        "vaft_version": __version__,
        "checksum": hashlib.sha256(payload.tobytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    uri = f"hdf5://{directory}/{shot}.omas.h5"
    with h5pyd.File(uri, "w") as domain:
        chunk = max(1, min(int(payload.size), 1024 * 1024))
        image = domain.create_dataset(
            "h5image",
            shape=payload.shape,
            dtype=np.uint8,
            chunks=(chunk,),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        image[:] = payload
        manifest_dataset = domain.create_dataset(
            "manifest", shape=_manifest_bytes(manifest).shape, dtype=np.uint8
        )
        manifest_dataset[:] = _manifest_bytes(manifest)
    return uri


def _download_remote_image(remote_uri: str, out_path: Path) -> Path:
    """Download one HSDS HDF5 image to a local file via hsget."""
    run_hsget(remote_uri, out_path)
    ensure_imas_hdf5_userblock(out_path, out_path.parent)
    return out_path


def _download_remote_shot(directory: str, shot: int, shot_dir: Path) -> list[Path]:
    """Download every IMAS HDF5 image stored for one shot."""

    try:
        entries = list(h5pyd.Folder(f"/{directory}/{shot}/", mode="r"))
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not open HSDS folder /{directory}/{shot}/"
        ) from exc

    h5_files = sorted(
        entry
        for entry in entries
        if entry.endswith(".h5") and not is_derived_filename(entry)
    )
    if not h5_files:
        raise FileNotFoundError(f"No HDF5 images found in /{directory}/{shot}/")

    downloaded = []
    for filename in h5_files:
        remote_uri = f"hdf5://{directory}/{shot}/{filename}"
        local_path = shot_dir / filename
        print(f"[INFO] Downloading {remote_uri} -> {local_path}")
        downloaded.append(_download_remote_image(remote_uri, local_path))
    return downloaded


def _upload_local_image(local_path: Path, remote_uri: str) -> str:
    """Upload one local HDF5 image file to HSDS."""
    run_hsload(local_path, remote_uri)
    verify_uploaded_image(local_path, remote_uri)
    return remote_uri


#: The shot's master carries external links to every IDS file beside it, and
#: readers resolve a shot's contents from those links rather than from the
#: folder listing. Replacing it is therefore the commit point of a write: until
#: it lands, the shot still reads as whatever was there before.
MASTER_FILENAME = "master.h5"


def upload_order(filenames: Iterable[str]) -> list[str]:
    """Order a shot's files so the master is uploaded last.

    Uploading is file-by-file and cannot be made atomic, so the order decides
    what a crash leaves behind. Every payload file goes up while the remote
    master still describes the previous state, and the master is replaced only
    once its payload is in place.

    This used to be plain alphabetical order, which put ``master.h5`` ahead of
    part of the payload for four of the seven replicating stages -- including
    ``diagnostics``, the routine baseline. The three that were safe were safe
    only because their IDS names happen to sort before the string ``master``,
    which is not a property anyone chose.
    """
    names = sorted(filenames)
    payload = [name for name in names if Path(name).name != MASTER_FILENAME]
    master = [name for name in names if Path(name).name == MASTER_FILENAME]
    return payload + master


def _merge_current_master(
    source: str, shot: int, then: Optional[Callable[[Path], None]] = None
) -> Callable[[Path], None]:
    """A finalizer that folds the master stored *now* into the one about to replace it.

    Read immediately before the replacement, after this write's payload is
    remote, so a link another writer added meanwhile is kept rather than
    overwritten. ``then`` -- the caller's own finalizer, replication's merge of
    the master it captured before its first attempt -- runs afterwards.
    """
    import tempfile

    def finalize(local_master: Path) -> None:
        from .replication import (
            ReplicationError,
            _fetch_remote_master,
            _remote_canonical_files,
            _require_remote_entries,
        )
        from .staging import merge_master_links

        with tempfile.TemporaryDirectory(prefix="vaft-master-current-") as workdir:
            current = _fetch_remote_master(source, shot, Path(workdir) / "master.current.h5")
            if current is not None:
                present = _remote_canonical_files(_require_remote_entries(source, shot))
                if not present:
                    raise ReplicationError(
                        f"/{source}/{shot}/ lists no IDS files right after this write's "
                        "payload was uploaded; refusing to merge against an empty listing, "
                        "which would drop every link the stored master carries."
                    )
                merge_master_links(local_master, current, present_files=present)
        if then is not None:
            then(local_master)

    return finalize


def _publish_staged_shot(
    shot_dir: Path,
    source: str,
    shot: int,
    finalize_master: Optional[Callable[[Path], None]] = None,
) -> list[str]:
    """Upload a staged shot under its master lock, merging the stored master."""
    from ._master_lock import shot_master_lock

    with shot_master_lock(source, shot):
        # A new shot's folder is created here, not provisioned in advance.
        ensure_shot_folder(source, shot)
        return _upload_local_shot(
            shot_dir=shot_dir,
            directory=source,
            shot=shot,
            finalize_master=_merge_current_master(source, shot, finalize_master),
        )


def _upload_local_shot(
    shot_dir: Path,
    directory: str,
    shot: int,
    *,
    finalize_master: Optional[Callable[[Path], None]] = None,
) -> list[str]:
    """Upload every generated IMAS HDF5 image for one shot to HSDS.

    ``finalize_master`` is called with the local master immediately before it
    is uploaded, and after the payload is already remote. Replication uses it
    to fold the pre-write master's links in locally, so the remote master goes
    from "the previous state" to "the previous state plus this stage" in a
    single write and is never observably stage-only.

    What this guarantees: a crash at any point cannot orphan IDS that were
    already published for this shot, because the master that names them is
    replaced last and only once. What it does not guarantee: the payload may be
    partly uploaded when the crash happens, so this write's own data can be
    missing until a retry. That is ordering, not transactionality.
    """
    h5_files = [
        path for path in shot_dir.iterdir() if path.is_file() and path.suffix == ".h5"
    ]
    if not h5_files:
        raise FileNotFoundError(f"No IMAS HDF5 images were generated in {shot_dir}")

    by_name = {path.name: path for path in h5_files}
    ordered = [by_name[name] for name in upload_order(by_name)]

    uploaded = []
    for local_path in ordered:
        if local_path.name == MASTER_FILENAME and finalize_master is not None:
            finalize_master(local_path)
        remote_uri = f"hdf5://{directory}/{shot}/{local_path.name}"
        print(f"[INFO] Uploading {local_path} -> {remote_uri}")
        uploaded.append(_upload_local_image(local_path, remote_uri))
    return uploaded


def _ods_occurrences(
    occurrence: Mapping[str, int] | Literal[0] | None,
    *,
    for_read: bool = False,
) -> dict[str, int]:
    """Preserve explicit scalar zero on reads and omit it on legacy writes."""
    mapped = _occurrence_map(occurrence)
    if occurrence is None or isinstance(occurrence, Mapping):
        return mapped
    if mapped["*"] == 0:
        return mapped if for_read else {}
    raise TypeError("occurrence must be a mapping of IDS names to integers or zero")


def load_ods(
    shot: Union[int, list[int]],
    source: Optional[str] = None,
    *,
    directory: Optional[str] = None,
    occurrence: Mapping[str, int] | Literal[0] | None = None,
    paths: Optional[list] = None,
    time: Optional[float] = None,
    imas_version: Optional[str] = None,
    skip_uncertainties: bool = False,
    consistency_check: bool = True,
    verbose: bool = False,
    path: Optional[Union[str, Path]] = None,
    local_dir: Optional[Union[str, Path]] = None,
    cache: Literal["auto", "off"] | str | Path = "auto",
    transport: Literal["auto", "canonical", "h5image"] = "auto",
    cache_max: int | str | None = None,
) -> Union[omas.ODS, list[omas.ODS]]:
    """
    Load ODS data by reading IMAS images from ``{source}/{shot}`` and converting via OMAS.

    Args:
        shot: One shot number or a list of shot numbers.
        source: Named HSDS source holding the shot. Defaults to ``main``; pass
            ``"public"`` to read the legacy reference.
        directory: Deprecated alias for ``source``.
        occurrence: Map IDS names to non-negative Python or NumPy integers.
            Named entries override the ``"*"`` default. All values, even unused
            ones, are validated before I/O. ``None`` and ``{}`` pass no overrides.
            Scalar integer zero explicitly selects ``{"*": 0}`` on reads.
        paths: Optional IMAS paths to fetch.
        time: Optional time slice in seconds.
        imas_version: Optional IMAS DD version for conversion.
        skip_uncertainties: Skip uncertainty loading when ``True``.
        consistency_check: Run ODS consistency checks after conversion.
        verbose: Print IMAS loading progress.
        path: Optional existing IMAS HDF5 directory containing ``master.h5``.
            When set, files are read directly and no HSDS download is attempted.
        local_dir: Optional local staging base directory. When omitted a temporary directory
            is used and cleaned up automatically.
        cache: ``"auto"`` (default) stores validated HSDS domains under the user cache,
            ``"off"`` always downloads, or a path selects a cache base directory.
        cache_max: Size cap of the domain cache (bytes or e.g. ``"500M"``;
            ``0`` disables it, ``"none"`` removes the cap). ``None`` falls back
            to ``$VAFT_HSDS_CACHE_MAX``, the user config file, then 1 GiB; see
            :mod:`vaft.database.hsds_cache`.

    Returns:
        One ``omas.ODS`` or a list of ``omas.ODS`` objects.
    """
    occurrence = _ods_occurrences(occurrence, for_read=True)
    _quiet_http_loggers()

    source = resolve_source(source, directory=directory)

    if isinstance(shot, list) and path is not None:
        raise ValueError("path can only be used when loading a single shot")

    if isinstance(shot, list):
        ods_list = []
        for s in shot:
            ods = _load_one_shot(
                int(s),
                directory=source,
                occurrence=occurrence,
                paths=paths,
                time=time,
                imas_version=imas_version,
                skip_uncertainties=skip_uncertainties,
                consistency_check=consistency_check,
                verbose=verbose,
                path=None,
                local_dir=local_dir,
                cache=cache,
                transport=transport,
                cache_max=cache_max,
            )
            print("Successfully loaded ODS data for shot:", s)
            ods_list.append(ods)
        print("Successfully loaded a list of ODS data")
        return ods_list

    s = int(shot)
    ods = _load_one_shot(
        s,
        directory=source,
        occurrence=occurrence,
        paths=paths,
        time=time,
        imas_version=imas_version,
        skip_uncertainties=skip_uncertainties,
        consistency_check=consistency_check,
        verbose=verbose,
        path=path,
        local_dir=local_dir,
        cache=cache,
        transport=transport,
        cache_max=cache_max,
    )
    print("Successfully loaded ODS data for shot:", s)
    return ods


def _load_one_shot(
    shot: int,
    *,
    directory: str,
    occurrence: dict,
    paths: Optional[list],
    time: Optional[float],
    imas_version: Optional[str],
    skip_uncertainties: bool,
    consistency_check: bool,
    verbose: bool,
    path: Optional[Union[str, Path]],
    local_dir: Optional[Union[str, Path]],
    cache: Literal["auto", "off"] | str | Path,
    transport: Literal["auto", "canonical", "h5image"],
    cache_max: int | str | None = None,
) -> omas.ODS:
    """Load one shot from HSDS IMAS images and convert it to ODS."""
    _quiet_http_loggers()

    if path is not None:
        shot_dir = Path(path).expanduser()
        if not (shot_dir / "master.h5").exists():
            raise FileNotFoundError(
                f"No master.h5 found in IMAS HDF5 directory: {shot_dir}"
            )
        ods = load_omas_imas(
            occurrence=occurrence,
            paths=paths,
            time=time,
            imas_version=imas_version,
            skip_uncertainties=skip_uncertainties,
            consistency_check=consistency_check,
            verbose=verbose,
            uri="imas:hdf5?path=" + str(shot_dir),
            available_ids=[
                name[:-3] for name in external_h5_links(shot_dir / "master.h5")
            ],
        )
        ods["dataset_description.data_entry.user"] = str(directory)
        ods.setdefault("dataset_description.data_entry.pulse", int(shot))
        ods.setdefault("dataset_description.data_entry.run", 0)
        return ods

    # The full-shot cache does not record which occurrences it contains.
    if paths is None and time is None and transport != "canonical" and not occurrence:
        derived = _load_derived_omas_cache(directory, shot, consistency_check)
        if derived is not None:
            derived["dataset_description.data_entry.user"] = str(directory)
            derived.setdefault("dataset_description.data_entry.pulse", int(shot))
            derived.setdefault("dataset_description.data_entry.run", 0)
            return derived

    staging_ctx = (
        temporary_directory(prefix="hsds_imas_ods_")
        if local_dir is None
        else nullcontext(str(local_dir))
    )
    with staging_ctx as staging_base:
        shot_dir = Path(staging_base) / str(shot)
        shot_dir.mkdir(parents=True, exist_ok=True)
        requested_ids = requested_ids_from_paths(paths)
        plan = stage_imas_shot(
            directory=directory,
            shot=shot,
            staging_dir=shot_dir,
            requested_ids=requested_ids,
            cache=cache,
            transport=transport,
            cache_max=cache_max,
        )

        ods = load_omas_imas(
            occurrence=occurrence,
            paths=paths,
            time=time,
            imas_version=imas_version,
            skip_uncertainties=skip_uncertainties,
            consistency_check=consistency_check,
            verbose=verbose,
            uri="imas:hdf5?path=" + str(shot_dir),
            available_ids=[name[:-3] for name in plan["files"] if name != "master.h5"],
        )
        # TODO: Revisit the selected-shot density correction from the
        # confinement_time_for_kps branch and adapt it to this IMAS-backed ODS
        # loading flow if those overestimated n_e shots still require scaling.

        ods["dataset_description.data_entry.user"] = str(directory)
        ods.setdefault("dataset_description.data_entry.pulse", int(shot))
        ods.setdefault("dataset_description.data_entry.run", 0)
        return ods


@contextmanager
def _recorded_source(ods: omas.ODS, user: str):
    """State the namespace being written in the ODS, restoring it afterwards."""
    key = "dataset_description.data_entry.user"
    had = key in ods
    previous = ods[key] if had else None
    ods[key] = str(user)
    try:
        yield
    finally:
        if had:
            ods[key] = previous
        else:
            del ods[key]


def _remote_pulse_time_begin(source: str, shot: int):
    """Read one existing scalar; only a genuine 404/410 means no metadata."""
    try:
        with h5pyd.File(f'hdf5://{source}/{shot}/dataset_description.h5', 'r') as handle:
            root = handle['dataset_description'] if 'dataset_description' in list(handle.keys()) else handle
            if 'pulse_time_begin' not in list(root.keys()):
                return None
            value = root['pulse_time_begin'][()]
            return value.decode('utf-8') if isinstance(value, bytes) else value
    except OSError as exc:
        if exc.args and exc.args[0] in (404, 410):
            return None
        raise


@contextmanager
def _preserved_acquisition_time(ods, source: str, shot: int, *, enabled: bool):
    """A pipeline write cannot erase or change a known acquisition instant.

    Called under the shot master lock. The temporary UTC metadata is shared by
    canonical and derived exports; the caller's ODS is restored on every exit.
    """
    if not enabled:
        yield
        return
    from vaft.machine_mapping.dataset_description import PULSE_TIME_BEGIN_PATH, pulse_time_begin_utc
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone
    key = PULSE_TIME_BEGIN_PATH
    had = key in ods
    original = ods[key] if had else None
    zone = pulse_datetime_timezone()
    incoming = pulse_time_begin_utc(original, source_timezone=zone)
    remote = pulse_time_begin_utc(_remote_pulse_time_begin(source, shot), source_timezone=zone)
    if incoming is not None and remote is not None and incoming != remote:
        raise ValueError(f'shot {shot}: conflicting acquisition instants; no metadata was published')
    selected = incoming or remote
    if selected is not None:
        ods[key] = selected
    try:
        yield
    finally:
        if had:
            ods[key] = original
        elif key in ods:
            del ods[key]


def save_ods(
    ods: omas.ODS,
    shot: int,
    filename: Optional[str] = None,
    env: str = "server",
    *,
    source: Optional[str] = None,
    directory: Optional[str] = None,
    path: Optional[Union[str, Path]] = None,
    occurrence: Mapping[str, int] | Literal[0] | None = None,
    user: Optional[str] = None,
    machine: Optional[str] = None,
    run: Optional[int] = None,
    imas_version: Optional[str] = None,
    verbose: bool = True,
    derived_cache: Literal["auto", "none", "imas-images", "omas", "both"] = "auto",
    finalize_master: Optional[Callable[[Path], None]] = None,
    preserve_acquisition_time: bool = False,
) -> Optional[str]:
    """
    Save ODS data by converting it to IMAS HDF5 images.

    ``filename`` is kept only for compatibility with the old API and is ignored,
    because IMAS-backed storage produces multiple ``.h5`` files per shot.

    Args:
        ods: ODS object to save.
        shot: Shot number / IMAS pulse.
        filename: Ignored compatibility parameter.
        env: ``server`` uploads to HSDS, ``local`` only writes local IMAS files.
        source: Named HSDS source to publish into for ``env="server"``. Defaults
            to ``main``. Writing to the read-only legacy ``public`` source raises.
        directory: Deprecated alias for ``source``.
        path: Local target directory for ``env="local"``.
        occurrence: Map individual IDS names to non-negative Python or NumPy
            integers. All values, even unused ones, are validated before I/O.
            ``"*"`` is read-only. ``None`` and integer zero pass no overrides.
        user: Optional IMAS user metadata override.
        machine: Optional IMAS machine metadata override.
        run: Optional IMAS run number. Defaults to ODS metadata or ``0``.
        imas_version: Optional IMAS DD version used during conversion.
        verbose: Print IMAS conversion progress.
        preserve_acquisition_time: Pipeline policy: normalize VEST clocks to UTC,
            preserve an existing acquisition time and refuse conflicting instants.
            Reads only dataset_description under the shot publication lock.

    Returns:
        HSDS shot URI for ``env="server"`` or local directory path for ``env="local"``.
    """
    _ = filename
    occurrence = _ods_occurrences(occurrence)
    if "*" in occurrence:
        raise ValueError("OMAS occurrence must be a mapping keyed by IDS name")
    if preserve_acquisition_time and env != 'server':
        raise ValueError('preserve_acquisition_time applies only to server writes')
    if finalize_master is not None and env != "server":
        # The hook runs inside the upload loop, which only the server path
        # reaches. Raising beats the silent no-op a local write would otherwise
        # give, for the same reason `vaft.database.save` refuses it on the
        # native IDS path.
        raise TypeError(
            f"finalize_master applies to env='server' only; got env={env!r}. "
            "A local write uploads nothing, so the hook would never run."
        )
    _quiet_http_loggers()

    source = resolve_source(source, directory=directory, writable=env == "server")
    shot = int(shot)
    if derived_cache not in {"auto", "none", "imas-images", "omas", "both"}:
        raise ValueError(
            "derived_cache must be 'auto', 'none', 'imas-images', 'omas', or 'both'"
        )
    # On the server path the URI opens the data entry, so `user` has no effect
    # beyond dataset_description.data_entry.user -- which records the namespace
    # a shot was written to. An override could only mislabel the destination.
    if env == "server" and user is not None and user != source:
        raise ValueError(
            f"user={user!r} contradicts the HSDS source being written ({source!r}). "
            "dataset_description.data_entry.user records the namespace a shot was "
            "written to; pass source= to choose it."
        )
    # The per-IDS transport passed the public-shot rollout thresholds. Keep the
    # historical full-ODS cache readable, but no longer create it by default.
    derived_mode = "imas-images" if derived_cache == "auto" else derived_cache
    run_value = int(
        run if run is not None else ods.get("dataset_description.data_entry.run", 0)
    )

    if env == "local":
        if path is None:
            path = Path(f"~/public/imasdb/VEST/3/{shot}/{run_value}").expanduser()
        local_path = Path(path).expanduser()
        local_path.mkdir(parents=True, exist_ok=True)

        save_omas_imas(
            ods,
            user=user,
            machine=machine,
            pulse=shot,
            run=run_value,
            occurrence=occurrence,
            new=not any(local_path.glob("*.h5")),
            imas_version=imas_version,
            verbose=verbose,
            uri="imas:hdf5?path=" + str(local_path),
        )
        print(f"[INFO] Saved IMAS images to: {local_path}")
        return str(local_path)

    if env != "server":
        raise ValueError(f"Unsupported env: {env!r}")

    if not is_connect():
        raise ConnectionError("Connection to HSDS server failed")
    require_source_exists(source)

    # save_omas_imas() only fills data_entry.user when it is absent, so an ODS
    # loaded from one source and republished to another would keep the namespace
    # it came from. The source actually written is the authoritative provenance,
    # so state it for every artifact this call produces -- the canonical IMAS
    # images and the derived full-ODS cache alike -- then hand the caller's ODS
    # back exactly as it was given to us.
    with (
        _recorded_source(ods, source),
        temporary_directory(prefix="hsds_imas_ods_") as staging_base,
    ):
        shot_dir = Path(staging_base) / str(shot)
        shot_dir.mkdir(parents=True, exist_ok=True)

        from ._master_lock import shot_master_lock
        metadata_lock = shot_master_lock(source, shot) if preserve_acquisition_time else nullcontext()
        with metadata_lock, _preserved_acquisition_time(ods, source, shot, enabled=preserve_acquisition_time):
            save_omas_imas(
                ods,
                user=source,
                machine=machine,
                pulse=shot,
                run=run_value,
                occurrence=occurrence,
                new=True,
                imas_version=imas_version,
                verbose=verbose,
                uri="imas:hdf5?path=" + str(shot_dir),
            )
            # One writer of this shot's master at a time on this host, and the
            # master replaced is "what is there *now*, plus this write" -- never a
            # copy read before the payload went up. Without the merge a
            # plain save (the corrective updaters') replaced the master with one
            # naming only its own IDS.
            from ._master_lock import shot_master_lock

            # The derived images are published under the same hold of the shot's
            # lock: the master image is stamped with the stored master's revision
            # at publish time, so publishing it after another writer replaced the
            # master would label this write's master as that writer's -- and the
            # reader would trust it, and lose the other writer's IDS.
            with shot_master_lock(source, shot):
                _publish_staged_shot(shot_dir, source, shot, finalize_master)
                if derived_mode != "none":
                    wall_time.sleep(8.0)
                if derived_mode in {"imas-images", "both"}:
                    for image_path in sorted(shot_dir.glob("*.h5")):
                        try:
                            result = publish_image(
                                image_path,
                                source,
                                shot,
                                imas_version=imas_version,
                            )
                            print(f"[INFO] Published derived IMAS image: {result['uri']}")
                        except Exception as exc:
                            logging.warning(
                                "Could not publish derived IMAS image for shot %s (%s): %s",
                                shot,
                                image_path.name,
                                exc,
                            )
            if derived_mode in {"omas", "both"}:
                try:
                    cache_uri = _publish_derived_omas_cache(
                        ods,
                        source,
                        shot,
                        imas_version,
                    )
                    print(f"[INFO] Published derived OMAS cache: {cache_uri}")
                except Exception as exc:
                    # Canonical IMAS persistence has succeeded. A derived cache must
                    # never turn that successful write into an application failure.
                    logging.warning(
                        "Could not publish derived OMAS cache for shot %s: %s", shot, exc
                    )

    return f"hdf5://{source}/{shot}/"


# --------------------------------------------------------------------------- #
# Deprecated compatibility shims: old call names kept as aliases that warn
# --------------------------------------------------------------------------- #

def load(shot, source: Optional[str] = None, **kwargs):
    """Deprecated compatibility alias for :func:`load_ods`."""
    import warnings

    warnings.warn(
        "vaft.database.ods.load() is deprecated; use "
        "vaft.database.load(shot, source=...).",
        DeprecationWarning,
        stacklevel=2,
    )
    return load_ods(shot, source, **kwargs)


def exist_ts_file(*args, **kwargs):
    """Return processed Thomson-scattering shots through the current helper."""
    import warnings

    warnings.warn(
        "vaft.database.exist_ts_file() is deprecated; use "
        "vaft.database.exist_shot(data_filter='ts').",
        DeprecationWarning,
        stacklevel=2,
    )
    return exist_shot(data_filter="ts")
