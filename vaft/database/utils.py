"""
Common utilities and helper functions for VEST database operations.

This module provides shared functionality used by multiple database interfaces
(ODS, IDS, raw) such as shot listing and file existence checking.
"""

import logging
import shutil
from pathlib import Path
from typing import Optional, List, Union

import h5py
import h5pyd
import numpy as np
import pandas as pd
import requests

from .sources import LEGACY_SOURCE, MissingSourceError
from .sources import resolve as resolve_source

__all__ = [
    "CP_REGISTRY_GROUP",
    "CX_REGISTRY_GROUP",
    "TS_REGISTRY_GROUP",
    "ensure_imas_hdf5_userblock",
    "exist_shot",
    "shot_entries",
    "is_connect",
    "processed_registry_uri",
    "read_legacy_processed_registry",
    "require_source_exists",
]


def require_source_exists(source: str) -> None:
    """Fail with the administrator fix when a source folder is not there yet.

    ``hsload`` does not create a missing top-level folder, so publishing into a
    source nobody has provisioned otherwise surfaces as an opaque CLI exit code.

    Only a genuine 404/410 means the namespace is absent. Anything else -- a
    timeout, a refused connection, a server too busy to answer -- is transient,
    and must be raised as itself so the caller can retry it. Reporting a blip
    under concurrent load as "the namespace does not exist" sends an operator to
    run `hstouch` on a folder that is already there; that happened across 1298
    replications before this distinction existed.
    """
    try:
        # mode="r" is explicit rather than load-bearing: h5pyd.Folder() already
        # defaults to "r", and only w/w-/x reach its create branch. Note that a
        # missing folder logs "folder put status_code: 404" on the way to
        # raising -- h5pyd's message is misnamed, no PUT is issued.
        # Opening the folder performs the one domain-metadata request needed to
        # distinguish an existing namespace from a missing one.  Do not
        # iterate it: on a production source such as ``main`` that paginates
        # every shot subdomain, turning a cheap preflight probe into thousands
        # of requests per publication.
        h5pyd.Folder("/" + source + "/", mode="r")
    except OSError as exc:
        status = exc.args[0] if exc.args else None
        if status in (404, 410):
            raise MissingSourceError(source, str(exc)) from exc
        raise


class ShotFolderError(OSError):
    """Raised when a shot's HSDS folder is missing and could not be created."""


def ensure_shot_folder(source: str, shot: int) -> None:
    """Create ``/{source}/{shot}/`` on its first write, as the writing account.

    ``hsload`` does not create a missing folder, so every shot used to need an
    ``hstouch`` before its first replication (``provision_hsds_shots.sh``). The
    writer now makes it itself, right before its first upload.

    h5pyd's ``mode="x"`` creates only on a 404/410 and otherwise just opens, so
    an existing folder costs one GET and is never touched. Two hosts creating the
    same new shot at once is the one race: the loser's PUT is refused (409) and
    the folder it wanted is there, which is success. A path that exists as a
    *domain* (``hstouch /main/123`` without the trailing slash) is refused --
    every later upload into it would fail as if it were a permissions problem.
    """
    path = f"/{source}/{int(shot)}/"
    try:
        folder = h5pyd.Folder(path, mode="x")
    except OSError as exc:
        status = exc.args[0] if exc.args else None
        if status == 409:
            folder = h5pyd.Folder(path, mode="r")
        elif status == 403:
            raise ShotFolderError(
                403,
                f"HSDS refused to create {path}: this account may not create "
                f"folders in /{source}/. Have an administrator grant it create "
                f"permission there, or provision the shot with "
                f"`hstouch -o <owner> {path}`.",
            ) from exc
        else:
            raise
    kind = getattr(folder, "_obj_class", "folder")
    close = getattr(folder, "close", None)
    if close is not None:
        close()
    if kind != "folder":
        raise ShotFolderError(
            409,
            f"{path} exists as an HDF5 domain, not a folder; it was created "
            f"without the trailing slash and must be deleted and recreated "
            f"with `hstouch -o <owner> {path}`.",
        )


def processed_registry_uri(
    source: Optional[str] = None, *, writable: bool = False
) -> str:
    """Return the legacy corrective-pipeline registry domain for one named source.

    Must match the path the legacy polling updaters write to
    (workflow/automatic_pipeline_2_corrective_data_update/legacy/*.py), otherwise
    exist_shot() reads a stale copy and never reflects reprocessing. The
    Snakemake pipeline 2 does not maintain this registry; its record is the
    per-stage manifest and replication record.

    The registry is opened with raw h5pyd rather than through
    :func:`vaft.database.save`, so its own writability gate is the only thing
    standing between an append-mode open and the read-only legacy namespace.
    Pass ``writable=True`` at every call site that opens it for writing.
    """
    return f"hdf5://{resolve_source(source, writable=writable)}/processed_shots.h5"


def _require_h5pyd() -> None:
    """Compatibility guard for HSDS modules; h5pyd is a core dependency."""


def ensure_imas_hdf5_userblock(path: Union[str, Path], entry_dir: Union[str, Path]) -> None:
    """Repair an IMAS HDF5 image downloaded from HSDS so IMAS-Core can open it.

    HSDS ``hsget`` recreates the HDF5 data model but mangles two things IMAS-Core
    needs:

    1. The ``HDF5_BACKEND_VERSION`` root attribute is rebuilt as a short ASCII
       fixed-string; IMAS-Core's C reader expects the 20-byte UTF-8 fixed-string
       its writer produces and otherwise fails with
       ``Unable to read attribute: HDF5_BACKEND_VERSION``. We rewrite it to the
       expected datatype.
    2. The 1024-byte userblock IMAS stores the data-entry path in is dropped. We
       prefix the existing HDF5 bytes to restore it (preserving the internal
       layout).

    Both repairs are idempotent.
    """
    file_path = Path(path)

    # (1) normalize the HDF5_BACKEND_VERSION attribute datatype
    try:
        with h5py.File(file_path, "r+") as handle:
            if "HDF5_BACKEND_VERSION" not in handle.attrs:
                return
            type_id = handle.attrs.get_id("HDF5_BACKEND_VERSION").get_type()
            if type_id.get_size() != 20 or type_id.get_cset() != h5py.h5t.CSET_UTF8:
                value = (
                    np.asarray(handle.attrs["HDF5_BACKEND_VERSION"]).tobytes().rstrip(b"\x00")
                    or b"1.0"
                )
                del handle.attrs["HDF5_BACKEND_VERSION"]
                handle.attrs.create(
                    "HDF5_BACKEND_VERSION",
                    value,
                    dtype=h5py.string_dtype(encoding="utf-8", length=20),
                )
            userblock_size = handle.userblock_size
    except OSError:
        return

    # (2) restore the userblock if HSDS stripped it
    if userblock_size >= 1024:
        return

    entry_path = str(Path(entry_dir).resolve()).encode()[:1023] + b"\0"
    userblock = entry_path.ljust(1024, b"\0")
    tmp_path = file_path.with_name(file_path.name + ".userblock_tmp")

    with open(tmp_path, "wb") as dst:
        dst.write(userblock)
        with open(file_path, "rb") as src:
            shutil.copyfileobj(src, dst)
    tmp_path.replace(file_path)


# The HTTP stack logs every request at INFO/DEBUG. These helpers used to lower
# the *root* logger to WARNING, which silenced INFO logging for the whole
# process -- for the hosted GUI, for every session at once. Only the
# two noisy libraries are quietened now, and only when nobody configured them.
_NOISY_HTTP_LOGGERS = ("h5pyd", "urllib3")


def _quiet_http_loggers() -> None:
    """Raise the h5pyd and urllib3 loggers to WARNING unless already configured.

    A logger whose level was set explicitly (e.g. ``urllib3`` at DEBUG while
    debugging a connection) is left alone; the root logger is never touched.
    """
    for name in _NOISY_HTTP_LOGGERS:
        logger = logging.getLogger(name)
        if logger.level == logging.NOTSET:
            logger.setLevel(logging.WARNING)


def is_connect() -> bool:
    """
    Check if the user is connected to the HSDS server.

    Returns:
        bool: True if connected and server is READY, False otherwise.
    """
    _quiet_http_loggers()
    try:
        return h5pyd.getServerInfo().get("state") == "READY"
    except requests.exceptions.ConnectTimeout:
        return False


def _is_connection_failure(exc: BaseException) -> bool:
    """Whether an h5pyd error means the server could not be reached at all.

    h5pyd turns a transport failure into a bare ``OSError`` raised inside
    ``except requests.ConnectionError`` (``httpconn.py``), so the requests error
    is in the exception chain; an HTTP error such as 403 or 404 is raised as
    ``OSError(status, reason)`` with no such cause. Only the first is a
    connection problem -- an auth failure or a missing folder must not be
    reported as one.

    (These handlers used to catch ``urllib3.exceptions.MaxRetryError``, which
    h5pyd never lets through: measured on urllib3 1.26.13 and 2.8.0 alike, an
    unreachable endpoint raises ``OSError("Connection Error")``.)
    """
    if not isinstance(exc, OSError) or (exc.args and isinstance(exc.args[0], int)):
        return False
    seen = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if isinstance(link, requests.exceptions.ConnectionError):
            return True
        if link.__cause__ is not None:
            link = link.__cause__
        elif link.__suppress_context__:
            break  # ``raise ... from None``: the author cut the chain on purpose
        else:
            link = link.__context__
    return False


def shot_entries(source: str) -> List[str]:
    """Strict paginated namespace discovery, including empty numeric entries.

    h5pyd 0.24 Folder.__iter__ calls _getSubdomains until an empty page and
    yields basenames. Enumeration alone says nothing about IDS or data validity.
    A context manager closes the HTTP connection even when a later page fails.
    """
    _quiet_http_loggers()
    folder = h5pyd.Folder("/" + resolve_source(source) + "/", mode="r")
    try:
        if hasattr(folder, '__enter__'):
            with folder as entries:
                return list(entries)
        return list(folder)
    finally:
        # Real h5pyd is idempotent; simple injected iterable backends may not
        # expose a lifecycle at all.
        if not hasattr(folder, '__enter__'):
            close = getattr(folder, 'close', None)
            if close is not None:
                close()


def _get_namespace_folders(source: str, sort: int = -1, *, strict: bool = False) -> List[str]:
    """Return the shot folders of one named source, with optional sorting.

    Every source stores shots the same way, so the same numeric filter applies
    to all of them; listing must not depend on which namespace is asked for.
    """
    try:
        folder = shot_entries(source)
        folder_list = [
            item for item in folder if not item.endswith(".h5") and item.isdigit()
        ]

        if sort == 0:
            pass
        elif sort == 1:
            folder_list = sorted(folder_list, key=int)
        elif sort == -1:
            folder_list = sorted(folder_list, key=int, reverse=True)
        else:
            print(f"[WARNING] Invalid sort value: {sort}. Using default (0, no sorting)")

        print(folder_list)
        return folder_list
    except OSError as exc:
        if not _is_connection_failure(exc):
            raise
        if strict:
            raise ConnectionError(
                f"the HSDS server holding source {source!r} could not be reached, so its "
                "shots cannot be listed"
            ) from exc
        print("Connection error")
        return []


def exist_shot(
    source: Optional[str] = None,
    shot: Optional[int] = None,
    data_filter: Optional[str] = None,
    sort: int = -1,
    *,
    username: Optional[str] = None,
    strict: bool = False,
) -> Union[List[str], bool, pd.DataFrame, None]:
    """Return a list of shot names or processed-diagnostic data from HSDS.

    Supports multiple filter options and folder-specific behaviors:
    - None (default): Standard ODS/IDS shots from the named HSDS source
    - 'ts' or 'thomson_scattering': Thomson scattering processed shots from processed_shots.h5
    - 'cx' or 'charge_exchange': Charge exchange (IDS/CES) processed shots from processed_shots.h5
    - 'cp' or 'core_profiles': Kinetic core_profiles built shots from processed_shots.h5

    Note: the 'ts'/'cx'/'cp' tables are read from the legacy corrective-pipeline
    registry (``processed_shots.h5``), written only by the quarantined polling
    scripts under ``workflow/automatic_pipeline_2_corrective_data_update/legacy/``.
    The Snakemake pipeline 2 does not update it, so a source it alone has filled
    returns ``None``. It logs what the updater *attempted*. A row does
    not guarantee the shot ODS actually carries that diagnostic — check the
    ``Status`` column ('invalid' means the run found nothing usable). Each updater
    writes its own registry group (``shots`` / ``cx_shots`` / ``cp_shots``), so the
    three listings are independent and never overwrite one another.

    Args:
        source (str, optional): Named HSDS source to list. Defaults to ``main``;
            pass ``"public"`` to inspect the legacy reference.
        shot (int, optional): The specific shot number to search for. Only used with ODS filter.
        data_filter (str, optional): Filter type - None for ODS, 'ts'/'thomson_scattering'
            for Thomson scattering, 'cx'/'charge_exchange' for charge exchange,
            'cp'/'core_profiles' for kinetic core_profiles.
        username (str, optional): Deprecated alias for ``source``.
        sort (int, optional): Sort order for shot listings.
            - 1: Ascending (oldest first)
            - -1: Descending (newest first)
            - 0: No sorting
        strict (bool, optional): For a plain shot listing, raise ConnectionError
            when the server cannot be reached instead of printing "Connection
            error" and returning an empty list -- for callers to whom an empty
            list would mean "no shots".

    Returns:
        Union[List[str], bool, pd.DataFrame, None]:
            - For ODS (data_filter=None):
              - List of folder/file names if no shot parameter
              - True if specific shot exists
              - False if specific shot does not exist
              - Empty list on connection error
            - For Thomson Scattering / Charge Exchange / core_profiles:
              - pd.DataFrame with columns: Index, Shot Number, Last Processed, Status
              - None on error or no matching data
    """
    _quiet_http_loggers()

    _filter = data_filter.lower().strip() if isinstance(data_filter, str) else data_filter
    source = resolve_source(source, directory=username)

    # Handle Thomson Scattering filter
    if _filter in ('ts', 'thomson_scattering', 'thomson scattering'):
        return _exist_shot_ts(sort=sort != 0, source=source)

    # Handle Charge Exchange (IDS / CES) filter
    if _filter in ('cx', 'charge_exchange', 'charge exchange', 'ces', 'ids'):
        return _exist_shot_cx(sort=sort != 0, source=source)

    # Handle kinetic core_profiles filter
    if _filter in ('cp', 'core_profiles', 'core_profile', 'kinetic',
                   'kinetic_core_profile'):
        return _exist_shot_cp(sort=sort != 0, source=source)

    # Check for specific shot
    if shot is not None:
        try:
            folder = list(h5pyd.Folder("/" + source + "/", mode="r"))
            for file in folder:
                if file.split(".")[0] == str(shot):
                    print(file)
                    return True
            print("File does not exist")
            return False
        except OSError as exc:
            if not _is_connection_failure(exc):
                raise
            print("Connection error")
            return False

    return _get_namespace_folders(source, sort=sort, strict=strict)


def read_legacy_processed_registry(group: str) -> dict:
    """Return the legacy ``public`` registry entries for one diagnostic group.

    The registry moved with the shots it describes, so a freshly created source
    starts empty and every updater would reprocess its whole backlog. Reading
    the legacy copy avoids that without ever writing to ``public``.
    """
    records: dict = {}
    try:
        with h5pyd.File(processed_registry_uri(LEGACY_SOURCE), "r") as handle:
            if group not in handle:
                return records
            for key in handle[group]:
                entry = handle[group][key]
                value = {}
                for field in ("timestamp", "status"):
                    if field not in entry:
                        continue
                    raw = entry[field][...]
                    if isinstance(raw, np.ndarray) and raw.dtype == object:
                        raw = raw.item()
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    value[field] = str(raw)
                records[key] = value
    except Exception as exc:  # noqa: BLE001 - a missing legacy copy is normal
        print(f"[INFO] No legacy processed-shot registry to read: {exc}")
    return records


# HDF5 groups inside processed_shots.h5, one per diagnostic. Each updater owns
# its own group so Thomson and charge_exchange records never collide (both are
# keyed by bare shot number). Keep these in sync with the legacy updaters in
# workflow/automatic_pipeline_2_corrective_data_update/legacy/.
TS_REGISTRY_GROUP = "shots"       # legacy/update_thomson_scattering_and_core_profile.py
CX_REGISTRY_GROUP = "cx_shots"    # legacy/update_charge_exchange.py
CP_REGISTRY_GROUP = "cp_shots"    # legacy/update_core_profile.py


def _exist_shot_ts(sort: bool = True, source: Optional[str] = None) -> Union[pd.DataFrame, None]:
    """
    Retrieve all processed Thomson scattering shots from h5pyd in a formatted table.

    Behavior:
    - Reads the ``shots`` group (each shotnumber as subgroup) from processed_shots.h5.
    - Extracts timestamp and status for each shot.
    - Returns DataFrame with columns: Index, Shot Number, Last Processed, Status.

    Args:
        sort (bool, optional): Whether to sort shots by shot number. Defaults to True.

    Returns:
        Union[pd.DataFrame, None]: DataFrame of TS shots or None on error.
    """
    return _read_processed_registry(
        sort=sort, group=TS_REGISTRY_GROUP, label="Thomson Scattering", source=source
    )


def _exist_shot_cx(sort: bool = True, source: Optional[str] = None) -> Union[pd.DataFrame, None]:
    """
    Retrieve processed charge_exchange (IDS/CES) shots from h5pyd in a table.

    Identical in shape and behavior to :func:`_exist_shot_ts` — it just reads the
    charge_exchange registry group (:data:`CX_REGISTRY_GROUP`) instead of the
    Thomson one, so the two listings never collide.

    Args:
        sort (bool, optional): Whether to sort shots by shot number. Defaults to True.

    Returns:
        Union[pd.DataFrame, None]: DataFrame of charge_exchange shots or None.
    """
    return _read_processed_registry(
        sort=sort, group=CX_REGISTRY_GROUP, label="Charge Exchange", source=source
    )


def _exist_shot_cp(sort: bool = True, source: Optional[str] = None) -> Union[pd.DataFrame, None]:
    """
    Retrieve shots with kinetic core_profiles built, in a table.

    Identical in shape and behavior to :func:`_exist_shot_ts`, reading the
    core_profiles registry group (:data:`CP_REGISTRY_GROUP`). Statuses recorded
    by ``legacy/update_core_profile.py``: ``kinetic_core_profile`` (real Ti/Vtor slice),
    ``core_profile`` (electron-only slices), ``thomson_only``, ``invalid``.

    Args:
        sort (bool, optional): Whether to sort shots by shot number. Defaults to True.

    Returns:
        Union[pd.DataFrame, None]: DataFrame of core_profiles shots or None.
    """
    return _read_processed_registry(
        sort=sort, group=CP_REGISTRY_GROUP, label="Core Profiles", source=source
    )


def _read_processed_registry(
    sort: bool = True,
    group: str = TS_REGISTRY_GROUP,
    label: str = "Processed",
    source: Optional[str] = None,
) -> Union[pd.DataFrame, None]:
    """
    Read one diagnostic's shot registry group from ``processed_shots.h5``.

    Args:
        sort: Whether to sort shots by shot number.
        group: HDF5 group name to read (e.g. ``shots`` for Thomson,
            ``cx_shots`` for charge_exchange).
        label: Human-readable diagnostic name for printed output.

    Returns:
        DataFrame with columns Index, Shot Number, Last Processed, Status, or
        None on error / when the group is missing or empty.
    """
    _quiet_http_loggers()

    try:
        uri = processed_registry_uri(source)
        with h5pyd.File(uri, "r") as f:
            if group not in f:
                print(f"[INFO] No '{group}' group found in {uri}.")
                return None

            g = f[group]
            if len(g.keys()) == 0:
                print("[INFO] No processed shots recorded yet.")
                return None

            shots, timestamps, status = [], [], []

            # Get keys with optional sorting
            keys = sorted(g.keys(), key=lambda x: int(x)) if sort else list(g.keys())

            for key in keys:
                try:
                    ts = g[key]["timestamp"][...]
                    st = g[key]["status"][...]

                    # Handle numpy array with object dtype containing bytes
                    if isinstance(ts, np.ndarray) and ts.dtype == object:
                        ts = ts.item().decode('utf-8')

                    if isinstance(st, np.ndarray) and st.dtype == object:
                        st = st.item().decode('utf-8')

                except Exception as e:
                    print(f"[WARNING] Error processing shot {key}: {e}")
                    ts, st = "N/A", "unknown"

                shots.append(int(key))
                timestamps.append(ts)
                status.append(st)

        if not shots:
            print(f"[INFO] No {label} shots recorded yet.")
            return None

        df = pd.DataFrame({
            "Index": range(1, len(shots) + 1),
            "Shot Number": shots,
            "Last Processed": timestamps,
            "Status": status
        })

        print(f"Available {label} Shots:\n")
        print(df.to_string(index=False))

        return df

    except Exception as e:
        print(f"[ERROR] Failed to read processed shots: {e}")
        return None
