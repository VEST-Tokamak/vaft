"""Database access and storage infrastructure.

The high-level :func:`load`, :func:`open`, and :func:`save` APIs operate on
named HSDS sources -- one namespace per analysis lineage, so an EFIT baseline
and its CHEASE refinement of the same shot never overwrite each other. The
catalog, the ``main`` default and the read-only rule for the legacy ``public``
namespace all live in :mod:`vaft.database.sources`; ``directory=`` and
``target=`` remain accepted as deprecated aliases of ``source=``.

Sources are read one at a time and never merged: :func:`load` on ``main``
returns ``main``.  Analysis that wants an optional diagnostic alongside the
baseline -- IMPA, whose sparse source is described in :mod:`vaft.database.sources`
-- asks for both through :func:`vaft.database.compose`, which keeps the source of
every channel visible.

Canonical local FileDB paths live in :mod:`vaft.database.filedb`; local
OMAS/IMAS artifact loading remains exposed through :mod:`vaft.omas` and
:mod:`vaft.imas`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from importlib import import_module
from typing import Literal
import warnings

from .._occurrence import _occurrence_map as _occurrence_map

__all__ = [
    "raw",
    "ods",
    "ids",
    "utils",
    "filedb",
    "sources",
    "replication",
    "composition",
    "compose",
    "production_qa",
    "plotting",
    "load",
    "open",
    "save",
    "summary",
    "shot_inventory",
    "patch_acquisition_time",
    "verify_acquisition_time_patch",
    "collect_history",
    "build_history_tables",
    "analyze_history_tables",
    "acquisition_time_audit",
    "select_history_states",
    "acquisition_calendar",
    "backfill_candidates",
    "summary_coverage",
    "inventory_join",
    "history_records",
    "history_gaps",
    "write_history_snapshot",
    "read_history_snapshot",
    "summary_from_ods",
    "equilibrium_summary",
    "export_summary",
    "get_summary_preset",
    "summary_contract",
    "export",
]


def _paths(paths: str | list[str] | None) -> list[str] | None:
    if paths is None:
        return None
    values = [paths] if isinstance(paths, str) else list(paths)
    if not values or any(not isinstance(path, str) or not path for path in values):
        raise ValueError(
            "paths must be a non-empty string or list of non-empty strings"
        )
    return values


def _ids_from_paths(paths: list[str] | None) -> list[str] | None:
    if paths is None:
        return None
    names = [path.split(".", 1)[0].split("[", 1)[0] for path in paths]
    if any(name != path for name, path in zip(names, paths)):
        raise ValueError(
            "representation='imas' accepts top-level IDS names only; use representation='omas' for leaf paths"
        )
    return list(dict.fromkeys(names))


def _root_ids(paths: list[str] | None) -> list[str] | None:
    """Return the IDS roots used to scope an OMAS request.

    OMAS paths may name a leaf (including an AOS index); only native IMAS
    dispatch requires the stricter top-level-only validation above.
    """
    if paths is None:
        return None
    return list(dict.fromkeys(path.split(".", 1)[0].split("[", 1)[0] for path in paths))


def _discover_native_ids(source: str, shot: int, version: str) -> list[str]:
    """List stored domains that the selected IMAS DD can represent natively."""
    from .utils import _require_h5pyd

    _require_h5pyd()
    from . import utils
    import imas

    factory = imas.IDSFactory(version)
    names = sorted(
        name[:-3]
        for name in utils.h5pyd.Folder(f"/{source}/{shot}/", mode="r")
        if name.endswith(".h5") and name not in {"master.h5", "dataset_description.h5"}
    )
    return [name for name in names if factory.exists(name)]


def _infer_remote_imas_version(
    source: str, shot: int, ids: list[str] | None, requested: str | None
) -> str:
    if requested is not None:
        return requested
    from .utils import _require_h5pyd

    _require_h5pyd()
    from . import utils
    from ..imas.omas_imas import IMAS_DD_VERSION_CONVERSION

    candidates = ["dataset_description", *(ids or [])]
    for name in candidates:
        try:
            with utils.h5pyd.File(f"hdf5://{source}/{shot}/{name}.h5", "r") as handle:
                root = handle[name] if name in handle else handle
                for dataset in (
                    "imas_version",
                    "ids_properties&version_put&data_dictionary",
                ):
                    if dataset in root:
                        value = root[dataset][()]
                        if isinstance(value, bytes):
                            value = value.decode("utf-8", errors="replace")
                        return str(value)
        except Exception as exc:
            from .history import _fatal
            if _fatal(exc):
                raise
            continue
    warnings.warn(
        f"Could not infer IMAS DD version for HSDS source '{source}' shot {shot}; "
        f"using {IMAS_DD_VERSION_CONVERSION}",
        RuntimeWarning,
        stacklevel=3,
    )
    return IMAS_DD_VERSION_CONVERSION


def load(
    shot: int | list[int],
    source: str | None = None,
    *,
    directory: str | None = None,
    representation: Literal["omas", "imas"] = "omas",
    paths: str | list[str] | None = None,
    occurrence: int | Mapping[str, int] | None = None,
    imas_version: str | None = None,
    cache: str = "auto",
    transport: Literal["auto", "canonical", "h5image"] = "auto",
    cache_max: int | str | None = None,
):
    """Materialize an OMAS ODS or native IMAS IDS from remote HSDS storage.

    ``source`` names the HSDS namespace and defaults to ``main``; pass
    ``"public"`` to read the legacy reference. ``directory`` is a deprecated
    alias for ``source``.

    ``occurrence`` accepts an integer or a mapping by IDS name. Explicit
    entries, including zero, take precedence over the ``"*"`` default.

    ``cache="auto"`` keeps validated HSDS domains in a local cache bounded by
    ``cache_max`` (bytes or e.g. ``"500M"``; ``0`` disables caching, ``"none"``
    removes the cap). When ``cache_max`` is not given the cap comes from
    ``$VAFT_HSDS_CACHE_MAX``, then ``hsds.cache_max`` in the user config file,
    then 1 GiB; least-recently-used domains are evicted first. ``vaft cache``
    inspects and prunes it (:mod:`vaft.database.hsds_cache`).
    """
    from .sources import resolve

    source = resolve(source, directory=directory)
    selected_paths = _paths(paths)
    occurrences = _occurrence_map(occurrence)
    if representation == "omas":
        from .ods import load_ods

        roots = _root_ids(selected_paths)
        mapped = occurrences
        if roots is not None and "*" in occurrences:
            mapped = {name: occurrences.get(name, occurrences["*"]) for name in roots}
        version = _infer_remote_imas_version(
            source,
            int(shot[0] if isinstance(shot, list) else shot),
            roots,
            imas_version,
        )
        return load_ods(
            shot,
            source=source,
            occurrence=mapped,
            paths=selected_paths,
            imas_version=version,
            cache=cache,
            transport=transport,
            cache_max=cache_max,
        )
    if representation != "imas":
        raise ValueError("representation must be 'omas' or 'imas'")
    if isinstance(shot, list):
        raise ValueError("representation='imas' loads one shot at a time")
    names = _ids_from_paths(selected_paths)
    version = _infer_remote_imas_version(source, int(shot), names, imas_version)
    if names is None:
        names = _discover_native_ids(source, int(shot), version)
        if not names:
            raise FileNotFoundError(
                f"No native IMAS IDS are stored for shot {shot} in '{source}'"
            )
    from .ids import load as load_ids

    return load_ids(
        int(shot),
        names[0] if len(names) == 1 else names,
        source=source,
        occurrence=occurrences,
        dd_version=version,
        cache=cache,
        transport=transport,
        cache_max=cache_max,
    )


def open(
    shot: int,
    *,
    source: str | None = None,
    directory: str | None = None,
    representation: Literal["omas", "imas"] = "omas",
    paths: str | list[str] | None = None,
    occurrence: int | Mapping[str, int] | None = None,
    imas_version: str | None = None,
):
    """Open a read-only lazy OMAS ODS or native IMAS IDS adapter over HSDS.

    ``source`` names the HSDS namespace and defaults to ``main``; ``directory``
    is a deprecated alias for it.
    """
    if representation not in {"omas", "imas"}:
        raise ValueError("representation must be 'omas' or 'imas'")
    from .sources import resolve

    source = resolve(source, directory=directory)
    selected_paths = _paths(paths)
    occurrences = _occurrence_map(occurrence)
    if any(value != 0 for value in occurrences.values()):
        raise ValueError("lazy HSDS access currently supports occurrence 0 only")
    if representation == "imas":
        names = _ids_from_paths(selected_paths)
        stored_version = _infer_remote_imas_version(source, int(shot), names, None)
        if imas_version is not None and imas_version != stored_version:
            raise ValueError(
                "HSDS native lazy IMAS does not perform DD conversion; "
                f"requested {imas_version}, stored {stored_version}. Use database.load() for eager conversion."
            )
        from .lazy_imas import open_imas

        return open_imas(
            int(shot), source=source, ids=names, imas_version=stored_version
        )
    from .lazy_ods import open_ods

    return open_ods(
        int(shot),
        source=source,
        ids=_root_ids(selected_paths),
        imas_version=_infer_remote_imas_version(
            source, int(shot), _root_ids(selected_paths), imas_version
        ),
    )


def save(
    data,
    shot: int,
    *,
    source: str | None = None,
    target: str | None = None,
    directory: str | None = None,
    representation: Literal["omas", "imas"] | None = None,
    occurrence: int | Mapping[str, int] | None = None,
    imas_version: str | None = None,
    derived_cache: Literal["auto", "none", "imas-images", "omas", "both"] = "auto",
    finalize_master: Callable[[Path], None] | None = None,
    preserve_acquisition_time: bool = False,
):
    """Write an OMAS ODS or native IDS to remote HSDS storage.

    ``source`` names the HSDS namespace to publish into and defaults to
    ``main``. The legacy ``public`` source is read-only and is refused here, so
    a lineage cannot be overwritten by falling back to it. ``target`` and
    ``directory`` are deprecated aliases for ``source``.

    Native IDS writes support only occurrence 0. An explicit entry for
    the supplied IDS takes precedence over the ``"*"`` default.

    ``finalize_master`` is handed the local ``master.h5`` after the payload is
    remote and immediately before the master replaces the one already there.
    Replication uses it to merge the pre-write master's links in locally, so a
    stage write never leaves an observably stage-only master behind. It applies
    to the OMAS path only; the native IDS writer owns its own layout.
    """
    from .sources import resolve

    source = resolve(source, directory=directory, target=target, writable=True)
    is_ids = _is_imas_ids(data)
    inferred = "imas" if is_ids else "omas"
    if representation is not None and representation != inferred:
        raise TypeError(
            f"representation={representation!r} does not match the supplied object"
        )
    if inferred == "imas":
        if preserve_acquisition_time:
            raise TypeError("preserve_acquisition_time applies to the OMAS pipeline write path only")
        if finalize_master is not None:
            raise TypeError(
                "finalize_master applies to the OMAS write path only; the native "
                "IDS writer manages its own master. Passing it here would be a "
                "silent no-op."
            )
        occurrences = _occurrence_map(occurrence)
        metadata = getattr(data, "metadata", None)
        name = getattr(metadata, "name", None) or type(data).__name__
        selected = occurrences.get(name, occurrences.get("*", 0))
        if selected != 0:
            raise ValueError(
                f"native IDS save supports occurrence 0 only, got {selected} for {name}"
            )
        from .ids import save as save_ids

        return save_ids(
            data,
            shot,
            source=source,
            dd_version=imas_version,
            derived_cache=derived_cache,
        )
    from .ods import save_ods

    mapped = _occurrence_map(occurrence)
    if "*" in mapped:
        raise ValueError("OMAS occurrence must be a mapping keyed by IDS name")
    return save_ods(
        data,
        shot,
        finalize_master=finalize_master,
        **({"preserve_acquisition_time": True} if preserve_acquisition_time else {}),
        source=source,
        occurrence=mapped,
        imas_version=imas_version,
        derived_cache=derived_cache,
    )


def _is_imas_ids(obj) -> bool:
    try:
        from imas.ids_toplevel import IDSToplevel
    except Exception:
        return False
    return isinstance(obj, IDSToplevel)


def summary(shot_range=None, *, preset="equilibrium_global", source=None, directory=None,
            odss=None, provenance=False, shots=None):
    """Return a canonical preset summary for a range or all available shots.

    ``source`` names the HSDS namespace and defaults to ``main``; ``directory``
    is a deprecated alias for it.

    With ``odss`` (a ``{shot: ods}`` mapping or ODS objects carrying
    ``dataset_description.data_entry.pulse``) the table is built offline from
    those in-memory ODS instead, through the same extractor and column rules;
    see :func:`summary_from_ods`. ``shot_range`` must then be omitted, and
    ``source`` (default ``"local"``) only labels the source columns.
    ``result.attrs["skipped"]`` lists the shots that failed, on either path.

    ``provenance=True`` adds ``result.attrs["provenance"]``, a run record whose
    ``.table`` has one row per (row key, column): ``status`` (computed, copied,
    fallback, failed, missing, unrecorded), the ``step`` that produced the value,
    a ``reason`` and the decisive ``inputs`` (the R0 and B0 sources for the
    columns that depend on them); ``.code`` holds the vaft version and commit.
    """
    if odss is not None:
        if shot_range is not None or directory is not None or shots is not None:
            raise TypeError("odss= builds the table offline; omit shot_range and directory")
        return summary_from_ods(odss, preset=preset, source="local" if source is None else source,
                                provenance=provenance)
    from ._summary import summary as _summary
    from .sources import resolve

    # Resolve here so a deprecated alias is reported against the caller's frame
    # rather than this wrapper.
    return _summary(shot_range, preset=preset, source=resolve(source, directory=directory),
                    provenance=provenance, shots=shots)


def summary_from_ods(odss, *, preset="equilibrium_global", source="local", provenance=False):
    """Return the canonical preset summary of in-memory ODS (no database).

    The same table :func:`summary` returns for database shots holding the same
    data; see :func:`vaft.database._summary.summary_from_ods`.
    """
    from ._summary import summary_from_ods as _summary_from_ods

    return _summary_from_ods(odss, preset=preset, source=source, provenance=provenance)


def equilibrium_summary(shots, **kwargs):
    """Collect equilibrium monitoring tables from HSDS or HSDS plus FileDB.

    See :func:`vaft.database._equilibrium_monitoring.equilibrium_summary` for the
    backend contract, storage provenance and failure-coverage semantics.
    """
    from ._equilibrium_monitoring import equilibrium_summary as collect
    return collect(shots, **kwargs)



def get_summary_preset(name):
    """Return the :class:`SummaryPreset` describing one canonical summary sheet.

    The preset is the single source of truth for a sheet's column names, key
    columns and sort order, so consumers validate against it instead of
    hard-coding a schema.
    """
    from ._summary import get_summary_preset as _get_summary_preset

    return _get_summary_preset(name)


def summary_contract(preset=None):
    """A preset's declared row contract as a table (unit, quantity, definition per column).

    Without ``preset``, one row per preset: grain, identity and time axis. See
    :func:`vaft.database._summary.summary_contract`.
    """
    from ._summary import summary_contract as _summary_contract

    return _summary_contract(preset)


def export(shot, source=None, *, backend, output=None, overwrite=False, occurrence=0,
           cache="auto", transport="auto", cache_max=None):
    """Export one shot from an HSDS source as portable local files.

    ``backend`` is one name or several of ``imas-hdf5``, ``imas-nc``,
    ``omas-json``, ``omas-hdf5``, ``omas-nc`` and ``geqdsk``. Artifacts go
    directly under ``output`` (default: the current directory) as
    ``<family>_<shot>.<ext>``, or ``imas_<shot>_hdf5/`` and ``geqdsk_<shot>/``
    for the directory backends. Existing artifacts are refused unless
    ``overwrite=True``; every check runs before anything is downloaded.

    The shot is staged once however many backends are requested. ``imas-hdf5``
    is a copy of that staged entry, with no ODS round-trip; the converted
    backends read occurrence 0 only and refuse a shot that stores others.
    IDS are read in the DD version they were stored with (the newest, when
    stages wrote different minor versions); a mix of major versions is refused,
    and ``geqdsk`` requires DD 3 (DD 4 is COCOS 17).

    ``cache`` and ``cache_max`` are those of :func:`load`.

    Returns ``{backend: path}`` in the order requested.
    """
    from ._export import export as _export

    return _export(
        shot,
        source,
        backend=backend,
        output=output,
        overwrite=overwrite,
        occurrence=occurrence,
        cache=cache,
        transport=transport,
        cache_max=cache_max,
    )


def export_summary(df, path, *, mode="replace", key_columns=None, replace_groups=None):
    """Serialize or upsert an already-generated summary DataFrame."""
    from ._summary import export_summary as _export_summary

    return _export_summary(
        df,
        path,
        mode=mode,
        key_columns=key_columns,
        replace_groups=replace_groups,
    )


def __getattr__(name: str):
    # Composing two sources is an explicit request, never something `load` does
    # on its own: each source answers for itself, so a shot missing from the
    # optional `impa` source is not mistaken for an incomplete baseline. The
    # helper is exposed here so asking for it is as
    # easy as asking for one source, not so that anything does it implicitly.
    if name in {"patch_acquisition_time", "verify_acquisition_time_patch"}:
        value = getattr(import_module(".metadata", __name__), name)
        globals()[name] = value
        return value
    if name in {"analyze_history_tables", "acquisition_time_audit", "build_history_tables", "collect_history", "select_history_states", "acquisition_calendar", "backfill_candidates", "shot_inventory", "summary_coverage", "inventory_join", "history_records", "history_gaps", "write_history_snapshot", "read_history_snapshot"}:
        value = getattr(import_module(".history", __name__), name)
        globals()[name] = value
        return value
    if name == "compose":
        value = getattr(import_module(".composition", __name__), "compose")
        globals()[name] = value
        return value
    if name in __all__:
        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    # Plot adapters and their dd_*/extract_* twins (the Data Dictionary paths a
    # plot reads, and its undrawn view model):
    # resolved lazily so importing vaft.database pulls in neither the
    # plotting stack nor Matplotlib.
    if name.startswith(("plot_", "extract_", "dd_")) or name in ("available_plots", "stored_ids"):
        plotting = import_module(".plotting", __name__)
        try:
            value = getattr(plotting, name)
        except AttributeError:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
        globals()[name] = value
        return value
    # Preserve utility access patterns used by shipped notebooks and workflows.
    # High-level remote I/O still belongs to load/open/save above; these
    # compatibility attributes are deprecated at their implementation sites.
    for module_name in ("ods", "ids", "raw", "utils"):
        try:
            module = import_module(f".{module_name}", __name__)
        except Exception:
            continue
        if hasattr(module, name):
            value = getattr(module, name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # Listing the adapters needs the registry, which brings the plotting
    # stack in; a plain import never does -- only dir() pays for completion.
    names = set(globals()) | set(__all__)
    try:
        # Only what __getattr__ above resolves: the adapters and discovery,
        # not the plotting module's own helpers (render, extract, dd).
        names |= {
            name for name in dir(import_module(".plotting", __name__))
            if name.startswith(("plot_", "extract_", "dd_")) or name in ("available_plots", "stored_ids")
        }
    except Exception:  # pragma: no cover - the plotting stack is optional at dir() time
        pass
    return sorted(n for n in names if not n.startswith("_"))
