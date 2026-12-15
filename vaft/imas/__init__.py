"""Local IMAS importer and writer, and the native-IMAS plotting adapters.

Low-level OMAS--IMAS conversion machinery intentionally stays private in
``omas_imas``.  The public API detects local source formats automatically.

Plotting adapters (``plot_<canonical-stem>``, ``available_plots``,
``normalize_entries``, ``IDSEntry``) and their ``dd_<stem>``/``extract_<stem>``
twins live in ``.plotting`` / ``.access`` and are resolved lazily, so
importing ``vaft.imas`` does not pull in Matplotlib.
"""

from pathlib import Path

from ..database._local import IMASHandle
from .omas_imas import IMAS_DD_VERSION_CONVERSION

__all__ = ["IMASHandle", "load", "save", "to_equilibrium", "IMAS_DD_VERSION_CONVERSION"]

_PLOTTING_NAMES = frozenset({"available_plots", "compose", "normalize_entries", "render_plot", "plotting"})
_ACCESS_NAMES = frozenset({"IDSEntry"})
_PLOTTING_EXPORTS: frozenset | None = None


def _plotting_exports() -> frozenset:
    global _PLOTTING_EXPORTS
    if _PLOTTING_EXPORTS is None:
        from importlib import import_module

        _PLOTTING_EXPORTS = frozenset(import_module(".plotting", __name__).__all__)
    return _PLOTTING_EXPORTS


def __getattr__(name):
    # import_module rather than ``from . import``: the latter probes the
    # package attribute first, which would re-enter this hook.
    from importlib import import_module

    if name in _ACCESS_NAMES:
        value = getattr(import_module(".access", __name__), name)
    elif name in _PLOTTING_NAMES or name.startswith(("plot_", "dd_", "extract_")):
        plotting = import_module(".plotting", __name__)
        if name == "plotting":
            value = plotting
        elif name == "render_plot":
            value = plotting.render
        elif name in _plotting_exports() or name in _PLOTTING_NAMES:
            value = getattr(plotting, name)
        else:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | _ACCESS_NAMES | _PLOTTING_NAMES | _plotting_exports())


def load(source, *, imas_version=None):
    """Open any supported local artifact as a native IMAS context manager."""
    from ..database._local import open_imas

    return open_imas(source, imas_version=imas_version)


def _occurrence_for(occurrence, ids_name: str) -> int:
    if occurrence is None:
        return 0
    if isinstance(occurrence, int):
        return occurrence
    return int(occurrence.get(ids_name, occurrence.get("*", 0)))


def _project_handle_for_save(handle: IMASHandle):
    """Require every native source IDS to survive the occurrence 0 projection."""
    import imas

    ods = handle.to_omas()  # Also opens a lazy handle and populates handle.ids.
    if handle.info.converted:
        return ods

    if handle.info.format == "imas_hdf5":
        # A master key may encode <ids>_<occurrence>. Prefer exact DD names
        # and keep unknown keys intact so they cannot silently disappear.
        factory = imas.IDSFactory(handle.info.imas_version)
        source_ids = set()
        for key in handle.ids:
            name, _, suffix = key.rpartition("_")
            if suffix.isdecimal() and not factory.exists(key) and factory.exists(name):
                source_ids.add(name)
            else:
                source_ids.add(key)
    else:
        source_ids = set(handle.ids)

    missing = source_ids.difference(ods.keys())
    if missing:
        raise ValueError(
            "Cannot save IMASHandle because the occurrence 0 projection is missing "
            f"source IDS {', '.join(sorted(missing))}. "
            "The occurrence argument selects the destination only."
        )
    return ods


def _copy_entry(source_uri, target, ids_names, dd_version, *, occurrence=None):
    """Copy native IDS from one IMAS Data Entry into a new IMAS netCDF file.

    No ODS round-trip: each IDS is read and put through IMAS-Python's own
    backends, so the netCDF follows the IMAS convention, not OMAS's.
    """
    import imas

    target_path = Path(target)
    with imas.DBEntry(source_uri, "r", dd_version=dd_version) as source_entry:
        mode = "x" if not target_path.exists() else "w"
        with imas.DBEntry(str(target_path), mode, dd_version=dd_version) as target_entry:
            for name in ids_names:
                try:
                    occurrence_value = _occurrence_for(occurrence, name)
                    target_entry.put(source_entry.get(name, occurrence_value), occurrence_value)
                except Exception as exc:
                    # Newer public DDs intentionally omit legacy
                    # dataset_description; do not make a valid IDS export
                    # fail because that image is unavailable.
                    if name != "dataset_description":
                        raise RuntimeError(f"Could not export IDS {name!r} to {target_path}") from exc
    return target_path


def save(data, target, *, imas_version=None, occurrence=None):
    """Write OMAS, native IDS, or an IMAS handle to local IMAS HDF5/NetCDF."""
    import imas
    from ..database._local import IMASHandle
    from .omas_imas import save_omas_imas

    target_path = Path(target).expanduser()
    version = imas_version or IMAS_DD_VERSION_CONVERSION
    if isinstance(data, IMASHandle):
        data = _project_handle_for_save(data)

    if isinstance(data, imas.ids_toplevel.IDSToplevel):
        if target_path.suffix.lower() == ".nc":
            uri = str(target_path)
            mode = "x" if not target_path.exists() else "w"
        else:
            target_path.mkdir(parents=True, exist_ok=True)
            uri = "imas:hdf5?path=" + str(target_path)
            mode = "x" if not (target_path / "master.h5").exists() else "w"
        with imas.DBEntry(uri, mode, dd_version=version) as entry:
            ids_name = data.metadata.name
            entry.put(data, _occurrence_for(occurrence, ids_name))
        return target_path

    if target_path.suffix.lower() == ".nc":
        # Convert through a temporary HDF5 entry, then copy each native IDS into
        # IMAS-Python's netCDF backend.
        # Not tempfile.TemporaryDirectory: imas_core's HDF5 backend keeps large
        # IDS files open after DBEntry.close() returns, so on Windows cleanup
        # raises WinError 32 and fails a save that has already succeeded.
        from ..compat import temporary_directory

        with temporary_directory(prefix="vaft-imas-save-") as root:
            save_omas_imas(
                data,
                occurrence=occurrence or {},
                imas_version=version,
                new=True,
                verbose=False,
                uri="imas:hdf5?path=" + str(root),
            )
            # Image filenames encode non-zero occurrences (for example,
            # ``equilibrium_2.h5``), so derive native IDS names from the ODS
            # roots rather than parsing staging filenames.
            _copy_entry(
                "imas:hdf5?path=" + str(root),
                target_path,
                sorted(data.keys()),
                version,
                occurrence=occurrence,
            )
        return target_path

    target_path.mkdir(parents=True, exist_ok=True)
    save_omas_imas(
        data,
        occurrence=occurrence or {},
        imas_version=version,
        new=not (target_path / "master.h5").exists(),
        verbose=False,
        uri="imas:hdf5?path=" + str(target_path),
    )
    return target_path


def to_equilibrium(source, *, time_index=0, profile_index=0, convention=None):
    """Adapt an IMAS handle (or converted native IDS) for scientific algorithms."""
    from vaft.process.equilibrium import as_equilibrium

    return as_equilibrium(
        source, time_index=time_index, profile_index=profile_index, convention=convention
    )
