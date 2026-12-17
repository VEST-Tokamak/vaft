"""Local IMAS importer and writer, and the native-IMAS plotting adapters.

Low-level OMAS--IMAS conversion machinery intentionally stays private in
``omas_imas``.  The public API detects local source formats automatically.

Plotting adapters (``plot_<canonical-stem>``, ``available_plots``,
``normalize_entries``, ``IDSEntry``) and their ``dd_<stem>``/``extract_<stem>``
twins live in ``.plotting`` / ``.access`` and are resolved lazily, so
importing ``vaft.imas`` does not pull in Matplotlib.
"""

import os
import stat
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from .._occurrence import _occurrence_map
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


def _validate_occurrence(occurrence):
    """Validate all values while keeping None, scalars and mappings distinct."""
    from collections.abc import Mapping

    if occurrence is None:
        return None
    validated = _occurrence_map(occurrence)
    return validated if isinstance(occurrence, Mapping) else validated["*"]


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
    expected = {}
    with imas.DBEntry(source_uri, "r", dd_version=dd_version) as source_entry:
        mode = "x" if not target_path.exists() else "w"
        with imas.DBEntry(str(target_path), mode, dd_version=dd_version) as target_entry:
            for name in ids_names:
                # Newer DDs omit this legacy IDS. Actual read and write
                # failures for a defined IDS must still abort the copy.
                if name == "dataset_description" and not source_entry.factory.exists(name):
                    continue
                try:
                    occurrence_value = _occurrence_for(occurrence, name)
                    target_entry.put(source_entry.get(name, occurrence_value), occurrence_value)
                    expected[name] = occurrence_value
                except Exception as exc:
                    raise RuntimeError(f"Could not export IDS {name!r} to {target_path}") from exc
    _verify_netcdf(target_path, dd_version, expected)
    return target_path


def _verify_netcdf(staged: Path, dd_version, expected: dict[str, int]):
    """Reopen the closed file and check each intended IDS occurrence before publication."""
    import imas

    if not expected:
        raise RuntimeError("No IDS to publish in staged NetCDF")
    try:
        with imas.DBEntry(str(staged), "r", dd_version=dd_version) as entry:
            available = {name: entry.list_all_occurrences(name) for name in expected}
    except Exception as exc:
        raise RuntimeError(f"Could not verify staged NetCDF {staged}") from exc
    for name, index in expected.items():
        if index not in available[name]:
            raise RuntimeError(f"Missing IDS {name!r} occurrence {index} in staged NetCDF {staged}")


@contextmanager
def _staged_netcdf(target: Path):
    """Publish a closed NetCDF file on the same filesystem as the referent."""
    target = target.resolve()
    with TemporaryDirectory(dir=target.parent, prefix=".vaft-") as root, ExitStack() as locks:
        staged = Path(root) / "entry.nc"
        yield staged

        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISDIR(mode):
                raise IsADirectoryError(str(target))
            if not stat.S_ISREG(mode):
                raise OSError(f"Not a regular file: {target}")
            # POSIX rename ignores the advisory file lock used by HDF5.
            # Keep our lock through replacement. Windows enforces sharing itself.
            if os.name == "posix":
                import fcntl

                previous = locks.enter_context(target.open("r+b"))
                fcntl.flock(previous, fcntl.LOCK_EX | fcntl.LOCK_NB)
            staged.chmod(stat.S_IMODE(mode))
        os.replace(staged, target)


def save(data, target, *, imas_version=None, occurrence=None):
    """Write OMAS, native IDS, or an IMAS handle to local IMAS HDF5/NetCDF.

    For a native IDS in an existing HDF5 entry, an explicit ``occurrence``
    (an integer including zero, or a mapping) updates only the selected IDS
    occurrence. Omitting ``occurrence`` or passing ``None`` replaces the entire
    entry with the native IDS at occurrence zero.

    NetCDF saves replace the entire file even when ``occurrence`` is explicit.
    """
    occurrence = _validate_occurrence(occurrence)

    import imas

    from ..database._local import IMASHandle
    from .omas_imas import save_omas_imas

    target_path = Path(target).expanduser()
    version = imas_version or IMAS_DD_VERSION_CONVERSION
    if isinstance(data, IMASHandle):
        data = _project_handle_for_save(data)

    if isinstance(data, imas.ids_toplevel.IDSToplevel):
        ids_name = data.metadata.name
        index = _occurrence_for(occurrence, ids_name)
        is_netcdf = target_path.suffix.lower() == ".nc"
        if is_netcdf:
            output = _staged_netcdf(target_path)
            mode = "x"
        else:
            target_path.mkdir(parents=True, exist_ok=True)
            output = nullcontext("imas:hdf5?path=" + str(target_path))
            if (target_path / "master.h5").exists():
                mode = "a" if occurrence is not None else "w"
            else:
                mode = "x"
        with output as uri:
            with imas.DBEntry(str(uri), mode, dd_version=version) as entry:
                entry.put(data, index)
            if is_netcdf:
                _verify_netcdf(uri, version, {ids_name: index})
        return target_path

    if target_path.suffix.lower() == ".nc":
        # Convert through a temporary HDF5 entry, then copy each native IDS into
        # IMAS-Python's netCDF backend.
        # Not tempfile.TemporaryDirectory: imas_core's HDF5 backend keeps large
        # IDS files open after DBEntry.close() returns, so on Windows cleanup
        # raises WinError 32 and fails a save that has already succeeded.
        from ..compat import temporary_directory

        with (
            _staged_netcdf(target_path) as staged,
            temporary_directory(prefix="vaft-imas-save-") as root,
        ):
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
                staged,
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
