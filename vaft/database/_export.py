"""Export one HSDS shot as portable local files.

A shot on HSDS is a folder -- ``master.h5`` plus the IDS images it links to --
so ``hsget`` cannot fetch it whole. :func:`export` stages the canonical IMAS
HDF5 entry once, through the same cache and transport rules as
:func:`vaft.database.load`, and writes every requested backend from that one
local copy.

The IMAS and OMAS families are different formats even where they share an
extension: ``imas-hdf5`` is a native Data Entry directory, ``omas-hdf5`` one
OMAS file; ``imas-nc`` follows the IMAS netCDF convention, ``omas-nc`` is
OMAS's flat netCDF serialization.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Iterator, Literal
import uuid


#: backend -> (artifact name for a shot, whether it is a semantic conversion)
BACKENDS: dict[str, tuple[Callable[[int], str], bool]] = {
    "imas-hdf5": (lambda shot: f"imas_{shot}_hdf5", False),
    "imas-nc": (lambda shot: f"imas_{shot}.nc", True),
    "omas-json": (lambda shot: f"omas_{shot}.json", True),
    "omas-hdf5": (lambda shot: f"omas_{shot}.h5", True),
    "omas-nc": (lambda shot: f"omas_{shot}.nc", True),
    "geqdsk": (lambda shot: f"geqdsk_{shot}", True),
}

_DIRECTORY_BACKENDS = frozenset({"imas-hdf5", "geqdsk"})
_NETCDF_BACKENDS = frozenset({"imas-nc", "omas-nc"})
_OMAS_BACKENDS = frozenset({"omas-json", "omas-hdf5", "omas-nc"})


def _backends(backend: str | Iterable[str]) -> list[str]:
    names = [backend] if isinstance(backend, str) else list(backend)
    names = list(dict.fromkeys(names))
    if not names:
        raise ValueError(f"backend must name at least one of: {', '.join(BACKENDS)}")
    unknown = [name for name in names if name not in BACKENDS]
    if unknown:
        raise ValueError(
            f"Unknown export backend(s) {', '.join(map(repr, unknown))}; "
            f"choose from: {', '.join(BACKENDS)}"
        )
    return names


def _require_netcdf(names: list[str]) -> None:
    requested = [name for name in names if name in _NETCDF_BACKENDS]
    if not requested:
        return
    try:
        import netCDF4  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"Export backend(s) {', '.join(requested)} need the netCDF4 package; "
            "install it with `pip install netCDF4`."
        ) from error


def _target_exists(target: Path, *, backend: str, overwrite: bool) -> bool:
    """Check the directory entry itself and reject unsafe overwrites."""
    try:
        mode = target.lstat().st_mode
    except FileNotFoundError:
        return False
    if not overwrite or stat.S_ISLNK(mode):
        return True
    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
        raise OSError(errno.EINVAL, "Refusing to overwrite a special file", target)
    if backend in _DIRECTORY_BACKENDS:
        if not stat.S_ISDIR(mode):
            raise NotADirectoryError(errno.ENOTDIR, f"{backend} requires a directory", target)
    elif stat.S_ISDIR(mode):
        raise IsADirectoryError(errno.EISDIR, f"{backend} requires a regular file", target)
    return True


@contextmanager
def _atomic(target: Path, *, backend: str, overwrite: bool) -> Iterator[Path]:
    """Yield a hidden sibling path; move it onto ``target`` only on success.

    A failed backend leaves neither a partial artifact nor a damaged previous
    one. The partial keeps the target's name as its suffix, because the
    writers choose their format from the extension. On overwrite the previous
    artifact is renamed aside first and deleted only once the new one is in
    place, so a failed swap (a locked file on Windows) restores it.
    """
    token = uuid.uuid4().hex[:12]
    partial = target.with_name(f".{token}.partial.{target.name}")
    previous = target.with_name(f".{token}.previous.{target.name}")
    aside = swapped = False
    try:
        yield partial
        if not partial.exists():
            raise RuntimeError(f"export backend wrote nothing for {target.name}")
        if _target_exists(target, backend=backend, overwrite=overwrite):
            if not overwrite:
                raise FileExistsError(f"{target} already exists; pass overwrite=True")
            os.replace(target, previous)
            aside = True
        try:
            os.replace(partial, target)
            swapped = True
        except BaseException as error:
            if aside:
                try:
                    os.replace(previous, target)
                    aside = False
                except BaseException as restore_error:
                    raise RuntimeError(
                        f"Could not replace {target} and could not restore it; "
                        f"the previous artifact is kept at {previous}"
                    ) from restore_error
            raise error
    finally:
        _remove(partial)
        # Never delete the previous artifact while it is the only copy left.
        if swapped or not aside:
            _remove(previous)


def _remove(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()


def _version_key(version: str) -> tuple:
    return tuple(int(part) if part.isdigit() else -1 for part in version.split("."))


def _stored_dd_version(entry: Path) -> str:
    """The IMAS DD version to read a staged entry's IDS with.

    Read from each IDS's own ``ids_properties.version_put.data_dictionary``:
    ``master.h5`` carries no version, and ``dataset_description`` -- the only
    place the generic local detector looks -- does not exist from DD 4.1.
    ``main`` is a union of IDS written by different stages, so minor versions
    may differ; IMAS-Python reads those across a minor step, and the newest is
    used. No version, or IDS from different major versions, is refused:
    export never converts across a major DD version (COCOS changes there).
    """
    import h5py

    field = "ids_properties&version_put&data_dictionary"
    versions: dict[str, list[str]] = {}
    with h5py.File(entry / "master.h5", "r") as master:
        for key in master:
            if not isinstance(master.get(key, getlink=True), h5py.ExternalLink):
                continue
            group = master[key]
            if field in group:
                value = group[field][()]
                value = value.decode() if isinstance(value, bytes) else str(value)
                if value:
                    versions.setdefault(value, []).append(key)
    if not versions:
        raise ValueError(
            "Could not read the IMAS DD version from any stored IDS "
            f"({field}); refusing to guess one for the converted backends"
        )
    majors = {version.split(".", 1)[0] for version in versions}
    if len(majors) > 1:
        detail = "; ".join(f"{version}: {', '.join(sorted(keys))}" for version, keys in sorted(versions.items()))
        raise ValueError(
            f"Stored IDS were put with different major IMAS DD versions ({detail}); "
            "export does not convert across a major DD version. Export 'imas-hdf5' for a lossless copy."
        )
    return max(versions, key=_version_key)


def _stored_ids(entry: Path, version: str) -> list[str]:
    """IDS names to convert from a staged entry, refusing anything a conversion would drop.

    ``master.h5`` links each stored IDS image by name, occurrence ``n > 0`` as
    ``<ids>_<n>``. The converted backends carry occurrence 0 of IDS the data
    dictionary ``version`` defines; any other stored link is an error rather
    than a silent omission -- including an IDS stored only at ``n > 0``.
    ``dataset_description``, which newer DDs intentionally omit, only warns.
    """
    import re
    import warnings

    import h5py
    import imas

    factory = imas.IDSFactory(version)
    names: set[str] = set()
    occurrences: dict[str, list[int]] = {}
    undefined: list[str] = []
    with h5py.File(entry / "master.h5", "r") as master:
        links = [
            key for key in master
            if isinstance(master.get(key, getlink=True), h5py.ExternalLink)
        ]
    for key in links:
        match = re.fullmatch(r"(?P<ids>.+)_(?P<occurrence>\d+)", key)
        if factory.exists(key):
            names.add(key)
        elif match and factory.exists(match["ids"]):
            occurrences.setdefault(match["ids"], []).append(int(match["occurrence"]))
        elif (match["ids"] if match else key) == "dataset_description":
            warnings.warn(
                f"dataset_description is not defined in IMAS DD {version}; "
                "the converted backends omit it (imas-hdf5 keeps it)",
                RuntimeWarning,
                stacklevel=3,
            )
        else:
            undefined.append(key)
    problems = []
    if occurrences:
        detail = "; ".join(f"{name}: {sorted(values)}" for name, values in sorted(occurrences.items()))
        problems.append(f"IDS occurrences other than 0 ({detail})")
    if undefined:
        problems.append(f"IDS not defined in IMAS DD {version} ({', '.join(sorted(undefined))})")
    if problems:
        raise ValueError(
            "This shot stores " + " and ".join(problems) + ", which the converted "
            "backends cannot carry. Export 'imas-hdf5' for a lossless copy."
        )
    return sorted(names)


def _write_geqdsk(ods: Any, shot: int, directory: Path) -> None:
    from vaft.data.eqdsk import from_omas, geqdsk_filenames, write_geqdsk

    count = len(ods["equilibrium.time_slice"]) if "equilibrium.time_slice" in ods else 0
    if not count:
        raise ValueError(f"Shot {shot} has no equilibrium time slices to write as GEQDSK")
    times = []
    for index in range(count):
        key = f"equilibrium.time_slice.{index}.time"
        times.append(float(ods[key]) if key in ods else float(ods["equilibrium.time"][index]))
    directory.mkdir()
    for index, name in enumerate(geqdsk_filenames(shot, times)):
        write_geqdsk(from_omas(ods, index), directory / name)


def export(
    shot: int,
    source: str | None = None,
    *,
    backend: str | Iterable[str],
    output: str | Path | None = None,
    overwrite: bool = False,
    occurrence: int = 0,
    cache: str | Path = "auto",
    transport: Literal["auto", "canonical", "h5image"] = "auto",
    cache_max: int | str | None = None,
) -> dict[str, Path]:
    """Implementation of :func:`vaft.database.export`."""
    from vaft.compat import temporary_directory

    from . import staging
    from ._local import _read_occurrence
    from .sources import resolve

    names = _backends(backend)
    semantic = [name for name in names if BACKENDS[name][1]]
    if _read_occurrence(occurrence) != 0:
        raise ValueError(
            f"occurrence={occurrence!r} is not supported; export reads occurrence 0 "
            "('imas-hdf5' copies every stored occurrence as it is)"
        )
    directory = resolve(source)
    shot = int(shot)
    root = Path(Path.cwd() if output is None else output).expanduser()
    targets = {name: root / BACKENDS[name][0](shot) for name in names}
    existing = [
        str(path) for name, path in targets.items()
        if _target_exists(path, backend=name, overwrite=overwrite)
    ]
    if existing and not overwrite:
        raise FileExistsError(
            f"Export target(s) already exist: {', '.join(existing)}; pass overwrite=True"
        )
    _require_netcdf(names)
    root.mkdir(parents=True, exist_ok=True)

    with temporary_directory(prefix="vaft_export_") as scratch:
        entry = scratch / str(shot)
        entry.mkdir()
        staging.stage_imas_shot(
            directory, shot, entry, requested_ids=None, cache=cache, transport=transport,
            cache_max=cache_max,
        )
        version = _stored_dd_version(entry) if semantic else None
        if "geqdsk" in names and version.split(".", 1)[0] != "3":
            # from_omas assumes DD3's COCOS 11; DD4 stores COCOS 17, so psi
            # would be written with the opposite sign.
            raise ValueError(
                f"GEQDSK export needs a DD 3 shot; this one is stored in IMAS DD {version} "
                "(COCOS 17), which would flip psi. Export the other backends instead."
            )
        ids_names = _stored_ids(entry, version) if semantic else []

        ods = None
        needs_omas = not _OMAS_BACKENDS.isdisjoint(names)
        if needs_omas or "geqdsk" in names:
            from vaft.imas.omas_imas import load_omas_imas

            # As vaft.database.load does: naming the stored IDS keeps OMAS from
            # listing structures from its own DD table, which ends at 3.41.0
            # and would refuse a DD4 shot.
            ods = load_omas_imas(
                uri="imas:hdf5?path=" + str(entry),
                imas_version=version,
                occurrence={},
                consistency_check=False,
                verbose=False,
                available_ids=ids_names,
            )
            # The loader can skip failed reads. Check before defaults can
            # recreate a missing dataset_description or any backend writes.
            if needs_omas:
                missing = sorted(set(ids_names).difference(ods.keys()))
                if missing:
                    raise ValueError(
                        f"Cannot export shot {shot} to OMAS: stored IDS missing "
                        f"from the ODS at occurrence 0: {', '.join(missing)}"
                    )
            ods["dataset_description.data_entry.user"] = str(directory)
            ods.setdefault("dataset_description.data_entry.pulse", shot)
            ods.setdefault("dataset_description.data_entry.run", 0)

        for name in names:
            with _atomic(targets[name], backend=name, overwrite=overwrite) as partial:
                if name == "imas-hdf5":
                    shutil.copytree(entry, partial)
                elif name == "imas-nc":
                    from vaft.imas import _copy_entry

                    _copy_entry("imas:hdf5?path=" + str(entry), partial, ids_names, version, occurrence=0)
                elif name == "geqdsk":
                    _write_geqdsk(ods, shot, partial)
                else:
                    from vaft.omas import save as save_ods

                    save_ods(ods, partial)
    return dict(targets)


__all__ = ["BACKENDS", "export"]
