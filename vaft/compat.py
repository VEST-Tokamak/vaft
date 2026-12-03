"""Runtime compatibility helpers for dependency and platform differences.

Two kinds of difference are absorbed here, and nowhere else in VAFT:

* **Dependency API drift** -- NumPy/SciPy renames that would otherwise force
  every call site to branch on a version.
* **Platform differences** -- the handful of places where POSIX and Windows do
  not behave the same. Windows is a first-class VAFT platform, so these are
  resolved once, in named helpers that document *why* the platforms differ,
  rather than by scattering ``os.name`` checks through the codebase.
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib.abc
import logging
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import threading
from typing import Iterator
import warnings

IS_WINDOWS = os.name == "nt"

_RUNTIME_PATCH_APPLIED = False
__all__ = [
    "IS_WINDOWS",
    "trapz_compat",
    "cumtrapz_compat",
    "apply_runtime_compat_patches",
    "ensure_home_environment",
    "user_home",
    "executable_suffixes",
    "executable_candidates",
    "resolve_executable",
    "is_executable",
    "reopenable_temporary_file",
    "remove_directory",
    "temporary_directory",
    "short_temporary_directory",
    "ensure_imas_core_libnsl",
    "explain_imas_core_import_error",
]


def trapz_compat(y, x=None, dx=1.0, axis: int = -1):
    """Evaluate trapezoidal integration across NumPy versions."""
    import numpy as np

    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return trapezoid(y, x=x, dx=dx, axis=axis)

    legacy_trapz = getattr(np, "trapz", None)
    if legacy_trapz is not None:
        return legacy_trapz(y, x=x, dx=dx, axis=axis)

    from scipy import integrate

    scipy_trapezoid = getattr(integrate, "trapezoid", None)
    if scipy_trapezoid is not None:
        return scipy_trapezoid(y, x=x, dx=dx, axis=axis)

    raise AttributeError("No trapezoidal integration function is available")


def cumtrapz_compat(y, x=None, dx=1.0, axis: int = -1, initial=0.0):
    """Evaluate cumulative trapezoidal integration across SciPy versions."""
    from scipy import integrate

    cumulative = getattr(integrate, "cumulative_trapezoid", None)
    if cumulative is None:
        cumulative = getattr(integrate, "cumtrapz", None)
    if cumulative is None:
        raise AttributeError(
            "Neither scipy.integrate.cumulative_trapezoid nor scipy.integrate.cumtrapz is available"
        )
    return cumulative(y, x=x, dx=dx, axis=axis, initial=initial)


def user_home() -> Path:
    """Return the user's home directory on any platform.

    ``Path.home()`` already consults ``USERPROFILE`` on Windows, so this is a
    thin wrapper. It exists so callers have one obvious answer instead of
    reaching for ``os.environ["HOME"]``, which does not exist on a stock
    Windows install.
    """
    return Path.home()


def ensure_home_environment() -> str | None:
    """Set ``HOME`` from the platform home on native Windows when absent.

    Several dependencies read ``os.environ["HOME"]`` unguarded -- notably
    ``omas.omas_imas``, which evaluates it in a *default argument* and so
    raises ``KeyError: 'HOME'`` at import time, before any VAFT code runs and
    with a traceback that says nothing about the real problem.
    """
    if "HOME" in os.environ:
        return os.environ["HOME"]
    if not IS_WINDOWS:
        # A POSIX system without $HOME is unusual enough that guessing would
        # hide a real problem; report nothing and let the caller fail loudly.
        return None
    home = str(user_home())
    os.environ["HOME"] = home
    return home


#: Filename suffixes Windows will start directly, most preferred first.
#:
#: Deliberately *not* ``PATHEXT``. The stock value on a Windows host also lists
#: ``.VBS``, ``.JS``, ``.WSH`` and ``.MSC``; resolving ``$GPECHOME/bin/dcon.vbs``
#: as a stability solver is both nonsense and an attack surface. ``PATHEXT`` is
#: also process-mutable, which would make external-code resolution depend on the
#: caller's environment rather than on what is installed.
_WINDOWS_EXECUTABLE_SUFFIXES = (".exe", ".bat", ".cmd")


def executable_suffixes() -> tuple[str, ...]:
    """Return the suffixes this platform appends when launching a program.

    Empty on POSIX, where a program is whatever the execute bit says it is.

    ``IS_WINDOWS`` is read here rather than captured at import time so that the
    Windows resolution path can be exercised from a POSIX test run, which is the
    only way the CI Linux leg can cover it at all.
    """
    return _WINDOWS_EXECUTABLE_SUFFIXES if IS_WINDOWS else ()


def executable_candidates(path: str | Path) -> tuple[Path, ...]:
    """Return the filenames that could satisfy a request for ``path``.

    VAFT records external-code executables by their POSIX names -- ``bin/dcon``,
    ``bin/chease`` -- because that is what the upstream projects, the notebooks
    and the workflow configuration all say. A native Windows build of the same
    code is ``bin\\dcon.exe``, so the documented name has to resolve to it.

    The bare name comes *last*: a tree holding both ``dcon`` and ``dcon.exe`` is
    a cross-build, and the native executable is the one Windows can start.

    Suffixes are appended with ``with_name``, never ``with_suffix``. An operator
    who pins ``CHEASEConfig(executable="chease-3.1")`` means that file;
    ``with_suffix`` would silently rewrite it to ``chease.exe``.
    """
    base = Path(path)
    suffixes = executable_suffixes()
    if not suffixes or base.suffix.lower() in suffixes:
        return (base,)
    return (*(base.with_name(base.name + suffix) for suffix in suffixes), base)


def resolve_executable(path: str | Path) -> Path | None:
    """Return the file that satisfies ``path`` on this platform, or ``None``."""
    for candidate in executable_candidates(path):
        if candidate.is_file():
            return candidate
    return None


def is_executable(path: str | Path) -> bool:
    """Report whether this platform can start ``path`` as a program.

    On POSIX this is the execute bit, unchanged.

    On Windows ``os.access(path, os.X_OK)`` answers a question nobody asked: it
    is true for *every* readable file, so a POSIX build dropped into a Windows
    installation passes every check VAFT makes and then fails inside
    ``CreateProcess`` as an opaque ``WinError 193``. Windows decides what is
    executable by the filename suffix, with the PE ``MZ`` header as the fallback
    for a file whose suffix says nothing.
    """
    candidate = Path(path)
    if not candidate.is_file():
        return False
    if not IS_WINDOWS:
        return os.access(candidate, os.X_OK)
    if candidate.suffix.lower() in executable_suffixes():
        return True
    try:
        with candidate.open("rb") as handle:
            return handle.read(2) == b"MZ"
    except OSError:
        return False


@contextmanager
def reopenable_temporary_file(
    *, suffix: str = "", prefix: str = "vaft-"
) -> Iterator[Path]:
    """Yield a path to a temporary file another library may open by name.

    ``tempfile.NamedTemporaryFile`` cannot be used for this on Windows: the
    handle it holds is exclusive, so any library that takes a *path* and opens
    it itself -- ``omas.ODS.load`` and ``ODS.save`` among them -- fails with
    ``PermissionError: [Errno 13]``. POSIX allows the second open, which is
    why this only ever showed up on Windows.

    The file is created inside a private temporary directory and left closed,
    so the caller writes to it and hands the path on freely. Cleanup goes
    through :func:`temporary_directory` rather than ``TemporaryDirectory``
    directly: the consumer that opened the payload by name may still be
    holding it -- ``h5py`` and ``imas_core`` both do -- and a raw cleanup
    would then raise the very sharing violation this helper exists to avoid.
    """
    with temporary_directory(prefix=prefix) as scratch:
        yield scratch / f"payload{suffix}"


def remove_directory(path: str | Path, *, missing_ok: bool = True) -> bool:
    """Delete a directory tree; return whether it is now gone.

    POSIX unlinks a file that is still open, so a tree can always be removed.
    Windows refuses with ``WinError 32`` while any handle remains, and not
    every handle is VAFT's to close: ``imas_core``'s HDF5 backend keeps large
    IDS files open even after ``DBEntry.close()`` returns.

    Rather than crash a caller that has already finished its work, report the
    failure through the return value and leave the remains to the operating
    system's temporary-file reaper. Callers that genuinely require the removal
    can act on ``False``; most only need not to raise.
    """
    target = Path(path)
    if not target.exists():
        return bool(missing_ok)
    try:
        shutil.rmtree(target)
        return True
    except FileNotFoundError:
        # Something else removed it between the check above and the call --
        # a sibling stage, or the system's temp reaper. The tree is gone,
        # which is all this function promises.
        return True
    except OSError:
        if not IS_WINDOWS:
            # On POSIX this is a real bug, not a platform quirk. Silencing it
            # would hide it.
            raise
        shutil.rmtree(target, ignore_errors=True)
        return not target.exists()


@contextmanager
def temporary_directory(*, prefix: str = "vaft-") -> Iterator[Path]:
    """Like ``tempfile.TemporaryDirectory``, but never raises on cleanup.

    ``TemporaryDirectory.cleanup`` propagates the Windows sharing violation
    described in :func:`remove_directory`, which turns a foreign library's
    leaked handle into a failure of otherwise-complete VAFT work.

    Cleanup runs in a ``finally``, so anything raised there would *replace* an
    exception raised by the body and hide the real cause. A POSIX failure is
    still a genuine bug, so it is reported as a warning rather than swallowed
    outright -- visible, but never at the cost of the caller's own error.
    """
    scratch = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield scratch
    finally:
        try:
            remove_directory(scratch)
        except OSError as error:
            warnings.warn(
                f"Could not remove the temporary directory {scratch}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )


def _short_scratch_roots() -> tuple[Path, ...]:
    """Candidate parents for a length-budgeted scratch directory, shortest first.

    ``tempfile.gettempdir()`` is tried first so ``TMPDIR`` is still honoured,
    but it is frequently the longest of these: macOS points it at a per-session
    ``/var/folders/<2>/<28>/T`` and CI runners nest it under the workspace.
    """
    candidates = [Path(tempfile.gettempdir())]
    if IS_WINDOWS:
        # %SystemDrive%\Temp is the conventional short scratch root, and the
        # drive letter itself is the shortest writable path that exists.
        system_drive = os.environ.get("SystemDrive", "C:")
        candidates.append(Path(f"{system_drive}\\Temp"))
    else:
        candidates.append(Path("/tmp"))
    candidates.append(user_home())

    seen: dict[str, Path] = {}
    for candidate in candidates:
        seen.setdefault(str(candidate), candidate)
    return tuple(sorted(seen.values(), key=lambda path: len(str(path))))


@contextmanager
def short_temporary_directory(
    *, max_length: int, prefix: str = "vaft-"
) -> Iterator[Path]:
    """Like :func:`temporary_directory`, but the path is at most *max_length*.

    Some consumers cannot accept an arbitrarily long path, and say so badly.
    Two kinds turn up:

    * **Fortran fixed-width buffers.** A ``character*N`` variable holding a
      filename truncates silently at N, and the failure then surfaces as
      whatever the truncated name fails to open -- an error naming the wrong
      problem entirely.
    * **Windows ``MAX_PATH``.** Still 260 by default, and long-path support is
      opt-in per machine, so a deep temporary directory can fail on Windows for
      a path that is unremarkable on POSIX.

    The default temporary directory is often the longest one available (see
    :func:`_short_scratch_roots`), so this searches the short roots too and
    uses the first that leaves room. It reports every candidate it rejected,
    because "no scratch directory is short enough" is otherwise very hard to
    act on.
    """
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")

    # mkdtemp appends the prefix plus eight random characters to the root.
    needed = len(prefix) + 8 + 1  # +1 for the separator
    rejected: list[str] = []
    for root in _short_scratch_roots():
        if len(str(root)) + needed > max_length:
            rejected.append(f"{root} ({len(str(root)) + needed} characters)")
            continue
        # A root short enough still has to exist and be writable, and on
        # Windows the shortest candidate is the least likely to: a stock
        # install has no %SystemDrive%\Temp and an unprivileged user cannot
        # create one. Treating mkdtemp's failure as this root's rather than
        # the caller's is what lets the search go on to the next.
        try:
            scratch = Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))
        except OSError as error:
            rejected.append(f"{root} ({error.strerror or error})")
            continue
        try:
            yield scratch
        finally:
            try:
                remove_directory(scratch)
            except OSError as error:
                warnings.warn(
                    f"Could not remove the temporary directory {scratch}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return
    raise RuntimeError(
        "No writable scratch directory fits within "
        f"{max_length} characters. Tried: {'; '.join(rejected)}. "
        "Set TMPDIR to a shorter path."
    )


# ---------------------------------------------------------------------------
# imas_core on Linux distributions without libnsl.so.1 (#2463)
# ---------------------------------------------------------------------------
#
# The imas_core 5.7.3 cp312 x86_64 wheel is the one manylinux2014 build of that
# release, and the libtirpc it bundles carries ``DT_NEEDED libnsl.so.1``. RHEL /
# Rocky / Alma 10 no longer ship that library, so the first ``imas.DBEntry``
# fails with ``ImportError: libnsl.so.1: cannot open shared object file``
# (iterorganization/IMAS-Core#122). The other 5.7.3 wheels (manylinux_2_28)
# and every 5.7.2 wheel bundle a libtirpc without that entry.
#
# libtirpc imports *no symbol* from libnsl; the entry only has to be satisfied.
# The dynamic loader satisfies a ``DT_NEEDED`` name with an object that is
# already loaded under that SONAME, so VAFT copies a libnsl the machine does
# have (``libnsl.so.3`` from the ``libnsl2`` package or conda-forge
# ``libnsl``), rewrites the copy's SONAME to ``libnsl.so.1`` -- same length, so
# one string in ``.dynstr`` changes and nothing else moves -- and loads it
# before imas_core is imported. The installed packages are never modified.

LIBNSL_SONAME = "libnsl.so.1"
_LIBNSL_DONOR_SONAMES = ("libnsl.so.3", "libnsl.so.2")
_LIBNSL_SHIM_DISABLE_ENV = "VAFT_DISABLE_LIBNSL_SHIM"

_PT_LOAD = 1
_PT_DYNAMIC = 2
_DT_NULL = 0
_DT_NEEDED = 1
_DT_STRTAB = 5
_DT_SONAME = 14

#: Outcome of the last :func:`ensure_imas_core_libnsl` call, consulted by
#: :func:`explain_imas_core_import_error` so the error can say what was tried.
_LIBNSL_SHIM_STATE: dict[str, str] = {}


def _elf_dynamic_strings(data) -> dict[int, list[tuple[int, str]]] | None:
    """Return ``{DT_NEEDED: [...], DT_SONAME: [...]}`` of a 64-bit LE ELF image.

    Each entry is ``(file offset of the string, string)``. ``None`` for anything
    that is not a little-endian ELF64 object with a dynamic section -- the only
    kind the affected imas_core wheels ship (x86_64 and aarch64).
    """
    if len(data) < 64 or bytes(data[:4]) != b"\x7fELF":
        return None
    if data[4] != 2 or data[5] != 1:  # ELFCLASS64, ELFDATA2LSB
        return None
    (phoff,) = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    loads: list[tuple[int, int, int]] = []
    dynamic: tuple[int, int] | None = None
    for index in range(phnum):
        start = phoff + index * phentsize
        if start + 56 > len(data):
            return None
        p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz = struct.unpack_from(
            "<IIQQQQ", data, start
        )
        if p_type == _PT_LOAD:
            loads.append((p_vaddr, p_filesz, p_offset))
        elif p_type == _PT_DYNAMIC:
            dynamic = (p_offset, p_filesz)
    if dynamic is None:
        return None

    entries: list[tuple[int, int]] = []
    offset, size = dynamic
    for start in range(offset, min(offset + size, len(data) - 15), 16):
        tag, value = struct.unpack_from("<qQ", data, start)
        if tag == _DT_NULL:
            break
        entries.append((tag, value))

    strtab = next((value for tag, value in entries if tag == _DT_STRTAB), None)
    if strtab is None:
        return None
    strtab_offset = None
    for vaddr, filesz, file_offset in loads:
        if vaddr <= strtab < vaddr + filesz:
            strtab_offset = strtab - vaddr + file_offset
            break
    if strtab_offset is None:
        return None

    result: dict[int, list[tuple[int, str]]] = {_DT_NEEDED: [], _DT_SONAME: []}
    for tag, value in entries:
        if tag not in result:
            continue
        start = strtab_offset + value
        if start >= len(data):
            return None
        end = data.find(b"\0", start)
        if end < 0:
            return None
        result[tag].append((start, bytes(data[start:end]).decode("ascii", "replace")))
    return result


def _elf_needed(path: Path) -> list[str]:
    """Return the ``DT_NEEDED`` names of ``path`` (empty when unreadable)."""
    import mmap

    try:
        with path.open("rb") as handle, mmap.mmap(
            handle.fileno(), 0, access=mmap.ACCESS_READ
        ) as image:
            strings = _elf_dynamic_strings(image)
    except (OSError, ValueError, struct.error):
        return []
    if strings is None:
        return []
    return [name for _offset, name in strings[_DT_NEEDED]]


def _imas_core_libs_directory() -> Path | None:
    """Locate the auditwheel ``imas_core.libs`` directory without importing it."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("imas_core")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for location in spec.submodule_search_locations:
        candidate = Path(location).parent / "imas_core.libs"
        if candidate.is_dir():
            return candidate
    return None


def _libnsl_search_directories() -> list[Path]:
    """Directories a donor libnsl may live in, the active environment first."""
    roots = [Path(sys.prefix)]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        roots.append(Path(conda_prefix))
    directories = [root / "lib" for root in roots]
    multiarch = f"/usr/lib/{os.uname().machine}-linux-gnu" if hasattr(os, "uname") else ""
    for extra in ("/usr/lib64", "/lib64", multiarch, "/usr/lib", "/lib"):
        if extra:
            directories.append(Path(extra))
    unique: list[Path] = []
    for directory in directories:
        if directory not in unique:
            unique.append(directory)
    return unique


def _shim_cache_directories() -> list[Path]:
    """The per-user cache first, then a per-uid directory under the temp root.

    The temp fallback serves read-only or absent homes (cluster nodes,
    containers whose uid has no passwd entry, where ``Path.home()`` raises).
    """
    directories: list[Path] = []
    try:
        base = os.environ.get("XDG_CACHE_HOME") or str(user_home() / ".cache")
        directories.append(Path(base) / "vaft" / "compat")
    except (KeyError, RuntimeError, OSError):
        pass
    directories.append(Path(tempfile.gettempdir()) / f"vaft-compat-{os.getuid()}")
    return directories


def _private_directory(directory: Path) -> Path:
    """Create ``directory`` (mode 0700) and insist only this user can write it.

    A library is about to be loaded from here, so a directory another user owns
    or can write -- a pre-created ``/tmp/vaft-compat-<uid>`` -- must be refused,
    not trusted.
    """
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = directory.lstat()
    import stat

    if not stat.S_ISDIR(info.st_mode):
        raise OSError(f"{directory} is not a directory")
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise OSError(f"{directory} is not private to uid {os.getuid()}; refusing to load from it")
    return directory


def _build_soname_shim(donor: Path, soname: str, cache_directory: Path) -> Path:
    """Write a copy of ``donor`` whose SONAME is ``soname``; return its path.

    The copy is keyed by the donor's content, so a library upgrade produces a
    new shim instead of reusing a stale one, and a second process reuses the
    first one's file.
    """
    import hashlib

    data = bytearray(donor.read_bytes())
    strings = _elf_dynamic_strings(data)
    if strings is None or len(strings[_DT_SONAME]) != 1:
        raise ValueError(f"{donor} has no single SONAME to rewrite")
    offset, current = strings[_DT_SONAME][0]
    if len(current) != len(soname):
        raise ValueError(
            f"cannot rewrite SONAME {current!r} of {donor} to {soname!r} in place"
        )
    data[offset : offset + len(soname)] = soname.encode("ascii")

    digest = hashlib.sha256(data).hexdigest()[:16]
    _private_directory(cache_directory)
    target = cache_directory / f"{soname}.vaft-{digest}"
    # Reuse only a byte-identical file: a truncated or substituted one is rewritten.
    try:
        if target.read_bytes() == data:
            return target
    except OSError:
        pass
    handle, temporary = tempfile.mkstemp(dir=cache_directory, prefix=".shim-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.chmod(temporary, 0o755)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def ensure_imas_core_libnsl(
    *,
    libs_directory: Path | None = None,
    search_directories: list[Path] | None = None,
    cache_directory: Path | None = None,
    loader=None,
    soname: str = LIBNSL_SONAME,
    platform: str | None = None,
) -> str:
    """Make ``libnsl.so.1`` resolvable for imas_core before it is imported.

    Returns a short status: ``"not-linux"``, ``"disabled"``,
    ``"already-imported"``, ``"not-installed"``, ``"not-needed"``,
    ``"present"`` (the machine resolves it already), ``"shimmed"`` (VAFT
    loaded a renamed copy of a donor libnsl) or ``"missing"`` (nothing to build
    a shim from; the import will fail and
    :func:`explain_imas_core_import_error` says how to fix it).

    Never raises: it runs during ``import vaft`` and must not break code that
    never touches IMAS. Set ``VAFT_DISABLE_LIBNSL_SHIM=1`` to skip it.
    """
    def finish(status: str, detail: str = "") -> str:
        _LIBNSL_SHIM_STATE.clear()
        _LIBNSL_SHIM_STATE.update(status=status, detail=detail)
        return status

    if not (platform or sys.platform).startswith("linux"):
        return finish("not-linux")
    if os.environ.get(_LIBNSL_SHIM_DISABLE_ENV, "").strip() not in ("", "0"):
        return finish("disabled", f"{_LIBNSL_SHIM_DISABLE_ENV} is set")
    if libs_directory is None and "imas_core" in sys.modules:
        return finish("already-imported")
    import ctypes

    load = loader or (lambda name, **kwargs: ctypes.CDLL(name, **kwargs))

    try:
        libs = libs_directory or _imas_core_libs_directory()
        if libs is None:
            return finish("not-installed")
        if not any(
            soname in _elf_needed(candidate)
            for candidate in sorted(libs.glob("*.so*"))
            if candidate.is_file()
        ):
            return finish("not-needed")

        # The bundled libtirpc resolves it through its own $ORIGIN RPATH, so a
        # copy or symlink an operator dropped into imas_core.libs counts too.
        if (libs / soname).exists():
            return finish("present", str(libs / soname))
        try:
            load(soname)
            return finish("present", f"{soname} resolved by the dynamic loader")
        except OSError:
            pass

        directories = search_directories or _libnsl_search_directories()
        donors = [
            directory / name
            for name in _LIBNSL_DONOR_SONAMES
            for directory in directories
            if (directory / name).is_file()
        ]
        if not donors:
            searched = ", ".join(str(directory) for directory in directories)
            return finish("missing", f"no {soname} or {'/'.join(_LIBNSL_DONOR_SONAMES)} in {searched}")

        caches = [cache_directory] if cache_directory else _shim_cache_directories()
        errors: list[str] = []
        for donor in donors:
            shim = None
            for cache in caches:
                try:
                    shim = _build_soname_shim(donor.resolve(), soname, cache)
                    break
                except OSError as error:
                    errors.append(f"{cache}: {error}")
                except ValueError as error:
                    errors.append(str(error))
                    break
            if shim is None:
                continue
            # RTLD_LOCAL (ctypes' default): SONAME matching does not need the
            # global scope, and a libnsl2 donor depends on the *system*
            # libtirpc, which must not take over imas_core's bundled copy.
            try:
                load(str(shim))
            except OSError as error:
                errors.append(f"{shim}: {error}")
                continue
            logging.getLogger(__name__).info(
                "Loaded %s as %s for the imas_core wheel's bundled libtirpc (#2463).",
                donor,
                soname,
            )
            return finish("shimmed", f"{shim} (from {donor})")
        return finish("missing", "; ".join(errors))
    except Exception as error:  # noqa: BLE001 - must never break `import vaft`
        return finish("missing", f"{type(error).__name__}: {error}")


def explain_imas_core_import_error(error: BaseException) -> ImportError | None:
    """Return an actionable ImportError for a missing ``libnsl.so.1``, else ``None``.

    The raw loader message names the library but not why a stock install hits
    it or what to do. Callers ``raise explain_imas_core_import_error(e) from e``.
    """
    if LIBNSL_SONAME not in str(error):
        return None
    tried = _LIBNSL_SHIM_STATE.get("detail") or _LIBNSL_SHIM_STATE.get("status", "not run")
    return ImportError(
        f"imas_core cannot load {LIBNSL_SONAME}: {error}\n"
        "The imas_core 5.7.3 wheel for Python 3.12 on x86_64 bundles a libtirpc "
        f"that requires {LIBNSL_SONAME}, which RHEL/Rocky/Alma 10 and other recent "
        "distributions no longer ship (VAFT issue #2463, IMAS-Core#122). "
        f"VAFT's automatic workaround did not apply ({tried}).\n"
        "Fix (any one):\n"
        "  * conda install -c conda-forge libnsl   (VAFT then loads it automatically)\n"
        "  * install the system libnsl2 package (dnf install libnsl2)\n"
        "  * use Python 3.13/3.14, whose imas_core wheels do not need libnsl\n"
        "See install/README.md, 'imas_core and libnsl.so.1 on RHEL-family 10'."
    )


class _OmasRootLoggerGuard(importlib.abc.MetaPathFinder):
    """Keep the root logger level across the first import of ``omas``.

    OMAS compiles ``omas_cython`` with ``pyximport`` while ``omas.omas_utils``
    is imported, and pyximport parses a setuptools ``Distribution`` command
    line on *every* import -- even when the extension is already built.
    ``Distribution.parse_command_line`` then calls
    ``logging.getLogger().setLevel(logging.WARNING)``, silently undoing an
    application's ``logging.basicConfig(level=logging.INFO)``. The trigger is
    third-party and cannot be skipped, so the level is saved before the
    ``omas`` package executes and restored afterwards.

    Every spec handed out is wrapped, so a bare
    ``importlib.util.find_spec("omas")`` probe or a failed first import cannot
    use the guard up. The guard stays on ``sys.meta_path`` -- a free no-op once
    ``omas`` is in ``sys.modules`` -- because removing it would mutate a list
    another thread's import may be iterating. Not covered: pyximport stays
    installed after OMAS loads, so a later ``.pyx`` import elsewhere would
    reset the level again.
    """

    def __init__(self):
        self._searching = threading.local()

    def find_spec(self, fullname, path, target=None):
        if fullname != "omas" or fullname in sys.modules or getattr(self._searching, "active", False):
            return None
        # Re-entry flag: another finder that delegates to sys.meta_path must
        # not bounce the search back here.
        self._searching.active = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
        finally:
            self._searching.active = False
        loader = spec.loader
        # A loader that already carries an instance-level exec_module (ours, on
        # a cached loader such as zipimporter) is left alone.
        if loader is None or not hasattr(loader, "exec_module") or "exec_module" in vars(loader):
            return spec
        exec_module = loader.exec_module

        def exec_module_keeping_root_level(module):
            root = logging.getLogger()
            level = root.level
            try:
                exec_module(module)
            finally:
                vars(loader).pop("exec_module", None)
                if root.level != level:
                    root.setLevel(level)

        loader.exec_module = exec_module_keeping_root_level
        return spec


def _install_omas_root_logger_guard() -> None:
    """Protect the root logger level from OMAS's import-time distutils run.

    A no-op when ``omas`` is already imported (the reset, if any, happened
    before VAFT could intervene) or when the guard is already installed.
    """
    if "omas" in sys.modules:
        return
    if any(isinstance(finder, _OmasRootLoggerGuard) for finder in sys.meta_path):
        return
    sys.meta_path.insert(0, _OmasRootLoggerGuard())


def apply_runtime_compat_patches() -> None:
    """Apply broad NumPy/SciPy shims that are safe for all runtime paths."""
    global _RUNTIME_PATCH_APPLIED
    if _RUNTIME_PATCH_APPLIED:
        return

    # OMAS reads HOME while some of its modules are imported. Native Windows
    # normally provides USERPROFILE instead, so establish HOME before any
    # optional dependency imports below can reach OMAS.
    ensure_home_environment()
    # Likewise before anything can import OMAS: its import resets the root logger.
    _install_omas_root_logger_guard()
    # Before anything can import imas_core: its bundled libtirpc may need a
    # libnsl.so.1 the distribution no longer ships (#2463). Cheap when it does
    # not apply -- one find_spec and a header read of the bundled libraries.
    ensure_imas_core_libnsl()

    try:
        import numpy as np
        from scipy import integrate
    except Exception:
        # Optional dependencies are unavailable; skip without breaking importers.
        return

    # NumPy 2.0 removed `np.NaN`.
    if not hasattr(np, "NaN"):
        np.NaN = np.nan
    if not hasattr(np, "RankWarning"):
        try:
            from numpy.exceptions import RankWarning as _RankWarning
        except Exception:
            try:
                from numpy.polynomial.polyutils import RankWarning as _RankWarning
            except Exception:
                _RankWarning = RuntimeWarning
        np.RankWarning = _RankWarning

    # SciPy removed `integrate.cumtrapz` in favor of cumulative_trapezoid.
    if not hasattr(integrate, "cumtrapz") and hasattr(integrate, "cumulative_trapezoid"):
        integrate.cumtrapz = integrate.cumulative_trapezoid

    _RUNTIME_PATCH_APPLIED = True
