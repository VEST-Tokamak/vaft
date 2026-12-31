#!/usr/bin/env python3
"""Audit the compiled wheels `pip install vaft` would install, per platform and Python.

Why this exists: imas_core 5.7.3 shipped one manylinux2014 wheel (cp312,
x86_64) whose bundled libtirpc needs ``libnsl.so.1``. auditwheel allows that
library on every manylinux policy, so the wheel is formally compliant -- and it
fails to import on RHEL/Rocky/Alma 10, which no longer ship it. Hosted CI runners
never notice: Ubuntu still has the library, and the Linux test legs run one
Python while the defect existed for one other.

So this audit does not trust platform tags. For each (platform, Python) cell it

1. resolves VAFT's dependency tree for that cell from PyPI (``uv pip compile
   --no-sources --python-platform``, the same answer a user's pip would reach);
2. picks, from PyPI's file list, the wheel an installer on that cell would pick;
3. downloads only the compiled ones (never runs anything from them) and
   unpacks them side by side, as an install would lay them out;
4. reads every ELF / PE / Mach-O binary and checks that each shared library it
   needs is either shipped in the same install (on the binary's search path)
   or on the policy allowlist in ``.github/wheel-portability-policy.json``.

Nothing here executes downloaded code, so one Linux runner audits the Windows and
macOS wheels too. Dynamic loading (``dlopen`` of plugins) is invisible to a static
audit; the container smoke matrix in the same workflow covers that.

    python .github/scripts/audit_binary_wheels.py --platform linux --arch x86_64 --python 3.12
    python .github/scripts/audit_binary_wheels.py --platform linux --arch x86_64 --wheel some.whl

Exit status 1 when any error-level finding remains after the policy's exceptions.
Needs ``uv`` on PATH (resolution only) and ``packaging``; everything else is stdlib.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import http.client
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
import posixpath
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

REPOSITORY = Path(__file__).resolve().parents[2]
POLICY_PATH = REPOSITORY / ".github" / "wheel-portability-policy.json"

ERROR = "error"
WARNING = "warning"
EXCEPTED = "excepted"


# ---------------------------------------------------------------------------
# Binary formats
# ---------------------------------------------------------------------------


@dataclass
class Binary:
    """What a loader needs to know about one shared object or extension module."""

    kind: str  # "elf" | "pe" | "macho"
    needed: list[str] = field(default_factory=list)
    soname: str | None = None
    #: ELF DT_RPATH/DT_RUNPATH entries or Mach-O LC_RPATH entries, unexpanded.
    rpaths: list[str] = field(default_factory=list)
    #: Mach-O minimum OS version (LC_BUILD_VERSION / LC_VERSION_MIN_MACOSX).
    minos: tuple[int, int] | None = None
    #: Mach-O LC_LOAD_WEAK_DYLIB entries (also in ``needed``): dyld tolerates their absence.
    weak: list[str] = field(default_factory=list)


def _cstring(data: bytes, offset: int) -> str:
    end = data.find(b"\0", offset)
    if offset < 0 or offset >= len(data) or end < 0:
        raise ValueError("string outside the image")
    return data[offset:end].decode("utf-8", "replace")


_DT_NEEDED, _DT_STRTAB, _DT_SONAME, _DT_RPATH, _DT_RUNPATH = 1, 5, 14, 15, 29


def parse_elf(data: bytes) -> Binary | None:
    """Little-endian ELF64 (x86_64, aarch64): DT_NEEDED, DT_SONAME, RPATH/RUNPATH."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    (phoff,) = struct.unpack_from("<Q", data, 0x20)
    phentsize, phnum = struct.unpack_from("<HH", data, 0x36)
    loads, dynamic = [], None
    for index in range(phnum):
        start = phoff + index * phentsize
        if start + 56 > len(data):
            return None
        p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz = struct.unpack_from("<IIQQQQ", data, start)
        if p_type == 1:
            loads.append((p_vaddr, p_filesz, p_offset))
        elif p_type == 2:
            dynamic = (p_offset, p_filesz)
    if dynamic is None:
        return None  # static executable or object file: nothing to resolve
    entries = []
    offset, size = dynamic
    for start in range(offset, min(offset + size, len(data) - 15), 16):
        tag, value = struct.unpack_from("<qQ", data, start)
        if tag == 0:
            break
        entries.append((tag, value))
    strtab = next((value for tag, value in entries if tag == _DT_STRTAB), None)
    base = next(
        (strtab - vaddr + file_offset for vaddr, filesz, file_offset in loads
         if strtab is not None and vaddr <= strtab < vaddr + filesz),
        None,
    )
    if base is None:
        return None
    binary = Binary("elf")
    for tag, value in entries:
        if tag == _DT_NEEDED:
            binary.needed.append(_cstring(data, base + value))
        elif tag == _DT_SONAME:
            binary.soname = _cstring(data, base + value)
        elif tag in (_DT_RPATH, _DT_RUNPATH):
            binary.rpaths.extend(p for p in _cstring(data, base + value).split(":") if p)
    return binary


def parse_pe(data: bytes) -> Binary | None:
    """PE32/PE32+ DLL imports, including delay-loaded ones."""
    if len(data) < 0x40 or data[:2] != b"MZ":
        return None
    (pe,) = struct.unpack_from("<I", data, 0x3C)
    if data[pe : pe + 4] != b"PE\0\0":
        return None
    coff = pe + 4
    nsections, optional_size = struct.unpack_from("<H", data, coff + 2)[0], struct.unpack_from("<H", data, coff + 16)[0]
    optional = coff + 20
    (magic,) = struct.unpack_from("<H", data, optional)
    if magic == 0x20B:
        (image_base,) = struct.unpack_from("<Q", data, optional + 24)
        rva_count_at, directories = optional + 108, optional + 112
    elif magic == 0x10B:
        (image_base,) = struct.unpack_from("<I", data, optional + 28)
        rva_count_at, directories = optional + 92, optional + 96
    else:
        return None
    (rva_count,) = struct.unpack_from("<I", data, rva_count_at)
    sections = []
    for index in range(nsections):
        start = optional + optional_size + 40 * index
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, start + 8)
        sections.append((vaddr, max(vsize, raw_size), raw_ptr))

    def offset_of(rva: int) -> int:
        for vaddr, size, raw_ptr in sections:
            if vaddr <= rva < vaddr + size:
                return rva - vaddr + raw_ptr
        raise ValueError(f"RVA {rva:#x} outside every section")

    binary = Binary("pe")
    if rva_count > 1:
        rva, _size = struct.unpack_from("<II", data, directories + 8)
        if rva:
            cursor = offset_of(rva)
            while True:
                descriptor = struct.unpack_from("<IIIII", data, cursor)
                if not any(descriptor):
                    break
                binary.needed.append(_cstring(data, offset_of(descriptor[3])))
                cursor += 20
    if rva_count > 13:
        rva, _size = struct.unpack_from("<II", data, directories + 8 * 13)
        if rva:
            cursor = offset_of(rva)
            while True:
                attributes, name = struct.unpack_from("<II", data, cursor)
                if not name:
                    break
                # Attribute bit 0 clear: the pre-VC7 format stores VAs, not RVAs.
                binary.needed.append(_cstring(data, offset_of(name if attributes & 1 else name - image_base)))
                cursor += 32
    return binary


_MACHO_ARM64 = 0x0100000C
_LC_LOAD_WEAK_DYLIB = 0x80000018
_LC_LOAD = {0xC, _LC_LOAD_WEAK_DYLIB, 0x8000001F, 0x80000023, 0x20}  # load, weak, reexport, upward, lazy
_LC_ID_DYLIB, _LC_RPATH, _LC_BUILD_VERSION, _LC_VERSION_MIN_MACOSX = 0xD, 0x8000001C, 0x32, 0x24


def parse_macho(data: bytes, cputype: int = _MACHO_ARM64) -> Binary | None:
    """64-bit Mach-O (thin or the requested slice of a fat file)."""
    if len(data) < 32:
        return None
    (big_magic,) = struct.unpack_from(">I", data, 0)
    if big_magic in (0xCAFEBABE, 0xCAFEBABF):
        (count,) = struct.unpack_from(">I", data, 4)
        if count > 32:  # a Java class file shares the magic
            return None
        for index in range(count):
            if big_magic == 0xCAFEBABE:
                cpu, _sub, offset, size, _align = struct.unpack_from(">iiIII", data, 8 + 20 * index)
            else:
                cpu, _sub, offset, size, _align, _reserved = struct.unpack_from(">iiQQII", data, 8 + 32 * index)
            if cpu & 0xFFFFFFFF == cputype:
                return parse_macho(data[offset : offset + size], cputype)
        return None
    (magic,) = struct.unpack_from("<I", data, 0)
    if magic != 0xFEEDFACF:
        return None
    _magic, _cpu, _sub, _filetype, ncmds, _sizeofcmds, _flags, _reserved = struct.unpack_from("<IiiIIIII", data, 0)
    binary = Binary("macho")
    cursor = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, cursor)
        if cmd in _LC_LOAD or cmd in (_LC_ID_DYLIB, _LC_RPATH):
            (name_offset,) = struct.unpack_from("<I", data, cursor + 8)
            end = data.find(b"\0", cursor + name_offset, cursor + cmdsize)
            value = data[cursor + name_offset : end if end >= 0 else cursor + cmdsize].decode("utf-8", "replace")
            if cmd in _LC_LOAD:
                binary.needed.append(value)
                if cmd == _LC_LOAD_WEAK_DYLIB:
                    binary.weak.append(value)
            elif cmd == _LC_ID_DYLIB:
                binary.soname = value
            else:
                binary.rpaths.append(value)
        elif cmd in (_LC_BUILD_VERSION, _LC_VERSION_MIN_MACOSX):
            (version,) = struct.unpack_from("<I", data, cursor + (12 if cmd == _LC_BUILD_VERSION else 8))
            binary.minos = (version >> 16, (version >> 8) & 0xFF)
        cursor += cmdsize
    return binary


PARSERS = {"linux": parse_elf, "windows": parse_pe, "macos": parse_macho}


# ---------------------------------------------------------------------------
# Resolution against an unpacked install
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    severity: str
    rule: str
    wheel: str
    binary: str
    dependency: str
    message: str


class Install:
    """Wheels unpacked side by side under one root, as site-packages would hold them."""

    def __init__(self, root: Path, platform: str):
        self.root = root
        self.platform = platform
        self.owner: dict[str, str] = {}  # relative path -> wheel filename
        self.binaries: dict[str, Binary] = {}

    def _key(self, relative: str) -> str:
        return relative.lower() if self.platform == "windows" else relative

    def add_wheel(self, wheel: Path) -> None:
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                parts = _install_parts(PurePosixPath(info.filename).parts)
                if not parts:
                    continue
                relative = posixpath.join(*parts)
                if ".." in parts or relative.startswith("/"):
                    raise ValueError(f"{wheel.name}: unsafe member {info.filename!r}")
                with archive.open(info) as stream:
                    head = stream.read(4)
                if not _looks_binary(head):
                    self.owner[self._key(relative)] = wheel.name
                    continue
                data = archive.read(info)
                binary = PARSERS[self.platform](data)
                self.owner[self._key(relative)] = wheel.name
                if binary is not None:
                    self.binaries[relative] = binary

    def exists(self, relative: str) -> bool:
        return self._key(posixpath.normpath(relative)) in self.owner

    def anywhere(self, name: str) -> list[str]:
        target = self._key(name)
        return [path for path in self.owner if posixpath.basename(path) == target]


#: Where a ``<dist>.data/data/`` file lands, relative to site-packages: the
#: interpreter prefix. Files that reach site-packages through the prefix
#: (``Lib/site-packages`` on Windows, ``lib/pythonX.Y/site-packages`` on POSIX)
#: are mapped back into it -- mysql-connector ships libmysql.dll that way.
PREFIX = "__prefix__"


def _install_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    if not parts or not parts[0].endswith(".data"):
        return parts
    if len(parts) < 3:
        return ()
    scheme, rest = parts[1], parts[2:]
    if scheme in ("platlib", "purelib"):
        return rest
    if scheme == "data":
        lowered = [part.lower() for part in rest]
        for index in range(len(lowered)):
            if lowered[index] == "site-packages":
                return rest[index + 1 :]
        return (PREFIX, *rest)
    return (PREFIX, scheme, *rest)  # scripts, headers: outside site-packages


def _original_case(install: "Install", key: str) -> str:
    for path in install.binaries:
        if path.lower() == key:
            return path
    return key


def _looks_binary(head: bytes) -> bool:
    return head[:4] == b"\x7fELF" or head[:2] == b"MZ" or head in (
        b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"
    )


def _matches_exception(policy: dict, wheel: str, binary: str, dependency: str) -> str | None:
    for name, rule in policy.get("exceptions", {}).items():
        if (
            fnmatch.fnmatch(wheel, rule["wheel"])
            and fnmatch.fnmatch(binary, rule["binary"])
            and fnmatch.fnmatch(dependency, rule["dependency"])
        ):
            return f"{name} ({rule['issue']}: {rule['mitigation']})"
    return None


def analyse(install: Install, policy: dict, *, wheel_tags: dict[str, tuple[int, int]] | None = None) -> list[Finding]:
    """Check every binary of ``install`` against the platform's loader rules."""
    section = policy[install.platform]
    raw: list[tuple[str, str, str, str, str]] = []
    edges: dict[str, set[str]] = {}

    def report(severity, rule, relative, dependency, message):
        raw.append((severity, rule, relative, dependency, message))

    def link(relative, target):
        edges.setdefault(relative, set()).add(posixpath.normpath(target))

    for relative, binary in sorted(install.binaries.items()):
        directory = posixpath.dirname(relative)
        if install.platform == "linux":
            _check_elf(install, section, relative, directory, binary, report, link)
        elif install.platform == "windows":
            _check_pe(install, section, relative, binary, report, link)
        else:
            _check_macho(install, section, relative, directory, binary, report, link, wheel_tags or {})

    # What `import <module>` loads: every Python extension module and, through
    # resolved bundled dependencies, everything it pulls in. A binary outside
    # that closure (a Qt platform plugin, a MySQL auth plugin) is only dlopen()ed
    # on demand, so a missing library there breaks one feature, not the import.
    reachable: set[str] = set()
    pending = [path for path in install.binaries if _is_extension_module(path, install.platform)]
    while pending:
        path = pending.pop()
        if path in reachable:
            continue
        reachable.add(path)
        pending.extend(edges.get(path, ()))

    findings: list[Finding] = []
    for severity, rule, relative, dependency, message in raw:
        at_import = relative in reachable
        if severity == ERROR and not at_import:
            severity, rule = WARNING, f"{rule}/on-demand"
            message += " -- only loaded on demand (plugin or dlopen), not when the Python module is imported"
        elif severity == WARNING and rule == "desktop-library" and at_import:
            # Servers and containers are supported targets: an import that needs
            # an X11/GL library fails there, so this is an error, not a warning.
            severity, rule = ERROR, "desktop-library/import-time"
            message += " -- reached when the Python module is imported, so the import itself fails"
        wheel = install.owner.get(install._key(relative), "?")
        if severity == ERROR:
            excepted = _matches_exception(policy, wheel, relative, dependency)
            if excepted:
                severity, message = EXCEPTED, f"{message} -- excepted: {excepted}"
        findings.append(Finding(severity, rule, wheel, relative, dependency, message))
    return findings


def _is_extension_module(relative: str, platform: str) -> bool:
    name = posixpath.basename(relative)
    if platform == "windows":
        return name.lower().endswith(".pyd")
    # Only tagged modules (`_core.cpython-312-x86_64-linux-gnu.so`, `_core.abi3.so`):
    # every wheel build backend tags them. An untagged `foo.so` is far more often
    # a dlopen()ed plugin (mysql-connector's `plugin/auth_kerberos.so`) than a
    # module, and treating plugins as import-time turns their gaps into errors.
    return name.endswith(".so") and (".cpython-" in name or name.endswith(".abi3.so"))


def _check_elf(install, section, relative, directory, binary, report, link):
    system = set(section["system"])
    desktop = set(section["desktop"]["libraries"])
    dropped = section["dropped"]
    search = [
        posixpath.normpath(rpath.replace("${ORIGIN}", directory or ".").replace("$ORIGIN", directory or "."))
        for rpath in binary.rpaths
        if "$ORIGIN" in rpath or "${ORIGIN}" in rpath
    ]
    for name in binary.needed:
        if name in dropped:
            report(ERROR, "dropped-system-library", relative, name, dropped[name])
        elif name in system or name.startswith("libpython3"):
            continue
        elif name in desktop:
            report(WARNING, "desktop-library", relative, name, section["desktop"]["_why"])
        elif any(install.exists(posixpath.join(path, name)) for path in search):
            link(relative, next(posixpath.join(p, name) for p in search if install.exists(posixpath.join(p, name))))
        elif install.anywhere(name):
            link(relative, install.anywhere(name)[0])
            report(WARNING, "off-search-path", relative, name,
                   f"shipped at {install.anywhere(name)[0]} but not on this binary's RPATH/RUNPATH; "
                   "it loads only if something else loaded it first")
        else:
            report(ERROR, "unresolved", relative, name,
                   "neither shipped in the install nor on the allowlist: ImportError on a system without it")


#: Lower-cased file names in the auditing host's System32, when it is Windows.
#: A static list cannot keep up with the thousands of DLLs Windows ships, so a
#: Windows cell runs on a Windows runner and asks the OS. Redistributable
#: runtimes are checked *before* this, because Visual Studio on the runner puts
#: msvcp140.dll in System32 while a clean Windows lacks it.
WINDOWS_SYSTEM_DLLS: set[str] = set()


def load_windows_system_dlls(directory: Path | None = None) -> set[str]:
    root = directory or Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    if not root.is_dir():
        return set()
    return {entry.name.lower() for entry in root.iterdir()}


def _check_pe(install, section, relative, binary, report, link):
    system = {name.lower() for name in section["system"]} | WINDOWS_SYSTEM_DLLS
    runtime = {name.lower() for name in section["runtime"]["libraries"]}
    redistributable = {name.lower() for name in section["redistributable"]["libraries"]}
    patterns = [pattern.lower() for pattern in section["system_patterns"]]
    for raw in binary.needed:
        name = raw.lower()
        if name in runtime or any(fnmatch.fnmatch(name, p) for p in patterns):
            continue
        if install.anywhere(name):
            # Same directory, or a delvewheel <dist>.libs added with os.add_dll_directory.
            for target in install.anywhere(name):
                link(relative, _original_case(install, target))
            continue
        if name in redistributable:
            report(WARNING, "vc-redistributable", relative, raw, section["redistributable"]["_why"])
        elif name in system:
            continue
        else:
            report(ERROR, "unresolved", relative, raw, "DLL neither shipped nor a Windows system/runtime DLL")


def _check_macho(install, section, relative, directory, binary, report, link, wheel_tags):
    prefixes = tuple(section["system_prefixes"])

    def expand(path: str) -> str:
        return posixpath.normpath(path.replace("@loader_path", directory or "."))

    def report_dependency(severity, rule, dependency, message):
        if severity == ERROR and dependency in binary.weak:
            severity, rule = WARNING, f"{rule}/weak"
            message += " -- weakly linked (LC_LOAD_WEAK_DYLIB): dyld loads the binary without it"
        report(severity, rule, relative, dependency, message)

    for name in binary.needed:
        if name.startswith(prefixes):
            continue
        if name.startswith("@rpath/"):
            tail = name[len("@rpath/"):]
            found = [posixpath.join(expand(r), tail) for r in binary.rpaths
                     if r.startswith("@loader_path") and install.exists(posixpath.join(expand(r), tail))]
            if found:
                link(relative, found[0])
                continue
            elsewhere = install.anywhere(posixpath.basename(tail))
            if elsewhere:
                # Loads only when another binary already pulled in the same
                # install name. Keep following it, so what it needs still counts.
                link(relative, elsewhere[0])
                report_dependency(WARNING, "off-search-path", name, "shipped, but no LC_RPATH of this binary reaches it")
            else:
                report_dependency(ERROR, "unresolved", name, "@rpath dependency not shipped in the install")
        elif name.startswith("@loader_path/"):
            if install.exists(expand(name)):
                link(relative, expand(name))
            else:
                report_dependency(ERROR, "unresolved", name, "@loader_path dependency not shipped")
        elif name.startswith("@executable_path/"):
            report_dependency(WARNING, "executable-path", name, "depends on the host executable's layout")
        else:
            report_dependency(ERROR, "absolute-path", name,
                              "absolute path outside the system (e.g. Homebrew): exists only on the build machine")
    wheel = install.owner.get(install._key(relative), "")
    claimed = wheel_tags.get(wheel)
    if claimed:
        # The arm64 slice of a universal2 (or 10.x-tagged) wheel cannot target
        # anything below macOS 11.0, the first Apple silicon release.
        claimed = max(claimed, (11, 0))
    if binary.minos and claimed and binary.minos > claimed:
        report(ERROR, "minos-above-tag", relative, f"macOS {binary.minos[0]}.{binary.minos[1]}",
               f"built for macOS {binary.minos[0]}.{binary.minos[1]}, but the wheel tag claims "
               f"{claimed[0]}.{claimed[1]}: it installs on older macOS and then fails to load")


# ---------------------------------------------------------------------------
# Resolution and download
# ---------------------------------------------------------------------------


#: Legacy manylinux names (PEP 513/571/599) for the glibc minor they alias.
_MANYLINUX_LEGACY_ALIASES = {17: "manylinux2014", 12: "manylinux2010", 5: "manylinux1"}


def platform_tags(platform: str, arch: str, policy: dict) -> list[str]:
    from packaging import tags

    if platform == "linux":
        # Same order as packaging.tags: newest glibc first, each legacy alias
        # right after its PEP 600 equivalent, and nothing below the arch floor.
        section = policy["linux"]
        floor = max(section["glibc_min_minor"], 5 if arch in ("x86_64", "i686") else 17)
        names = []
        for minor in range(section["glibc_max_minor"], floor - 1, -1):
            names.append(f"manylinux_2_{minor}_{arch}")
            if minor in _MANYLINUX_LEGACY_ALIASES:
                names.append(f"{_MANYLINUX_LEGACY_ALIASES[minor]}_{arch}")
        return names
    if platform == "windows":
        return ["win_amd64"]
    major, minor = (int(part) for part in policy["macos"]["deployment_target"].split("."))
    return list(tags.mac_platforms((major, minor), arch))


def supported_tags(python: str, platforms: list[str]) -> list:
    from packaging import tags

    version = tuple(int(part) for part in python.split("."))
    return list(tags.cpython_tags(version, platforms=platforms)) + list(
        tags.compatible_tags(version, f"cp{version[0]}{version[1]}", platforms)
    )


def resolve(python: str, platform: str, arch: str, policy: dict, project: Path) -> list[tuple[str, str]]:
    """``uv pip compile`` the project for one cell; returns ``[(name, version)]``."""
    environment = dict(os.environ)
    if platform == "macos":
        environment["MACOSX_DEPLOYMENT_TARGET"] = policy["macos"]["deployment_target"]
    command = [
        "uv", "pip", "compile", str(project / "pyproject.toml"), "--no-sources", "--quiet",
        "--python-version", python, "--python-platform", policy[platform]["uv_platform"][arch],
        "--no-header", "--no-annotate",
    ]
    result = subprocess.run(command, capture_output=True, text=True, env=environment, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"uv could not resolve Python {python} on {platform}-{arch}:\n{result.stderr}")
    pins = []
    for line in result.stdout.splitlines():
        line = line.split(";", 1)[0].split("#", 1)[0].strip()
        if not line:
            continue
        if "==" not in line:
            raise RuntimeError(f"unpinned or direct-URL requirement in the resolution: {line!r}")
        name, version = line.split("==", 1)
        pins.append((name.strip(), version.strip()))
    if not pins:
        # An empty resolution would audit nothing and pass: refuse it.
        raise RuntimeError(f"uv returned no packages for Python {python} on {platform}-{arch}")
    return pins


def _fetch(url: str, timeout: int) -> bytes:
    """GET with retries: one dropped TLS connection must not fail a weekly run."""
    attempts = 4
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == attempts - 1:
                raise
        # URLError wraps failures before the response; a TLS EOF or truncated
        # body during read() surfaces as a bare OSError/SSLError or IncompleteRead.
        except (urllib.error.URLError, OSError, http.client.IncompleteRead):
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt * 5)
    raise AssertionError("unreachable")


def python_eligible(entry: dict, python: str | None) -> bool:
    """Whether an upload's ``requires_python`` admits the cell's target Python.

    Like pip's link evaluation: missing, None or blank metadata admits every
    Python, and a malformed specifier is ignored (admits) rather than fatal.
    Always evaluated against the explicit cell target, never the host Python.
    """
    if python is None:
        return True
    requires = entry.get("requires_python")
    if not isinstance(requires, str) or not requires.strip():
        return True
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import Version

    try:
        specifier = SpecifierSet(requires)
    except InvalidSpecifier:
        return True
    return specifier.contains(Version(python), prereleases=True)


def select_wheel(
    name: str, version: str, supported: list, *, python: str | None = None
) -> tuple[dict | None, bool, dict | None]:
    """The file an installer would pick for this cell, from PyPI's JSON API.

    Returns ``(wheel, compiled_elsewhere, sdist)``: the best wheel for the cell
    (or None), whether the release ships compiled (non-``any``) wheels for
    *some* platform, and the sdist entry (or None). With ``python`` given,
    files whose ``requires_python`` excludes that target are never picked
    (pip skips them too); ``compiled_elsewhere`` still covers the whole release.

    For the exact ``==`` pin the audit resolves, the order is (like pip's
    candidate sort, yanked last): ordinary compatible wheel > eligible
    non-yanked sdist > yanked compatible wheel > eligible yanked sdist.
    A yanked wheel is returned only when nothing non-yanked is eligible; the
    caller recognises it by its ``yanked`` flag.
    """
    from packaging.utils import parse_wheel_filename

    files = json.loads(_fetch(f"https://pypi.org/pypi/{name}/{version}/json", timeout=60))["urls"]
    compiled = any(
        entry["packagetype"] == "bdist_wheel" and not entry["filename"].endswith("-any.whl") for entry in files
    )
    eligible = [e for e in files if python_eligible(e, python)]
    sdists = [e for e in eligible if e["packagetype"] == "sdist"]
    # An exact == pin still installs a yanked file, so fall back to one.
    sdist = next((e for e in sdists if not e.get("yanked")), sdists[0] if sdists else None)
    rank = {tag: index for index, tag in enumerate(supported)}

    def best_wheel(candidates: list[dict]) -> dict | None:
        best, best_rank, best_build = None, None, None
        for entry in candidates:
            try:
                _name, _version, build, wheel_tags = parse_wheel_filename(entry["filename"])
            except Exception:  # noqa: BLE001 - a malformed upload is not ours to fix
                continue
            score = min((rank[tag] for tag in wheel_tags if tag in rank), default=None)
            if score is None:
                continue
            # Compatibility first; on a tie pip takes the highest build tag
            # ((number, suffix); no build tag is the empty tuple, so lowest).
            if best_rank is None or score < best_rank or (score == best_rank and build > best_build):
                best, best_rank, best_build = entry, score, build
        return best

    wheels = [e for e in eligible if e["packagetype"] == "bdist_wheel"]
    best = best_wheel([e for e in wheels if not e.get("yanked")])
    if best is None and (sdist is None or sdist.get("yanked")):
        # Exact-pin fallback only: no ordinary wheel and no non-yanked sdist,
        # so pip installs a yanked compatible wheel before a yanked sdist.
        best = best_wheel([e for e in wheels if e.get("yanked")])
    return best, compiled, sdist


#: Files in an sdist that mean "this needs a compiler". Listed, never extracted.
COMPILED_SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".pyx", ".f", ".f90", ".rs", ".go")
COMPILED_BUILD_FILES = ("Cargo.toml", "meson.build", "CMakeLists.txt")


def sdist_compiled_sources(archive: Path) -> list[str]:
    """Member names of an sdist that need a toolchain to build (first few)."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
    else:
        with tarfile.open(archive, "r:*") as bundle:
            names = bundle.getnames()
    hits = []
    for member in names:
        base = posixpath.basename(member)
        if base.lower().endswith(COMPILED_SOURCE_SUFFIXES) or base in COMPILED_BUILD_FILES:
            hits.append(member.split("/", 1)[-1])
    return hits[:3]


def download(entry: dict, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / entry["filename"]
    expected = entry["digests"]["sha256"]
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return target
    data = _fetch(entry["url"], timeout=300)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"sha256 mismatch for {entry['filename']}")
    target.write_bytes(data)
    return target


def macos_tag_version(filename: str) -> tuple[int, int] | None:
    from packaging.utils import parse_wheel_filename

    versions = []
    for tag in parse_wheel_filename(filename)[3]:
        if tag.platform.startswith("macosx_"):
            _, major, minor, _arch = tag.platform.split("_", 3)
            versions.append((int(major), int(minor)))
    return min(versions) if versions else None


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def audit_cell(python, platform, arch, policy, project, cache) -> tuple[list[Finding], dict]:
    pins = resolve(python, platform, arch, policy, project)
    supported = supported_tags(python, platform_tags(platform, arch, policy))
    compiled, findings = [], []
    for name, version in pins:
        entry, has_compiled_wheels, sdist = select_wheel(name, version, supported, python=python)
        if entry is not None and entry.get("yanked"):
            # Exact-pin fallback: only a yanked wheel (and at most a yanked sdist)
            # fits this cell. Never a source build and never excepted; it stays
            # blocking, and a compiled one is still analysed below.
            findings.append(Finding(
                ERROR, "yanked-wheel", entry["filename"], "-", f"{name}=={version}",
                "the resolved exact == pin selects a yanked wheel. "
                "An original requirement with a version range may exclude it.",
            ))
            if not entry["filename"].endswith("-any.whl"):
                compiled.append(entry)
        elif entry is None and sdist is None:
            findings.append(Finding(ERROR, "no-installable-file", "-", "-", f"{name}=={version}",
                                    "no eligible wheel or source distribution for this target"))
        elif entry is None and has_compiled_wheels:
            findings.append(Finding(
                ERROR, "source-build", "-", "-", f"{name}=={version}",
                "no eligible compiled wheel for this target, falling back to source: the install "
                "compiles the sdist (needs a toolchain and the C libraries; usually fails for users)",
            ))
        elif entry is None:
            sources = sdist_compiled_sources(download(sdist, cache))
            if sources:
                findings.append(Finding(
                    ERROR, "source-build", "-", "-", f"{name}=={version}",
                    f"no wheel at all, and the sdist has compiled sources ({', '.join(sources)}): "
                    "every install compiles it, which fails without a toolchain",
                ))
            else:
                findings.append(Finding(WARNING, "no-wheel", "-", "-", f"{name}=={version}",
                                        "sdist only, no compiled sources: built locally at install time"))
        elif not entry["filename"].endswith("-any.whl"):
            compiled.append(entry)
    for finding in findings:
        if finding.rule == "source-build":
            excepted = _matches_exception(policy, finding.dependency, "-", "-")
            if excepted:
                finding.severity, finding.message = EXCEPTED, f"{finding.message} -- excepted: {excepted}"
    with tempfile.TemporaryDirectory(prefix="wheel-audit-") as scratch:
        install = Install(Path(scratch), platform)
        for entry in compiled:
            install.add_wheel(download(entry, cache))
        tags_by_wheel = {e["filename"]: macos_tag_version(e["filename"]) for e in compiled} if platform == "macos" else None
        findings += analyse(install, policy, wheel_tags=tags_by_wheel)
    summary = {
        "python": python, "platform": f"{platform}-{arch}", "packages": len(pins),
        "compiled_wheels": sorted(e["filename"] for e in compiled), "binaries": len(install.binaries),
    }
    return findings, summary


def audit_wheels(wheels, platform, policy) -> tuple[list[Finding], dict]:
    with tempfile.TemporaryDirectory(prefix="wheel-audit-") as scratch:
        install = Install(Path(scratch), platform)
        for wheel in wheels:
            install.add_wheel(Path(wheel))
        tags_by_wheel = {Path(w).name: macos_tag_version(Path(w).name) for w in wheels} if platform == "macos" else None
        findings = analyse(install, policy, wheel_tags=tags_by_wheel)
    return findings, {"wheels": [Path(w).name for w in wheels], "binaries": len(install.binaries)}


def render_markdown(cells: list[tuple[dict, list[Finding]]]) -> str:
    lines = ["## Wheel portability audit", ""]
    for summary, findings in cells:
        counts = {s: sum(f.severity == s for f in findings) for s in (ERROR, WARNING, EXCEPTED)}
        label = f"{summary.get('platform', 'local wheels')} / Python {summary.get('python', '-')}"
        status = "FAIL" if counts[ERROR] else "pass"
        lines.append(f"### {status}: {label} -- {counts[ERROR]} error, {counts[WARNING]} warning, {counts[EXCEPTED]} excepted")
        if "compiled_wheels" in summary:
            lines.append(f"{summary['packages']} packages, {len(summary['compiled_wheels'])} compiled wheels, {summary['binaries']} binaries.")
        header = ["", "| severity | rule | wheel | binary | needs | why |", "|---|---|---|---|---|---|"]

        def table(rows):
            return header + [f"| {f.severity} | {f.rule} | `{f.wheel}` | `{f.binary}` | `{f.dependency}` | {f.message} |"
                             for f in rows]

        blocking = [f for f in findings if f.severity != WARNING]
        warnings = [f for f in findings if f.severity == WARNING]
        if blocking:
            lines += table(blocking)
        if warnings:
            lines += ["", f"<details><summary>{len(warnings)} warnings</summary>", *table(warnings), "", "</details>"]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--platform", required=True, choices=sorted(PARSERS))
    parser.add_argument("--arch", required=True, help="x86_64 | aarch64 (linux), amd64 (windows), arm64 (macos)")
    parser.add_argument("--python", action="append", default=[], help="repeatable, e.g. --python 3.12")
    parser.add_argument("--wheel", action="append", default=[], help="audit these local wheels instead of resolving")
    parser.add_argument("--project", type=Path, default=REPOSITORY)
    parser.add_argument("--policy", type=Path, default=POLICY_PATH)
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "vaft-wheel-audit-cache")
    parser.add_argument("--windows-system-dir", type=Path,
                        help="directory listing Windows system DLLs (default: %%SystemRoot%%\\System32 when run on Windows)")
    parser.add_argument("--macos-target", help="override the policy's macOS deployment target, e.g. 15.0")
    parser.add_argument("--report", type=Path, help="write findings as JSON")
    parser.add_argument("--summary", type=Path, help="append a Markdown summary (e.g. $GITHUB_STEP_SUMMARY)")
    arguments = parser.parse_args(argv)
    policy = json.loads(arguments.policy.read_text(encoding="utf-8"))
    if arguments.macos_target:
        policy["macos"]["deployment_target"] = arguments.macos_target
    if arguments.platform == "windows":
        WINDOWS_SYSTEM_DLLS.update(load_windows_system_dlls(arguments.windows_system_dir))
        if not WINDOWS_SYSTEM_DLLS:
            print("note: no System32 listing (not on Windows); system DLLs come from the policy list only, "
                  "so expect false 'unresolved' findings for Windows components", file=sys.stderr)

    cells = []
    if arguments.wheel:
        cells.append(tuple(reversed(audit_wheels(arguments.wheel, arguments.platform, policy))))
    for python in arguments.python:
        findings, summary = audit_cell(python, arguments.platform, arguments.arch, policy, arguments.project, arguments.cache)
        cells.append((summary, findings))
    if not cells:
        parser.error("give --python or --wheel")

    markdown = render_markdown(cells)
    print(markdown)
    if arguments.summary:
        with arguments.summary.open("a", encoding="utf-8") as stream:
            stream.write(markdown + "\n")
    if arguments.report:
        arguments.report.write_text(
            json.dumps([{"cell": s, "findings": [asdict(f) for f in fs]} for s, fs in cells], indent=2),
            encoding="utf-8",
        )
    return 1 if any(f.severity == ERROR for _summary, findings in cells for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
