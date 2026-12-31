"""Rules of the wheel-portability audit (.github/scripts/audit_binary_wheels.py).

The audit reads real wheels in CI; these tests pin its *decisions* with synthetic
ELF images and wheels, offline. The regression it exists for: a bundled
library needing libnsl.so.1, which manylinux allows and RHEL 10 lacks.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "scripts" / "audit_binary_wheels.py"
POLICY = json.loads((ROOT / ".github" / "wheel-portability-policy.json").read_text(encoding="utf-8"))
WORKFLOW = (ROOT / ".github" / "workflows" / "wheel-portability.yml").read_text(encoding="utf-8")

spec = importlib.util.spec_from_file_location("audit_binary_wheels", SCRIPT)
audit = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = audit  # dataclasses resolve annotations through sys.modules
spec.loader.exec_module(audit)


def elf(*, soname=None, needed=(), runpath=None) -> bytes:
    """Smallest little-endian ELF64 the parser accepts (PT_LOAD at a non-zero vaddr)."""
    base = 0x400000
    names = [*needed] + [n for n in (soname, runpath) if n]
    strtab, offsets = b"\0", {}
    for name in names:
        offsets[name] = len(strtab)
        strtab += name.encode() + b"\0"
    strtab_offset = 64 + 56 * 2
    dynamic_offset = strtab_offset + len(strtab)
    dynamic_offset += (-dynamic_offset) % 8
    entries = [(1, offsets[n]) for n in needed]
    if soname:
        entries.append((14, offsets[soname]))
    if runpath:
        entries.append((29, offsets[runpath]))
    entries += [(5, base + strtab_offset), (0, 0)]
    dynamic = b"".join(struct.pack("<qQ", t, v) for t, v in entries)
    total = dynamic_offset + len(dynamic)
    header = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9) + struct.pack(
        "<HHIQQQIHHHHHH", 3, 62, 1, 0, 64, 0, 0, 64, 56, 2, 64, 0, 0
    )
    load = struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, total, total, 0x1000)
    dyn = struct.pack("<IIQQQQQQ", 2, 6, dynamic_offset, base + dynamic_offset, base + dynamic_offset,
                      len(dynamic), len(dynamic), 8)
    body = header + load + dyn + strtab
    return body + bytes(dynamic_offset - len(body)) + dynamic


def wheel(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def run(tmp_path, members, policy=POLICY, name="pkg-1.0-cp312-cp312-manylinux_2_28_x86_64.whl"):
    install = audit.Install(tmp_path, "linux")
    install.add_wheel(wheel(tmp_path / name, members))
    return audit.analyse(install, policy)


EXT = "pkg/_core.cpython-312-x86_64-linux-gnu.so"


def by_dependency(findings):
    return {f.dependency: f for f in findings}


def test_elf_parser_reads_needed_soname_and_runpath():
    binary = audit.parse_elf(elf(soname="liba.so.1", needed=("libc.so.6", "libb.so"), runpath="$ORIGIN:/opt/x"))
    assert binary.needed == ["libc.so.6", "libb.so"]
    assert binary.soname == "liba.so.1"
    assert binary.rpaths == ["$ORIGIN", "/opt/x"]


def test_libnsl_is_dropped_from_the_manylinux_allowlist():
    assert "libnsl.so.1" not in POLICY["linux"]["system"]
    assert "libnsl.so.1" in POLICY["linux"]["dropped"]


def test_the_2463_shape_is_an_error_without_its_exception(tmp_path):
    """Extension -> bundled libtirpc (via $ORIGIN) -> libnsl.so.1."""
    members = {
        EXT: elf(needed=("libtirpc-x.so.1", "libc.so.6"), runpath="$ORIGIN/../pkg.libs"),
        "pkg.libs/libtirpc-x.so.1": elf(soname="libtirpc-x.so.1", needed=("libnsl.so.1",)),
    }
    policy = copy.deepcopy(POLICY)
    policy["exceptions"] = {}
    finding = by_dependency(run(tmp_path, members, policy))["libnsl.so.1"]
    assert (finding.severity, finding.rule) == (audit.ERROR, "dropped-system-library")
    assert finding.binary == "pkg.libs/libtirpc-x.so.1"


def test_a_documented_exception_downgrades_exactly_its_finding(tmp_path):
    members = {
        EXT: elf(needed=("libtirpc-x.so.1",), runpath="$ORIGIN/../pkg.libs"),
        "pkg.libs/libtirpc-x.so.1": elf(needed=("libnsl.so.1", "libmystery.so.2")),
    }
    policy = copy.deepcopy(POLICY)
    policy["exceptions"] = {"test": {"wheel": "pkg-1.0-*", "binary": "pkg.libs/libtirpc-*",
                                     "dependency": "libnsl.so.1", "issue": "#0", "mitigation": "none"}}
    found = by_dependency(run(tmp_path, members, policy))
    assert found["libnsl.so.1"].severity == audit.EXCEPTED
    assert found["libmystery.so.2"].severity == audit.ERROR


def test_bundled_libraries_on_the_runpath_are_fine(tmp_path):
    members = {
        EXT: elf(needed=("libhelper.so", "libstdc++.so.6"), runpath="$ORIGIN"),
        "pkg/libhelper.so": elf(soname="libhelper.so", needed=("libm.so.6",)),
    }
    assert run(tmp_path, members) == []


def test_desktop_library_is_an_error_at_import_and_a_warning_in_a_plugin(tmp_path):
    """The opencv-python case: Qt/GL reached from cv2 itself vs. a platform plugin."""
    members = {
        EXT: elf(needed=("libQt5Gui.so.5",), runpath="$ORIGIN"),
        "pkg/libQt5Gui.so.5": elf(needed=("libGL.so.1",)),
        "pkg/plugins/libqxcb.so": elf(needed=("libX11.so.6",)),
    }
    found = by_dependency(run(tmp_path, members))
    assert (found["libGL.so.1"].severity, found["libGL.so.1"].rule) == (audit.ERROR, "desktop-library/import-time")
    assert (found["libX11.so.6"].severity, found["libX11.so.6"].rule) == (audit.WARNING, "desktop-library")


def test_unresolved_library_only_a_plugin_needs_is_a_warning(tmp_path):
    members = {
        EXT: elf(needed=("libc.so.6",)),
        "pkg/plugin/auth_kerberos.so": elf(needed=("libkeyutils.so.1",)),
    }
    finding = by_dependency(run(tmp_path, members))["libkeyutils.so.1"]
    assert (finding.severity, finding.rule) == (audit.WARNING, "unresolved/on-demand")


def test_unresolved_library_of_an_extension_module_is_an_error(tmp_path):
    finding = by_dependency(run(tmp_path, {EXT: elf(needed=("libkeyutils.so.1",))}))["libkeyutils.so.1"]
    assert (finding.severity, finding.rule) == (audit.ERROR, "unresolved")


@pytest.mark.parametrize(("member", "installed"), [
    ("pkg-1.0.data/platlib/pkg/x.so", ("pkg", "x.so")),
    ("pkg-1.0.data/data/lib/site-packages/libmysql.dll", ("libmysql.dll",)),
    ("pkg-1.0.data/data/Lib/site-packages/libmysql.dll", ("libmysql.dll",)),
    ("pkg-1.0.data/data/share/doc/x", (audit.PREFIX, "share", "doc", "x")),
    ("pkg-1.0.data/scripts/tool", (audit.PREFIX, "scripts", "tool")),
])
def test_wheel_data_schemes_land_where_an_installer_puts_them(member, installed):
    assert audit._install_parts(tuple(member.split("/"))) == installed


def test_unsafe_wheel_member_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unsafe"):
        run(tmp_path, {"../evil.so": elf()})


def _windows_install(tmp_path, binaries, files=()):
    install = audit.Install(tmp_path, "windows")
    for path in [*binaries, *files]:
        install.owner[install._key(path)] = "w-1.0-cp314-cp314-win_amd64.whl"
    install.binaries.update(binaries)
    return install


def test_vc_redistributable_is_flagged_even_when_system32_has_it(tmp_path, monkeypatch):
    """Visual Studio on the runner puts msvcp140.dll in System32; a clean Windows lacks it."""
    monkeypatch.setattr(audit, "WINDOWS_SYSTEM_DLLS", {"msvcp140.dll", "pdh.dll"})
    install = _windows_install(tmp_path, {"w/_x.pyd": audit.Binary("pe", needed=["MSVCP140.dll", "pdh.dll", "KERNEL32.dll"])})
    found = by_dependency(audit.analyse(install, POLICY))
    assert found["MSVCP140.dll"].rule == "vc-redistributable"
    assert set(found) == {"MSVCP140.dll"}


def test_windows_dll_shipped_anywhere_in_the_install_resolves(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "WINDOWS_SYSTEM_DLLS", set())
    install = _windows_install(tmp_path, {"_mysql.pyd": audit.Binary("pe", needed=["libmysql.dll", "libnope.dll"])},
                               files=["libmysql.dll"])
    found = by_dependency(audit.analyse(install, POLICY))
    assert set(found) == {"libnope.dll"} and found["libnope.dll"].severity == audit.ERROR


def _macos_install(tmp_path, minos):
    install = audit.Install(tmp_path, "macos")
    path = "m/_x.cpython-314-darwin.so"
    install.owner[path] = "m-1.0-cp314-cp314-macosx_10_15_universal2.whl"
    install.binaries[path] = audit.Binary("macho", needed=["/usr/lib/libSystem.B.dylib"], minos=minos)
    return install


def test_universal2_arm64_slice_at_macos_11_is_not_a_violation(tmp_path):
    install = _macos_install(tmp_path, (11, 0))
    tags = {"m-1.0-cp314-cp314-macosx_10_15_universal2.whl": (10, 15)}
    assert audit.analyse(install, POLICY, wheel_tags=tags) == []


def test_binary_built_for_a_newer_macos_than_its_tag_is_an_error(tmp_path):
    install = _macos_install(tmp_path, (15, 0))
    tags = {"m-1.0-cp314-cp314-macosx_10_15_universal2.whl": (14, 0)}
    (finding,) = audit.analyse(install, POLICY, wheel_tags=tags)
    assert finding.rule == "minos-above-tag" and finding.severity == audit.ERROR


def test_an_empty_resolution_is_refused_not_passed(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="", stderr=""))
    with pytest.raises(RuntimeError, match="no packages"):
        audit.resolve("3.12", "linux", "x86_64", POLICY, ROOT)


def _pypi(monkeypatch, files):
    monkeypatch.setattr(audit, "_fetch", lambda url, timeout: json.dumps({"urls": files}).encode())


def test_wheel_selection_prefers_the_most_specific_tag_and_never_another_platform(monkeypatch):
    _pypi(monkeypatch, [
        {"packagetype": "sdist", "filename": "p-1.tar.gz"},
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-abi3-manylinux_2_17_x86_64.whl"},
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-cp312-manylinux_2_28_x86_64.whl"},
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-cp312-macosx_15_0_arm64.whl"},
        {"packagetype": "bdist_wheel", "filename": "p-1-cp313-cp313-manylinux_2_17_aarch64.whl"},
    ])
    linux = audit.supported_tags("3.12", audit.platform_tags("linux", "x86_64", POLICY))
    best, compiled, sdist = audit.select_wheel("p", "1", linux)
    assert best["filename"] == "p-1-cp312-cp312-manylinux_2_28_x86_64.whl" and compiled
    assert sdist["filename"] == "p-1.tar.gz"
    old_mac = copy.deepcopy(POLICY)
    old_mac["macos"]["deployment_target"] = "14.0"
    mac14 = audit.supported_tags("3.12", audit.platform_tags("macos", "arm64", old_mac))
    best, compiled, _ = audit.select_wheel("p", "1", mac14)
    assert best is None and compiled  # -> a source build on macOS 14
    mac15 = audit.supported_tags("3.12", audit.platform_tags("macos", "arm64", POLICY))
    assert audit.select_wheel("p", "1", mac15)[0]["filename"].endswith("macosx_15_0_arm64.whl")
    aarch64 = audit.supported_tags("3.12", audit.platform_tags("linux", "aarch64", POLICY))
    assert audit.select_wheel("p", "1", aarch64)[0] is None  # the cp313 aarch64 wheel is not for 3.12


@pytest.mark.parametrize(("low", "high"), [
    ("p-1-cp312-cp312-manylinux_2_28_x86_64.whl", "p-1-1-cp312-cp312-manylinux_2_28_x86_64.whl"),
    ("p-1-2-cp312-cp312-manylinux_2_28_x86_64.whl", "p-1-10-cp312-cp312-manylinux_2_28_x86_64.whl"),
    ("p-1-2a-cp312-cp312-manylinux_2_28_x86_64.whl", "p-1-2b-cp312-cp312-manylinux_2_28_x86_64.whl"),
])
@pytest.mark.parametrize("reverse", [False, True])
def test_equal_rank_wheels_pick_the_highest_build_tag_like_pip(monkeypatch, low, high, reverse):
    files = [{"packagetype": "bdist_wheel", "filename": name} for name in (low, high)]
    _pypi(monkeypatch, files[::-1] if reverse else files)
    linux = audit.supported_tags("3.12", audit.platform_tags("linux", "x86_64", POLICY))
    assert audit.select_wheel("p", "1", linux)[0]["filename"] == high


@pytest.mark.parametrize("reverse", [False, True])
def test_a_high_build_tag_does_not_trump_better_compatibility(monkeypatch, reverse):
    better = "p-1-cp312-cp312-manylinux_2_28_x86_64.whl"
    files = [{"packagetype": "bdist_wheel", "filename": name}
             for name in (better, "p-1-99-cp312-cp312-manylinux_2_17_x86_64.whl")]
    _pypi(monkeypatch, files[::-1] if reverse else files)
    linux = audit.supported_tags("3.12", audit.platform_tags("linux", "x86_64", POLICY))
    assert audit.select_wheel("p", "1", linux)[0]["filename"] == better


def _linux(python):
    return audit.supported_tags(python, audit.platform_tags("linux", "x86_64", POLICY))


ABI3_NEW = "p-1-cp39-abi3-manylinux_2_28_x86_64.whl"
ABI3_OLD = "p-1-cp39-abi3-manylinux_2_17_x86_64.whl"


@pytest.mark.parametrize("reverse", [False, True])
def test_requires_python_excludes_a_better_ranked_wheel_for_the_explicit_target(monkeypatch, reverse):
    """pip --python-version 3.11 skips the higher abi3 wheel restricted to >=3.12, whatever the host runs."""
    files = [
        {"packagetype": "bdist_wheel", "filename": ABI3_NEW, "requires_python": ">=3.12"},
        {"packagetype": "bdist_wheel", "filename": ABI3_OLD, "requires_python": ">=3.9"},
        {"packagetype": "bdist_wheel", "filename": "p-1-7-cp39-abi3-manylinux_2_5_x86_64.whl"},
    ]
    _pypi(monkeypatch, files[::-1] if reverse else files)
    assert audit.select_wheel("p", "1", _linux("3.11"), python="3.11")[0]["filename"] == ABI3_OLD
    assert audit.select_wheel("p", "1", _linux("3.13"), python="3.13")[0]["filename"] == ABI3_NEW
    assert audit.select_wheel("p", "1", _linux("3.11"))[0]["filename"] == ABI3_NEW  # 3-arg call: unfiltered


def test_requires_python_filters_the_sdist_and_keeps_compiled_elsewhere(monkeypatch):
    _pypi(monkeypatch, [
        {"packagetype": "sdist", "filename": "p-1.tar.gz", "requires_python": ">=3.12"},
        {"packagetype": "sdist", "filename": "p-1.zip", "requires_python": ">=3.8", "yanked": True},
        {"packagetype": "bdist_wheel", "filename": ABI3_NEW, "requires_python": ">=3.12"},
    ])
    best, compiled, sdist = audit.select_wheel("p", "1", _linux("3.11"), python="3.11")
    assert best is None and compiled and sdist["filename"] == "p-1.zip"  # eligible, even yanked
    assert audit.select_wheel("p", "1", _linux("3.12"), python="3.12")[2]["filename"] == "p-1.tar.gz"


@pytest.mark.parametrize("requires", ["<missing>", None, "", "  ", ">=3.12,<", "not a specifier", 312])
def test_missing_blank_or_malformed_requires_python_is_eligible(monkeypatch, requires):
    entry = {"packagetype": "bdist_wheel", "filename": ABI3_OLD}
    if requires != "<missing>":
        entry["requires_python"] = requires
    _pypi(monkeypatch, [entry, {"packagetype": "bdist_wheel", "filename": ABI3_NEW, "requires_python": ">=3.12"}])
    assert audit.select_wheel("p", "1", _linux("3.11"), python="3.11")[0]["filename"] == ABI3_OLD
    assert audit.python_eligible(entry, "3.11")


@pytest.mark.parametrize(("sdist_requires", "rule", "wording"), [
    (">=3.12", "no-installable-file", "no eligible wheel or source distribution for this target"),
    (">=3.9", "source-build", "no eligible compiled wheel for this target, falling back to source"),
])
def test_audit_cell_passes_its_python_and_skips_ineligible_files(tmp_path, monkeypatch, sdist_requires, rule, wording):
    _pypi(monkeypatch, [
        {"packagetype": "bdist_wheel", "filename": "trie-1-cp39-abi3-manylinux_2_28_x86_64.whl",
         "requires_python": ">=3.12"},
        {"packagetype": "sdist", "filename": "trie-1.tar.gz", "requires_python": sdist_requires},
    ])
    monkeypatch.setattr(audit, "resolve", lambda *a: [("trie", "1")])
    (finding,), summary = audit.audit_cell("3.11", "linux", "x86_64", POLICY, ROOT, tmp_path)
    assert (finding.dependency, finding.severity, finding.rule) == ("trie==1", audit.ERROR, rule)
    assert wording in finding.message
    assert "PyPI" not in finding.message and "other platforms" not in finding.message
    assert summary["compiled_wheels"] == []  # the >=3.12 wheel is never downloaded or analysed


def test_oldest_manylinux_tags_are_installable():
    linux = audit.platform_tags("linux", "x86_64", POLICY)
    assert "manylinux_2_5_x86_64" in linux and "manylinux1_x86_64" in linux


def _manylinux_policy(low, high):
    policy = copy.deepcopy(POLICY)
    policy["linux"]["glibc_min_minor"], policy["linux"]["glibc_max_minor"] = low, high
    return policy


@pytest.mark.parametrize("arch", ["x86_64", "i686"])
def test_manylinux_aliases_follow_their_glibc_minor_on_x86(arch):
    expected = []
    for minor in range(POLICY["linux"]["glibc_max_minor"], 4, -1):
        expected.append(f"manylinux_2_{minor}_{arch}")
        expected += {17: [f"manylinux2014_{arch}"], 12: [f"manylinux2010_{arch}"], 5: [f"manylinux1_{arch}"]}.get(minor, [])
    assert audit.platform_tags("linux", arch, POLICY) == expected
    assert expected[-1] == f"manylinux1_{arch}" and expected[-2] == f"manylinux_2_5_{arch}"


def test_manylinux_floor_is_2_17_on_aarch64():
    tags = audit.platform_tags("linux", "aarch64", POLICY)
    assert tags[0] == f"manylinux_2_{POLICY['linux']['glibc_max_minor']}_aarch64"
    assert tags[-2:] == ["manylinux_2_17_aarch64", "manylinux2014_aarch64"]
    assert not any(t.startswith(("manylinux2010", "manylinux1_", "manylinux_2_16_", "manylinux_2_5_")) for t in tags)
    assert len(tags) == len(set(tags))


@pytest.mark.parametrize(("arch", "low", "high", "expected"), [
    ("x86_64", 13, 18, ["manylinux_2_18_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64",
                        "manylinux_2_16_x86_64", "manylinux_2_15_x86_64", "manylinux_2_14_x86_64",
                        "manylinux_2_13_x86_64"]),
    ("x86_64", 12, 16, ["manylinux_2_16_x86_64", "manylinux_2_15_x86_64", "manylinux_2_14_x86_64",
                        "manylinux_2_13_x86_64", "manylinux_2_12_x86_64", "manylinux2010_x86_64"]),
    ("x86_64", 6, 11, [f"manylinux_2_{m}_x86_64" for m in range(11, 5, -1)]),
    ("x86_64", 1, 5, ["manylinux_2_5_x86_64", "manylinux1_x86_64"]),
    ("x86_64", 1, 4, []),
    ("aarch64", 5, 17, ["manylinux_2_17_aarch64", "manylinux2014_aarch64"]),
    ("aarch64", 5, 16, []),
    ("aarch64", 18, 20, ["manylinux_2_20_aarch64", "manylinux_2_19_aarch64", "manylinux_2_18_aarch64"]),
])
def test_manylinux_tags_respect_policy_boundaries(arch, low, high, expected):
    assert audit.platform_tags("linux", arch, _manylinux_policy(low, high)) == expected


@pytest.mark.parametrize("reverse", [False, True])
def test_manylinux_legacy_alias_ranks_with_its_glibc_minor_in_selection(monkeypatch, reverse):
    legacy, newer, older = ("p-1-cp312-cp312-manylinux2014_x86_64.whl", "p-1-cp312-cp312-manylinux_2_18_x86_64.whl",
                            "p-1-cp312-cp312-manylinux_2_16_x86_64.whl")
    linux = audit.supported_tags("3.12", audit.platform_tags("linux", "x86_64", POLICY))
    for files, winner in (([legacy, older], legacy), ([legacy, newer], newer)):
        entries = [{"packagetype": "bdist_wheel", "filename": name} for name in files]
        _pypi(monkeypatch, entries[::-1] if reverse else entries)
        assert audit.select_wheel("p", "1", linux)[0]["filename"] == winner


def test_manylinux_selection_skips_aarch64_wheels_below_the_floor(monkeypatch):
    _pypi(monkeypatch, [
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-cp312-manylinux_2_16_aarch64.whl"},
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-cp312-manylinux2010_aarch64.whl"},
    ])
    aarch64 = audit.supported_tags("3.12", audit.platform_tags("linux", "aarch64", POLICY))
    best, compiled, _ = audit.select_wheel("p", "1", aarch64)
    assert best is None and compiled
    _pypi(monkeypatch, [
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-cp312-manylinux_2_16_aarch64.whl"},
        {"packagetype": "bdist_wheel", "filename": "p-1-cp312-cp312-manylinux2014_aarch64.whl"},
    ])
    assert audit.select_wheel("p", "1", aarch64)[0]["filename"] == "p-1-cp312-cp312-manylinux2014_aarch64.whl"


def _sdist(path, members):
    import tarfile

    with tarfile.open(path, "w:gz") as bundle:
        for name in members:
            info = tarfile.TarInfo(f"pkg-1/{name}")
            info.size = 0
            bundle.addfile(info, io.BytesIO(b""))
    return path


def test_sdist_with_compiled_sources_is_a_source_build(tmp_path):
    assert audit.sdist_compiled_sources(_sdist(tmp_path / "c.tar.gz", ["setup.py", "src/trie.pyx", "lib/a.c"]))
    assert audit.sdist_compiled_sources(_sdist(tmp_path / "r.tar.gz", ["pyproject.toml", "Cargo.toml"]))
    assert audit.sdist_compiled_sources(_sdist(tmp_path / "p.tar.gz", ["setup.py", "pkg/__init__.py"])) == []


def test_sdist_only_compiled_package_fails_the_cell_and_pure_one_warns(tmp_path, monkeypatch):
    archives = {
        "trie": _sdist(tmp_path / "trie-1.tar.gz", ["setup.py", "trie.pyx"]),
        "pool": _sdist(tmp_path / "pool-1.tar.gz", ["setup.py", "pool/__init__.py"]),
    }
    monkeypatch.setattr(audit, "resolve", lambda *a: [("trie", "1"), ("pool", "1")])
    monkeypatch.setattr(audit, "select_wheel", lambda name, version, supported, *, python=None: (None, False, {"name": name}))
    monkeypatch.setattr(audit, "download", lambda entry, cache: archives[entry["name"]])
    findings, _ = audit.audit_cell("3.10", "linux", "x86_64", POLICY, ROOT, tmp_path)
    found = by_dependency(findings)
    assert found["trie==1"].severity == audit.ERROR and found["trie==1"].rule == "source-build"
    assert found["pool==1"].severity == audit.WARNING


@pytest.mark.parametrize(("other_wheel", "sdist", "exception", "severity", "rule"), [
    (False, False, True, audit.ERROR, "no-installable-file"),
    (True, False, False, audit.ERROR, "no-installable-file"),
    (True, False, True, audit.ERROR, "no-installable-file"),
    (True, True, False, audit.ERROR, "source-build"),
    (True, True, True, audit.EXCEPTED, "source-build"),
])
def test_source_build_exception_requires_an_sdist(tmp_path, monkeypatch, other_wheel, sdist, exception, severity, rule):
    policy = copy.deepcopy(POLICY)
    if exception:
        policy["exceptions"]["test"] = {"wheel": "trie==1", "binary": "-", "dependency": "-",
                                        "issue": "#1", "mitigation": "test"}
    files = []
    if other_wheel:
        files.append({"packagetype": "bdist_wheel", "filename": "trie-1-cp314-cp314-win_amd64.whl"})
    if sdist:
        files.append({"packagetype": "sdist", "filename": "trie-1.tar.gz"})
    _pypi(monkeypatch, files)
    monkeypatch.setattr(audit, "resolve", lambda *a: [("trie", "1")])
    (finding,), _ = audit.audit_cell("3.14", "linux", "x86_64", policy, ROOT, tmp_path)
    assert (finding.dependency, finding.severity, finding.rule) == ("trie==1", severity, rule)


def test_fetch_retries_a_dropped_connection(monkeypatch):
    calls = []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise audit.urllib.error.URLError("EOF occurred in violation of protocol")
        return io.BytesIO(b"ok")

    monkeypatch.setattr(audit.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(audit.time, "sleep", lambda seconds: None)
    assert audit._fetch("https://example.invalid/x", timeout=1) == b"ok" and len(calls) == 3


def test_fetch_retries_a_body_truncated_mid_read(monkeypatch):
    import ssl

    class Truncated(io.BytesIO):
        def read(self, *a):
            raise ssl.SSLEOFError("EOF occurred in violation of protocol")

    responses = [Truncated(), audit.http.client.IncompleteRead(b"x"), io.BytesIO(b"ok")]

    def opener(url, timeout):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(audit.urllib.request, "urlopen", opener)
    monkeypatch.setattr(audit.time, "sleep", lambda seconds: None)
    assert audit._fetch("https://example.invalid/x", timeout=1) == b"ok"


def test_fetch_does_not_retry_a_404(monkeypatch):
    calls = []

    def missing(url, timeout):
        calls.append(url)
        raise audit.urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(audit.urllib.request, "urlopen", missing)
    with pytest.raises(audit.urllib.error.HTTPError):
        audit._fetch("https://example.invalid/x", timeout=1)
    assert len(calls) == 1


def test_a_yanked_sdist_is_still_inspected(monkeypatch):
    _pypi(monkeypatch, [{"packagetype": "sdist", "filename": "p-1.tar.gz", "yanked": True}])
    linux = audit.supported_tags("3.12", audit.platform_tags("linux", "x86_64", POLICY))
    assert audit.select_wheel("p", "1", linux)[2]["filename"] == "p-1.tar.gz"


WHEEL_28 = "p-1-cp312-cp312-manylinux_2_28_x86_64.whl"
WHEEL_17 = "p-1-cp312-cp312-manylinux_2_17_x86_64.whl"


def _yanked_files(monkeypatch, files, reverse):
    _pypi(monkeypatch, files[::-1] if reverse else files)


@pytest.mark.parametrize("reverse", [False, True])
def test_yanked_wheel_is_the_exact_pin_fallback_whatever_the_order(monkeypatch, reverse):
    files = [
        {"packagetype": "sdist", "filename": "p-1.tar.gz", "yanked": True},
        {"packagetype": "bdist_wheel", "filename": WHEEL_28, "yanked": True},
    ]
    _yanked_files(monkeypatch, files, reverse)
    best, compiled, sdist = audit.select_wheel("p", "1", _linux("3.12"), python="3.12")
    assert best["filename"] == WHEEL_28 and best["yanked"] and compiled
    assert sdist["filename"] == "p-1.tar.gz"  # the tuple still carries the (yanked) sdist
    # An ordinary compatible wheel beats a better-ranked yanked one.
    _yanked_files(monkeypatch, [*files, {"packagetype": "bdist_wheel", "filename": WHEEL_17}], reverse)
    assert audit.select_wheel("p", "1", _linux("3.12"), python="3.12")[0]["filename"] == WHEEL_17


@pytest.mark.parametrize("reverse", [False, True])
def test_yanked_wheel_ranks_below_an_eligible_non_yanked_sdist(monkeypatch, reverse):
    wheel_entry = {"packagetype": "bdist_wheel", "filename": WHEEL_28, "yanked": True}
    good_sdist = {"packagetype": "sdist", "filename": "p-1.tar.gz", "requires_python": ">=3.9"}
    yanked_sdist = {"packagetype": "sdist", "filename": "p-1.zip", "yanked": True}
    _yanked_files(monkeypatch, [wheel_entry, good_sdist, yanked_sdist], reverse)
    best, compiled, sdist = audit.select_wheel("p", "1", _linux("3.12"), python="3.12")
    assert best is None and compiled and sdist["filename"] == "p-1.tar.gz"
    # The non-yanked sdist excluded by Requires-Python: the yanked wheel comes back.
    good_sdist["requires_python"] = ">=3.13"
    _yanked_files(monkeypatch, [wheel_entry, good_sdist, yanked_sdist], reverse)
    best, _, sdist = audit.select_wheel("p", "1", _linux("3.12"), python="3.12")
    assert best["filename"] == WHEEL_28 and sdist["filename"] == "p-1.zip"
    # The yanked wheel itself excluded by Requires-Python: only the yanked sdist is left.
    wheel_entry["requires_python"] = ">=3.13"
    _yanked_files(monkeypatch, [wheel_entry, good_sdist, yanked_sdist], reverse)
    best, compiled, sdist = audit.select_wheel("p", "1", _linux("3.12"), python="3.12")
    assert best is None and compiled and sdist["filename"] == "p-1.zip"


@pytest.mark.parametrize("reverse", [False, True])
def test_yanked_wheels_keep_compatibility_before_build_number(monkeypatch, reverse):
    high_build = "p-1-99-cp312-cp312-manylinux_2_17_x86_64.whl"
    files = [{"packagetype": "bdist_wheel", "filename": n, "yanked": True} for n in (WHEEL_28, high_build)]
    _yanked_files(monkeypatch, files, reverse)
    assert audit.select_wheel("p", "1", _linux("3.12"))[0]["filename"] == WHEEL_28
    files = [{"packagetype": "bdist_wheel", "filename": n, "yanked": True} for n in (WHEEL_17, high_build)]
    _yanked_files(monkeypatch, files, reverse)
    assert audit.select_wheel("p", "1", _linux("3.12"))[0]["filename"] == high_build
    # A non-yanked pure wheel still beats any yanked compiled wheel.
    _yanked_files(monkeypatch, [*files, {"packagetype": "bdist_wheel", "filename": "p-1-py3-none-any.whl"}], reverse)
    assert audit.select_wheel("p", "1", _linux("3.12"))[0]["filename"] == "p-1-py3-none-any.whl"


def _yanked_policy():
    policy = copy.deepcopy(POLICY)
    policy["exceptions"]["yanked-source"] = {"wheel": "yankedpkg==1", "binary": "-", "dependency": "-",
                                             "issue": "#2536", "mitigation": "test"}
    return policy


def test_audit_inspects_a_yanked_compiled_wheel_without_a_source_exception(tmp_path, monkeypatch):
    filename = "yankedpkg-1-cp312-cp312-manylinux_2_28_x86_64.whl"
    archive = wheel(tmp_path / filename, {
        EXT: elf(needed=("libtirpc-x.so.1", "libc.so.6"), runpath="$ORIGIN/../pkg.libs"),
        "pkg.libs/libtirpc-x.so.1": elf(soname="libtirpc-x.so.1", needed=("libnsl.so.1",)),
    })
    _pypi(monkeypatch, [
        {"packagetype": "bdist_wheel", "filename": filename, "yanked": True},
        {"packagetype": "sdist", "filename": "yankedpkg-1.tar.gz", "yanked": True},
    ])
    monkeypatch.setattr(audit, "resolve", lambda *a: [("yankedpkg", "1")])
    monkeypatch.setattr(audit, "download", lambda entry, cache: archive)
    findings, summary = audit.audit_cell("3.12", "linux", "x86_64", _yanked_policy(), ROOT, tmp_path / "cache")
    assert summary["compiled_wheels"] == [filename]
    rules = {f.rule: f for f in findings}
    assert "source-build" not in rules and all(f.severity != audit.EXCEPTED for f in findings)
    yanked = rules["yanked-wheel"]
    assert (yanked.severity, yanked.wheel, yanked.dependency) == (audit.ERROR, filename, "yankedpkg==1")
    assert "exact == pin" in yanked.message and "original" in yanked.message
    dropped = by_dependency(findings)["libnsl.so.1"]
    assert (dropped.severity, dropped.rule) == (audit.ERROR, "dropped-system-library")


def test_audit_blocks_a_yanked_pure_wheel_without_downloading_it(tmp_path, monkeypatch):
    _pypi(monkeypatch, [{"packagetype": "bdist_wheel", "filename": "yankedpkg-1-py3-none-any.whl", "yanked": True}])
    monkeypatch.setattr(audit, "resolve", lambda *a: [("yankedpkg", "1")])
    monkeypatch.setattr(audit, "download", lambda entry, cache: pytest.fail("pure wheel downloaded"))
    (finding,), summary = audit.audit_cell("3.12", "linux", "x86_64", _yanked_policy(), ROOT, tmp_path)
    assert (finding.severity, finding.rule, finding.dependency) == (audit.ERROR, "yanked-wheel", "yankedpkg==1")
    assert summary["compiled_wheels"] == []


def test_weak_macos_dependency_is_a_warning(tmp_path):
    install = audit.Install(tmp_path, "macos")
    path = "m/_x.cpython-314-darwin.so"
    install.owner[path] = "m-1.0-cp314-cp314-macosx_11_0_arm64.whl"
    install.binaries[path] = audit.Binary("macho", needed=["@rpath/libopt.dylib", "@rpath/libreq.dylib"],
                                          weak=["@rpath/libopt.dylib"])
    found = by_dependency(audit.analyse(install, POLICY))
    assert found["@rpath/libopt.dylib"].severity == audit.WARNING
    assert found["@rpath/libreq.dylib"].severity == audit.ERROR


def test_every_exception_names_an_issue_and_a_mitigation():
    for name, rule in POLICY["exceptions"].items():
        assert rule.get("issue", "").startswith("#"), name
        assert rule.get("mitigation"), name
        assert {"wheel", "binary", "dependency"} <= set(rule), name
        if "smoke_prebuild" in rule:  # only a source-build exception can be prebuilt
            assert rule["binary"] == rule["dependency"] == "-", name
            assert rule["smoke_prebuild"] == rule["wheel"], name


def test_smoke_prebuilds_exactly_the_excepted_requirements():
    script = (ROOT / ".github" / "scripts" / "run_container_smoke.sh").read_text(encoding="utf-8")
    assert "smoke_prebuild" in script and "--find-links /wheels" in script
    assert "manylinux_2_28" in script  # wheels must install on every smoke image's glibc


def test_workflow_runs_on_main_weekly_and_always_reports():
    assert "branches: [main]" in WORKFLOW and "schedule:" in WORKFLOW
    result = WORKFLOW.split("  result:", 1)[1].split("\n  notify:", 1)[0]
    assert "name: Wheel portability" in result and "if: always()" in result
    assert 'github.base_ref' not in WORKFLOW.split("  audit:", 1)[1].split("  smoke:", 1)[0]  # decided once, upstream
    assert "needs.applicability.result" in result  # a failed decision is not "not applicable"
    assert "labeled" not in WORKFLOW.split("pull_request:", 1)[1].split("push:", 1)[0]


@pytest.mark.skipif(sys.platform == "win32", reason="The summary runs on Ubuntu and requires Bash")
@pytest.mark.parametrize(("decided", "run", "audit_result", "smoke", "expected"), [
    ("success", "false", "skipped", "skipped", 0),
    ("success", "true", "success", "success", 0),
    ("success", "true", "failure", "success", 1),
    ("success", "true", "success", "skipped", 1),
    ("success", "", "success", "success", 1),
    ("success", "invalid", "success", "success", 1),
    ("failure", "false", "skipped", "skipped", 1),
    ("cancelled", "true", "success", "success", 1),
])
def test_workflow_result_decision(decided, run, audit_result, smoke, expected):
    result = WORKFLOW.split("  result:", 1)[1].split("\n  notify:", 1)[0]
    script = result.split("run: |\n", 1)[1]
    process = subprocess.run(
        ["bash", "-e", "-c", script],
        env={"DECIDED": decided, "RUN": run, "AUDIT": audit_result, "SMOKE": smoke},
        check=False,
    )
    assert process.returncode == expected
