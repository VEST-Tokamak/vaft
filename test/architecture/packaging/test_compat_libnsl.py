"""The imas_core libnsl.so.1 compatibility shim (#2463).

The imas_core 5.7.3 cp312 x86_64 wheel bundles a libtirpc with
``DT_NEEDED libnsl.so.1``, which RHEL/Rocky/Alma 10 no longer ship. VAFT loads a
renamed copy of a donor libnsl before imas_core is imported. The dynamic-loader
half of that is Linux-only and is verified by hand (see the PR); these tests pin
the parts that decide *what* VAFT does, using synthetic ELF images so they run
on every platform.
"""

from __future__ import annotations

import importlib.util
import struct
import sys
from pathlib import Path

import pytest

from vaft import compat

ROOT = Path(__file__).resolve().parents[3]


def _elf(*, soname: str | None = None, needed: tuple[str, ...] = ()) -> bytes:
    """Build the smallest little-endian ELF64 shared object the parser accepts.

    Layout: ELF header, two program headers (one PT_LOAD over the whole file at
    a non-zero virtual address, so a vaddr/offset mix-up is caught, and the
    PT_DYNAMIC), the string table, then the dynamic section.
    """
    base = 0x400000
    names = [*needed] + ([soname] if soname else [])
    strtab = b"\0"
    offsets = {}
    for name in names:
        offsets[name] = len(strtab)
        strtab += name.encode() + b"\0"
    header_size, phentsize, phnum = 64, 56, 2
    strtab_offset = header_size + phentsize * phnum
    dynamic_offset = strtab_offset + len(strtab)
    dynamic_offset += (-dynamic_offset) % 8
    entries = [(1, offsets[name]) for name in needed]
    if soname:
        entries.append((14, offsets[soname]))
    entries += [(5, base + strtab_offset), (0, 0)]
    dynamic = b"".join(struct.pack("<qQ", tag, value) for tag, value in entries)
    total = dynamic_offset + len(dynamic)

    ident = b"\x7fELF" + bytes([2, 1, 1]) + bytes(9)
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH", 3, 62, 1, 0, header_size, 0, 0, header_size, phentsize, phnum, 64, 0, 0
    )
    load = struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, total, total, 0x1000)
    dyn = struct.pack(
        "<IIQQQQQQ", 2, 6, dynamic_offset, base + dynamic_offset, base + dynamic_offset,
        len(dynamic), len(dynamic), 8,
    )
    body = header + load + dyn + strtab
    body += bytes(dynamic_offset - len(body))
    return body + dynamic


def _soname(path: Path) -> str:
    strings = compat._elf_dynamic_strings(path.read_bytes())
    assert strings is not None
    return strings[compat._DT_SONAME][0][1]


@pytest.fixture(autouse=True)
def isolated_shim_state(monkeypatch):
    """Keep the import-time shim result intact for the rest of the suite."""
    monkeypatch.setattr(compat, "_LIBNSL_SHIM_STATE", {})


@pytest.fixture
def affected_wheel(tmp_path):
    """An ``imas_core.libs`` directory shaped like the 5.7.3 cp312 wheel's."""
    libs = tmp_path / "imas_core.libs"
    libs.mkdir()
    (libs / "libtirpc-e18627af.so.1.0.10").write_bytes(
        _elf(soname="libtirpc-e18627af.so.1.0.10", needed=("libnsl.so.1", "libc.so.6"))
    )
    (libs / "libal.so.5").write_bytes(_elf(soname="libal.so.5", needed=("libc.so.6",)))
    return libs


@pytest.fixture
def donor_directory(tmp_path):
    directory = tmp_path / "lib"
    directory.mkdir()
    (directory / "libnsl.so.3").write_bytes(_elf(soname="libnsl.so.3", needed=("libc.so.6",)))
    return directory


@pytest.fixture
def shim_cache(tmp_path, monkeypatch):
    """Keep the real cache checks wherever POSIX ownership is available."""
    cache = tmp_path / "cache"
    if not hasattr(compat.os, "getuid"):
        def private_directory(directory):
            assert directory == cache
            cache.mkdir(exist_ok=True)
            return cache

        monkeypatch.setattr(compat, "_private_directory", private_directory)
    return cache


class FailingThenRecordingLoader:
    """Fails by-name lookups (no system libnsl.so.1); records path loads."""

    def __init__(self):
        self.loaded: list[str] = []

    def __call__(self, name, **_kwargs):
        if "/" not in name and "\\" not in name:
            raise OSError(f"{name}: cannot open shared object file")
        self.loaded.append(name)


def test_loader_rejects_basenames_and_records_both_path_styles():
    loader = FailingThenRecordingLoader()
    with pytest.raises(OSError):
        loader("libnsl.so.1")
    loader("/cache/libnsl.so.1")
    loader(r"C:\cache\libnsl.so.1")
    assert loader.loaded == ["/cache/libnsl.so.1", r"C:\cache\libnsl.so.1"]


def _ensure(libs, **kwargs):
    kwargs.setdefault("platform", "linux")
    return compat.ensure_imas_core_libnsl(libs_directory=libs, **kwargs)


def test_parser_reads_needed_and_soname():
    strings = compat._elf_dynamic_strings(_elf(soname="libx.so.1", needed=("liba.so", "libb.so.2")))
    assert [name for _offset, name in strings[compat._DT_NEEDED]] == ["liba.so", "libb.so.2"]
    assert [name for _offset, name in strings[compat._DT_SONAME]] == ["libx.so.1"]


@pytest.mark.parametrize(
    "image",
    [b"", b"not an elf at all" * 8, b"\x7fELF" + bytes([1, 1]) + bytes(80)],  # ELF32
    ids=["empty", "text", "elf32"],
)
def test_parser_rejects_what_it_does_not_understand(image):
    assert compat._elf_dynamic_strings(image) is None


def test_shim_rewrites_only_the_soname(shim_cache, donor_directory):
    donor = donor_directory / "libnsl.so.3"
    shim = compat._build_soname_shim(donor, "libnsl.so.1", shim_cache)
    assert _soname(shim) == "libnsl.so.1"
    original, rewritten = donor.read_bytes(), shim.read_bytes()
    assert len(original) == len(rewritten)
    assert sum(a != b for a, b in zip(original, rewritten)) == 1  # the "3" -> "1"
    # Content-keyed: a second call reuses the file instead of rewriting it.
    assert compat._build_soname_shim(donor, "libnsl.so.1", shim_cache) == shim


def test_shim_refuses_a_soname_of_another_length(tmp_path):
    donor = tmp_path / "libnsl.so.10"
    donor.write_bytes(_elf(soname="libnsl.so.10"))
    with pytest.raises(ValueError, match="in place"):
        compat._build_soname_shim(donor, "libnsl.so.1", tmp_path / "cache")


def test_affected_wheel_without_system_libnsl_gets_a_shim(shim_cache, affected_wheel, donor_directory):
    loader = FailingThenRecordingLoader()
    status = _ensure(
        affected_wheel,
        search_directories=[donor_directory],
        cache_directory=shim_cache,
        loader=loader,
    )
    assert status == "shimmed"
    assert len(loader.loaded) == 1
    assert _soname(Path(loader.loaded[0])) == "libnsl.so.1"
    # The installed wheel is never touched.
    assert sorted(path.name for path in affected_wheel.iterdir()) == [
        "libal.so.5",
        "libtirpc-e18627af.so.1.0.10",
    ]


def test_system_libnsl_so_1_means_nothing_to_do(affected_wheel, donor_directory):
    calls = []
    status = _ensure(affected_wheel, search_directories=[donor_directory], loader=lambda name, **_: calls.append(name))
    assert status == "present"
    assert calls == ["libnsl.so.1"]


def test_operator_symlink_in_the_wheel_counts_as_present(affected_wheel):
    (affected_wheel / "libnsl.so.1").write_bytes(_elf(soname="libnsl.so.3"))
    status = _ensure(affected_wheel, loader=FailingThenRecordingLoader())
    assert status == "present"


def test_unaffected_wheel_is_left_alone(tmp_path):
    libs = tmp_path / "imas_core.libs"
    libs.mkdir()
    (libs / "libtirpc-cff449a4.so.3.0.0").write_bytes(
        _elf(soname="libtirpc-cff449a4.so.3.0.0", needed=("libc.so.6",))
    )
    loader = FailingThenRecordingLoader()
    assert _ensure(libs, loader=loader) == "not-needed"
    assert loader.loaded == []


def test_no_donor_reports_missing_and_the_error_says_how_to_fix_it(tmp_path, affected_wheel):
    empty = tmp_path / "empty"
    empty.mkdir()
    status = _ensure(affected_wheel, search_directories=[empty], loader=FailingThenRecordingLoader())
    assert status == "missing"

    raw = ImportError("libnsl.so.1: cannot open shared object file: No such file or directory")
    explained = compat.explain_imas_core_import_error(raw)
    assert isinstance(explained, ImportError)
    message = str(explained)
    assert "conda install -c conda-forge libnsl" in message
    assert "#2463" in message
    assert str(empty) in message  # says where it looked


def test_unrelated_import_errors_are_not_rewritten():
    assert compat.explain_imas_core_import_error(ImportError("libhdf5.so: nope")) is None


def test_not_linux_and_opt_out_skip_everything(monkeypatch, affected_wheel):
    loader = FailingThenRecordingLoader()
    assert _ensure(affected_wheel, platform="darwin", loader=loader) == "not-linux"
    monkeypatch.setenv("VAFT_DISABLE_LIBNSL_SHIM", "1")
    assert _ensure(affected_wheel, loader=loader) == "disabled"
    assert loader.loaded == []


def test_unexpected_failures_never_escape(affected_wheel):
    def explode(name, **_kwargs):
        raise RuntimeError("boom")

    assert _ensure(affected_wheel, loader=explode) == "missing"


def test_runtime_patches_run_the_shim_before_imas_core_can_load():
    source = (ROOT / "vaft" / "compat.py").read_text(encoding="utf-8")
    body = source.split("def apply_runtime_compat_patches", 1)[1]
    assert body.index("ensure_imas_core_libnsl()") < body.index("import numpy")


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_vaft_environment_libnsl", ROOT / "install" / "check_vaft_environment.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_environment_checker_reports_the_libnsl_failure():
    checker = _checker()

    def importer(name):
        if name == "imas_core._al_lowlevel":
            raise ImportError("libnsl.so.1: cannot open shared object file")
        return sys.modules.get(name) or compat

    result = checker.check_imas_core(importer=importer)
    assert result.failed
    assert "libnsl.so.1" in result.detail
    assert "conda-forge libnsl" in result.remediation


def test_environment_checker_passes_and_mentions_an_active_shim(monkeypatch):
    checker = _checker()
    monkeypatch.setattr(compat, "_LIBNSL_SHIM_STATE", {"status": "shimmed", "detail": "/c/libnsl.so.1.vaft-x"})

    class FakeImasCore:
        __version__ = "5.7.3"

    def importer(name):
        return {"vaft.compat": compat, "imas_core": FakeImasCore}.get(name, object())

    result = checker.check_imas_core(importer=importer)
    assert result.status == checker.PASS
    assert "5.7.3" in result.detail and "compatibility shim" in result.detail


posix_only = pytest.mark.skipif(not hasattr(__import__("os"), "getuid"), reason="POSIX permissions")


@posix_only
def test_a_directory_others_can_write_is_refused(tmp_path, donor_directory):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    with pytest.raises(OSError, match="not private"):
        compat._build_soname_shim(donor_directory / "libnsl.so.3", "libnsl.so.1", shared)


@posix_only
def test_a_planted_cache_file_is_replaced_not_loaded(tmp_path, donor_directory):
    cache = tmp_path / "cache"
    shim = compat._build_soname_shim(donor_directory / "libnsl.so.3", "libnsl.so.1", cache)
    good = shim.read_bytes()
    shim.write_bytes(b"\x7fELF planted")
    assert compat._build_soname_shim(donor_directory / "libnsl.so.3", "libnsl.so.1", cache) == shim
    assert shim.read_bytes() == good


@posix_only
def test_an_unusable_first_cache_falls_back_to_the_next(monkeypatch, tmp_path, affected_wheel, donor_directory):
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    private = tmp_path / "private"
    monkeypatch.setattr(compat, "_shim_cache_directories", lambda: [shared, private])
    loader = FailingThenRecordingLoader()
    status = _ensure(affected_wheel, search_directories=[donor_directory], loader=loader)
    assert status == "shimmed"
    assert Path(loader.loaded[0]).parent == private
    assert list(shared.iterdir()) == []


def test_a_home_lookup_failure_still_offers_the_temp_cache(monkeypatch):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    def no_home():
        raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(compat, "user_home", no_home)
    if not hasattr(__import__("os"), "getuid"):
        pytest.skip("POSIX only")
    directories = compat._shim_cache_directories()
    assert len(directories) == 1 and directories[0].name.startswith("vaft-compat-")


def test_the_shim_is_loaded_without_rtld_global(shim_cache, affected_wheel, donor_directory):
    """A libnsl2 donor pulls in the system libtirpc; global scope would let it
    override imas_core's bundled copy."""
    modes = []
    load_path = FailingThenRecordingLoader()

    def loader(name, **kwargs):
        load_path(name, **kwargs)
        modes.append(kwargs)

    _ensure(affected_wheel, search_directories=[donor_directory], cache_directory=shim_cache, loader=loader)
    assert modes == [{}]


def test_already_imported_imas_core_is_not_touched(monkeypatch):
    monkeypatch.setitem(sys.modules, "imas_core", object())
    assert compat.ensure_imas_core_libnsl(platform="linux") == "already-imported"
