"""Shared cache root and namespaces (#2317): precedence, compatibility, ownership."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import threading
import time

import pytest

from vaft.data import storage
from vaft.cli import cache as cache_cli
from vaft.data.public import _fetch
from vaft.database import hsds_cache


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for name in (
        "VAFT_CACHE_DIR",
        "VAFT_PUBLIC_DATA_DIR",
        "VAFT_FILEDB_DIR",
        "XDG_CACHE_HOME",
        "LOCALAPPDATA",
        "VAFT_HSDS_CACHE_MAX",
    ):
        monkeypatch.delenv(name, raising=False)
    return home


def _run(*argv):
    out = io.StringIO()
    code = cache_cli.main(list(argv), out=out)
    return code, out.getvalue()


# -- precedence --------------------------------------------------------------
def test_hsds_precedence_is_unchanged(isolated_home, tmp_path, monkeypatch):
    assert hsds_cache.cache_base() == isolated_home / ".cache" / "vaft" / "hsds"
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    assert hsds_cache.cache_base() == tmp_path / "vol" / "hsds"
    assert hsds_cache.cache_base(tmp_path / "mine") == tmp_path / "mine"
    monkeypatch.setenv("VAFT_CACHE_DIR", "")
    assert hsds_cache.cache_base() == isolated_home / ".cache" / "vaft" / "hsds"


def test_public_precedence(isolated_home, tmp_path, monkeypatch):
    platform_default = storage.default_cache_root() / "public"
    assert _fetch.cache_dir() == platform_default
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    assert _fetch.cache_dir() == tmp_path / "vol" / "public"
    monkeypatch.setenv("VAFT_PUBLIC_DATA_DIR", str(tmp_path / "pub"))
    assert _fetch.cache_dir() == tmp_path / "pub"
    assert _fetch.cache_dir(tmp_path / "explicit") == tmp_path / "explicit"


def test_existing_public_cache_is_not_relocated(isolated_home, tmp_path, monkeypatch):
    legacy = storage.default_cache_root() / "public"
    legacy.mkdir(parents=True)
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    # The legacy cache keeps being used until the shared location exists.
    assert _fetch.cache_dir() == legacy
    (tmp_path / "vol" / "public").mkdir(parents=True)
    assert _fetch.cache_dir() == tmp_path / "vol" / "public"


def test_new_namespaces_use_the_shared_root(isolated_home, tmp_path, monkeypatch):
    root = storage.default_cache_root()
    assert storage.namespace_path("references/samples") == root / "references" / "samples"
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    assert storage.namespace_path("generated/efund") == tmp_path / "vol" / "generated" / "efund"
    assert storage.namespace_path("generated/efund", tmp_path / "x") == tmp_path / "x"
    assert storage.cache_path("references", "samples") == tmp_path / "vol" / "references" / "samples"


@pytest.mark.parametrize(
    ("system", "platform", "env", "expected_parts"),
    [
        ("posix", "linux", {}, (".cache", "vaft")),
        ("posix", "linux", {"XDG_CACHE_HOME": "XDG"}, ("XDG", "vaft")),
        ("posix", "darwin", {}, ("Library", "Caches", "vaft")),
        ("nt", "win32", {}, ("AppData", "Local", "vaft")),
        ("nt", "win32", {"LOCALAPPDATA": "LAD"}, ("LAD", "vaft")),
    ],
)
def test_platform_roots(isolated_home, tmp_path, monkeypatch, system, platform, env, expected_parts):
    for key, value in env.items():
        monkeypatch.setenv(key, str(tmp_path / value))
    root = storage._platform_cache_root(system, platform, isolated_home)
    base = tmp_path if env else isolated_home
    assert root == base.joinpath(*expected_parts)


def test_empty_xdg_is_unset(isolated_home, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    root = storage._platform_cache_root("posix", "linux", isolated_home)
    assert root == isolated_home / ".cache" / "vaft"


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "a\\b", "C:", "x\0y"])
def test_cache_path_rejects_traversal(bad):
    with pytest.raises(ValueError):
        storage.cache_path("references", bad)


def test_resolution_has_no_side_effects(isolated_home, tmp_path, monkeypatch):
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    for name in storage.NAMESPACES:
        storage.namespace_path(name)
        storage.namespace_report(name)
    hsds_cache.cache_base()
    _fetch.cache_dir()
    assert not (tmp_path / "vol").exists()
    assert not (isolated_home / ".cache").exists()


def test_unknown_namespace():
    with pytest.raises(ValueError, match="unknown cache namespace"):
        storage.namespace_path("everything")


# -- entries and ownership --------------------------------------------------
def _publish(name, key, content=b"x", **kwargs):
    def populate(directory: Path) -> None:
        (directory / "table.bin").write_bytes(content)

    return storage.publish_entry(name, key, populate, record={"sha256": "abc"}, **kwargs)


def test_publish_is_atomic_and_listed(tmp_path):
    root = tmp_path / "gen"
    path = _publish("generated/efund", "id1", override=root)
    assert path == root / "id1"
    assert json.loads((path / storage.ENTRY_RECORD).read_text())["sha256"] == "abc"
    assert [e.key for e in storage.entries("generated/efund", root)] == ["id1"]
    assert storage.entry_path("generated/efund", "id1", root) == path


def test_failed_publish_leaves_nothing(tmp_path):
    root = tmp_path / "gen"

    def populate(directory: Path) -> None:
        (directory / "half.bin").write_bytes(b"partial")
        raise RuntimeError("verification failed")

    with pytest.raises(RuntimeError):
        storage.publish_entry("generated/efund", "id1", populate, override=root)
    assert storage.entry_path("generated/efund", "id1", root) is None
    assert [p.name for p in root.iterdir() if not p.name.startswith(".vaft") and p.name != ".lock"] == []


def test_concurrent_publish_keeps_one_complete_entry(tmp_path):
    root = tmp_path / "gen"
    results = []

    def worker(tag: bytes) -> None:
        results.append(_publish("generated/efund", "same", content=tag, override=root))

    threads = [threading.Thread(target=worker, args=(bytes([i]),)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 4  # every thread returned; none raised
    assert {str(p) for p in results} == {str(root / "same")}
    assert len(storage.entries("generated/efund", root)) == 1


def test_concurrent_first_use_writes_the_marker_once(tmp_path, monkeypatch):
    """Concurrent first users claim the namespace one at a time.

    Each used to write its own marker temporary and ``os.replace`` it over the
    marker; on Windows that replace fails while another thread reads or
    replaces the marker ("Access is denied"), and the reader then took the
    namespace for a foreign one. The marker must be written exactly once.
    """
    root = tmp_path / "gen"
    replaced = []
    real_replace = os.replace

    def slow_replace(src, dst):
        if Path(dst).name == storage.NAMESPACE_MARKER:
            replaced.append(dst)
            time.sleep(0.05)  # widen the window another claimant would race into
        return real_replace(src, dst)

    monkeypatch.setattr(storage.os, "replace", slow_replace)
    barrier = threading.Barrier(6)
    errors = []

    def worker() -> None:
        barrier.wait()
        try:
            storage.ensure_namespace("generated/efund", override=root)
        except Exception as exc:  # noqa: BLE001 - every failure is the finding
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(replaced) == 1
    assert storage._owned(root, "generated/efund")
    assert not [p.name for p in root.iterdir() if p.name.endswith(".part")]


def test_removal_requires_marker_and_skips_unknown(tmp_path):
    root = tmp_path / "gen"
    root.mkdir()
    (root / "user_file.txt").write_text("mine")
    with pytest.raises(ValueError, match="not removing anything"):
        storage.remove_entries("generated/efund", everything=True, override=root)
    # A directory that already holds a user's files is never claimed.
    with pytest.raises(ValueError, match="refusing to claim"):
        _publish("generated/efund", "id1", override=root)
    (root / "user_file.txt").unlink()
    _publish("generated/efund", "id1", override=root)
    (root / "user_file.txt").write_text("mine")
    result = storage.remove_entries("generated/efund", everything=True, override=root)
    assert result.removed == ["id1"]
    assert result.skipped == ["user_file.txt"]
    assert (root / "user_file.txt").read_text() == "mine"


@pytest.mark.skipif(sys.platform == "win32", reason="symlink creation needs privileges on Windows")
def test_symlinked_entry_is_never_followed(tmp_path):
    root = tmp_path / "gen"
    _publish("generated/efund", "real", override=root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / storage.ENTRY_RECORD).write_text("{}")
    (outside / "precious.dat").write_text("keep")
    (root / "link").symlink_to(outside, target_is_directory=True)
    result = storage.remove_entries("generated/efund", everything=True, override=root)
    assert result.removed == ["real"]
    assert "link" in result.skipped
    assert (outside / "precious.dat").read_text() == "keep"


def test_dry_run_and_older_than(tmp_path):
    root = tmp_path / "gen"
    old = _publish("generated/efund", "old", override=root)
    _publish("generated/efund", "new", override=root)
    os.utime(old / storage.ENTRY_RECORD, (1, 1))
    preview = storage.remove_entries("generated/efund", older_than=3600, dry_run=True, override=root)
    assert preview.removed == ["old"] and old.exists()
    storage.remove_entries("generated/efund", older_than=3600, override=root)
    assert [e.key for e in storage.entries("generated/efund", root)] == ["new"]


def test_removal_needs_a_selection(tmp_path):
    with pytest.raises(ValueError, match="say what to remove"):
        storage.remove_entries("generated/efund", override=tmp_path)


def test_filedb_inside_namespace_is_refused(tmp_path, monkeypatch):
    root = tmp_path / "gen"
    _publish("generated/efund", "id1", override=root)
    monkeypatch.setenv("VAFT_FILEDB_DIR", str(root / "id1"))
    with pytest.raises(ValueError, match="FileDB root"):
        storage.remove_entries("generated/efund", everything=True, override=root)


def test_hsds_is_not_managed_here():
    with pytest.raises(ValueError, match="hsds_cache"):
        storage.entries("hsds")


# -- CLI ---------------------------------------------------------------------
def test_cli_default_info_is_unchanged(isolated_home):
    code, text = _run("info", "--json")
    report = json.loads(text)
    assert code == 0
    assert "namespaces" not in report
    assert report["location"] == str(isolated_home / ".cache" / "vaft" / "hsds")


def test_cli_info_all_lists_every_namespace(isolated_home):
    code, text = _run("info", "--all", "--json")
    names = [r["namespace"] for r in json.loads(text)["namespaces"]]
    assert code == 0
    assert names == list(storage.NAMESPACES)


def test_cli_generated_prune_and_clear(isolated_home, tmp_path, monkeypatch):
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    _publish("generated/efund", "id1")
    assert _run("prune", "--type", "generated")[0] == 2  # no cap: needs --older-than
    assert _run("prune", "--type", "generated", "--max", "1G")[0] == 2
    assert _run("clear", "--type", "generated")[0] == 2  # needs --yes or --entry
    code, text = _run("list", "--type", "generated")
    assert code == 0 and "id1" in text
    code, text = _run("clear", "--type", "generated", "--entry", "id1", "--dry-run")
    assert "Would remove 1" in text
    assert storage.entry_path("generated/efund", "id1") is not None
    code, text = _run("clear", "--type", "generated", "--yes")
    assert code == 0 and storage.entry_path("generated/efund", "id1") is None


def test_cli_all_is_never_a_removal_scope(isolated_home):
    with pytest.raises(SystemExit):
        _run("clear", "--type", "all", "--yes")
    with pytest.raises(SystemExit):
        _run("prune", "--type", "all", "--older-than", "1d")


def test_cli_hsds_only_flags_are_refused_elsewhere(isolated_home):
    assert _run("list", "--type", "public", "--shot", "39915")[0] == 2
    assert _run("clear", "--entry", "x")[0] == 2


def test_public_removal_only_touches_verified_registry_files(isolated_home, tmp_path, monkeypatch):
    public = tmp_path / "pub"
    public.mkdir()
    monkeypatch.setenv("VAFT_PUBLIC_DATA_DIR", str(public))
    key, source = next(iter(sorted(_fetch.SOURCES.items())))
    (public / source.filename).write_bytes(b"not the real bytes")
    (public / "pr08").mkdir()
    (public / "pr08" / "user.dat").write_text("keep")
    code, text = _run("clear", "--type", "public", "--yes")
    assert code == 0
    assert "checksum mismatch" in text
    assert (public / source.filename).exists()  # mismatching file left for inspection
    monkeypatch.setattr(_fetch, "sha256_of", lambda path: source.sha256.lower())
    code, text = _run("clear", "--type", "public", "--entry", key)
    assert code == 0 and not (public / source.filename).exists()
    assert (public / "pr08" / "user.dat").read_text() == "keep"


@pytest.mark.parametrize("key", [".hidden", ".x.part", ".lock", storage.NAMESPACE_MARKER])
def test_dot_keys_are_refused(tmp_path, key):
    with pytest.raises(ValueError, match="must not start"):
        _publish("generated/efund", key, override=tmp_path / "gen")
    with pytest.raises(ValueError):
        storage.entry_path("generated/efund", key, tmp_path / "gen")


def test_marker_for_another_namespace_is_refused(tmp_path):
    root = tmp_path / "shared"
    _publish("generated/efund", "id1", override=root)
    with pytest.raises(ValueError, match="another namespace"):
        _publish("references/samples", "ref", override=root)


def test_stale_parts_are_removed_only_when_ours_and_idle(tmp_path):
    root = tmp_path / "gen"
    _publish("generated/efund", "id1", override=root)
    ours = root / ".id2.abcd1234.part"
    ours.mkdir()
    (ours / "partial.bin").write_bytes(b"x")
    foreign = root / ".user_thing.part"  # not the mkdtemp pattern
    foreign.mkdir()
    fresh = root / ".id3.efgh5678.part"
    fresh.mkdir()
    for path in (ours, ours / "partial.bin", foreign):
        os.utime(path, (1, 1))
    result = storage.remove_entries("generated/efund", keys=["nothing"], override=root)
    assert result.stale_parts_removed == [".id2.abcd1234.part"]
    assert not ours.exists() and foreign.exists() and fresh.exists()
    assert ".user_thing.part" in result.skipped


def test_populate_runs_without_the_namespace_lock(tmp_path):
    root = tmp_path / "gen"
    _publish("generated/efund", "first", override=root)
    seen = []

    def populate(directory: Path) -> None:
        # A clear in another thread must not wait for this "download".
        worker = threading.Thread(
            target=lambda: seen.append(
                storage.remove_entries("generated/efund", keys=["first"], override=root).removed
            )
        )
        worker.start()
        worker.join(timeout=10)
        assert not worker.is_alive()
        (directory / "t.bin").write_bytes(b"y")

    storage.publish_entry("generated/efund", "second", populate, override=root)
    assert seen == [["first"]]
    assert [e.key for e in storage.entries("generated/efund", root)] == ["second"]


def _publish_in_process(root: str, tag: int) -> str:
    from pathlib import Path as _Path

    from vaft.data import storage as _storage

    return str(
        _storage.publish_entry(
            "generated/efund", "same", lambda d: (d / "t.bin").write_bytes(bytes([tag])), override=_Path(root)
        )
    )


def test_concurrent_publish_across_processes(tmp_path):
    import concurrent.futures
    import multiprocessing

    root = tmp_path / "gen"
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=3, mp_context=context) as pool:
        paths = list(pool.map(_publish_in_process, [str(root)] * 6, range(6)))
    assert set(paths) == {str(root / "same")}
    assert len(storage.entries("generated/efund", root)) == 1
    assert not [p for p in root.iterdir() if p.name.endswith(".part")]


def test_cli_partial_failure_reports_and_continues(isolated_home, tmp_path, monkeypatch):
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "vol"))
    _publish("references/samples", "ref1")
    unmarked = tmp_path / "vol" / "references" / "efit-baseline"
    unmarked.mkdir(parents=True)
    (unmarked / "user.bin").write_bytes(b"keep")
    code, text = _run("clear", "--type", "references", "--yes")
    assert code == 1
    assert "Removed 1 references/samples" in text
    assert (unmarked / "user.bin").exists()


def test_cli_all_and_type_conflict(isolated_home):
    assert _run("info", "--all", "--type", "public")[0] == 2


def test_cli_cache_with_multi_namespace_type(isolated_home, tmp_path):
    assert _run("list", "--type", "references", "--cache", str(tmp_path))[0] == 2


def test_public_cache_hit_refreshes_last_use(isolated_home, tmp_path, monkeypatch):
    monkeypatch.setenv("VAFT_PUBLIC_DATA_DIR", str(tmp_path / "pub"))
    target = tmp_path / "pub" / "f.dat"
    target.parent.mkdir()
    target.write_bytes(b"data")
    os.utime(target, (1, 1))
    import hashlib

    _fetch.fetch("https://example.invalid/f", sha256=hashlib.sha256(b"data").hexdigest(), filename="f.dat")
    assert target.stat().st_mtime > 1
