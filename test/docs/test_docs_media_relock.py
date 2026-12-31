"""Offline regression tests for relocking a local docs tree."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def media():
    script = Path(__file__).resolve().parents[2] / "docs" / "scripts" / "media.py"
    spec = importlib.util.spec_from_file_location("vaft_docs_media_relock", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _entry(name, content):
    digest = hashlib.sha256(content).hexdigest()
    return {"sha256": digest, "bytes": len(content), "asset": f"{digest[:16]}-{name}"}


@pytest.fixture
def lockfile(tmp_path):
    (tmp_path / "assets").mkdir()
    lock = {
        "schema_version": 1,
        "repository": "test/docs",
        "release": "docs-media",
        "include": ["assets/*.gif"],
        "files": {
            "assets/a.gif": _entry("a.gif", b"a"),
            "assets/b.gif": _entry("b.gif", b"b"),
        },
    }
    path = tmp_path / "media.lock.json"
    # Noncanonical formatting makes even a formatting-only rewrite visible.
    path.write_bytes(json.dumps(lock).encode())
    return path


@pytest.mark.parametrize("partial", [False, True], ids=["cold", "changed-and-added"])
def test_missing_inputs_preserve_lock(media, lockfile, partial):
    docs = lockfile.parent
    before = lockfile.read_bytes()
    if partial:
        (docs / "assets/a.gif").write_bytes(b"changed")
        (docs / "assets/new.gif").write_bytes(b"new")

    with pytest.raises(media.MediaError) as caught:
        media.relock(docs)
    message = str(caught.value)
    assert "assets/b.gif" in message
    assert ("assets/a.gif" in message) == (not partial)
    assert "media.py fetch" in message
    assert lockfile.read_bytes() == before


def test_lock_cli_reports_missing_inputs(media, lockfile, capsys):
    before = lockfile.read_bytes()
    assert media.main(["lock", "--docs", str(lockfile.parent)]) != 0
    error = capsys.readouterr().err
    assert "assets/a.gif" in error and "assets/b.gif" in error
    assert lockfile.read_bytes() == before


def test_complete_regeneration_and_addition(media, lockfile):
    docs = lockfile.parent
    expected = json.loads(lockfile.read_bytes())
    for name, content in [("a.gif", b"A"), ("b.gif", b"longer"), ("new.gif", b"new")]:
        path = f"assets/{name}"
        (docs / path).write_bytes(content)
        expected["files"][path] = _entry(name, content)
    (docs / "assets/ignored.png").write_bytes(b"ignored")

    assert media.relock(docs) == expected
    assert media.load_lock(docs) == expected
    assert media.verify(docs) == []


def test_unchanged_lock_keeps_format_and_mtime(media, lockfile):
    docs = lockfile.parent
    (docs / "assets/a.gif").write_bytes(b"a")
    (docs / "assets/b.gif").write_bytes(b"b")
    os.utime(lockfile, (1_600_000_000, 1_600_000_000))
    before = lockfile.read_bytes(), lockfile.stat().st_mtime_ns
    media.relock(docs)
    assert (lockfile.read_bytes(), lockfile.stat().st_mtime_ns) == before


def test_invalid_new_entry_preserves_lock(media, lockfile, monkeypatch):
    docs = lockfile.parent
    (docs / "assets/a.gif").write_bytes(b"a")
    (docs / "assets/b.gif").write_bytes(b"b")
    (docs / "assets/new.gif").write_bytes(b"new")
    before = lockfile.read_bytes()
    original = media._sha256
    monkeypatch.setattr(media, "_sha256", lambda p: "bad" if p.name == "new.gif" else original(p))
    with pytest.raises(media.MediaError, match="assets/new.gif"):
        media.relock(docs)
    assert lockfile.read_bytes() == before


def test_interrupted_replace_preserves_lock_and_cleans_up(media, lockfile, monkeypatch):
    docs = lockfile.parent
    (docs / "assets/a.gif").write_bytes(b"changed")
    (docs / "assets/b.gif").write_bytes(b"b")
    before = lockfile.read_bytes()
    original_paths = set(docs.iterdir())

    def interrupt(source, destination):
        assert Path(destination) == lockfile
        assert Path(source).parent == docs
        assert lockfile.read_bytes() == before
        staged = json.loads(Path(source).read_bytes())
        assert staged["files"]["assets/a.gif"] == _entry("a.gif", b"changed")
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        media.relock(docs)
    assert lockfile.read_bytes() == before
    assert set(docs.iterdir()) == original_paths


def test_relock_requires_existing_lock(media, tmp_path):
    with pytest.raises(media.MediaError, match="does not exist"):
        media.relock(tmp_path)
    assert not (tmp_path / "media.lock.json").exists()
