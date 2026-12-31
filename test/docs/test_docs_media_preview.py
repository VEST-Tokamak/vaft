"""Offline regression tests: ``build.py --regenerate-only`` honours the media flags.

Every test drives ``main`` against a synthetic checkout under ``tmp_path``:
git, the generators and provenance writing are stubbed, and any attempt to
download is intercepted, so nothing touches the network, git state or the repo.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

CONTENT = b"GIF89a synthetic preview frame"
DIGEST = hashlib.sha256(CONTENT).hexdigest()
LOCKED = "assets/preview.gif"


@pytest.fixture
def build(monkeypatch):
    script = Path(__file__).resolve().parents[2] / "docs" / "build.py"
    spec = importlib.util.spec_from_file_location("vaft_docs_build_preview", script)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checkout(tmp_path, monkeypatch, build):
    """A fake checkout whose docs/ carries one small locked file; returns a call log."""
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    lock = {
        "schema_version": 1,
        "repository": "example/docs",
        "release": "docs-media",
        "include": ["assets/*.gif"],
        "files": {
            LOCKED: {"sha256": DIGEST, "bytes": len(CONTENT), "asset": f"{DIGEST[:16]}-preview.gif"},
        },
    }
    (docs / "media.lock.json").write_text(json.dumps(lock), encoding="utf-8")

    log = {"downloads": [], "regenerated": [], "provenance": []}

    def fake_urlopen(request, *args, **kwargs):
        log["downloads"].append(getattr(request, "full_url", request))
        raise AssertionError("no download expected")

    def fake_git(_repo, *args, check=True):
        out = "main" if "--abbrev-ref" in args else ("2026-01-01T00:00:00+00:00" if args[0] == "show" else "0" * 40)
        return subprocess.CompletedProcess(["git", *args], 0, stdout=out + "\n", stderr="")

    def fake_regenerate(track, *, quiet=False):
        assert track.root == repo
        placed = docs / LOCKED
        log["regenerated"].append(placed.read_bytes() if placed.exists() else None)

    # main() derives the checkout from build.__file__; point it at the fake one.
    monkeypatch.setattr(build, "__file__", str(docs / "build.py"))
    monkeypatch.setattr(build, "_require", lambda tool: None)
    monkeypatch.setattr(build, "_git", fake_git)
    monkeypatch.setattr(build, "_read_version", lambda root: "0.0.0")
    monkeypatch.setattr(build, "declared_generators", lambda d: [{"module": "m", "output": "o"}])
    monkeypatch.setattr(build, "regenerate_data", fake_regenerate)
    monkeypatch.setattr(build, "write_track_provenance", lambda t: log["provenance"].append(t))
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    # Keep the default cache inside tmp_path, never in the user's home.
    monkeypatch.setenv("VAFT_DOCS_MEDIA_CACHE", str(tmp_path / "default-cache"))
    log["docs"] = docs
    log["tmp"] = tmp_path
    return log


def _warm(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    (cache / DIGEST).write_bytes(CONTENT)
    return cache


def test_offline_cold_cache_fails_without_downloading(build, checkout, capsys):
    cold = checkout["tmp"] / "cold"
    code = build.main(["--regenerate-only", "--offline-media", "--media-cache", str(cold), "--quiet"])
    assert code == build.EXIT_FAILED
    assert checkout["downloads"] == []
    assert checkout["regenerated"] == [] and checkout["provenance"] == []
    assert not (checkout["docs"] / LOCKED).exists()
    err = capsys.readouterr().err
    assert "fetching is disabled" in err and str(cold) in err


def test_offline_explicit_warm_cache_succeeds(build, checkout):
    cache = _warm(checkout["tmp"] / "warm")
    code = build.main(["--regenerate-only", "--offline-media", "--media-cache", str(cache), "--quiet"])
    assert code == build.EXIT_OK
    assert checkout["downloads"] == []
    assert checkout["regenerated"] == [CONTENT]  # media placed before generators ran
    assert len(checkout["provenance"]) == 1


def test_online_explicit_warm_cache_uses_it(build, checkout):
    cache = _warm(checkout["tmp"] / "warm")
    code = build.main(["--regenerate-only", "--media-cache", str(cache), "--quiet"])
    assert code == build.EXIT_OK
    assert checkout["downloads"] == []
    assert (checkout["docs"] / LOCKED).read_bytes() == CONTENT
    assert not (checkout["tmp"] / "default-cache").exists()


def test_ordinary_defaults_are_passed_through(build, checkout, monkeypatch):
    calls = []

    def spy(track, cache=None, *, offline=False):
        calls.append((track.root, cache, offline))
        return []

    monkeypatch.setattr(build, "materialize_media", spy)
    assert build.main(["--regenerate-only", "--quiet"]) == build.EXIT_OK
    assert calls == [(checkout["docs"].parent, None, False)]
    assert len(checkout["regenerated"]) == 1


def test_ordinary_defaults_download_into_default_cache(build, checkout, monkeypatch):
    class Response:
        def __init__(self):
            self._data = [CONTENT, b""]

        def read(self, *args):
            return self._data.pop(0) if self._data else b""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def serving_urlopen(request, *args, **kwargs):
        checkout["downloads"].append(request.full_url)
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", serving_urlopen)
    assert build.main(["--regenerate-only", "--quiet"]) == build.EXIT_OK
    assert len(checkout["downloads"]) == 1
    assert checkout["downloads"][0].endswith(f"{DIGEST[:16]}-preview.gif")
    assert (checkout["tmp"] / "default-cache" / DIGEST).read_bytes() == CONTENT
    assert checkout["regenerated"] == [CONTENT]


def test_lockless_checkout_needs_no_media(build, checkout):
    (checkout["docs"] / "media.lock.json").unlink()
    code = build.main(["--regenerate-only", "--offline-media", "--media-cache",
                       str(checkout["tmp"] / "cold"), "--quiet"])
    assert code == build.EXIT_OK
    assert checkout["downloads"] == []
