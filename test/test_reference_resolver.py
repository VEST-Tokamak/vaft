"""Reference-sample resolution, fetching and verification (#2329).

Every test builds a throw-away data root (manifest, files, Release lock) and
points :func:`vaft.data.resources.data_path` at it, so nothing here depends on
the real samples or on the network; downloads go to a local HTTP server.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import http.server
import io
import json
from pathlib import Path
import threading

import pytest
import yaml

from vaft.data import reference_resolver as resolver
from vaft.data import resources, sample_release, storage

SHOT = 12345
REF = "vest-12345-test-v1"
OMAS = b"omas-bytes " * 1000
SOURCE = b"source-bytes " * 2000
SMALL = b"small provenance record\n"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_root(root: Path, *, status="published", checkout=True, lock_omas_sha=None,
                projection=False):
    sample = root / "samples" / str(SHOT)
    (sample / "source").mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "reference_id": REF + ("-wheel" if projection else ""),
        "shot": SHOT,
        "representations": {
            "omas": {"path": "omas.json.gz", "sha256": _sha(OMAS), "package": "repository-only"},
        },
        "pipeline": {"config": "source/small.yaml", "config_sha256": _sha(SMALL)},
        "external": {"path": "../../elsewhere/file.bin", "sha256": "0" * 64},
    }
    (sample / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (sample / "source" / "small.yaml").write_bytes(SMALL)
    if checkout:
        (sample / "omas.json.gz").write_bytes(OMAS)
        (sample / "source" / "big.json.gz").write_bytes(SOURCE)
    files = [
        {"path": "omas.json.gz", "size": len(OMAS), "sha256": lock_omas_sha or _sha(OMAS)},
        {"path": "source/big.json.gz", "size": len(SOURCE), "sha256": _sha(SOURCE)},
    ]
    lock = {"schema_version": 1, "repository": "VEST-Tokamak/vaft", "release_tag": "samples-v1",
            "references": [], "projections": []}
    if projection:
        lock["projections"].append({"reference_id": REF + "-wheel", "projection_of": REF,
                                    "shot": SHOT, "files": files[:1]})
    else:
        lock["references"].append({
            "reference_id": REF, "shot": SHOT, "status": status, "current": True,
            "assets": [dict(f, asset=sample_release.asset_name(REF, f["path"])) for f in files],
        })
    (root / "samples" / "release_lock.yaml").write_text(yaml.safe_dump(lock), encoding="utf-8")
    return sample


@pytest.fixture
def server(tmp_path):
    """A local HTTP server; ``serve[asset] = bytes`` publishes an asset."""
    served: dict[str, bytes] = {}
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            name = self.path.rsplit("/", 1)[-1]
            requests.append(name)
            if name not in served:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(served[name])))
            self.end_headers()
            self.wfile.write(served[name])

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield {"served": served, "requests": requests, "base": base}
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def env(tmp_path, monkeypatch, server):
    root = tmp_path / "data"
    cache = tmp_path / "cache"
    monkeypatch.setattr(resources, "data_path", lambda name="": root / name)
    monkeypatch.setenv("VAFT_CACHE_DIR", str(cache))
    monkeypatch.delenv("VAFT_OFFLINE", raising=False)
    monkeypatch.setattr(
        sample_release, "asset_url",
        lambda asset, *, tag=None, repository=None: f"{server['base']}/{tag}/{asset}",
    )
    resolver._HASHES.clear()
    resolver._LOCKS.clear()
    server["served"].update({
        sample_release.asset_name(REF, "omas.json.gz"): OMAS,
        sample_release.asset_name(REF, "source/big.json.gz"): SOURCE,
    })
    return {"root": root, "cache": cache, **server}


def test_checkout_hit_is_verified_and_needs_no_network(env):
    sample = _write_root(env["root"])
    found = resolver.resolve(SHOT, "omas.json.gz")
    assert found.source == "checkout" and found.path == sample / "omas.json.gz"
    assert resources.sample(SHOT) == sample / "omas.json.gz"
    assert env["requests"] == []


def test_checkout_mismatch_is_an_error_not_a_fallback(env):
    sample = _write_root(env["root"])
    (sample / "omas.json.gz").write_bytes(b"edited")
    with pytest.raises(resolver.ReferenceIntegrityError, match="new reference_id"):
        resources.sample(SHOT)
    assert env["requests"] == []


def test_download_verifies_then_caches(env):
    _write_root(env["root"], checkout=False)
    first = resolver.resolve(SHOT, "source/big.json.gz")
    assert first.source == "download"
    assert first.path.read_bytes() == SOURCE
    assert first.path.parent.parent == env["cache"] / "references" / "samples"
    record = json.loads((first.path.parent / storage.ENTRY_RECORD).read_text())
    assert record["reference_id"] == REF and record["sha256"] == _sha(SOURCE)
    second = resolver.resolve(SHOT, "source/big.json.gz")
    assert second.source == "cache" and second.path == first.path
    assert env["requests"] == [sample_release.asset_name(REF, "source/big.json.gz")]
    # the public helpers keep returning a local Path
    assert resources.sample(SHOT).read_bytes() == OMAS
    assert resources.sample_file(SHOT, "source/big.json.gz") == first.path


def test_corrupt_download_is_rejected_and_nothing_is_cached(env):
    _write_root(env["root"], checkout=False)
    env["served"][sample_release.asset_name(REF, "omas.json.gz")] = b"x" * len(OMAS)
    with pytest.raises(resolver.ReferenceIntegrityError, match="Nothing was cached"):
        resources.sample(SHOT)
    namespace = env["cache"] / "references" / "samples"
    assert not [p for p in namespace.iterdir() if not p.name.startswith(".")]


@pytest.mark.parametrize("payload", [OMAS + b"extra", OMAS[:-10]], ids=["oversized", "truncated"])
def test_truncated_or_oversized_download_is_rejected(env, payload):
    _write_root(env["root"], checkout=False)
    env["served"][sample_release.asset_name(REF, "omas.json.gz")] = payload
    with pytest.raises(resolver.ReferenceIntegrityError):
        resolver.resolve(SHOT, "omas.json.gz")


def test_missing_release_asset_is_unavailable_not_corrupt(env):
    _write_root(env["root"], checkout=False)
    del env["served"][sample_release.asset_name(REF, "omas.json.gz")]
    with pytest.raises(resolver.ReferenceUnavailableError, match="404") as excinfo:
        resources.sample(SHOT)
    assert excinfo.value.reason == "network"
    assert "Clone the VAFT" not in str(excinfo.value)  # not mislabelled as repository-only


def test_unwritable_cache_is_a_file_not_found_with_guidance(env, monkeypatch):
    _write_root(env["root"], checkout=False)

    def refuse(*args, **kwargs):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(storage, "publish_entry", refuse)
    with pytest.raises(FileNotFoundError, match="VAFT_CACHE_DIR to a writable") as excinfo:
        resources.sample(SHOT)
    assert excinfo.value.reason == "cache"


def test_windows_style_paths_are_refused(env):
    _write_root(env["root"])
    for bad in ("..\\..\\x", "C:/x", "source\\big.json.gz"):
        with pytest.raises(ValueError, match="relative"):
            resolver.resolve(SHOT, bad)


def test_corrupt_cache_entry_is_reported_not_redownloaded(env):
    _write_root(env["root"], checkout=False)
    path = resolver.resolve(SHOT, "omas.json.gz").path
    path.write_bytes(b"y" * len(OMAS))
    resolver._HASHES.clear()
    with pytest.raises(resolver.ReferenceIntegrityError, match="vaft cache clear --type references"):
        resolver.resolve(SHOT, "omas.json.gz")
    assert len(env["requests"]) == 1


def test_offline_mode_raises_the_explicit_error(env, monkeypatch):
    _write_root(env["root"], checkout=False)
    monkeypatch.setenv("VAFT_OFFLINE", "1")
    with pytest.raises(FileNotFoundError) as excinfo:
        resolver.resolve(SHOT, "omas.json.gz")
    message = str(excinfo.value)
    assert isinstance(excinfo.value, resolver.ReferenceUnavailableError)
    assert excinfo.value.reason == "offline"
    for needle in (str(SHOT), REF, _sha(OMAS), "VAFT_OFFLINE", f"vaft data fetch {SHOT}"):
        assert needle in message
    assert env["requests"] == []
    # a verified cached copy is still used offline
    monkeypatch.delenv("VAFT_OFFLINE")
    resolver.resolve(SHOT, "omas.json.gz")
    monkeypatch.setenv("VAFT_OFFLINE", "yes")
    assert resolver.resolve(SHOT, "omas.json.gz").source == "cache"


def test_unpublished_asset_keeps_the_repository_only_message(env):
    _write_root(env["root"], status="pending", checkout=False)
    with pytest.raises(FileNotFoundError) as excinfo:
        resources.sample(SHOT)
    message = str(excinfo.value)
    assert "Clone the VAFT GitHub repository" in message
    assert "pending, not published yet" in message
    assert env["requests"] == []


def test_concurrent_fetches_publish_one_complete_entry(env):
    """Threads here; cross-process atomicity is storage.publish_entry's rename under its flock."""
    _write_root(env["root"], checkout=False)
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(lambda _: resolver.resolve(SHOT, "source/big.json.gz").path, range(6)))
    assert len(set(paths)) == 1 and paths[0].read_bytes() == SOURCE
    namespace = env["cache"] / "references" / "samples"
    assert not list(namespace.glob(".*.part"))
    assert [p.name for p in namespace.iterdir() if not p.name.startswith(".")] == [
        sample_release.asset_name(REF, "source/big.json.gz")
    ]


def test_unknown_shot_and_unsafe_paths(env):
    _write_root(env["root"])
    with pytest.raises(ValueError, match="Unknown VAFT sample shot"):
        resolver.resolve(99999, "omas.json.gz")
    with pytest.raises(ValueError, match="relative"):
        resolver.resolve(SHOT, "../../etc/passwd")


def test_manifest_and_lock_must_agree(env):
    _write_root(env["root"], lock_omas_sha="f" * 64)
    with pytest.raises(resolver.ReferenceIntegrityError, match="manifest pins"):
        resources.sample(SHOT)


def test_small_pinned_files_resolve_from_the_checkout_only(env):
    _write_root(env["root"])
    found = resolver.resolve(SHOT, "source/small.yaml")
    assert found.source == "checkout" and found.sha256 == _sha(SMALL)
    paths = {item.path for item in resolver.expected_files(SHOT)}
    assert paths == {"omas.json.gz", "source/big.json.gz", "source/small.yaml"}  # no ../ pin
    with pytest.raises(resolver.ReferenceUnavailableError, match="not a Release asset"):
        resolver.resolve(SHOT, "source/not-there.txt")


def test_wheel_projection_is_never_downloaded(env):
    sample = _write_root(env["root"], checkout=False, projection=True)
    with pytest.raises(resolver.ReferenceUnavailableError, match="not a Release asset"):
        resources.sample(SHOT)
    (sample / "omas.json.gz").write_bytes(OMAS)
    assert resources.sample(SHOT) == sample / "omas.json.gz"
    assert env["requests"] == []


def test_an_installed_projection_reaches_its_parents_released_files(env):
    """The wheel ships a projection; its ``source/`` dump is the parent's asset."""
    sample = _write_root(env["root"], checkout=False, projection=True)
    lock_path = env["root"] / "samples" / "release_lock.yaml"
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    files = [  # the parent's omas differs from the projection's: never served for it
        {"path": "omas.json.gz", "size": len(OMAS) + 1, "sha256": "f" * 64},
        {"path": "source/big.json.gz", "size": len(SOURCE), "sha256": _sha(SOURCE)},
    ]
    lock["references"].append({
        "reference_id": REF, "shot": SHOT, "status": "published", "current": True,
        "assets": [dict(f, asset=sample_release.asset_name(REF, f["path"])) for f in files],
    })
    lock_path.write_text(yaml.safe_dump(lock), encoding="utf-8")

    found = resolver.resolve(SHOT, "source/big.json.gz")
    assert found.source == "download" and found.path.read_bytes() == SOURCE
    assert found.reference_id == REF  # the parent's asset, not the projection's
    assert env["requests"] == [sample_release.asset_name(REF, "source/big.json.gz")]
    # The projection's own file stays wheel-only: never fetched from the parent.
    with pytest.raises(resolver.ReferenceUnavailableError, match="not a Release asset"):
        resources.sample(SHOT)
    (sample / "omas.json.gz").write_bytes(OMAS)
    assert resources.sample(SHOT) == sample / "omas.json.gz"
    assert len(env["requests"]) == 1


def test_no_network_at_import():
    import subprocess
    import sys

    code = (
        "import socket\n"
        "def refuse(*a, **k):\n"
        "    raise AssertionError('network access at import time')\n"
        "socket.socket.connect = refuse\n"
        "socket.create_connection = refuse\n"
        "import vaft.data.reference_resolver, vaft.data.resources, vaft.cli.data\n"
    )
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root)


def test_cli_fetch_verify_where(env):
    from vaft.cli import data as cli

    _write_root(env["root"], checkout=False)
    out = io.StringIO()
    assert cli.main(["where", str(SHOT)], out=out) == 0
    assert "missing" in out.getvalue() and "[published]" in out.getvalue()
    assert env["requests"] == []

    out = io.StringIO()
    assert cli.main(["fetch", str(SHOT), "--json"], out=out) == 0
    rows = json.loads(out.getvalue())
    assert {row["source"] for row in rows} == {"download"}
    assert len(rows) == 2  # released files only, not the small record in Git

    out = io.StringIO()
    assert cli.main(["verify", str(SHOT)], out=out) == 0
    assert "3 verified, 0 missing, 0 corrupt" in out.getvalue()  # 2 cached + small record

    # corrupt a cached copy: verify reports it and fails
    entry = env["cache"] / "references" / "samples" / sample_release.asset_name(REF, "omas.json.gz")
    (entry / "omas.json.gz").write_bytes(b"z" * len(OMAS))
    resolver._HASHES.clear()
    out = io.StringIO()
    assert cli.main(["verify", str(SHOT)], out=out) == 1
    assert "problem:" in out.getvalue()


def test_cli_fetch_reports_unpublished_and_fails(env):
    from vaft.cli import data as cli

    _write_root(env["root"], status="pending", checkout=False)
    out = io.StringIO()
    assert cli.main(["fetch", str(SHOT)], out=out) == 1
    assert "0 available, 2 unavailable" in out.getvalue()


def test_cli_is_registered():
    from vaft.cli import _main

    assert "data" in _main._COMMANDS


def test_real_samples_resolve_from_the_checkout_and_match_the_lock(monkeypatch):
    """Every released file of the committed samples verifies in this checkout."""
    monkeypatch.setenv("VAFT_OFFLINE", "1")
    checked = 0
    for shot in resources.available_samples():
        for item in resolver.expected_files(shot):
            local = resources.data_path(f"samples/{shot}/{item.path}")
            if item.asset and local.is_file():
                assert resolver.resolve(shot, item.path).source == "checkout"
                checked += 1
    if resources.data_path("samples/39915/imas.nc").is_file():  # full checkout, not the wheel
        assert checked >= 10


def test_mcp_list_samples_never_downloads(env):
    """Listing samples is a probe: published-but-absent files stay absent."""
    from vaft.mcp import _tools

    _write_root(env["root"], checkout=False)
    rows = json.loads(json.dumps(_tools.list_samples()))
    assert env["requests"] == []
    assert next(r for r in rows["items"] if r["shot"] == SHOT)["installed"] is False
