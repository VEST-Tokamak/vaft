"""The ``vaft/data/legacy`` release lock and its resolver (#2598).

The committed lock must equal what the registry implies and keep the sample
lock's immutability rules; the resolver is exercised on a throw-away data root
with a local HTTP server, so nothing here needs the network.
"""

from __future__ import annotations

import copy
import hashlib
import http.server
import json
from pathlib import Path
import shutil
import threading

import pytest
import yaml

from vaft.data import legacy_release, reference_resolver, resources, sample_release
from vaft.data.sample_release import ReferenceLockError

ROOT = Path(__file__).resolve().parents[1]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# -- the committed lock ----------------------------------------------------
def test_committed_lock_is_current():
    assert legacy_release.check_lock() == []


def test_lock_covers_exactly_the_registry_release_destinations():
    registry = json.loads((ROOT / legacy_release.REGISTRY).read_text(encoding="utf-8"))
    lock = legacy_release.load_lock()
    proposals = {p["reference_id"]: p for p in registry["proposed_references"]}
    assert {e["reference_id"] for e in lock["references"]} == set(proposals)
    for entry in lock["references"]:
        reference_id = entry["reference_id"]
        containers = proposals[reference_id].get("containers")
        if containers:
            wanted = {c["asset"] for c in containers}
        else:
            wanted = {
                Path(f["path"]).name for f in registry["files"]
                if f.get("destination") == f"release:{reference_id}"
            }
        assert {a["path"] for a in entry["assets"]} == wanted, reference_id
    released = {a["path"] for e in lock["references"] for a in e["assets"]}
    for entry in registry["files"]:
        if entry["retention"] == "migrate_release" and not entry["path"].endswith("_45531.csv"):
            assert Path(entry["path"]).name in released, entry["path"]


def test_asset_names_are_safe_and_disjoint_from_the_sample_lock():
    names = [a["asset"] for e in legacy_release.load_lock()["references"] for a in e["assets"]]
    assert len(names) == len(set(names))
    for entry in legacy_release.load_lock()["references"]:
        for asset in entry["assets"]:
            assert asset["asset"] == sample_release.asset_name(entry["reference_id"], asset["path"])
    samples = {a["asset"] for e in sample_release.load_lock()["references"] for a in e["assets"]}
    assert not samples & set(names)


def test_sxr_containers_restore_the_csvs_the_sample_manifest_pins():
    """Q6: only the #1186 containers are released; each names the CSV it restores."""
    lock = {e["reference_id"]: e for e in legacy_release.load_lock()["references"]}
    assets = lock["vest-45531-sxr-digitizer-v1"]["assets"]
    manifest = yaml.safe_load((ROOT / "vaft/data/samples/45531/manifest.yaml").read_text(encoding="utf-8"))
    pins = {Path(p).name: d for p, d in sample_release._pinned_sha256(manifest).items()}
    assert sorted(a["path"] for a in assets) == ["digitizer_17592_45531.h5", "digitizer_22577_45531.h5"]
    for asset in assets:
        restores = asset["restores"]
        assert restores["path"] == asset["path"].replace(".h5", ".csv")
        assert pins[restores["path"]] == restores["sha256"]
        local = ROOT / "vaft/data/legacy" / restores["path"]
        if local.is_file():
            assert local.stat().st_size == restores["size"]


# -- immutability, on a throw-away repository ------------------------------
REF = "vest-11111-test-v1"
PAYLOAD = b"legacy payload " * 100


def _repo(root: Path, payload: bytes = PAYLOAD) -> Path:
    (root / "vaft/data/legacy").mkdir(parents=True)
    (root / "vaft/data/samples").mkdir()
    (root / "docs/architecture/data_assets").mkdir(parents=True)
    (root / "vaft/data/legacy/payload.mat").write_bytes(payload)
    registry = {
        "proposed_references": [{"reference_id": REF, "shot": 11111, "kind": "scientific_reference"}],
        "files": [{
            "path": "vaft/data/legacy/payload.mat", "sha256": _sha(payload), "sha256_policy": "pinned",
            "destination": f"release:{REF}", "retention": "migrate_release",
        }],
    }
    (root / legacy_release.REGISTRY).write_text(json.dumps(registry), encoding="utf-8")
    return root


def test_lock_round_trip_and_staleness(tmp_path):
    root = _repo(tmp_path)
    legacy_release.write_lock(root)
    assert legacy_release.check_lock(root) == []
    (root / "vaft/data/legacy/payload.mat").write_bytes(b"edited")
    problems = legacy_release.check_lock(root)
    assert problems and "registry pins" in problems[0]


def test_changed_bytes_under_the_same_id_are_refused(tmp_path):
    root = _repo(tmp_path)
    legacy_release.write_lock(root)
    previous = legacy_release.load_lock(legacy_release.lock_path(root / "vaft/data"))
    shutil.rmtree(root / "vaft")
    shutil.rmtree(root / "docs")
    _repo(root, b"other bytes")
    with pytest.raises(ReferenceLockError, match="new reference_id"):
        legacy_release.build_lock(root, previous)


def test_published_bytes_may_be_absent_but_pending_ones_may_not(tmp_path):
    root = _repo(tmp_path)
    legacy_release.write_lock(root)
    lock_file = legacy_release.lock_path(root / "vaft/data")
    lock = legacy_release.load_lock(lock_file)
    (root / "vaft/data/legacy/payload.mat").unlink()
    with pytest.raises(ReferenceLockError, match="absent"):
        legacy_release.build_lock(root, lock)
    lock["references"][0]["status"] = "published"
    rebuilt = legacy_release.build_lock(root, lock)
    assert rebuilt["references"][0]["assets"] == lock["references"][0]["assets"]


def _publish(root: Path) -> dict:
    legacy_release.write_lock(root)
    lock_file = legacy_release.lock_path(root / "vaft/data")
    lock = legacy_release.load_lock(lock_file)
    lock["references"][0]["status"] = "published"
    lock_file.write_text(legacy_release.dump_lock(lock), encoding="utf-8")
    return lock


def test_a_purged_published_file_keeps_its_record(tmp_path):
    """After #2331/#207 remove the file and regenerate the registry, the lock still rebuilds."""
    root = _repo(tmp_path)
    lock = _publish(root)
    (root / "vaft/data/legacy/payload.mat").unlink()
    registry_file = root / legacy_release.REGISTRY
    registry = json.loads(registry_file.read_text())
    registry["files"] = []
    registry_file.write_text(json.dumps(registry))
    assert legacy_release.check_lock(root) == []
    assert legacy_release.build_lock(root)["references"][0]["assets"] == lock["references"][0]["assets"]


def test_a_published_reference_cannot_gain_files(tmp_path):
    root = _repo(tmp_path)
    _publish(root)
    (root / "vaft/data/legacy/extra.mat").write_bytes(b"extra")
    registry_file = root / legacy_release.REGISTRY
    registry = json.loads(registry_file.read_text())
    registry["files"].append(dict(registry["files"][0], path="vaft/data/legacy/extra.mat", sha256=_sha(b"extra")))
    registry_file.write_text(json.dumps(registry))
    with pytest.raises(ReferenceLockError, match="new reference_id"):
        legacy_release.build_lock(root)


def test_a_withdrawn_current_reference_is_refused(tmp_path):
    root = _repo(tmp_path)
    legacy_release.write_lock(root)
    lock = legacy_release.load_lock(legacy_release.lock_path(root / "vaft/data"))
    lock["references"][0]["status"] = "withdrawn"
    with pytest.raises(ReferenceLockError, match="withdrawn"):
        legacy_release.build_lock(root, lock)


def test_base_comparison_refuses_hand_edits(tmp_path):
    root = _repo(tmp_path)
    legacy_release.write_lock(root)
    lock_file = legacy_release.lock_path(root / "vaft/data")
    base = legacy_release.load_lock(lock_file)
    published = copy.deepcopy(base)
    published["references"][0]["status"] = "published"
    lock_file.write_text(legacy_release.dump_lock(published), encoding="utf-8")
    assert legacy_release.check_lock(root, base=base) == []  # pending -> published is allowed
    assert any("not allowed" in p for p in legacy_release.check_lock(root, base={**published,
               "references": [dict(published["references"][0], status="withdrawn")]}))
    assert any("removed" in p for p in legacy_release.check_lock(root, base={
        "references": [*published["references"], dict(published["references"][0], reference_id="gone")]}))


# -- the resolver ----------------------------------------------------------
@pytest.fixture
def env(tmp_path, monkeypatch):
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
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    data = tmp_path / "data"
    (data / "legacy").mkdir(parents=True)
    (data / "samples").mkdir()
    monkeypatch.setattr(resources, "data_path", lambda name="": data / name)
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("VAFT_OFFLINE", raising=False)
    monkeypatch.setattr(
        sample_release, "asset_url",
        lambda asset, *, tag=None, repository=None: f"{base}/{tag}/{asset}",
    )
    reference_resolver._HASHES.clear()
    asset = sample_release.asset_name(REF, "payload.mat")
    served[asset] = PAYLOAD

    def write(status="published", checkout=False):
        lock = {
            "repository": "VEST-Tokamak/vaft", "release_tag": "samples-v1",
            "references": [{
                "reference_id": REF, "shot": 11111, "status": status, "current": True,
                "assets": [{"path": "payload.mat", "asset": asset, "size": len(PAYLOAD), "sha256": _sha(PAYLOAD)}],
            }],
        }
        (data / legacy_release.LOCK_RELATIVE).write_text(yaml.safe_dump(lock), encoding="utf-8")
        if checkout:
            (data / "legacy" / "payload.mat").write_bytes(PAYLOAD)

    yield {"write": write, "requests": requests, "served": served, "asset": asset, "data": data}
    httpd.shutdown()
    httpd.server_close()


def test_checkout_hit_needs_no_network(env):
    env["write"](checkout=True)
    found = legacy_release.resolve("payload.mat")
    assert found.source == "checkout" and found.reference_id == REF
    assert env["requests"] == []


def test_checkout_mismatch_is_an_error(env):
    env["write"](checkout=True)
    (env["data"] / "legacy" / "payload.mat").write_bytes(b"edited")
    with pytest.raises(reference_resolver.ReferenceIntegrityError):
        legacy_release.resolve("payload.mat")


def test_download_verifies_then_caches(env):
    env["write"]()
    first = legacy_release.resolve("payload.mat")
    assert first.source == "download" and first.path.read_bytes() == PAYLOAD
    second = legacy_release.resolve("payload.mat")
    assert second.source == "cache" and second.path == first.path
    assert env["requests"] == [env["asset"]]


def test_corrupt_download_is_rejected(env):
    env["write"]()
    env["served"][env["asset"]] = b"x" * len(PAYLOAD)
    with pytest.raises(reference_resolver.ReferenceIntegrityError):
        legacy_release.resolve("payload.mat")


def test_pending_and_offline_are_unavailable(env, monkeypatch):
    env["write"](status="pending")
    with pytest.raises(reference_resolver.ReferenceUnavailableError) as info:
        legacy_release.resolve("payload.mat")
    assert info.value.reason == "unpublished"
    env["write"]()
    monkeypatch.setenv("VAFT_OFFLINE", "1")
    with pytest.raises(reference_resolver.ReferenceUnavailableError) as info:
        legacy_release.resolve("payload.mat")
    assert info.value.reason == "offline"
    assert env["requests"] == []


def test_the_current_reference_wins_over_a_superseded_one(env):
    env["write"]()
    lock_file = env["data"] / legacy_release.LOCK_RELATIVE
    lock = yaml.safe_load(lock_file.read_text())
    old = copy.deepcopy(lock["references"][0])
    old.update(reference_id="vest-11111-test-v0", current=False)
    old["assets"][0].update(asset="vest-11111-test-v0__payload.mat", sha256="0" * 64)
    lock["references"].insert(0, old)
    lock_file.write_text(yaml.safe_dump(lock))
    assert legacy_release.expected("payload.mat").reference_id == REF


def test_unknown_and_unsafe_names(env):
    env["write"]()
    with pytest.raises(KeyError):
        legacy_release.resolve("nothing.mat")
    with pytest.raises(ValueError):
        legacy_release.resolve("../payload.mat")


def test_real_lock_resolves_present_files_from_the_checkout():
    for entry in legacy_release.load_lock()["references"]:
        for asset in entry["assets"]:
            if (ROOT / "vaft/data/legacy" / asset["path"]).is_file():
                found = legacy_release.resolve(asset["path"], download=False)
                assert found.source == "checkout"
                return
    pytest.skip("no released legacy file is present in this checkout")
