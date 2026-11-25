"""Release lock and catalog of the reference samples (#2328)."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
from pathlib import Path
import re
import sys

import pytest
import yaml

from vaft.data import sample_catalog, sample_release
from vaft.data.sample_release import ReferenceLockError

_ROOT = Path(__file__).resolve().parents[1]


def _load_publisher():
    script = _ROOT / "workflow" / "reference_samples" / "publish_release.py"
    spec = importlib.util.spec_from_file_location("publish_release", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["publish_release"] = module
    spec.loader.exec_module(module)
    return module


def _sample(root: Path, shot: int, reference_id: str, payload: bytes = b"{}", *, big_source: bool = True) -> dict:
    directory = root / "samples" / str(shot)
    (directory / "source").mkdir(parents=True, exist_ok=True)
    omas = gzip.compress(payload, mtime=0)
    (directory / "omas.json.gz").write_bytes(omas)
    raw = b"r" * (sample_release.RELEASE_MIN_BYTES if big_source else 10)
    (directory / "source" / "raw.json.gz").write_bytes(raw)
    (directory / "source" / "config.yaml").write_text("x: 1\n")
    manifest = {
        "schema_version": 1,
        "reference_id": reference_id,
        "shot": shot,
        "machine": "VEST",
        "imas_dd_version": "3.41.0",
        "source": {
            "kind": "pipeline-until-efit",
            "git_commit": "a" * 40,
            "filedb_root": "server, ~/private/path",
            "raw_source": "source/raw.json.gz",
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
        },
        "representations": {
            "omas": {"path": "omas.json.gz", "sha256": hashlib.sha256(omas).hexdigest(), "size": len(omas)}
        },
    }
    (directory / "manifest.yaml").write_text(yaml.safe_dump(manifest))
    return manifest


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    _sample(root, 11111, "test-11111-v1")
    return root


# -- the repository's own lock ------------------------------------------------
def test_committed_lock_is_current():
    assert sample_release.check_lock() == []


def test_committed_lock_names_safe_unique_assets():
    lock = sample_release.load_lock()
    names = [a["asset"] for e in lock["references"] for a in e["assets"]]
    assert len(names) == len(set(names))
    assert all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]", n) for n in names)
    ids = [e["reference_id"] for e in lock["references"]]
    assert len(ids) == len(set(ids))


# -- building the lock -------------------------------------------------------
def test_release_set_is_representations_and_large_sources(data_root):
    lock = sample_release.build_lock(data_root, previous={})
    (entry,) = lock["references"]
    assert [a["path"] for a in entry["assets"]] == ["omas.json.gz", "source/raw.json.gz"]
    assert entry["status"] == "pending" and entry["current"] is True
    assert entry["assets"][1]["asset"] == "test-11111-v1__source__raw.json.gz"


def test_small_sources_stay_in_git(tmp_path):
    root = tmp_path / "data"
    _sample(root, 22222, "test-22222-v1", big_source=False)
    (entry,) = sample_release.build_lock(root, previous={})["references"]
    assert [a["path"] for a in entry["assets"]] == ["omas.json.gz"]


def test_changed_bytes_under_the_same_id_are_refused(data_root):
    first = sample_release.build_lock(data_root, previous={})
    _sample(data_root, 11111, "test-11111-v1", payload=b'{"changed": 1}')
    with pytest.raises(ReferenceLockError, match="need a new reference_id"):
        sample_release.build_lock(data_root, previous=first)
    _sample(data_root, 11111, "test-11111-v2", payload=b'{"changed": 1}')
    assert sample_release.build_lock(data_root, previous=first)["references"][0]["reference_id"] == "test-11111-v2"


def test_manifest_pin_must_match_the_stored_file(data_root):
    (data_root / "samples" / "11111" / "source" / "raw.json.gz").write_bytes(b"x" * sample_release.RELEASE_MIN_BYTES)
    with pytest.raises(ReferenceLockError, match="pins"):
        sample_release.build_lock(data_root, previous={})


def test_published_references_survive_supersession(data_root):
    first = sample_release.build_lock(data_root, previous={})
    first["references"][0]["status"] = "published"
    again = sample_release.build_lock(data_root, previous=first)
    assert again["references"][0]["status"] == "published"
    _sample(data_root, 11111, "test-11111-v2", payload=b'{"new": 1}')
    moved = {e["reference_id"]: e for e in sample_release.build_lock(data_root, previous=first)["references"]}
    assert moved["test-11111-v1"]["current"] is False and moved["test-11111-v1"]["status"] == "published"
    assert moved["test-11111-v2"]["status"] == "pending"


def test_unpublished_superseded_references_are_dropped(data_root):
    first = sample_release.build_lock(data_root, previous={})
    _sample(data_root, 11111, "test-11111-v2", payload=b'{"new": 1}')
    ids = [e["reference_id"] for e in sample_release.build_lock(data_root, previous=first)["references"]]
    assert ids == ["test-11111-v2"]


def test_wheel_projection_needs_its_own_id(data_root):
    wheel = data_root / "wheel_samples" / "11111"
    wheel.mkdir(parents=True)
    (wheel / "manifest.yaml").write_text(yaml.safe_dump({"reference_id": "test-11111-v1"}))
    with pytest.raises(ReferenceLockError, match="its own id"):
        sample_release.build_lock(data_root, previous={})
    (wheel / "manifest.yaml").write_text(
        yaml.safe_dump({"reference_id": "test-11111-v1-wheel", "projection_of": "nope"})
    )
    with pytest.raises(ReferenceLockError, match="unknown projection_of"):
        sample_release.build_lock(data_root, previous={})
    (wheel / "manifest.yaml").write_text(
        yaml.safe_dump({"reference_id": "test-11111-v1-wheel", "projection_of": "test-11111-v1"})
    )
    assert sample_release.build_lock(data_root, previous={})["references"]


def test_repository_wheel_projection_has_its_own_identity():
    wheel = yaml.safe_load((_ROOT / "vaft/data/wheel_samples/39915/manifest.yaml").read_text())
    registered = yaml.safe_load((_ROOT / "vaft/data/samples/39915/manifest.yaml").read_text())
    assert wheel["reference_id"] != registered["reference_id"]
    assert wheel["projection_of"] == registered["reference_id"]


@pytest.mark.parametrize("bad", ["ref id", "ref/x", "ref~1"])
def test_unsafe_asset_names_are_refused(bad):
    with pytest.raises(ReferenceLockError):
        sample_release.asset_name(bad, "omas.json.gz")


# -- catalog -------------------------------------------------------------------
def test_catalog_links_only_published_assets(data_root):
    lock = sample_release.build_lock(data_root, previous={})
    sample_release.lock_path(data_root).write_text(sample_release.dump_lock(lock))
    snapshot = sample_catalog.catalog(data_root)
    assert snapshot["counts"] == {"registered": 1, "published": 0, "pending": 1, "packaged": 0}
    assert all(a["url"] is None for a in snapshot["references"][0]["assets"])
    lock["references"][0]["status"] = "published"
    sample_release.lock_path(data_root).write_text(sample_release.dump_lock(lock))
    snapshot = sample_catalog.catalog(data_root)
    urls = [a["url"] for a in snapshot["references"][0]["assets"]]
    assert urls[0] == (
        "https://github.com/VEST-Tokamak/vaft/releases/download/samples-v1/test-11111-v1__omas.json.gz"
    )


def test_catalog_does_not_publish_server_paths(data_root):
    sample_release.lock_path(data_root).write_text(
        sample_release.dump_lock(sample_release.build_lock(data_root, previous={}))
    )
    text = yaml.safe_dump(sample_catalog.catalog(data_root))
    assert "private/path" not in text and "filedb_root" not in text


def test_catalog_records_source_checksums_the_docs_build_can_verify():
    """docs/build.py proves a snapshot came from its track by re-hashing ``path:``/``sha256:`` pairs."""
    text = yaml.safe_dump(sample_catalog.catalog(), sort_keys=False, width=100)
    pairs = re.findall(r"path:\s*([^\s,}\]]+)\s*,?\s*sha256:\s*([0-9a-f]{64})", text)
    assert ("vaft/data/samples/release_lock.yaml", sample_catalog._sha256(sample_release.lock_path().read_bytes())) in pairs
    for relative, digest in pairs:
        assert hashlib.sha256((_ROOT / relative).read_bytes()).hexdigest() == digest


# -- publisher ---------------------------------------------------------------
def test_publisher_plan_never_overwrites(data_root):
    publisher = _load_publisher()
    lock = sample_release.build_lock(data_root, previous={})
    first, second = lock["references"][0]["assets"]
    uploads, conflicts = publisher.plan(lock, None)
    assert [a["asset"] for _, a in uploads] == [first["asset"], second["asset"]]
    uploads, conflicts = publisher.plan(lock, {first["asset"]: first["size"], second["asset"]: 1})
    assert uploads == [] and len(conflicts) == 1
