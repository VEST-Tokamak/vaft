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
    entries = {e["reference_id"]: e for e in sample_release.build_lock(data_root, previous=first)["references"]}
    assert entries["test-11111-v2"]["current"] is True
    assert entries["test-11111-v1"]["status"] == "withdrawn"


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


def test_unpublished_superseded_references_are_withdrawn_not_dropped(data_root):
    first = sample_release.build_lock(data_root, previous={})
    _sample(data_root, 11111, "test-11111-v2", payload=b'{"new": 1}')
    lock = sample_release.build_lock(data_root, previous=first)
    status = {e["reference_id"]: (e["status"], e["current"]) for e in lock["references"]}
    assert status == {"test-11111-v1": ("withdrawn", False), "test-11111-v2": ("pending", True)}
    # A withdrawn id can never come back, with any bytes.
    _sample(data_root, 11111, "test-11111-v1")
    with pytest.raises(ReferenceLockError, match="withdrawn"):
        sample_release.build_lock(data_root, previous=lock)


def test_a_published_file_set_never_changes(data_root):
    lock = sample_release.build_lock(data_root, previous={})
    lock["references"][0]["status"] = "published"
    extra = data_root / "samples" / "11111" / "source" / "extra.json.gz"
    extra.write_bytes(b"e" * sample_release.RELEASE_MIN_BYTES)
    with pytest.raises(ReferenceLockError, match="different file set"):
        sample_release.build_lock(data_root, previous=lock)


def _committed(data_root, lock):
    sample_release.lock_path(data_root).write_text(sample_release.dump_lock(lock))


def test_check_against_base_catches_hand_edits(data_root):
    base = sample_release.build_lock(data_root, previous={})
    _committed(data_root, base)
    assert sample_release.check_lock(data_root, base=base) == []
    # Marking published by hand is a legal move here (the publisher's job), so
    # the CI step verifies it on the Release; newly_published names it.
    edited = sample_release.load_lock(sample_release.lock_path(data_root))
    edited["references"][0]["status"] = "published"
    _committed(data_root, edited)
    assert sample_release.newly_published(edited, base) == ["test-11111-v1"]
    # Removing an entry, rewriting assets or moving status backwards is refused.
    published = sample_release.build_lock(data_root, previous=edited)
    removed = {**published, "references": []}
    _committed(data_root, removed)
    assert any("never removed" in p for p in sample_release.check_lock(data_root, base=published))
    backwards = sample_release.build_lock(data_root, previous=published)
    backwards["references"][0]["status"] = "pending"
    _committed(data_root, backwards)
    assert any("not allowed" in p for p in sample_release.check_lock(data_root, base=published))


def test_missing_lock_file_is_an_error(data_root):
    assert "does not exist" in sample_release.check_lock(data_root)[0]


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
    projected = gzip.compress(b"{}", mtime=0)
    (wheel / "omas.json.gz").write_bytes(projected)
    (wheel / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "reference_id": "test-11111-v1-wheel",
                "projection_of": "test-11111-v1",
                "representations": {"omas": {"path": "omas.json.gz"}},
            }
        )
    )
    lock = sample_release.build_lock(data_root, previous={})
    (projection,) = lock["projections"]
    assert projection["projection_of"] == "test-11111-v1"
    # New bytes under the same wheel id are refused, like any reference.
    (wheel / "omas.json.gz").write_bytes(gzip.compress(b'{"slices": 2}', mtime=0))
    with pytest.raises(ReferenceLockError, match="new reference_id"):
        sample_release.build_lock(data_root, previous=lock)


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
def test_catalog_accepts_the_docs_build_provenance_flags(tmp_path):
    output = tmp_path / "reference_samples.yml"
    assert sample_catalog.main(
        ["--output", str(output), "--provenance-commit", "abc123", "--provenance-ref", "develop"]
    ) == 0
    assert yaml.safe_load(output.read_text())["provenance"] == {"commit": "abc123", "ref": "develop"}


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


# -- a checkout without the released bytes (#2331, prerequisite of #207) ------
def _published(data_root):
    lock = sample_release.build_lock(data_root, previous={})
    lock["references"][0]["status"] = "published"
    return lock


def _drop_released_bytes(data_root):
    directory = data_root / "samples" / "11111"
    (directory / "omas.json.gz").unlink()
    (directory / "source" / "raw.json.gz").unlink()


def test_published_entries_survive_absent_bytes(data_root):
    lock = _published(data_root)
    _drop_released_bytes(data_root)
    again = sample_release.build_lock(data_root, previous=lock)
    assert again == lock
    _committed(data_root, lock)
    assert sample_release.check_lock(data_root) == []


def test_partly_absent_published_bytes_keep_the_recorded_file_set(data_root):
    lock = _published(data_root)
    (data_root / "samples" / "11111" / "source" / "raw.json.gz").unlink()
    assert sample_release.build_lock(data_root, previous=lock) == lock


def test_present_published_bytes_are_still_hashed(data_root):
    lock = _published(data_root)
    (data_root / "samples" / "11111" / "source" / "raw.json.gz").unlink()
    (data_root / "samples" / "11111" / "omas.json.gz").write_bytes(b"changed")
    with pytest.raises(ReferenceLockError, match="pins"):
        sample_release.build_lock(data_root, previous=lock)


def test_absent_published_bytes_must_agree_with_the_manifest_pin(data_root):
    lock = _published(data_root)
    _drop_released_bytes(data_root)
    lock["references"][0]["assets"][0]["sha256"] = "0" * 64
    with pytest.raises(ReferenceLockError, match="disagrees with the manifest pin"):
        sample_release.build_lock(data_root, previous=lock)


def test_pending_references_still_need_their_bytes(data_root):
    lock = sample_release.build_lock(data_root, previous={})
    _drop_released_bytes(data_root)
    with pytest.raises(ReferenceLockError, match="not stored"):
        sample_release.build_lock(data_root, previous=lock)


def _load_dropper():
    script = _ROOT / "workflow" / "reference_samples" / "drop_released_bytes.py"
    spec = importlib.util.spec_from_file_location("drop_released_bytes", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_the_dropper_removes_exactly_the_published_assets(data_root):
    dropper = _load_dropper()
    lock = _published(data_root)
    _sample(data_root, 22222, "test-22222-v1")  # pending: its bytes must stay
    lock["references"] += sample_release.build_lock(data_root, previous={})["references"][1:]
    path = sample_release.lock_path(data_root)
    path.write_text(sample_release.dump_lock(lock))
    sample = data_root / "samples"
    assert dropper.released_files(path) == [
        sample / "11111" / "omas.json.gz",
        sample / "11111" / "source" / "raw.json.gz",
    ]


def test_the_dropper_covers_every_published_asset_of_the_repository_lock():
    dropper = _load_dropper()
    lock = sample_release.load_lock()
    expected = {
        (str(entry["shot"]), asset["path"])
        for entry in lock["references"] if entry["status"] == "published"
        for asset in entry["assets"]
    }
    found = {
        (path.parent.name if path.parent.name != "source" else path.parent.parent.name,
         ("source/" if path.parent.name == "source" else "") + path.name)
        for path in dropper.released_files()
    }
    assert found == expected and len(expected) >= 19


def test_the_dropper_keeps_the_pending_successor_of_a_superseded_reference(data_root):
    dropper = _load_dropper()
    lock = _published(data_root)
    _sample(data_root, 11111, "test-11111-v2", payload=b'{"new": 1}')
    lock = sample_release.build_lock(data_root, previous=lock)
    status = {e["reference_id"]: (e["status"], e["current"]) for e in lock["references"]}
    assert status == {"test-11111-v1": ("published", False), "test-11111-v2": ("pending", True)}
    path = sample_release.lock_path(data_root)
    path.write_text(sample_release.dump_lock(lock))
    assert dropper.released_files(path) == []
