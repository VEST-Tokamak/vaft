"""The #207 purge candidate generator classifies history by archive status.

``workflow/data_asset_audit/purge_candidates.py`` decides which blobs a history
rewrite may strip. These checks run it on a throw-away git repository with a
synthetic lock and registry: published bytes and decided retirements are
scenario A, superseded bytes and open questions only scenario B, and the
current wheel projection, small files and a kept tip's fixtures are never
candidates.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "workflow" / "data_asset_audit" / "purge_candidates.py"
MIN = 1000


@pytest.fixture(scope="module")
def pc():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("purge_candidates", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE,
                          text=True, env=env).stdout


def _payload(tag: str) -> bytes:
    return gzip.compress((tag * 4000).encode(), mtime=0)[: MIN * 3] + tag.encode() * MIN


def _write(repo: Path, path: str, data: bytes) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture(scope="module")
def history(tmp_path_factory, pc):
    repo = tmp_path_factory.mktemp("repo")
    _git(repo, "init", "-q", "-b", "develop")
    s = {}
    # 1: superseded sample version (recorded by an old manifest), a retired layout,
    # a superseded legacy blob, a small source record.
    s["old"] = _write(repo, "vaft/data/samples/39915/omas.json.gz", _payload("old"))
    _write(repo, "vaft/data/samples/39915/manifest.yaml",
           f"reference_id: vest-39915-x-v1\nrepresentations:\n  omas:\n    sha256: {s['old']}\n".encode())
    _write(repo, "vaft/data/samples/39915/source/config.yaml", b"small: true\n")
    s["layout"] = _write(repo, "vaft/data/omas/39915.json", _payload("layout"))
    s["legacy_old"] = _write(repo, "vaft/data/legacy/shot_1.json.gz", _payload("legacy-old"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "one")
    # 2: published version, current wheel projection, current legacy payload, a fixture
    # that shares the retired layout's bytes.
    (repo / "vaft/data/omas/39915.json").unlink()
    s["new"] = _write(repo, "vaft/data/samples/39915/omas.json.gz", _payload("new"))
    _write(repo, "vaft/data/samples/39915/manifest.yaml",
           f"reference_id: vest-39915-x-v2\nrepresentations:\n  omas:\n    sha256: {s['new']}\n".encode())
    s["wheel"] = _write(repo, "vaft/data/wheel_samples/39915/omas.json.gz", _payload("wheel"))
    s["legacy_new"] = _write(repo, "vaft/data/legacy/shot_1.json.gz", _payload("legacy-new"))
    _write(repo, "test/data/copy_of_layout.json", _payload("layout"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "two")
    blob = lambda path: _git(repo, "rev-parse", f"HEAD:{path}").strip()
    lock = {
        "release_min_bytes": MIN,
        "references": [{"reference_id": "vest-39915-x-v2", "status": "published", "assets": [
            {"path": "omas.json.gz", "asset": "vest-39915-x-v2__omas.json.gz", "size": 1,
             "sha256": s["new"]}]}],
        "projections": [{"reference_id": "vest-39915-x-v2-wheel", "files": [
            {"path": "omas.json.gz", "sha256": s["wheel"]}]}],
    }
    old_legacy_blob = _git(repo, "rev-parse", "HEAD~1:vaft/data/legacy/shot_1.json.gz").strip()
    registry = {
        "owner_questions": [{"id": "Q5", "status": "decided", "decision": "retire"},
                            {"id": "Q2", "status": "open"}],
        "files": [{"git_blob": blob("vaft/data/legacy/shot_1.json.gz"), "sha256": s["legacy_new"],
                   "role": "raw_acquisition", "retention": "migrate_release", "questions": ["Q2"]}],
        "history": [{"git_blob": old_legacy_blob, "sha256": s["legacy_old"], "purge_candidate": True,
                     "questions": ["Q5"]}],
    }
    result = pc.classify(repo, lock, registry, ["refs/heads/develop"])
    return repo, s, result, lock, registry


def _by_sha(result):
    return {r["sha256"]: r for r in result["rows"]}


def test_published_bytes_are_scenario_a(history):
    _, s, result, *_ = history
    row = _by_sha(result)[s["new"]]
    assert (row["status"], row["scenario"]) == ("published", "A")
    assert row["reference_ids"] == ["vest-39915-x-v2"]


def test_decided_retirement_is_scenario_a_open_question_is_b(history):
    _, s, result, *_ = history
    rows = _by_sha(result)
    assert rows[s["legacy_old"]]["status"] == "retired"
    assert rows[s["legacy_old"]]["scenario"] == "A"
    assert rows[s["legacy_new"]]["status"] == "blocked_owner"
    assert rows[s["legacy_new"]]["scenario"] == "B"


def test_superseded_version_needs_archive_and_names_its_reference(history):
    _, s, result, *_ = history
    row = _by_sha(result)[s["old"]]
    assert (row["status"], row["scenario"]) == ("needs_archive", "B")
    assert row["reference_ids"] == ["vest-39915-x-v1"]
    assert row["first_commit"] and row["last_removed_commit"]


def test_wheel_projection_and_small_files_are_never_candidates(history):
    _, s, result, *_ = history
    assert s["wheel"] not in _by_sha(result)
    assert result["excluded"]["current_wheel_projection"]["blobs"] == 1
    assert all(r["raw_bytes"] >= MIN for r in result["rows"] if r["status"] != "efit_baseline")


def test_blob_shared_with_a_kept_fixture_is_protected(history, pc, tmp_path):
    _, s, result, *_ = history
    row = _by_sha(result)[s["layout"]]
    assert row["protected_by"] == ["refs/heads/develop:test/data/copy_of_layout.json"]
    out = tmp_path / "c.json"
    out.write_text(__import__("json").dumps({"candidates": result["rows"]}))
    ids_b = pc.list_ids(out, "B")
    assert row["blob"] not in ids_b
    ids_a = pc.list_ids(out, "A")
    assert set(ids_a) < set(ids_b)
    assert {r["blob"] for r in result["rows"] if r["scenario"] == "A"} == set(ids_a)


def test_a_decided_question_that_is_not_a_retirement_does_not_retire(history, pc):
    repo, s, _, lock, registry = history
    archived = {**registry, "owner_questions": [
        {"id": "Q5", "status": "decided", "decision": "Release references, archived first"},
        {"id": "Q2", "status": "open"}]}
    rows = _by_sha(pc.classify(repo, lock, archived, ["refs/heads/develop"]))
    assert rows[s["legacy_old"]]["status"] == "blocked_owner"
    assert rows[s["legacy_old"]]["scenario"] == "B"


def test_paths_outside_the_scanned_layout_are_reported(history, pc, tmp_path):
    repo, *_ = history
    # The same bytes under an old top-level layout: the rewrite deletes them there too.
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    _git(clone, "checkout", "-q", "-B", "develop")
    _write(clone, "VEST/data/39915.json", _payload("old"))
    _git(clone, "add", "-A")
    _git(clone, "commit", "-qm", "old layout copy")
    occ = pc.blob_occurrences(clone, pathspecs=())
    blob = _git(clone, "rev-parse", "HEAD:VEST/data/39915.json").strip()
    assert "VEST/data/39915.json" in occ[blob]["paths"]
    assert "vaft/data/samples/39915/omas.json.gz" in occ[blob]["paths"]


def test_a_current_payload_retired_by_decision_is_scenario_a(history, pc):
    repo, s, _, lock, registry = history
    files = [{**registry["files"][0], "questions": ["Q5"]}]
    rows = _by_sha(pc.classify(repo, lock, {**registry, "files": files}, ["refs/heads/develop"]))
    assert (rows[s["legacy_new"]]["status"], rows[s["legacy_new"]]["scenario"]) == ("retired", "A")


def _decision(**rule):
    return {"decisions": [{"id": "d1", "decided": "2026-12-06", "record": "https://example/207", **rule}]}


def test_a_reference_id_retirement_moves_its_bytes_to_scenario_a(history, pc):
    repo, s, _, lock, registry = history
    decisions = _decision(reference_ids=["vest-39915-x-v1"], groups=["samples.shot.representations"])
    rows = _by_sha(pc.classify(repo, lock, registry, ["refs/heads/develop"], None, decisions))
    row = rows[s["old"]]
    assert (row["status"], row["scenario"], row["decision"]) == ("retired", "A", "d1")
    # A retired layout has no reference id: the decision does not reach it.
    assert rows[s["layout"]]["status"] == "needs_archive"


def test_unpinned_bytes_of_a_locked_id_need_the_explicit_flag(history, pc):
    repo, s, _, lock, registry = history
    # The lock still carries v1 at other bytes: the old bytes are an earlier version of a reused id.
    reused = {**lock, "references": lock["references"] + [
        {"reference_id": "vest-39915-x-v1", "status": "published", "assets": []}]}
    without = pc.classify(repo, reused, registry, ["refs/heads/develop"], None,
                          _decision(reference_ids=["unrelated"]))
    assert _by_sha(without)[s["old"]]["status"] == "needs_archive"
    with_flag = pc.classify(repo, reused, registry, ["refs/heads/develop"], None,
                            _decision(reference_ids=["unrelated"], include_unpinned_bytes_of_locked_ids=True))
    assert _by_sha(with_flag)[s["old"]]["status"] == "retired"
    assert with_flag["summary"]["decision:d1"]["blobs"] == 1


def _pointer(oid: str, size: int) -> bytes:
    return f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n".encode()


def test_efit_generations_follow_the_lock_and_the_decision(tmp_path, pc):
    repo = tmp_path / "efit"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "develop")
    old, older, cur = ("a" * 64), ("b" * 64), ("c" * 64)
    for oid in (older, old, cur):
        _write(repo, "vaft/data/efit/ec129129.ddd", _pointer(oid, 19305664))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", oid[0])
    lock = {"release_min_bytes": MIN, "references": [], "projections": []}
    registry: dict = {}
    efit = lambda status: {"release_tag": "efit-baseline-v1", "baseline": {
        "status": status, "assets": [{"asset": "x__ec129129.ddd", "sha256": cur}]}}
    by_oid = lambda result: {r["lfs_object"]["sha256"]: r for r in result["rows"]}
    rows = by_oid(pc.classify(repo, lock, registry, ["refs/heads/develop"], efit("published"),
                              _decision(efit_lfs_objects=[old])))
    assert (rows[cur]["status"], rows[cur]["scenario"]) == ("published", "A")
    assert (rows[old]["status"], rows[old]["decision"]) == ("retired", "d1")
    assert rows[older]["status"] == "efit_baseline"
    pending = by_oid(pc.classify(repo, lock, registry, ["refs/heads/develop"], efit("pending"), None))
    assert {r["status"] for r in pending.values()} == {"efit_baseline"}


def test_a_decision_never_reaches_projections_layouts_or_pending_bytes(tmp_path, pc):
    repo = tmp_path / "proj"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "develop")
    old = _write(repo, "vaft/data/wheel_samples/39915/omas.json.gz", _payload("wheel-old"))
    _write(repo, "vaft/data/wheel_samples/39915/manifest.yaml",
           f"reference_id: vest-x-v1\nrepresentations:\n  omas:\n    sha256: {old}\n".encode())
    layout = _write(repo, "vaft/data/omas/39915.json", _payload("layout-v1"))
    _write(repo, "vaft/data/samples/39915/manifest.yaml",
           f"reference_id: vest-x-v1\nrepresentations:\n  omas:\n    sha256: {layout}\n".encode())
    pending = _write(repo, "vaft/data/samples/39915/omas.json.gz", _payload("pending"))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "one")
    _write(repo, "vaft/data/wheel_samples/39915/omas.json.gz", _payload("wheel-new"))
    _write(repo, "vaft/data/samples/39915/manifest.yaml",
           f"reference_id: vest-x-v2\nrepresentations:\n  omas:\n    sha256: {pending}\n".encode())
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "two")
    lock = {"release_min_bytes": MIN, "projections": [], "references": [
        {"reference_id": "vest-x-v2", "status": "pending", "assets": [
            {"asset": "a", "size": 1, "sha256": pending}]}]}
    # No `groups`: the default must still exclude projections and layouts.
    decisions = _decision(reference_ids=["vest-x-v1", "vest-x-v2"], include_unpinned_bytes_of_locked_ids=True)
    rows = _by_sha(pc.classify(repo, lock, {}, [], None, decisions))
    assert rows[old]["status"] == "needs_archive"          # superseded wheel projection
    assert rows[layout]["status"] == "needs_archive"       # retired layout, attributed to a retired id
    assert rows[pending]["status"] == "needs_archive"      # pinned by a pending lock entry


def test_mixed_attribution_is_not_retired(history, pc, tmp_path):
    repo, s, _, lock, registry = history
    clone = tmp_path / "mixed"
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    _git(clone, "checkout", "-q", "-B", "develop")
    _write(clone, "vaft/data/samples/39915/manifest.yaml",
           f"reference_id: vest-39915-other-v1\nrepresentations:\n  omas:\n    sha256: {s['old']}\n".encode())
    _git(clone, "commit", "-qam", "second id for the old bytes")
    rows = _by_sha(pc.classify(clone, lock, registry, [], None, _decision(reference_ids=["vest-39915-x-v1"])))
    assert rows[s["old"]]["status"] == "needs_archive"


def test_a_decision_may_not_retire_the_current_efit_baseline(history, pc):
    repo, _, _, lock, registry = history
    efit = {"baseline": {"status": "published", "assets": [{"asset": "x", "sha256": "c" * 64}]}}
    with pytest.raises(ValueError, match="current EFIT baseline"):
        pc.classify(repo, lock, registry, [], efit, _decision(efit_lfs_objects=["c" * 64]))


def test_list_ids_can_leave_out_one_decision(pc, tmp_path):
    out = tmp_path / "c.json"
    out.write_text(__import__("json").dumps({"candidates": [
        {"blob": "a", "scenario": "A", "decision": "d1"}, {"blob": "b", "scenario": "A"},
        {"blob": "c", "scenario": "B"}]}))
    assert pc.list_ids(out, "A", ["d1"]) == ["b"]
    assert pc.list_ids(out, "B") == ["a", "b", "c"]


def test_legacy_bytes_a_published_reference_holds_or_restores_are_scenario_a(history, pc):
    repo, s, _, lock, registry = history
    decided = {**registry, "owner_questions": [
        {"id": "Q5", "status": "decided", "decision": "retire"},
        {"id": "Q2", "status": "decided", "decision": "cleared for public distribution"}]}
    container = {"references": [{"reference_id": "vest-1-raw-v1", "status": "published", "assets": [
        {"asset": "vest-1-raw-v1__shot_1.h5", "sha256": "f" * 64,
         "restores": {"path": "shot_1.json.gz", "sha256": s["legacy_new"]}}]}]}
    row = _by_sha(pc.classify(repo, lock, decided, [], None, None, container))[s["legacy_new"]]
    assert (row["status"], row["scenario"]) == ("published", "A")
    pending = {"references": [{**container["references"][0], "status": "pending"}]}
    row = _by_sha(pc.classify(repo, lock, decided, [], None, None, pending))[s["legacy_new"]]
    assert (row["status"], row["scenario"]) == ("needs_archive", "B")


def _archive_lock(row, status="published", sha=None):
    # The reference says published but only the asset's own status counts.
    return {"release_tag": "history-archive-v1", "references": [{"reference_id": "r", "status": "published", "assets": [
        {"asset": "x", "status": status, "blob": row["blob"], "sha256": sha or row["sha256"],
         "size": row["raw_bytes"]}]}]}


def test_a_published_archive_asset_makes_its_blob_archived(history, pc):
    repo, s, result, lock, registry = history
    row = _by_sha(result)[s["old"]]
    args = (repo, lock, registry, [], None, None, None)
    archived = _by_sha(pc.classify(*args, _archive_lock(row)))[s["old"]]
    assert (archived["status"], archived["scenario"]) == ("archived", "A")
    pending = _by_sha(pc.classify(*args, _archive_lock(row, "pending")))[s["old"]]
    assert pending["status"] == "needs_archive"
    with pytest.raises(ValueError, match="archive lock SHA-256"):
        pc.classify(*args, _archive_lock(row, sha="0" * 64))


def test_a_git_blob_retirement_never_reaches_locked_bytes(history, pc):
    repo, s, result, lock, registry = history
    old = _by_sha(result)[s["old"]]["blob"]
    rows = _by_sha(pc.classify(repo, lock, registry, [], None, _decision(git_blobs=[old])))
    assert (rows[s["old"]]["status"], rows[s["old"]]["decision"]) == ("retired", "d1")
    new = _by_sha(result)[s["new"]]["blob"]
    # Published bytes are never needs_archive, so the rule does not even apply to them.
    rows = _by_sha(pc.classify(repo, lock, registry, [], None, _decision(git_blobs=[new])))
    assert rows[s["new"]]["status"] == "published"


def test_history_archive_lock_names_assets_and_keeps_status():
    sys.path.insert(0, str(SCRIPT.parent))
    import history_archive

    def row(blob, path, reason, commit):
        return {"blob": blob * 40, "status": "needs_archive", "reason": reason, "paths": [path],
                "first_commit": commit * 40, "last_removed_commit": None, "raw_bytes": 5,
                "sha256": blob * 64, "groups": ["history.retired_layouts"], "reference_ids": []}
    candidates = {"candidates": [
        row("a", "VEST/data/39915 copy.json", "retired layout", "1"),
        row("b", "VEST/data/39915 copy.json", "retired layout", "1"),  # same commit + path
        row("c", "vaft/data/wheel_samples/39915/imas.nc", "superseded wheel projection", "2"),
        {**row("d", "x", "retired layout", "3"), "status": "retired"},  # not archived
    ]}
    lock = history_archive.build(candidates)
    names = [a["asset"] for e in lock["references"] for a in e["assets"]]
    assert names == ["111111111__VEST__data__39915-copy.json",
                     "111111111__VEST__data__39915-copy.json__bbbbbbbbb",
                     "222222222__vaft__data__wheel_samples__39915__imas.nc"]
    assert all(re.fullmatch(r"[A-Za-z0-9._-]+", n) for n in names)
    assert {e["status"] for e in lock["references"]} == {"pending"}
    for a in lock["references"][0]["assets"]:
        a["status"] = "published"
    again = history_archive.build(candidates, lock)
    assert again["references"][0]["status"] == "published"
    assert again["summary"] == {"assets": 3, "bytes": 15}
    # A blob that joins a published reference later stays pending, and so does the reference.
    candidates["candidates"].append(row("e", "VEST/data/39916.json", "retired layout", "4"))
    grown = history_archive.build(candidates, again)
    statuses = {a["blob"][0]: a["status"] for a in grown["references"][0]["assets"]}
    assert statuses == {"a": "published", "b": "published", "e": "pending"}
    assert grown["references"][0]["status"] == "pending"


def test_publish_stages_blob_bytes_and_rejects_a_mismatch(tmp_path):
    sys.path.insert(0, str(SCRIPT.parent))
    import publish_history_archive as pub

    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    data = b"archived bytes\n"
    (repo / "f").write_bytes(data)
    blob = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "f"], check=True,
                          capture_output=True, text=True).stdout.strip()
    asset = {"asset": "a__f", "blob": blob, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    out = tmp_path / "o"
    out.mkdir()
    assert pub.stage_blob(repo, asset, out).read_bytes() == data
    with pytest.raises(RuntimeError, match="lock says"):
        pub.stage_blob(repo, {**asset, "sha256": "0" * 64}, out)
    assert not (out / "a__f").exists()


def test_the_committed_archive_lock_matches_the_candidate_list():
    sys.path.insert(0, str(SCRIPT.parent))
    import history_archive

    assert history_archive.LOCK.read_text() == history_archive.generated(), "run history_archive.py --write"


def test_a_git_blob_retirement_may_not_drop_an_archive_lock_entry(history, pc):
    repo, s, result, lock, registry = history
    row = _by_sha(result)[s["old"]]
    with pytest.raises(ValueError, match="whose bytes a lock pins"):
        pc.classify(repo, lock, registry, [], None, _decision(git_blobs=[row["blob"]]), None,
                    _archive_lock(row, "pending"))
