"""The repository legacy-directory registry (#2598) covers what the tree holds.

``docs/architecture/data_assets/legacy_registry.json`` classifies every file
under ``vaft/data/legacy/`` by scientific role and retention. These checks keep
it complete and keep its recorded identities true; they do not judge diffs
(rejecting new binary or full-dataset payloads is the legacy rule of
``footprint_guard.py``, #207, which reads this same registry).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import json

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "docs" / "architecture" / "data_assets" / "legacy_registry.json"
LEGACY = ROOT / "vaft" / "data" / "legacy"


def _registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def _entries() -> list[dict]:
    return _registry()["files"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def test_vocabularies_are_closed():
    data = _registry()
    assert data["schema_version"] == 1
    roles = set(data["vocabularies"]["role"])
    retention = set(data["vocabularies"]["retention"])
    access = set(data["vocabularies"]["access"])
    for entry in _entries():
        assert entry["role"] in roles, entry["path"]
        assert entry["retention"] in retention, entry["path"]
        assert set(entry["access"]) <= access, entry["path"]


def test_every_file_in_the_directory_is_registered_once():
    paths = [entry["path"] for entry in _entries()]
    assert len(paths) == len(set(paths)), "a path is registered twice"
    # Dotfiles (.DS_Store and the like) are never committed; anything else in
    # the directory, tracked or not, needs an entry.
    on_disk = {
        f"vaft/data/legacy/{p.name}"
        for p in LEGACY.iterdir()
        if p.is_file() and not p.name.startswith(".")
    }
    assert on_disk == set(paths), (
        f"unregistered: {sorted(on_disk - set(paths))}; "
        f"registered but absent: {sorted(set(paths) - on_disk)}"
    )


@pytest.mark.parametrize("entry", _entries(), ids=lambda e: Path(e["path"]).name)
def test_recorded_identity_matches_the_file(entry):
    """Pinned payloads keep their exact bytes.

    ``recorded`` entries are regenerated text that a Windows checkout may carry
    with CRLF line ends, so neither their size nor their hash is compared here.
    """
    if entry["sha256_policy"] != "pinned":
        return
    path = ROOT / entry["path"]
    assert path.stat().st_size == entry["size"], (
        f"{entry['path']}: size {path.stat().st_size}, registry says {entry['size']}"
    )
    actual = _sha256(path)
    assert actual == entry["sha256"], (
        f"{entry['path']} changed (sha256 {actual}); a pinned legacy payload "
        "never changes in place -- see storage_policy.md section 10"
    )


def test_only_registered_lightweight_text_stays():
    """Retained files are text, and only roles the policy allows stay in Git."""
    data = _registry()
    limit = data["limits"]["retained_file_bytes"]
    allowed = set(data["limits"]["retained_roles"])
    for entry in _entries():
        if entry["retention"] != "keep_in_git":
            continue
        assert entry["role"] in allowed, entry["path"]
        path = ROOT / entry["path"]
        # max_bytes is what the footprint guard enforces on later edits.
        assert entry["size"] <= entry["max_bytes"] <= limit, entry["path"]
        head = path.read_bytes()[:65536]
        assert b"\x00" not in head, f"{entry['path']} is retained but is not text"


def test_every_unresolved_entry_names_an_owner_question():
    owner_questions = _registry()["owner_questions"]
    questions = {q["id"]: q for q in owner_questions}
    for question in owner_questions:
        assert question["status"] in {"open", "decided"}, question["id"]
        if question["status"] == "decided":
            assert question.get("decision"), question["id"]
    for entry in _entries():
        for qid in entry.get("questions", []):
            assert qid in questions, (entry["path"], qid)
        if entry["status"] == "owner_question":
            assert any(
                questions[qid]["status"] == "open" for qid in entry.get("questions", [])
            ), f"{entry['path']} waits on no open question"


def test_proposed_destinations_name_a_reference_id():
    proposals = {p["reference_id"] for p in _registry()["proposed_references"]}
    for entry in _entries():
        destination = entry["destination"]
        if destination.startswith("release:"):
            assert destination.removeprefix("release:") in proposals, entry["path"]


def test_the_footprint_guard_reads_this_registry():
    """One source of truth: the guard's legacy rule and this registry agree."""
    import importlib.util
    import sys

    script = ROOT / "workflow" / "data_asset_audit" / "footprint_guard.py"
    spec = importlib.util.spec_from_file_location("footprint_guard_for_registry", script)
    guard = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = guard  # dataclasses resolve their module by name
    spec.loader.exec_module(guard)
    assert guard.LEGACY_REGISTRY_PATH == REGISTRY.relative_to(ROOT).as_posix()
    resources, datasets = guard.legacy_roles(_registry())
    kept = {e["path"] for e in _entries() if e["retention"] == "keep_in_git"}
    assert set(resources) == kept
    assert set(datasets) == {e["path"] for e in _entries()} - kept
