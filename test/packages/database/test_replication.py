"""Replicating finalized canonical FileDB products into named HSDS sources.

The invariant under test throughout: a FileDB product existing on disk never
implies it reached HSDS, and one stage's replication never disturbs another's.
"""

import json
from pathlib import Path

import h5py
import pytest
from omas import ODS

from vaft.database import replication
from vaft.database.filedb import FileDB
from vaft.database.replication import (
    ProductNotEligibleError,
    ReplicationRecord,
    StageNotReplicableError,
    is_reusable,
    replicate_stage,
    sha256_file,
)
from vaft.database.staging import external_h5_links, merge_master_links


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #


def _product_ods() -> ODS:
    """A diagnostics-shaped product: owned IDS plus one the stage does not own."""
    ods = ODS(consistency_check=False)
    ods["dataset_description.data_entry.pulse"] = 39915
    ods["magnetics.ids_properties.comment"] = "owned by diagnostics"
    ods["barometry.ids_properties.comment"] = "owned by diagnostics"
    ods["equilibrium.ids_properties.comment"] = "owned by EFIT, not by diagnostics"
    return ods


@pytest.fixture
def staged(tmp_path):
    """A FileDB with one completed diagnostics product for shot 39915."""
    from vaft.omas import save as save_local

    db = FileDB(tmp_path)
    product = db.omas_product("diagnostics", shot=39915)
    product.parent.mkdir(parents=True, exist_ok=True)
    save_local(_product_ods(), product)

    manifest = db.omas_manifest("diagnostics", shot=39915)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"stage": "diagnostics", "status": "success"}), encoding="utf-8")
    return db


def _patch_remote(monkeypatch, *, sent):
    """Stand in for HSDS: capture what a save would have written."""
    monkeypatch.setattr(replication, "_fetch_remote_master", lambda *a, **k: None)
    monkeypatch.setattr(replication, "merge_remote_master", lambda *a, **k: ())
    monkeypatch.setattr(
        replication, "_round_trip", lambda ods, **kwargs: {"passed": True}
    )
    monkeypatch.setattr(
        "vaft.database.utils.require_source_exists", lambda source: None
    )

    def fake_save(ods, shot, *, source=None, occurrence=None, **kwargs):
        sent.append({"shot": shot, "source": source, "ids": sorted(ods.keys())})
        return f"hdf5://{source}/{shot}/"

    monkeypatch.setattr("vaft.database.save", fake_save)


# --------------------------------------------------------------------------- #
# what may be replicated at all
# --------------------------------------------------------------------------- #


def test_a_stage_with_no_destination_is_refused(tmp_path):
    with pytest.raises(StageNotReplicableError, match="not replicated to HSDS"):
        replicate_stage("static", 39915, filedb=FileDB(tmp_path))


def test_ideal_gpec_replication_is_refused_and_names_its_issue(tmp_path):
    with pytest.raises(StageNotReplicableError, match=r"#95"):
        replicate_stage("gpec_ideal", 39915, filedb=FileDB(tmp_path))


def test_a_missing_manifest_is_refused_rather_than_assumed_complete(tmp_path):
    db = FileDB(tmp_path)
    product = db.omas_product("diagnostics", shot=39915)
    product.parent.mkdir(parents=True, exist_ok=True)
    product.write_text("{}", encoding="utf-8")

    with pytest.raises(ProductNotEligibleError, match="No stage manifest"):
        replicate_stage("diagnostics", 39915, filedb=db)


@pytest.mark.parametrize("status", ["skipped", "blocked", "failed"])
def test_an_unfinished_stage_has_nothing_to_replicate(staged, status):
    manifest = staged.omas_manifest("diagnostics", shot=39915)
    manifest.write_text(json.dumps({"stage": "diagnostics", "status": status}), encoding="utf-8")

    with pytest.raises(ProductNotEligibleError, match="nothing to replicate"):
        replicate_stage("diagnostics", 39915, filedb=staged)


def test_a_manifest_with_no_status_is_refused(staged):
    manifest = staged.omas_manifest("diagnostics", shot=39915)
    manifest.write_text(json.dumps({"stage": "diagnostics"}), encoding="utf-8")

    with pytest.raises(ProductNotEligibleError, match="records no status"):
        replicate_stage("diagnostics", 39915, filedb=staged)


# --------------------------------------------------------------------------- #
# owned-subtree semantics
# --------------------------------------------------------------------------- #


def test_only_the_ids_the_stage_owns_are_sent(staged, monkeypatch):
    sent = []
    _patch_remote(monkeypatch, sent=sent)

    record = replicate_stage("diagnostics", 39915, filedb=staged)

    assert sent[0]["source"] == "main"
    # equilibrium is in the product but belongs to EFIT; it must not travel.
    assert "equilibrium" not in sent[0]["ids"]
    assert set(record.ids) == {"magnetics", "barometry"}
    # Provenance rides along so the replica knows which shot it describes.
    assert "dataset_description" in sent[0]["ids"]


def test_ids_publishes_only_the_named_owned_ids(staged, monkeypatch):
    """A corrective update of one IDS rewrites that IDS file and nothing else."""
    sent = []
    _patch_remote(monkeypatch, sent=sent)

    record = replicate_stage("diagnostics", 39915, filedb=staged, ids=("barometry",))

    assert sent[0]["ids"] == ["barometry", "dataset_description"]
    assert record.ids == ("barometry",)


def test_a_subset_replication_never_stands_for_the_whole_stage(staged, monkeypatch):
    """Publishing only barometry must not make a later full replication a no-op."""
    sent = []
    _patch_remote(monkeypatch, sent=sent)

    subset = replicate_stage("diagnostics", 39915, filedb=staged, ids=("barometry",))
    assert subset.requested_ids == ("barometry",)
    full = replicate_stage("diagnostics", 39915, filedb=staged)

    assert len(sent) == 2
    assert "magnetics" in sent[1]["ids"]
    assert full.requested_ids is None


def test_a_whole_stage_record_stands_for_a_subset_request(staged, monkeypatch):
    sent = []
    _patch_remote(monkeypatch, sent=sent)

    replicate_stage("diagnostics", 39915, filedb=staged)
    replicate_stage("diagnostics", 39915, filedb=staged, ids=("barometry",))

    assert len(sent) == 1


@pytest.mark.parametrize("ids", [(), ("equilibrium",), ("barometry", "wall")])
def test_ids_must_name_ids_the_stage_owns(staged, ids):
    with pytest.raises(ValueError, match="must name IDS the diagnostics stage owns"):
        replicate_stage("diagnostics", 39915, filedb=staged, ids=ids)


def test_a_product_carrying_none_of_its_owned_ids_is_refused(tmp_path, monkeypatch):
    from vaft.omas import save as save_local

    db = FileDB(tmp_path)
    product = db.omas_product("eddy", shot=39915)
    product.parent.mkdir(parents=True, exist_ok=True)
    ods = ODS(consistency_check=False)
    ods["magnetics.ids_properties.comment"] = "carried through, not owned"
    save_local(ods, product)
    manifest = db.omas_manifest("eddy", shot=39915)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"status": "success"}), encoding="utf-8")

    _patch_remote(monkeypatch, sent=[])
    with pytest.raises(ProductNotEligibleError, match="none of the IDS this stage owns"):
        replicate_stage("eddy", 39915, filedb=db)


def test_the_record_names_the_source_actually_written(staged, monkeypatch):
    _patch_remote(monkeypatch, sent=[])

    record = replicate_stage("diagnostics", 39915, filedb=staged)

    assert record.source == "main"
    assert record.remote_uri == "hdf5://main/39915/"
    written = json.loads(
        staged.omas_replication_record("diagnostics", shot=39915).read_text(encoding="utf-8")
    )
    assert written["source"] == "main"


# --------------------------------------------------------------------------- #
# local completion vs. remote replication
# --------------------------------------------------------------------------- #


def test_a_finished_product_is_not_replicated_until_it_is(staged):
    """The two states have separate homes and neither implies the other."""
    assert staged.omas_product("diagnostics", shot=39915).exists()
    assert staged.omas_manifest("diagnostics", shot=39915).exists()
    assert not staged.omas_replication_record("diagnostics", shot=39915).exists()


def test_repeating_a_replication_reuses_the_record(staged, monkeypatch):
    sent = []
    _patch_remote(monkeypatch, sent=sent)

    first = replicate_stage("diagnostics", 39915, filedb=staged)
    second = replicate_stage("diagnostics", 39915, filedb=staged)

    assert len(sent) == 1, "an unchanged product must not be re-sent"
    assert second == first
    assert second.validated


def test_a_rebuilt_product_is_replicated_again(staged, monkeypatch):
    from vaft.omas import save as save_local

    sent = []
    _patch_remote(monkeypatch, sent=sent)
    replicate_stage("diagnostics", 39915, filedb=staged)

    # Same path, different bytes: the recorded hash no longer describes it.
    changed = _product_ods()
    changed["magnetics.ids_properties.comment"] = "reprocessed"
    save_local(changed, staged.omas_product("diagnostics", shot=39915))

    replicate_stage("diagnostics", 39915, filedb=staged)

    assert len(sent) == 2


def test_a_record_alone_does_not_make_a_replication_reusable():
    record = ReplicationRecord(
        stage="diagnostics", shot=39915, source="main",
        remote_uri="hdf5://main/39915/", ids=("magnetics",), occurrence=0,
        product_sha256="abc", state="validated", attempts=1, started_at="now",
    )

    assert is_reusable(record, product_sha256="abc", require_validation=True)
    # A different product at the same path is a different product.
    assert not is_reusable(record, product_sha256="def", require_validation=True)
    # Sent but never checked does not satisfy a contract that wants validation.
    from dataclasses import replace

    sent_only = replace(record, state="replicated")
    assert not is_reusable(sent_only, product_sha256="abc", require_validation=True)
    assert is_reusable(sent_only, product_sha256="abc", require_validation=False)


def test_a_failed_replication_is_recorded_and_raises(staged, monkeypatch):
    _patch_remote(monkeypatch, sent=[])

    def explode(*args, **kwargs):
        raise RuntimeError("connection reset")

    monkeypatch.setattr("vaft.database.save", explode)

    with pytest.raises(replication.ReplicationError, match="connection reset"):
        replicate_stage("diagnostics", 39915, filedb=staged, attempts=1)

    record = replication.read_record(
        staged.omas_replication_record("diagnostics", shot=39915)
    )
    assert record.state == "failed"
    assert not record.replicated
    # A failed replication must not look reusable on the next run.
    assert not is_reusable(
        record, product_sha256=record.product_sha256, require_validation=False
    )


def test_a_transient_failure_is_retried(staged, monkeypatch):
    _patch_remote(monkeypatch, sent=[])
    calls = []

    def flaky(ods, shot, *, source=None, occurrence=None, **kwargs):
        calls.append(source)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return f"hdf5://{source}/{shot}/"

    monkeypatch.setattr("vaft.database.save", flaky)

    record = replicate_stage(
        "diagnostics", 39915, filedb=staged, attempts=3, retry_delay=0
    )

    assert len(calls) == 2
    assert record.validated


def _tree(root: Path) -> list[tuple[str, int]]:
    if not root.exists():
        return []
    return sorted(
        (str(path.relative_to(root)), path.stat().st_size)
        for path in root.rglob("*")
        if path.is_file()
    )


def test_a_validated_replication_leaves_the_hsds_cache_untouched(
    staged, monkeypatch, tmp_path
):
    """The round trip reads the server, not a cache it fills.

    With the default ``cache="auto"`` every validated replica was copied into
    ``~/.cache/vaft/hsds``; on vestserver that copy reached 539 GiB. The fake
    read builds the real ``HSDSDomainCache`` for whatever ``cache`` it is
    handed, so an ``"auto"`` read would create the cache tree under ``$HOME``.
    """
    from vaft.database import staging

    home = tmp_path / "home"
    cache_root = home / ".cache" / "vaft" / "hsds"
    cache_root.mkdir(parents=True)
    (cache_root / "existing.h5").write_bytes(b"entry from an earlier read")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        staging.HSDSDomainCache, "_endpoint", staticmethod(lambda: "test-endpoint")
    )
    before = _tree(cache_root)

    monkeypatch.setattr(replication, "_fetch_remote_master", lambda *a, **k: None)
    monkeypatch.setattr(replication, "merge_remote_master", lambda *a, **k: ())
    monkeypatch.setattr(
        "vaft.database.utils.require_source_exists", lambda source: None
    )
    stored = {}

    def fake_save(ods, shot, *, source=None, occurrence=None, **kwargs):
        stored["ods"] = ods
        return f"hdf5://{source}/{shot}/"

    reads = []

    def fake_load(shot, source=None, *, paths=None, occurrence=None, cache="auto", **kwargs):
        reads.append(cache)
        cache_store = staging.HSDSDomainCache(source, shot, cache)
        if cache_store.enabled:
            (cache_store.root / "magnetics.h5").write_bytes(b"replica copy")
        return stored["ods"]

    monkeypatch.setattr("vaft.database.save", fake_save)
    monkeypatch.setattr("vaft.database.load", fake_load)

    record = replicate_stage("diagnostics", 39915, filedb=staged)

    assert record.validated
    assert reads == ["off"]
    assert _tree(cache_root) == before


# --------------------------------------------------------------------------- #
# the master merge: one stage must not hide another
# --------------------------------------------------------------------------- #


def _master(path: Path, links) -> Path:
    with h5py.File(path, "w") as handle:
        for name in links:
            handle[name] = h5py.ExternalLink(f"{name}.h5", f"/{name}")
    return path


def test_merging_keeps_every_stage_visible_to_the_eager_reader(tmp_path):
    """stage_imas_shot resolves a shot's contents from the master's links.

    A stage that uploads a master describing only its own IDS would make every
    other stage's IDS disappear from the shot, even though the files remain.
    """
    previous = _master(tmp_path / "previous.h5", ["magnetics", "pf_active"])
    current = _master(tmp_path / "current.h5", ["equilibrium"])

    added = merge_master_links(
        current,
        previous,
        present_files=["magnetics.h5", "pf_active.h5", "equilibrium.h5"],
    )

    assert added == ("magnetics", "pf_active")
    assert external_h5_links(current) == [
        "equilibrium.h5",
        "magnetics.h5",
        "pf_active.h5",
    ]


def test_merging_drops_links_whose_file_is_gone(tmp_path):
    previous = _master(tmp_path / "previous.h5", ["magnetics", "removed"])
    current = _master(tmp_path / "current.h5", ["equilibrium"])

    merge_master_links(current, previous, present_files=["magnetics.h5", "equilibrium.h5"])

    assert "removed.h5" not in external_h5_links(current)


def test_the_stage_that_just_wrote_wins_a_name_collision(tmp_path):
    previous = _master(tmp_path / "previous.h5", ["equilibrium"])
    current = tmp_path / "current.h5"
    with h5py.File(current, "w") as handle:
        handle["equilibrium"] = h5py.ExternalLink("equilibrium.h5", "/refreshed")

    added = merge_master_links(current, previous, present_files=["equilibrium.h5"])

    assert added == ()
    with h5py.File(current, "r") as handle:
        assert handle.get("equilibrium", getlink=True).path == "/refreshed"


def test_a_first_write_has_no_previous_master_to_merge(tmp_path):
    current = _master(tmp_path / "current.h5", ["equilibrium"])

    assert merge_master_links(current, None, present_files=["equilibrium.h5"]) == ()
    assert external_h5_links(current) == ["equilibrium.h5"]


# --------------------------------------------------------------------------- #
# the master must survive a retry and a flaky fetch
# --------------------------------------------------------------------------- #


def test_the_previous_master_is_captured_once_not_per_attempt(staged, monkeypatch):
    """A retry must merge against the state before the first attempt.

    Re-reading the remote master between attempts would merge against the
    master this stage's own failed attempt left behind, dropping every other
    stage's IDS from the shot for good.
    """
    monkeypatch.setattr(
        "vaft.database.utils.require_source_exists", lambda source: None
    )
    monkeypatch.setattr(
        replication, "_round_trip", lambda ods, **kwargs: {"passed": True}
    )
    fetches = []
    monkeypatch.setattr(
        replication,
        "_fetch_remote_master",
        lambda source, shot, target: fetches.append(target) or None,
    )
    monkeypatch.setattr(replication, "merge_remote_master", lambda *a, **k: ())

    calls = []

    def flaky(ods, shot, *, source=None, occurrence=None, **kwargs):
        calls.append(source)
        if len(calls) < 3:
            raise RuntimeError("transient")
        return f"hdf5://{source}/{shot}/"

    monkeypatch.setattr("vaft.database.save", flaky)

    replicate_stage("diagnostics", 39915, filedb=staged, attempts=3, retry_delay=0)

    assert len(calls) == 3
    assert len(fetches) == 1, "the pre-write master must be read exactly once"


def test_an_unfetchable_existing_master_is_an_error_not_an_absence(monkeypatch):
    """Reading a fetch failure as "no master" would skip the merge silently."""
    monkeypatch.setattr(replication, "_remote_entries", lambda s, shot: ("master.h5",))

    def failed_get(uri, target):
        return target  # leaves nothing behind

    monkeypatch.setattr("vaft.database.transport.run_hsget", failed_get)

    with pytest.raises(replication.ReplicationError, match="could not be materialized"):
        replication._fetch_remote_master("main", 39915, Path("/nonexistent/master.h5"))


def _fake_folder(monkeypatch, behaviour):
    """Replace ``h5pyd.Folder`` with ``behaviour(path)`` -> iterable of names."""
    import types

    class Folder:
        def __init__(self, path, mode="r"):
            self._names = behaviour(path)

        def __iter__(self):
            return iter(self._names)

    monkeypatch.setattr(
        "vaft.database.utils.h5pyd", types.SimpleNamespace(Folder=Folder)
    )


@pytest.mark.parametrize("status", [404, 410])
def test_a_shot_with_no_folder_yet_simply_has_no_master(monkeypatch, status):
    """Only a definite not-found is an absence (cold review data F3)."""

    def absent(path):
        raise OSError(status, "Not Found")

    _fake_folder(monkeypatch, absent)

    assert replication._fetch_remote_master("main", 39915, Path("/x/master.h5")) is None


def test_an_unlistable_shot_folder_is_an_error_not_an_absent_master(monkeypatch):
    """A 503 on the listing says nothing about whether a master exists."""

    def busy(path):
        raise OSError(503, "Service Unavailable")

    _fake_folder(monkeypatch, busy)

    with pytest.raises(OSError, match="Service Unavailable"):
        replication._fetch_remote_master("main", 39915, Path("/x/master.h5"))


def test_a_failed_listing_never_publishes_a_stage_only_master(staged, monkeypatch):
    """One failed listing must cost a retry, not the shot's union master.

    The shot already holds other stages. The first listing of its folder fails
    while every request around it succeeds; the write must not go ahead without
    the finalizer that carries the stored links.
    """
    listings = []

    def flaky(path):
        listings.append(path)
        if len(listings) == 1:
            raise OSError(503, "Service Unavailable")
        return ["master.h5", "equilibrium.h5"]

    _fake_folder(monkeypatch, flaky)
    monkeypatch.setattr(
        "vaft.database.utils.require_source_exists", lambda source: None
    )
    monkeypatch.setattr(
        "vaft.database.transport.run_hsget",
        lambda uri, target: Path(target).write_bytes(b"previous master"),
    )
    monkeypatch.setattr(replication, "merge_remote_master", lambda *a, **k: ())
    monkeypatch.setattr(
        replication, "_round_trip", lambda ods, **kwargs: {"passed": True}
    )
    finalizers = []
    monkeypatch.setattr(
        "vaft.database.save",
        lambda ods, shot, *, finalize_master=None, **kw: finalizers.append(
            finalize_master
        ),
    )

    record = replicate_stage(
        "diagnostics", 39915, filedb=staged, attempts=3, retry_delay=0
    )

    assert record.attempts == 2
    assert finalizers and all(hook is not None for hook in finalizers)


def test_derived_images_are_not_mistaken_for_stage_ids():
    from vaft.database.h5image import derived_filename

    entries = ("equilibrium.h5", derived_filename("equilibrium.h5"), "master.h5")

    assert replication._remote_canonical_files(entries) == ("equilibrium.h5",)


# --------------------------------------------------------------------------- #
# a source is the union of what its stages sent, not one cumulative product
# --------------------------------------------------------------------------- #


#: Every fixture here is the magnetic-EFIT lineage, which is the only one
#: pipeline 1 produces today. Named once so a future family test has something
#: to vary rather than a literal to hunt for.
FAMILY = "magnetic"

#: Which stability product these fixtures stand for. Any one would do -- the
#: point is that a stage product now belongs to exactly one.
PRODUCT = "dcon-peeling"


def _lineage(stage):
    """The lineage arguments a stage's FileDB path takes."""
    from vaft.database.filedb import stage_lineage

    return stage_lineage(
        stage, family=FAMILY, refinement="chease", product=PRODUCT
    )


def _stage_product(db, stage, shot, ods, status="success", manifest_extra=None):
    from vaft.omas import save as save_local

    product = db.omas_product(stage, shot=shot, **_lineage(stage))
    product.parent.mkdir(parents=True, exist_ok=True)
    save_local(ods, product)
    manifest = db.omas_manifest(stage, shot=shot, **_lineage(stage))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "status": status, **(manifest_extra or {})}
    manifest.write_text(json.dumps(payload), encoding="utf-8")


def test_a_vacuum_shot_reaches_main_without_an_equilibrium(tmp_path, monkeypatch):
    """A shot that never reached EFIT still replicates what it did produce.

    Requiring a cumulative post-EFIT product would mean only shots with a
    successful reconstruction exist in `main` at all.
    """
    db = FileDB(tmp_path)
    diagnostics = ODS(consistency_check=False)
    diagnostics["magnetics.ids_properties.comment"] = "vacuum shot"
    _stage_product(db, "diagnostics", 45000, diagnostics)

    eddy = ODS(consistency_check=False)
    eddy["magnetics.ids_properties.comment"] = "carried through"
    eddy["pf_passive.ids_properties.comment"] = "computed"
    _stage_product(db, "eddy", 45000, eddy)

    # EFIT was skipped: its product exists, but the manifest says so.
    _stage_product(db, "efit", 45000, ODS(consistency_check=False), status="skipped")

    sent = []
    _patch_remote(monkeypatch, sent=sent)

    replicate_stage("diagnostics", 45000, filedb=db)
    replicate_stage("eddy", 45000, filedb=db)
    with pytest.raises(ProductNotEligibleError):
        replicate_stage("efit", 45000, filedb=db)

    replicated = {ids for call in sent for ids in call["ids"]}
    assert {"magnetics", "pf_passive"} <= replicated
    assert "equilibrium" not in replicated
    assert {call["source"] for call in sent} == {"main"}


def test_replication_refuses_an_eddy_product_that_carries_more_than_it_owns(
    tmp_path, monkeypatch
):
    """`_project` stays defensive even though the builder no longer over-carries.

    The eddy product is now built as its own projection, so a product shaped
    like the one below should not exist. This asserts replication would still
    refuse to publish its extra IDS if one did -- a stale product on disk, a
    hand-assembled one, or a regression in the builder.
    """
    db = FileDB(tmp_path)
    eddy = ODS(consistency_check=False)
    eddy["magnetics.ids_properties.comment"] = "an IDS eddy does not own"
    eddy["pf_passive.ids_properties.comment"] = "computed here"
    _stage_product(db, "eddy", 45000, eddy)

    sent = []
    _patch_remote(monkeypatch, sent=sent)
    replicate_stage("eddy", 45000, filedb=db)

    assert "magnetics" not in sent[0]["ids"]
    assert "pf_passive" in sent[0]["ids"]


def test_the_refinement_and_the_baseline_land_in_different_sources(tmp_path, monkeypatch):
    """main must not acquire a CHEASE-refined equilibrium."""
    db = FileDB(tmp_path)
    for stage in ("efit", "chease"):
        ods = ODS(consistency_check=False)
        ods["equilibrium.ids_properties.comment"] = stage
        _stage_product(db, stage, 39915, ods)

    sent = []
    _patch_remote(monkeypatch, sent=sent)
    baseline = replicate_stage("efit", 39915, filedb=db)
    refined = replicate_stage("chease", 39915, filedb=db)

    assert baseline.source == "main"
    # The refinement hangs beneath the baseline it refines rather than sitting
    # in a namespace of its own, and is still a separate source: `main` does not
    # acquire it, because nothing is unioned on read.
    assert refined.source == "main/chease"
    assert baseline.ids == refined.ids == ("equilibrium",)


def test_replication_reads_the_family_it_is_given(tmp_path, monkeypatch):
    """The lineage a product was written under has to reach the reader.

    `PipelinePaths` files an electron-EFIT run's products under
    `omas/efit/electron/...`. If replication defaults to `magnetic` regardless,
    it either fails on a path the pipeline never wrote or -- worse, when an
    earlier magnetic run left one there -- publishes the magnetic equilibrium to
    HSDS under the electron campaign. That is the lineage collision this grammar
    exists to prevent, at the one boundary that leaves the local tree.
    """
    from vaft.database.filedb import stage_lineage

    db = FileDB(tmp_path)
    for family, comment in (("magnetic", "the magnetic one"), ("electron", "the electron one")):
        ods = ODS(consistency_check=False)
        ods["equilibrium.ids_properties.comment"] = comment
        lineage = stage_lineage("efit", family=family)
        product = db.omas_product("efit", shot=39915, **lineage)
        product.parent.mkdir(parents=True, exist_ok=True)
        from vaft.omas import save as save_local

        save_local(ods, product)
        manifest = db.omas_manifest("efit", shot=39915, **lineage)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"stage": "efit", "status": "success"}), encoding="utf-8")

    sent = []
    _patch_remote(monkeypatch, sent=sent)
    electron = replicate_stage("efit", 39915, filedb=db, family="electron")

    assert electron.state in ("success", "validated")
    assert (
        electron.product_sha256
        == sha256_file(db.omas_product("efit", shot=39915, family="electron"))
    )
    assert electron.product_sha256 != sha256_file(
        db.omas_product("efit", shot=39915, family="magnetic")
    ), "the electron run must not have replicated the magnetic product"


def test_a_failed_stability_replication_leaves_the_baseline_alone(tmp_path, monkeypatch):
    db = FileDB(tmp_path)
    for stage in ("efit", "mhd_linear"):
        ods = ODS(consistency_check=False)
        ods["equilibrium.ids_properties.comment" if stage == "efit"
            else "mhd_linear.ids_properties.comment"] = stage
        _stage_product(db, stage, 39915, ods)

    _patch_remote(monkeypatch, sent=[])
    baseline = replicate_stage("efit", 39915, filedb=db)

    def only_stability_fails(ods, shot, *, source=None, **kwargs):
        if source.startswith("main/chease"):
            raise RuntimeError("stability replication failed")
        return f"hdf5://{source}/{shot}/"

    monkeypatch.setattr("vaft.database.save", only_stability_fails)
    with pytest.raises(replication.ReplicationError):
        replicate_stage("mhd_linear", 39915, filedb=db, product=PRODUCT, attempts=1)

    # The EFIT record is untouched: separate stages, separate records.
    assert replication.read_record(
        db.omas_replication_record("efit", family="magnetic", shot=39915)
    ) == baseline
    assert (
        replication.read_record(
            db.omas_replication_record("mhd_linear", family="magnetic", refinement="chease", product=PRODUCT, shot=39915)
        ).state
        == "failed"
    )


def test_a_missing_hsds_namespace_fails_with_the_provisioning_fix(staged, monkeypatch):
    """Nothing creates a top-level namespace, and nothing falls back to public."""
    from vaft.database.sources import MissingSourceError

    sent = []
    _patch_remote(monkeypatch, sent=sent)

    def unprovisioned(source):
        raise MissingSourceError(source, "domain not found")

    monkeypatch.setattr("vaft.database.utils.require_source_exists", unprovisioned)

    with pytest.raises(MissingSourceError, match="hstouch"):
        replicate_stage("diagnostics", 39915, filedb=staged)

    assert sent == [], "nothing is sent to a namespace that does not exist"


def test_per_code_and_mode_stability_detail_travels_in_the_shapes_that_exist(
    tmp_path, monkeypatch
):
    """DCON, RDCON and STRIDE share one publication lineage but keep their identity.

    Each solver appends a ``<solver name=... n_tor=...>`` fragment to the one
    ``<parameters>`` string `vaft.machine_mapping.mhd_linear` maintains, so the
    lineage is the field's own contents and survives replication as a string.

    This test used to assert a nested ``code.parameters.cases.N.status`` shape
    that no producer writes and that would not survive an IMAS entry
    (the measurement is in ``test_code_parameters_contract.py``).  The
    per-(code, mode) status it was reaching for lives in the stage manifest,
    which `replicate_stage` reads for eligibility only -- so it is checked here
    where it exists, and the fact that it does not reach the replica is stated
    rather than implied.  Closing that gap means carrying the status in
    mhd_linear itself.
    """
    import xml.etree.ElementTree as ET

    from vaft.machine_mapping.mhd_linear import _append_code_parameters

    db = FileDB(tmp_path)
    ods = ODS(consistency_check=False)
    ods["mhd_linear.time"] = [0.3, 0.31]
    # -1 is "this solver did not successfully run"; the second slice succeeded.
    ods["mhd_linear.code.output_flag"] = [-1, 0]
    for solver, n_tor in (("dcon", 1), ("rdcon", 2), ("stride", 1)):
        _append_code_parameters(
            ods,
            "mhd_linear",
            f'<solver name="{solver}" n_tor="{n_tor}"/>',
            code_name="GPEC-suite",
        )
    cases = {
        "t=316/dcon/n=1": {"status": "success"},
        "t=316/rdcon/n=2": {"status": "no_output"},
        "t=316/stride/n=1": {"status": "failed", "reason": "no equilibrium"},
    }
    _stage_product(db, "mhd_linear", 39915, ods, manifest_extra={"modules_modes": cases})

    captured = {}

    def capture(projected, shot, *, source=None, occurrence=None, **kwargs):
        captured["ods"] = projected
        return f"hdf5://{source}/{shot}/"

    _patch_remote(monkeypatch, sent=[])
    monkeypatch.setattr("vaft.database.save", capture)

    record = replicate_stage("mhd_linear", 39915, filedb=db, product=PRODUCT)

    assert record.source == f"main/chease/{PRODUCT}"
    replicated = captured["ods"]

    # The local product leg keeps the field a string: only the Access Layer
    # parses it, so a consumer can still read it as XML here.
    parameters = replicated["mhd_linear.code.parameters"]
    assert isinstance(parameters, str)
    root = ET.fromstring(parameters)
    assert [(e.get("name"), e.get("n_tor")) for e in root.findall("solver")] == [
        ("dcon", "1"),
        ("rdcon", "2"),
        ("stride", "1"),
    ]

    # A slice no solver reached travels as an explicit negative flag, not as an
    # absence -- which is what "a failed case travels as a failed case" means
    # in the fields mhd_linear actually has.
    assert list(replicated["mhd_linear.code.output_flag"]) == [-1, 0]

    # Per-(code, mode) status lives in the manifest, and the manifest is not
    # replicated: `replicate_stage` reads it to decide eligibility and sends
    # only the IDS the stage owns, so nothing carries that status onward.
    manifest = json.loads(db.omas_manifest("mhd_linear", family="magnetic", refinement="chease", product=PRODUCT, shot=39915).read_text(encoding="utf-8"))
    assert manifest["modules_modes"]["t=316/stride/n=1"]["status"] == "failed"
    assert set(replicated.keys()) <= {"mhd_linear", "ntms", "dataset_description"}
    assert "failed" not in json.dumps(replicated["mhd_linear.code.parameters"])


def test_a_landed_replica_that_fails_its_check_is_still_recorded(staged, monkeypatch):
    """The bytes are on the server; only the comparison failed.

    Recording nothing would send the next run back through the upload instead of
    straight to the check, and would lose the fact that the data is there.
    """
    _patch_remote(monkeypatch, sent=[])

    def mismatch(ods, **kwargs):
        raise replication.RoundTripValidationError("psi differs")

    monkeypatch.setattr(replication, "_round_trip", mismatch)

    with pytest.raises(replication.RoundTripValidationError):
        replicate_stage("diagnostics", 39915, filedb=staged)

    record = replication.read_record(
        staged.omas_replication_record("diagnostics", shot=39915)
    )
    assert record.state == "replicated"
    assert record.replicated and not record.validated
    assert "psi differs" in record.error
    # A run that demands validation still has work to do; one that does not, does not.
    assert not is_reusable(
        record, product_sha256=record.product_sha256, require_validation=True
    )
    assert is_reusable(
        record, product_sha256=record.product_sha256, require_validation=False
    )


def test_the_record_counts_the_attempt_that_actually_worked(staged, monkeypatch):
    _patch_remote(monkeypatch, sent=[])
    calls = []

    def flaky(ods, shot, *, source=None, **kwargs):
        calls.append(source)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return f"hdf5://{source}/{shot}/"

    monkeypatch.setattr("vaft.database.save", flaky)

    record = replicate_stage(
        "diagnostics", 39915, filedb=staged, attempts=5, retry_delay=0
    )

    assert record.attempts == 2, "not the configured ceiling"


# --------------------------------------------------------------------------- #
# round-trip validation vs. Access Layer write stamps
# --------------------------------------------------------------------------- #


def test_access_layer_stamps_are_recognised_but_dd_version_is_not():
    """`version_put` mixes writer identity with a real compatibility signal.

    `access_layer`/`access_layer_language` say which library wrote the replica.
    `data_dictionary` says which DD it conforms to -- a genuine difference worth
    failing on, so it must not be swept up by the same filter.
    """
    f = replication._is_write_provenance
    assert f("pf_passive.ids_properties.version_put.access_layer")
    assert f("pf_passive.ids_properties.version_put.access_layer_language")
    assert not f("pf_passive.ids_properties.version_put.data_dictionary")
    assert not f("pf_passive.current")
    assert not f("equilibrium.time_slice.0.profiles_2d.0.psi")


def _round_trip_against(monkeypatch, replica, sent_stamps=None):
    """Run _round_trip with a supplied replica, returning its summary.

    `sent` mirrors what replicate_stage actually passes: the object *after*
    save_ods, which the Access Layer has already stamped in memory. The
    comparison runs with scope="reference", so a path absent from `sent` is
    never compared at all -- which is why the stamps have to be here for this
    to reproduce the production case.
    """
    monkeypatch.setattr("vaft.database.load", lambda *a, **k: replica)
    sent = ODS(consistency_check=False)
    sent["pf_passive.ids_properties.comment"] = "eddy currents"
    sent["pf_passive.loop.0.name"] = "PF1"
    for leaf, value in (sent_stamps or {}).items():
        sent[f"pf_passive.ids_properties.version_put.{leaf}"] = value
    return sent, replication._round_trip(
        sent, shot=39915, source="main", ids=("pf_passive",), occurrence=0
    )


def test_a_replica_stamped_by_the_access_layer_still_validates(monkeypatch):
    """The source is OMAS JSON and has no Access Layer, so the replica always
    carries stamps the source structurally cannot have. Before this was
    excluded, no replication could ever reach `validated`."""
    replica = ODS(consistency_check=False)
    replica["pf_passive.ids_properties.comment"] = "eddy currents"
    replica["pf_passive.loop.0.name"] = "PF1"
    replica["pf_passive.ids_properties.version_put.access_layer"] = "5.7.2"
    replica["pf_passive.ids_properties.version_put.access_layer_language"] = "IMAS-Python 2.3.0"

    # The writer stamped its own identity into the object it sent.
    _sent, summary = _round_trip_against(
        monkeypatch,
        replica,
        sent_stamps={"access_layer": "5.6.0", "access_layer_language": "IMAS-Python 2.1.0"},
    )

    assert summary["passed"] is True
    assert summary["write_provenance_excluded"] == 2


def test_a_real_difference_still_fails_the_round_trip(monkeypatch):
    """Excluding the stamps must not blunt the check it exists to perform."""
    replica = ODS(consistency_check=False)
    replica["pf_passive.ids_properties.comment"] = "eddy currents"
    replica["pf_passive.loop.0.name"] = "PF9-WRONG"
    replica["pf_passive.ids_properties.version_put.access_layer"] = "5.7.2"

    with pytest.raises(replication.RoundTripValidationError, match="loop.0.name"):
        _round_trip_against(monkeypatch, replica, sent_stamps={"access_layer": "5.6.0"})


def test_a_data_dictionary_mismatch_still_fails(monkeypatch):
    """The DD version is a compatibility signal, not writer identity."""
    replica = ODS(consistency_check=False)
    replica["pf_passive.ids_properties.comment"] = "eddy currents"
    replica["pf_passive.loop.0.name"] = "PF1"
    replica["pf_passive.ids_properties.version_put.data_dictionary"] = "9.9.9"

    with pytest.raises(replication.RoundTripValidationError, match="data_dictionary"):
        _round_trip_against(monkeypatch, replica, sent_stamps={"data_dictionary": "3.41.0"})


# --------------------------------------------------------------------------- #
# an unavailable channel is empty locally and absent remotely
# --------------------------------------------------------------------------- #


def _entry(kind, path="magnetics.b_field_pol_probe.0.field.data", reference_shape=None):
    from vaft.omas.comparison import ComparisonEntry, DifferenceKind, ParityClassification

    return ComparisonEntry(
        path=path,
        classification=ParityClassification.REGRESSION,
        kind=kind,
        message="",
        reference_shape=reference_shape,
        candidate_shape=None,
        reference_type="ndarray",
        candidate_type=None,
        rtol=None,
        atol=None,
        max_abs_error=None,
        max_rel_error=None,
        policy_rule=None,
        policy_note=None,
    )


def test_an_empty_local_array_absent_from_the_replica_is_not_a_regression():
    """A disabled coil or unrecorded field code arrives as a zero-length array.

    IMAS stores no node for one, so the replica lacks the path. Both sides say
    "no data"; only the representation differs.
    """
    from vaft.omas.comparison import DifferenceKind

    assert replication._is_empty_left_unwritten(
        _entry(DifferenceKind.MISSING_CANDIDATE, reference_shape=(0,))
    )


def test_real_data_missing_from_the_replica_still_fails():
    """The narrowness is the point: a populated path that did not arrive is
    data loss, which is exactly what this check exists to catch."""
    from vaft.omas.comparison import DifferenceKind

    assert not replication._is_empty_left_unwritten(
        _entry(DifferenceKind.MISSING_CANDIDATE, reference_shape=(4096,))
    )
    # A value difference is never explained away by emptiness.
    assert not replication._is_empty_left_unwritten(
        _entry(DifferenceKind.NUMERICAL, reference_shape=(0,))
    )
    # No shape information means no grounds to excuse it.
    assert not replication._is_empty_left_unwritten(
        _entry(DifferenceKind.MISSING_CANDIDATE, reference_shape=None)
    )


def test_a_replica_missing_only_empty_channels_validates(monkeypatch):
    """End to end: the local product carries an unavailable channel, the
    replica does not, and the round trip still passes."""
    import numpy as np

    replica = ODS(consistency_check=False)
    replica["pf_passive.ids_properties.comment"] = "eddy currents"
    replica["pf_passive.loop.0.name"] = "PF1"

    monkeypatch.setattr("vaft.database.load", lambda *a, **k: replica)
    sent = ODS(consistency_check=False)
    sent["pf_passive.ids_properties.comment"] = "eddy currents"
    sent["pf_passive.loop.0.name"] = "PF1"
    sent["pf_passive.loop.0.current.data"] = np.array([])  # unavailable channel

    summary = replication._round_trip(
        sent, shot=39915, source="main", ids=("pf_passive",), occurrence=0
    )

    assert summary["passed"] is True
    assert summary["empty_arrays_unwritten"] >= 1


# --------------------------------------------------------------------------- #
# a busy server is not a missing namespace
# --------------------------------------------------------------------------- #


def test_a_genuine_404_is_reported_as_a_missing_namespace(monkeypatch):
    from vaft.database import utils
    from vaft.database.sources import MissingSourceError

    def absent(path, mode=None):
        raise OSError(404, "Not Found")

    monkeypatch.setattr(utils.h5pyd, "Folder", absent)
    with pytest.raises(MissingSourceError, match="hstouch"):
        utils.require_source_exists("main")


def test_a_transient_failure_is_raised_as_itself(monkeypatch):
    """Under concurrent load HSDS answers some probes with anything but 404.

    Reporting those as "the namespace does not exist" sends an operator to
    provision a folder that is already there -- which happened across 1298
    replications -- and, because a missing namespace is not retryable, it also
    killed each shot outright instead of retrying a blip.
    """
    from vaft.database import utils
    from vaft.database.sources import MissingSourceError

    def busy(path, mode=None):
        raise OSError(503, "Service Unavailable")

    monkeypatch.setattr(utils.h5pyd, "Folder", busy)
    with pytest.raises(OSError) as excinfo:
        utils.require_source_exists("main")
    assert not isinstance(excinfo.value, MissingSourceError)
    assert excinfo.value.args[0] == 503


def test_a_transient_probe_failure_is_retried(staged, monkeypatch):
    from vaft.database import replication as R

    calls = []

    def flaky(source):
        calls.append(source)
        if len(calls) == 1:
            raise OSError(503, "Service Unavailable")

    monkeypatch.setattr("vaft.database.utils.require_source_exists", flaky)
    monkeypatch.setattr(R, "_fetch_remote_master", lambda *a, **k: None)
    monkeypatch.setattr(R, "merge_remote_master", lambda *a, **k: ())
    monkeypatch.setattr(R, "_round_trip", lambda ods, **kw: {"passed": True})
    monkeypatch.setattr("vaft.database.save", lambda *a, **k: "uri")

    record = replicate_stage(
        "diagnostics", 39915, filedb=staged, attempts=3, retry_delay=0
    )

    assert len(calls) == 2
    assert record.validated


def test_a_missing_namespace_is_not_retried(staged, monkeypatch):
    """Provisioning is an operator action; three attempts cannot fix it."""
    from vaft.database import replication as R
    from vaft.database.sources import MissingSourceError

    calls = []

    def absent(source):
        calls.append(source)
        raise MissingSourceError(source, "domain not found")

    fetches = []

    def fetch(source, shot, dest):
        fetches.append(source)
        return None

    monkeypatch.setattr("vaft.database.utils.require_source_exists", absent)
    monkeypatch.setattr(R, "_fetch_remote_master", fetch)
    monkeypatch.setattr(R, "merge_remote_master", lambda *a, **k: ())
    monkeypatch.setattr("vaft.database.save", lambda *a, **k: "uri")

    with pytest.raises(MissingSourceError):
        replicate_stage("diagnostics", 39915, filedb=staged, attempts=3, retry_delay=0)

    assert len(calls) == 1
    # The probe comes first: an unprovisioned namespace never costs a fetch.
    assert fetches == []


#: What the solver stages write as `<stage>_status` when they finish `no_output`.
_NOTHING_BY_DESIGN = [
    ("efit", "completed_no_gfiles: returncode=0; gfiles=0"),
    ("efit", "skipped: efit.run=false; kfiles=6"),
    ("chease", "skipped: no EFIT gfiles; input_gfiles=0"),
    ("chease", "skipped: chease.run=false; input_gfiles=3"),
    ("chease", "failed: refined_gfiles=0; failed=3"),
    # The shot's data lacks an eddy input: an unrecorded PF circuit.
    ("eddy", "skipped: required input unavailable: PF5 current was not acquired (NaN in pf_active)"),
]
_FAULTS = [
    ("efit", "skipped: EFIT executable unavailable: /opt/efit; kfiles=6"),
    ("chease", "skipped: CHEASE executable unavailable: ; input_gfiles=3"),
    ("chease", "missing_input"),
    ("efit", ""),
    # EFIT wrote g-files; `no_output` then means every one was unreadable or
    # the conversion raised -- a VAFT fault, not a solver verdict (cold review
    # 0.8.0 delta-absorb-14 infra F1).
    ("efit", "completed: returncode=0; gfiles=3; parse_errors=3"),
    ("efit", "completed: returncode=0; gfiles=3"),
]


def _no_output(db, stage, reason, shot=48940):
    extra = {f"{stage}_status": reason} if reason else {}
    _stage_product(db, stage, shot, ODS(consistency_check=False), status="no_output", manifest_extra=extra)


@pytest.mark.parametrize(("stage", "reason"), _NOTHING_BY_DESIGN)
def test_a_stage_that_produced_nothing_is_recorded_skipped_not_raised(tmp_path, monkeypatch, stage, reason):
    """EFIT whose every slice failed is ``no_output``, and so is the CHEASE after it.

    Raising left the replication record missing, so a new-shot worker counted
    the shot failed and retried the same replication until it gave up, while
    the shot's diagnostics and eddy were already published (48940, 2026-10-02).
    """
    db = FileDB(tmp_path)
    _no_output(db, stage, reason)
    sent = []
    _patch_remote(monkeypatch, sent=sent)
    monkeypatch.setattr(replication, "_remote_entries", lambda source, shot: ("magnetics.h5", "master.h5"))

    record = replicate_stage(stage, 48940, filedb=db)

    assert record.state == "skipped"
    assert not record.replicated and not record.validated
    assert "no_output" in record.error and reason.split(";")[0] in record.error
    assert sent == []
    stored = replication.read_record(db.omas_replication_record(stage, shot=48940, **_lineage(stage)))
    assert stored.state == "skipped"


@pytest.mark.parametrize(("stage", "reason"), _FAULTS)
def test_a_stage_that_could_not_run_still_fails(tmp_path, monkeypatch, stage, reason):
    """A missing executable also ends ``no_output``; that is a fault, not a result.

    Recording it skipped would leave every shot of a misconfigured host
    ``partial``, never retried and never given up -- invisible.
    """
    db = FileDB(tmp_path)
    _no_output(db, stage, reason)
    _patch_remote(monkeypatch, sent=[])
    monkeypatch.setattr(replication, "_remote_entries", lambda source, shot: ())
    with pytest.raises(ProductNotEligibleError, match="fault, not a result"):
        replicate_stage(stage, 48940, filedb=db)
    assert not db.omas_replication_record(stage, shot=48940, **_lineage(stage)).exists()


def test_nothing_to_publish_over_an_earlier_publication_fails(tmp_path, monkeypatch):
    """A rerun that converges nothing must not hide the equilibrium already on main."""
    db = FileDB(tmp_path)
    _no_output(db, "efit", "completed_no_gfiles: returncode=0; gfiles=0")
    _patch_remote(monkeypatch, sent=[])
    monkeypatch.setattr(replication, "_remote_entries", lambda source, shot: ("equilibrium.h5", "master.h5"))
    with pytest.raises(ProductNotEligibleError, match="still holds equilibrium.h5"):
        replicate_stage("efit", 48940, filedb=db)


def test_a_listing_that_keeps_failing_on_the_skipped_path_is_recorded_failed(tmp_path, monkeypatch):
    """cold review 0.8.0 delta-absorb-14 infra F4: the stale check lists the
    shot folder before any retry loop, so a 503 escaped as a raw OSError with
    no record written. It is a transient remote failure like any other: retried
    `attempts` times, then recorded ``failed`` and raised as ReplicationError."""
    db = FileDB(tmp_path)
    _no_output(db, "efit", "completed_no_gfiles: returncode=0; gfiles=0")
    _patch_remote(monkeypatch, sent=[])
    listings = []

    def busy(path):
        listings.append(path)
        raise OSError(503, "Service Unavailable")

    _fake_folder(monkeypatch, busy)
    with pytest.raises(replication.ReplicationError, match="503"):
        replicate_stage("efit", 48940, filedb=db, attempts=3, retry_delay=0)
    assert listings == ["/main/48940/"] * 3
    stored = replication.read_record(db.omas_replication_record("efit", shot=48940, **_lineage("efit")))
    assert stored.state == "failed" and stored.attempts == 3
    assert "503" in stored.error


def test_a_listing_that_recovers_on_the_skipped_path_records_skipped(tmp_path, monkeypatch):
    db = FileDB(tmp_path)
    _no_output(db, "efit", "completed_no_gfiles: returncode=0; gfiles=0")
    _patch_remote(monkeypatch, sent=[])
    answers = [OSError(503, "Service Unavailable"), OSError(503, "Service Unavailable"), ("magnetics.h5", "master.h5")]

    def flaky(path):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    _fake_folder(monkeypatch, flaky)
    record = replicate_stage("efit", 48940, filedb=db, attempts=3, retry_delay=0)
    assert record.state == "skipped" and answers == []


def test_a_stage_that_later_succeeds_is_replicated_over_its_skipped_record(tmp_path, monkeypatch):
    db = FileDB(tmp_path)
    _no_output(db, "efit", "completed_no_gfiles: returncode=0; gfiles=0")
    sent = []
    _patch_remote(monkeypatch, sent=sent)
    monkeypatch.setattr(replication, "_remote_entries", lambda source, shot: ())
    assert replicate_stage("efit", 48940, filedb=db).state == "skipped"

    ods = ODS(consistency_check=False)
    ods["equilibrium.time"] = [0.3]
    _stage_product(db, "efit", 48940, ods, status="success")
    record = replicate_stage("efit", 48940, filedb=db, validate=False)

    assert record.state != "skipped"
    assert [ids for call in sent for ids in call["ids"]] == ["equilibrium"]


@pytest.mark.parametrize("status", ["failed", "blocked", "skipped"])
def test_only_no_output_is_recorded_for_a_required_stage(tmp_path, monkeypatch, status):
    """A failed or blocked stage is still an error a person should see."""
    db = FileDB(tmp_path)
    _stage_product(db, "efit", 48940, ODS(consistency_check=False), status=status,
                   manifest_extra={"efit_status": "completed_no_gfiles: returncode=0; gfiles=0"})
    _patch_remote(monkeypatch, sent=[])
    with pytest.raises(ProductNotEligibleError, match="nothing to replicate"):
        replicate_stage("efit", 48940, filedb=db)


# --------------------------------------------------------------------------- #
# optional stages
# --------------------------------------------------------------------------- #


def _staged_impa(tmp_path, status: str, *, product: bool = True) -> FileDB:
    """A FileDB holding one IMPA product for shot 39915 with ``status``."""
    from vaft.omas import save as save_local

    db = FileDB(tmp_path)
    if product:
        path = db.omas_product("impa", shot=39915)
        path.parent.mkdir(parents=True, exist_ok=True)
        ods = ODS(consistency_check=False)
        ods["dataset_description.data_entry.pulse"] = 39915
        ods["magnetics.b_field_tor_probe.0.identifier"] = "impa:IMPA 01"
        save_local(ods, path)
    manifest = db.omas_manifest("impa", shot=39915)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"stage": "impa", "status": status}))
    return db


@pytest.mark.parametrize("status", ["rejected", "failed", "unavailable"])
def test_an_ineligible_optional_product_is_recorded_rather_than_raised(
    tmp_path, monkeypatch, status
):
    """A rejected IMPA calibration must not fail the run that produced it.

    Absence from a sparse source would otherwise be indistinguishable from
    "never attempted", so the reason is written down locally even though
    nothing is published.
    """
    sent = []
    _patch_remote(monkeypatch, sent=sent)
    db = _staged_impa(tmp_path, status)

    record = replicate_stage("impa", 39915, filedb=db)

    assert record.state == "skipped"
    assert not record.replicated and not record.validated
    assert status in record.error
    assert sent == []
    assert replication.read_record(db.omas_replication_record("impa", shot=39915)).state == "skipped"


def test_a_missing_optional_product_is_recorded_rather_than_raised(tmp_path, monkeypatch):
    sent = []
    _patch_remote(monkeypatch, sent=sent)
    db = _staged_impa(tmp_path, "success", product=False)

    record = replicate_stage("impa", 39915, filedb=db)

    assert record.state == "skipped"
    assert "No impa product" in record.error
    assert sent == []


def test_a_required_stage_still_raises_where_an_optional_one_records(staged):
    """The containment is the optional stage's, not a general weakening."""
    manifest = staged.omas_manifest("diagnostics", shot=39915)
    manifest.write_text(json.dumps({"stage": "diagnostics", "status": "rejected"}))

    with pytest.raises(ProductNotEligibleError, match="nothing to replicate"):
        replicate_stage("diagnostics", 39915, filedb=staged)


def test_an_accepted_optional_product_reaches_its_own_source(tmp_path, monkeypatch):
    sent = []
    _patch_remote(monkeypatch, sent=sent)
    db = _staged_impa(tmp_path, "success")

    record = replicate_stage("impa", 39915, filedb=db)

    assert record.state == "validated"
    assert [entry["source"] for entry in sent] == ["impa"]
    # The baseline source is never touched by the optional diagnostic.
    assert all(entry["source"] != "main" for entry in sent)
    assert sent[0]["ids"] == ["dataset_description", "magnetics"]


# --------------------------------------------------------------------------- #
# the finalizer must not prune on a listing it could not trust
# --------------------------------------------------------------------------- #


def test_the_finalizer_refuses_an_unreachable_listing(tmp_path, monkeypatch):
    """An unreadable folder must not read as "no files present".

    `_remote_entries` reports an absent folder and an unreachable one the same
    way. The finalizer acts on that emptiness by pruning links, and the master
    it produces is the commit point -- so a transient listing failure would
    publish a master describing only the in-flight stage, which is the exact
    harm the write ordering exists to prevent.
    """
    def unreachable(*_args, **_kwargs):
        raise OSError("HSDS is busy")

    monkeypatch.setattr(replication, "_require_remote_entries", unreachable)

    previous = tmp_path / "previous.h5"
    _master(previous, ["magnetics"])
    finalize = replication._master_finalizer("main", 39915, previous)

    with pytest.raises(OSError, match="busy"):
        finalize(_master(tmp_path / "current.h5", ["equilibrium"]))


def test_the_finalizer_refuses_a_listing_with_no_ids_files(tmp_path, monkeypatch):
    """The payload is already uploaded, so a healthy folder cannot be empty."""
    monkeypatch.setattr(replication, "_require_remote_entries", lambda *a, **k: ())

    previous = tmp_path / "previous.h5"
    _master(previous, ["magnetics"])
    finalize = replication._master_finalizer("main", 39915, previous)

    with pytest.raises(replication.ReplicationError, match="lists no IDS files"):
        finalize(_master(tmp_path / "current.h5", ["equilibrium"]))


def test_the_finalizer_carries_the_previous_links_when_the_listing_is_sound(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        replication,
        "_require_remote_entries",
        lambda *a, **k: ("magnetics.h5", "equilibrium.h5", "master.h5"),
    )

    previous = tmp_path / "previous.h5"
    _master(previous, ["magnetics"])
    current = _master(tmp_path / "current.h5", ["equilibrium"])

    replication._master_finalizer("main", 39915, previous)(current)

    assert external_h5_links(current) == ["equilibrium.h5", "magnetics.h5"]


def test_a_first_write_needs_no_finalizer():
    assert replication._master_finalizer("main", 39915, None) is None
