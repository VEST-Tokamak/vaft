"""The generic external-diagnostic archive API (#2593).

A toy archive registered here -- not one of VEST's -- exercises each part on
its own: archive with provenance and superseded bytes, lookup, a lossless
converter run under the tree lock, and the per-shot updater with its refusal
path. The VEST registrations are checked to be what the older ``barometry-pig``
and ``sxr-pack`` commands now run on; their behaviour is pinned by
``test_barometry_pig.py`` and ``test_digitizer_hdf5.py``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re

import pytest

from vaft.database import external_archive as ea
from vaft.database.filedb import FileDB


class ToyRefusal(RuntimeError):
    pass


def _inspect(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("level="):
        raise ValueError(f"{path}: no level line")
    return {"level": float(text.split("\n", 1)[0].split("=", 1)[1])}


def _gzip(source: Path, target: Path) -> ea.ConversionResult:
    data = source.read_bytes()
    target.write_bytes(gzip.compress(data, mtime=0))
    return ea.ConversionResult(hashlib.sha256(data).hexdigest(), len(data), {"codec": "gzip"})


def _verify(target: Path, expected: str) -> str:
    digest = hashlib.sha256(gzip.decompress(target.read_bytes())).hexdigest()
    if digest != expected:
        raise ValueError(f"{target} does not regenerate its source")
    return digest


UPDATES: list[tuple[int, bool]] = []


def toy_updater(filedb, shot, *, dry_run):
    if shot == 13:
        raise ToyRefusal("shot 13 is refused")
    UPDATES.append((shot, dry_run))
    return {"shot": shot, "status": "dry_run" if dry_run else "success"}


TOY = ea.ExternalArchive(
    name="toy_probe",
    tree="toy_probe",
    description="a test-only archive",
    formats=(
        ea.ArchiveFormat("toy_txt", re.compile(r"^toy_(?P<shot>\d+)\.txt$"), inspect=_inspect,
                         derived_keys=("level",), glob="*.txt"),
        ea.ArchiveFormat("toy_raw", re.compile(r"^(?P<shot>\d+)\.raw$"), note="raw without a level", glob="*.raw"),
    ),
    converter=ea.ArchiveConverter(
        source_pattern=re.compile(r"^toy_(?P<shot>\d+)\.txt$"),
        target_for=lambda path: path.with_suffix(".txt.gz"),
        convert=_gzip,
        verify=_verify,
        entry_fields={"codec": "gzip"},
    ),
    updater=f"{__name__}:toy_updater",
    update_errors=(ToyRefusal,),
)


@pytest.fixture(autouse=True)
def toy_registered():
    ea.register_external_archive(TOY, replace=True)
    UPDATES.clear()
    yield
    ea._REGISTRY.pop(TOY.name, None)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_the_vest_archives_are_registered_and_describe_their_operations():
    archives = ea.external_archives()
    pig, sxr = archives["barometry_pig"], archives["soft_x_rays"]
    assert pig.tree == "barometry_pig" and pig.updater and pig.replicate == ("diagnostics", ("barometry",))
    assert {fmt.name for fmt in pig.formats} == {"tektronix_csv", "share_raw_csv"}
    assert sxr.tree == "soft_x_rays" and sxr.converter is not None and sxr.updater is None
    assert sxr.converter.log_name == "_sxr_pack_log.jsonl"


def test_a_second_different_archive_under_one_name_is_refused():
    with pytest.raises(ea.ExternalArchiveError, match="already registered"):
        ea.register_external_archive(ea.ExternalArchive(name="toy_probe", tree="other", description=""))
    with pytest.raises(KeyError, match="toy_probe"):
        ea.external_archive("no_such_archive")


def test_discovery_matches_formats_and_skips_sidecars(tmp_path):
    _write(tmp_path / "in" / "toy_101.txt", "level=1.5\n")
    _write(tmp_path / "in" / "sub" / "102.raw", "x")
    _write(tmp_path / "in" / "._toy_103.txt", "level=0\n")
    _write(tmp_path / "in" / "unrelated.txt", "level=0\n")
    found = ea.discover("toy_probe", [tmp_path / "in"])
    assert [(c.path.name, c.shot, c.format.name) for c in found] == [("102.raw", 102, "toy_raw"),
                                                                     ("toy_101.txt", 101, "toy_txt")]


def test_archive_copies_records_provenance_and_supersedes_changed_bytes(tmp_path):
    filedb = FileDB(tmp_path / "fdb")
    source = _write(tmp_path / "toy_101.txt", "level=1.5\n")
    record = ea.archive_file(filedb, "toy_probe", source, 101, "toy_txt", provenance={"operator": "x"})
    assert record["action"] == "archived"
    directory = filedb.legacy("toy_probe", 101)
    provenance = json.loads((directory / ea.PROVENANCE_NAME).read_text())
    assert provenance["diagnostic"] == "toy_probe" and provenance["level"] == 1.5 and provenance["operator"] == "x"
    assert provenance["files"]["toy_101.txt"]["sha256"] == record["sha256"]

    again = ea.archive_file(filedb, "toy_probe", source, 101, "toy_txt")
    assert again["action"] == "unchanged"

    _write(source, "level=2.0\n")
    replaced = ea.archive_file(filedb, "toy_probe", source, 101, "toy_txt")
    assert replaced["action"] == "replaced"
    assert (directory / "toy_101.txt").read_text() == "level=2.0\n"
    kept = list((directory / ea.SUPERSEDED_DIR).iterdir())
    assert len(kept) == 1 and kept[0].read_text() == "level=1.5\n"
    assert json.loads((directory / ea.PROVENANCE_NAME).read_text())["level"] == 2.0


def test_a_file_that_is_not_its_format_is_refused_before_anything_is_written(tmp_path):
    filedb = FileDB(tmp_path / "fdb")
    records = ea.archive_files(filedb, "toy_probe", [_write(tmp_path / "toy_7.txt", "nope\n")])
    assert records[0]["action"] == "failed" and "no level line" in records[0]["error"]
    assert not filedb.legacy("toy_probe", 7).exists()


def test_a_format_note_is_recorded_once(tmp_path):
    filedb = FileDB(tmp_path / "fdb")
    ea.archive_files(filedb, "toy_probe", [_write(tmp_path / "5.raw", "x")])
    assert ea.read_provenance(filedb.legacy("toy_probe", 5))["note"] == "raw without a level"


def test_lookup_lists_shots_and_what_each_holds(tmp_path):
    filedb = FileDB(tmp_path / "fdb")
    ea.archive_files(filedb, "toy_probe", [_write(tmp_path / "toy_20.txt", "level=1\n"),
                                            _write(tmp_path / "10.raw", "x")])
    assert ea.archived_shots(filedb, "toy_probe") == [10, 20]
    assert ea.archived_shots(filedb, "toy_probe", first=15) == [20]
    assert ea.archived_shots(ea.archive_root(filedb, "toy_probe"), "toy_probe") == [10, 20]
    status = ea.archive_status(filedb, "toy_probe", 20)
    assert status["archived"] and status["files"] == [{"file": "toy_20.txt", "size": 8, "format": "toy_txt"}]
    assert ea.archive_status(filedb, "toy_probe", 99)["archived"] is False


def test_a_provenance_that_is_not_an_object_is_never_rewritten(tmp_path):
    directory = tmp_path / "1"
    _write(directory / ea.PROVENANCE_NAME, "[1, 2]")
    with pytest.raises(ValueError, match="not rewriting"):
        ea.update_provenance(directory, lambda payload: payload.update(x=1))
    assert (directory / ea.PROVENANCE_NAME).read_text() == "[1, 2]"


def test_convert_verifies_records_and_deletes_only_after_both(tmp_path):
    root = tmp_path / "tree"
    source = _write(root / "30" / "toy_30.txt", "level=3\n")
    _write(root / "31" / "toy_99.txt", "level=9\n")  # shot mismatch: not this directory's file
    report = ea.convert_tree(root, "toy_probe", delete_source=True)
    assert report.counts == {"packed": 1} and report.shots == 2
    assert not source.exists() and (root / "30" / "toy_30.txt.gz").exists()
    entry = ea.read_provenance(root / "30")["containers"]["toy_30.txt"]
    assert entry["codec"] == "gzip" and entry["source_sha256"] == hashlib.sha256(b"level=3\n").hexdigest()
    log = [json.loads(line) for line in (root / TOY.converter.log_name).read_text().splitlines()]
    assert [r["status"] for r in log] == ["packed"] and log[0]["csv_deleted"] is True


def test_convert_resumes_by_verifying_and_refuses_a_mismatched_container(tmp_path):
    root = tmp_path / "tree"
    _write(root / "40" / "toy_40.txt", "level=4\n")
    ea.convert_tree(root, "toy_probe")
    again = ea.convert_tree(root, "toy_probe", delete_source=True)
    assert again.counts == {"verified_existing": 1} and not (root / "40" / "toy_40.txt").exists()

    _write(root / "41" / "toy_41.txt", "level=4\n")
    (root / "41" / "toy_41.txt.gz").write_bytes(gzip.compress(b"other"))
    refused = ea.convert_tree(root, "toy_probe", first=41, delete_source=True)
    assert refused.failed == 1 and (root / "41" / "toy_41.txt").exists()


def test_a_dry_run_takes_no_lock_and_writes_nothing(tmp_path):
    root = tmp_path / "tree"
    _write(root / "50" / "toy_50.txt", "level=5\n")
    report = ea.convert_tree(root, "toy_probe", dry_run=True)
    assert report.counts == {"would_pack": 1}
    assert sorted(p.name for p in root.rglob("*")) == ["50", "toy_50.txt"]


def test_a_held_lock_refuses_a_second_run(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    with ea.exclusive_lock(root, TOY.converter.lock_name):
        with pytest.raises(ea.ArchiveLockedError):
            ea.convert_tree(root, "toy_probe")


def test_update_runs_the_registered_updater_and_reports_refusals(tmp_path):
    filedb = FileDB(tmp_path / "fdb")
    for shot in (12, 13):
        ea.archive_files(filedb, "toy_probe", [_write(tmp_path / f"{shot}.raw", "x")])
    results = list(ea.update_shots(filedb, "toy_probe", dry_run=True))
    assert UPDATES == [(12, True)]
    assert results[0]["status"] == "dry_run" and not ea.update_failed(results[0])
    assert results[1] == {"shot": 13, "status": "failed", "reason": "shot 13 is refused"}
    assert ea.update_failed(results[1])
    with pytest.raises(ea.ExternalArchiveError, match="no replication target"):
        ea.update_shot(filedb, "toy_probe", 12, replicate=True)


def test_an_archive_without_a_converter_or_updater_says_so(tmp_path):
    bare = ea.ExternalArchive(name="bare", tree="bare", description="")
    with pytest.raises(ea.ExternalArchiveError, match="no converter"):
        ea.convert_tree(tmp_path, bare)
    with pytest.raises(ea.ExternalArchiveError, match="no updater"):
        ea.update_shot(FileDB(tmp_path), bare, 1)


def test_the_generic_command_reaches_the_same_api(tmp_path, capsys):
    from vaft.cli.external_archive import main

    fdb = tmp_path / "fdb"
    _write(tmp_path / "in" / "toy_60.txt", "level=6\n")
    assert main(["archive", "toy_probe", str(tmp_path / "in"), "--filedb", str(fdb)]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "archived"
    assert main(["status", "toy_probe", "--shot", "60", "--filedb", str(fdb)]) == 0
    assert json.loads(capsys.readouterr().out)["files"][0]["format"] == "toy_txt"
    assert main(["convert", "toy_probe", "--filedb", str(fdb)]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["status"] == "packed" and lines[-1]["counts"] == {"packed": 1}
    assert main(["update", "toy_probe", "--filedb", str(fdb), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"
    assert main(["list"]) == 0
    names = {json.loads(line)["name"] for line in capsys.readouterr().out.splitlines()}
    assert {"barometry_pig", "soft_x_rays", "toy_probe"} <= names
