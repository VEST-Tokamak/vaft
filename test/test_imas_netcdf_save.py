"""Offline regressions for publication of local IMAS NetCDF files."""

import os
import stat
from pathlib import Path

import imas
import pytest
from omas import ODS

import vaft

DD = "3.41.0"


def _native(time):
    ids = imas.IDSFactory(DD).magnetics()
    ids.ids_properties.homogeneous_time = 1
    ids.time = [time]
    return ids


def _ods(time):
    ods = ODS()
    ods["magnetics.time"] = [time]
    return ods


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["native put", "dataset_description put", "source get"])
def test_failed_write_never_publishes(tmp_path, monkeypatch, existing, failure):
    target = tmp_path / "shot.nc"
    if existing:
        vaft.imas.save(_native(1.0), target, imas_version=DD)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    put, get = imas.DBEntry.put, imas.DBEntry.get
    written = []

    def failing_put(entry, ids, occurrence=0):
        put(entry, ids, occurrence)
        if entry.uri.endswith(".nc"):
            written.append(ids.metadata.name)
            assert target.exists() == existing
            if existing:
                assert target.read_bytes() == before[target]
            if failure != "source get":
                raise OSError("failed after put")

    def failing_get(entry, name, *args, **kwargs):
        if written and name == "magnetics":
            raise OSError("failed after put")
        return get(entry, name, *args, **kwargs)

    monkeypatch.setattr(imas.DBEntry, "put", failing_put)
    monkeypatch.setattr(imas.DBEntry, "get", failing_get)
    native = failure == "native put"
    with pytest.raises(OSError if native else RuntimeError) as error:
        vaft.imas.save(_native(2.0) if native else _ods(2.0), target, imas_version=DD)
    assert str(error.value if native else error.value.__cause__) == "failed after put"
    assert written == (["magnetics"] if native else ["dataset_description"])
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["drop", "wrong occurrence"])
@pytest.mark.parametrize(
    ("make_data", "missing"),
    [(_native, "magnetics"), (_ods, "magnetics"), (_ods, "dataset_description")],
)
def test_missing_staged_occurrence_never_publishes(
    tmp_path, monkeypatch, existing, failure, make_data, missing
):
    target = tmp_path / "shot.nc"
    if existing:
        vaft.imas.save(_native(1.0), target, imas_version=DD)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    put = imas.DBEntry.put
    attempted = []

    def faulty_put(entry, ids, occurrence=0):
        if entry.uri.endswith(".nc") and ids.metadata.name == missing:
            attempted.append(occurrence)
            if failure == "drop":
                return
            occurrence = 0
        return put(entry, ids, occurrence)

    monkeypatch.setattr(imas.DBEntry, "put", faulty_put)
    selector = {"*": 2, "dataset_description": 4}
    with pytest.raises(RuntimeError, match="staged NetCDF"):
        vaft.imas.save(make_data(2.0), target, imas_version=DD, occurrence=selector)
    assert attempted == [4 if missing == "dataset_description" else 2]
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("failure", ["drop", "wrong occurrence"])
def test_export_verifies_before_overwrite(tmp_path, monkeypatch, failure):
    from vaft.database import staging

    def stage_local(_directory, _shot, entry, **kwargs):
        vaft.imas.save(_native(time), entry, imas_version=DD)

    def export():
        return vaft.database.export(42, "public", backend="imas-nc", output=tmp_path, overwrite=True)

    monkeypatch.setattr(staging, "stage_imas_shot", stage_local)
    time = 1.0
    target = export()["imas-nc"]
    before = target.read_bytes()
    put = imas.DBEntry.put

    def faulty_put(entry, ids, occurrence=0):
        if entry.uri.endswith(".nc"):
            if failure == "drop":
                return
            occurrence = 1
        return put(entry, ids, occurrence)

    time = 2.0
    with monkeypatch.context() as patch:
        patch.setattr(imas.DBEntry, "put", faulty_put)
        with pytest.raises(RuntimeError, match="staged NetCDF"):
            export()
    assert target.read_bytes() == before
    assert list(tmp_path.iterdir()) == [target]

    assert export() == {"imas-nc": target}
    with imas.DBEntry(str(target), "r", dd_version=DD) as entry:
        assert list(entry.get("magnetics", 0).time) == [2.0]


@pytest.mark.parametrize("make_data", [_native, _ods])
def test_verification_only_lists_occurrences(tmp_path, monkeypatch, make_data):
    target = tmp_path / "shot.nc"
    get = imas.DBEntry.get
    list_occurrences = imas.DBEntry.list_all_occurrences
    checked = set()

    def check_list(entry, name):
        assert entry.mode == "r"
        assert entry.uri.endswith(".nc")
        assert not target.exists()
        checked.add(name)
        return list_occurrences(entry, name)

    def source_get(entry, *args, **kwargs):
        assert not entry.uri.endswith(".nc")
        return get(entry, *args, **kwargs)

    monkeypatch.setattr(imas.DBEntry, "list_all_occurrences", check_list)
    monkeypatch.setattr(imas.DBEntry, "get", source_get)
    vaft.imas.save(make_data(2.0), target, imas_version=DD)
    assert checked == ({"magnetics"} if make_data is _native else {"magnetics", "dataset_description"})


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("make_data", [_native, _ods])
def test_empty_file_after_close_never_publishes(tmp_path, monkeypatch, existing, make_data):
    target = tmp_path / "shot.nc"
    if existing:
        vaft.imas.save(_native(1.0), target, imas_version=DD)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    close = imas.DBEntry.close

    def truncate_after_close(entry, **kwargs):
        writer = entry.uri.endswith(".nc") and entry.mode != "r"
        close(entry, **kwargs)
        if writer:
            Path(entry.uri).write_bytes(b"")

    monkeypatch.setattr(imas.DBEntry, "close", truncate_after_close)
    with pytest.raises(RuntimeError, match="staged NetCDF"):
        vaft.imas.save(make_data(2.0), target, imas_version=DD)
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("failure", ["source", "target"])
def test_failed_close_prevents_replacement(tmp_path, monkeypatch, failure):
    target = tmp_path / "shot.nc"
    target.write_bytes(b"previous")
    close = imas.DBEntry.close

    def failing_close(entry, **kwargs):
        close(entry, **kwargs)
        if failure == "source" and entry.mode == "r":
            raise OSError("failed close")
        if failure == "target" and entry.uri.endswith(".nc"):
            raise OSError("failed close")

    monkeypatch.setattr(imas.DBEntry, "close", failing_close)
    with pytest.raises(OSError, match="failed close"):
        vaft.imas.save(_ods(2.0), target, imas_version=DD)
    assert target.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]


def test_failed_replace_from_handle_keeps_previous_file(tmp_path, monkeypatch):
    source = vaft.imas.save(_native(2.0), tmp_path / "source.nc", imas_version=DD)
    target = tmp_path / "shot.nc"
    target.write_bytes(b"previous")

    def locked(staged, destination):
        assert destination == target.resolve()
        with imas.DBEntry(str(staged), "r", dd_version=DD) as entry:
            assert list(entry.get("magnetics").time) == [2.0]
        raise PermissionError("locked destination")

    monkeypatch.setattr(os, "replace", locked)
    with vaft.imas.load(source) as handle, pytest.raises(PermissionError, match="locked destination"):
        vaft.imas.save(handle, target, imas_version=DD)
    assert target.read_bytes() == b"previous"
    assert set(tmp_path.iterdir()) == {source, target}


@pytest.mark.parametrize("make_data", [_native, _ods])
def test_overwrite_preserves_mode_and_selected_occurrence(tmp_path, make_data):
    target = tmp_path / "shot.nc"
    vaft.imas.save(_native(1.0), target, imas_version=DD)
    target.chmod(0o640)
    mode = stat.S_IMODE(target.stat().st_mode)
    result = vaft.imas.save(make_data(2.0), target, imas_version=DD, occurrence={"magnetics": 2})
    assert result == target
    assert stat.S_IMODE(target.stat().st_mode) == mode
    with imas.DBEntry(str(target), "r", dd_version=DD) as entry:
        assert list(entry.get("magnetics", 2).time) == [2.0]
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlinks and advisory locks")
def test_symlink_preserves_referent_when_locked_and_updates_it_when_unlocked(tmp_path):
    import fcntl

    target = tmp_path / "shot.nc"
    referent = tmp_path / "original.nc"
    referent.write_bytes(b"previous")
    target.symlink_to(referent.name)
    with referent.open("rb") as locked:
        fcntl.flock(locked, fcntl.LOCK_SH)
        with pytest.raises(BlockingIOError):
            vaft.imas.save(_native(1.0), target, imas_version=DD)
        assert target.read_bytes() == b"previous"
    assert vaft.imas.save(_native(2.0), target, imas_version=DD) == target
    assert target.is_symlink()
    with imas.DBEntry(str(referent), "r", dd_version=DD) as entry:
        assert list(entry.get("magnetics").time) == [2.0]
    assert set(tmp_path.iterdir()) == {target, referent}


def test_directory_is_never_replaced(tmp_path):
    target = tmp_path / "shot.nc"
    target.mkdir()
    (target / "keep").write_bytes(b"previous")
    with pytest.raises(IsADirectoryError):
        vaft.imas.save(_native(1.0), target, imas_version=DD)
    assert (target / "keep").read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [target]
