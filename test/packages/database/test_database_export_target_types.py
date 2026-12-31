"""Offline filesystem checks for export preflight and replacement."""

import errno
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from vaft.database import _export, export, staging

SHOT = 39915


@pytest.fixture(autouse=True)
def stage(monkeypatch):
    # Stop before any remote revision probe, even on a preflight regression.
    stage = Mock(side_effect=AssertionError("unexpected staging"))
    monkeypatch.setattr(staging, "stage_imas_shot", stage)
    return stage


@pytest.mark.parametrize(
    "backend",
    ["imas-nc", "omas-json", "omas-hdf5", "omas-nc", "imas-hdf5", "geqdsk"],
)
@pytest.mark.parametrize("overwrite", [False, True])
def test_wrong_type_preserved_before_staging(tmp_path, stage, backend, overwrite):
    target = tmp_path / _export.BACKENDS[backend][0](SHOT)
    if backend in ("imas-hdf5", "geqdsk"):
        keep = target
        error = NotADirectoryError
    else:
        target.mkdir()
        keep = target / "unrelated"
        error = IsADirectoryError
    keep.write_bytes(b"keep")

    with pytest.raises(error if overwrite else FileExistsError) as exc:
        export(SHOT, "public", backend=backend, output=tmp_path, overwrite=overwrite)

    if overwrite:
        assert Path(exc.value.filename) == target
    else:
        assert str(target) in str(exc.value)
    stage.assert_not_called()
    assert keep.read_bytes() == b"keep"


def test_later_bad_target_prevents_all_writes(tmp_path, stage):
    first = tmp_path / f"omas_{SHOT}.json"
    first.write_bytes(b"original")
    last = tmp_path / f"geqdsk_{SHOT}"
    last.write_bytes(b"keep")

    with pytest.raises(NotADirectoryError, match=last.name) as exc:
        export(
            SHOT,
            "public",
            backend=["omas-json", "imas-hdf5", "geqdsk"],
            output=tmp_path,
            overwrite=True,
        )

    assert Path(exc.value.filename) == last
    stage.assert_not_called()
    assert set(tmp_path.iterdir()) == {first, last}
    assert first.read_bytes() == b"original"
    assert last.read_bytes() == b"keep"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires FIFO support")
@pytest.mark.parametrize("backend", ["omas-json", "imas-hdf5"])
def test_fifo_is_never_replaced(tmp_path, stage, backend):
    target = tmp_path / _export.BACKENDS[backend][0](SHOT)
    os.mkfifo(target)
    before = target.lstat()

    with pytest.raises(FileExistsError):
        export(SHOT, "public", backend=backend, output=tmp_path)
    with pytest.raises(OSError, match="special file") as exc:
        export(SHOT, "public", backend=backend, output=tmp_path, overwrite=True)

    assert Path(exc.value.filename) == target
    stage.assert_not_called()
    assert target.is_fifo() and target.lstat().st_ino == before.st_ino


@pytest.fixture
def local_entry(stage, monkeypatch):
    import vaft.imas

    def write_entry(directory, shot, entry, **kwargs):
        (entry / "master.h5").write_bytes(b"new")

    def copy_entry(uri, partial, *args, **kwargs):
        partial.write_bytes(b"new")

    stage.side_effect = write_entry
    monkeypatch.setattr(_export, "_require_netcdf", lambda names: None)
    monkeypatch.setattr(_export, "_stored_dd_version", lambda entry: "3.41.0")
    monkeypatch.setattr(_export, "_stored_ids", lambda entry, version: [])
    monkeypatch.setattr(vaft.imas, "_copy_entry", copy_entry)


@pytest.mark.parametrize("backend", ["imas-nc", "imas-hdf5"])
def test_valid_replacement(tmp_path, local_entry, backend):
    target = tmp_path / _export.BACKENDS[backend][0](SHOT)
    if backend == "imas-hdf5":
        target.mkdir()
        (target / "old").write_bytes(b"old")
    else:
        target.write_bytes(b"old")

    assert export(SHOT, "public", backend=backend, output=tmp_path, overwrite=True) == {
        backend: target
    }
    assert list(tmp_path.iterdir()) == [target]
    if backend == "imas-hdf5":
        assert list(target.iterdir()) == [target / "master.h5"]
        assert (target / "master.h5").read_bytes() == b"new"
    else:
        assert target.read_bytes() == b"new"


@pytest.mark.parametrize("backend", ["imas-nc", "imas-hdf5"])
@pytest.mark.parametrize("broken", [False, True])
def test_symlink_replaced_without_following(tmp_path, local_entry, monkeypatch, backend, broken):
    target = tmp_path / _export.BACKENDS[backend][0](SHOT)
    referent = tmp_path / "referent"
    # Use the opposite kind so checking the referent would reject a valid swap.
    link_to_dir = backend == "imas-nc"
    keep = referent / "keep" if link_to_dir else referent
    if not broken:
        if link_to_dir:
            referent.mkdir()
        keep.write_bytes(b"keep")
    # Relative links avoid the Windows substitute-path prefix on readlink().
    link_text = referent.relative_to(target.parent)
    try:
        target.symlink_to(link_text, target_is_directory=link_to_dir)
    except (NotImplementedError, PermissionError) as error:
        pytest.skip(f"Cannot create symlink: {error}")
    except OSError as error:
        # Windows reports invalid function, unsupported operation or missing privilege.
        winerror = getattr(error, "winerror", None)
        unsupported = errno.errorcode.get(error.errno) in {"ENOSYS", "ENOTSUP", "EOPNOTSUPP"}
        if winerror in (1, 50, 1314) or unsupported:
            pytest.skip(f"Cannot create symlink: {error}")
        raise

    original_stat = Path.stat

    def no_follow(path, *, follow_symlinks=True):
        if path.parent == tmp_path and follow_symlinks and path.is_symlink():
            pytest.fail(f"followed symlink {path}")
        return original_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", no_follow)
    with pytest.raises(FileExistsError):
        export(SHOT, "public", backend=backend, output=tmp_path)
    assert target.readlink() == link_text
    export(SHOT, "public", backend=backend, output=tmp_path, overwrite=True)

    assert not target.is_symlink()
    result = target if backend == "imas-nc" else target / "master.h5"
    assert result.read_bytes() == b"new"
    if broken:
        assert not referent.exists()
    else:
        assert keep.read_bytes() == b"keep"


def test_type_change_during_staging_leaves_conflict_and_cleans_partial(tmp_path, stage, monkeypatch):
    target = tmp_path / f"imas_{SHOT}_hdf5"
    target.mkdir()

    def change_target(directory, shot, entry, **kwargs):
        target.rmdir()
        target.write_bytes(b"keep")
        (entry / "master.h5").write_bytes(b"new")

    stage.side_effect = change_target
    replace = Mock(side_effect=AssertionError("must not move the conflict aside"))
    monkeypatch.setattr(_export.os, "replace", replace)
    with pytest.raises(NotADirectoryError, match=target.name) as exc:
        export(SHOT, "public", backend="imas-hdf5", output=tmp_path, overwrite=True)

    assert Path(exc.value.filename) == target
    stage.assert_called_once()
    replace.assert_not_called()
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"keep"


def test_directory_appearing_after_file_write_is_preserved(tmp_path, local_entry, monkeypatch):
    import vaft.imas

    target = tmp_path / f"imas_{SHOT}.nc"

    def write_then_conflict(uri, partial, *args, **kwargs):
        partial.write_bytes(b"new")
        target.mkdir()
        (target / "unrelated").write_bytes(b"keep")

    monkeypatch.setattr(vaft.imas, "_copy_entry", write_then_conflict)
    with pytest.raises(IsADirectoryError, match=target.name) as exc:
        export(SHOT, "public", backend="imas-nc", output=tmp_path, overwrite=True)

    assert Path(exc.value.filename) == target
    assert list(tmp_path.iterdir()) == [target]
    assert (target / "unrelated").read_bytes() == b"keep"
