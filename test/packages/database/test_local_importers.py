from pathlib import Path

import pytest

import vaft
import vaft.database._local as _local_io


DATA = Path(__file__).resolve().parents[3] / "vaft" / "data"
GFILE = DATA / "efit" / "g039915.00317"
GFILES = [DATA / "efit" / "g039915.00317", DATA / "efit" / "g039915.00319"]


def test_omas_load_detects_single_and_multiple_geqdsk():
    single = vaft.omas.load(GFILE)
    multiple = vaft.omas.load(GFILES)

    assert "equilibrium" in single
    assert len(multiple["equilibrium.time_slice"]) == 2


def test_omas_json_and_hdf5_round_trip(tmp_path):
    source = vaft.omas.load(GFILE)
    for suffix in (".json", ".h5"):
        target = tmp_path / f"equilibrium{suffix}"
        vaft.omas.save(source, target)
        restored = vaft.omas.load(target)
        assert (
            restored["equilibrium.time_slice.0.profiles_2d.0.psi"].shape
            == source["equilibrium.time_slice.0.profiles_2d.0.psi"].shape
        )


@pytest.mark.parametrize("name", ["magnetics.json.gz", "magnetics.json", "magnetics.h5"])
def test_a_failed_save_leaves_the_previous_product_intact(tmp_path, monkeypatch, name):
    """A writer that dies mid-way must not disturb the canonical file.

    ``save`` used to open the target in place, so a disk-full or a killed
    worker left a short file under the canonical name that the next reader
    failed on with ``JSONDecodeError`` (cold review 0.7.0 data F16).
    Every format now writes beside the target and ``os.replace``s it, so a
    failure at any point of the write leaves the previous product as it was.
    The fault here fires after the bytes of the new product were written, the
    latest point a failure can occur.
    """
    import shutil

    from omas import ODS

    ods = ODS()
    ods["magnetics.time"] = [0.0, 1.0, 2.0]
    target = tmp_path / name
    vaft.omas.save(ods, target)
    good = target.read_bytes()

    def failing(real):
        def wrapper(*args, **kwargs):
            real(*args, **kwargs)
            raise OSError("disk full mid-write")
        return wrapper

    if name.endswith(".gz"):
        monkeypatch.setattr(shutil, "copyfileobj", failing(shutil.copyfileobj))
    else:
        monkeypatch.setattr(ODS, "save", failing(ODS.save))
    bigger = ODS()
    bigger["magnetics.time"] = list(range(50))
    with pytest.raises(OSError, match="disk full"):
        vaft.omas.save(bigger, target)

    assert target.read_bytes() == good
    assert sorted(p.name for p in tmp_path.iterdir()) == [name], "no staging file left behind"


def test_threads_saving_the_same_target_do_not_share_a_staging_file(tmp_path):
    """Four threads, each saving the same product repeatedly, all succeed.

    The staging name was `.<stem>.tmp-<pid><suffix>`, the same path for every
    thread of a process: one thread's `os.replace` moved another's half-written
    bytes onto the canonical name, and the other then failed with
    FileNotFoundError.  The token is now random per call.
    """
    import threading

    from omas import ODS

    ods = ODS()
    ods["magnetics.time"] = list(range(2000))
    target = tmp_path / "shared.json"
    errors: list[BaseException] = []

    def worker():
        try:
            for _ in range(5):
                vaft.omas.save(ods, target)
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shared.json"]
    assert list(vaft.omas.load(target)["magnetics.time"]) == list(range(2000))


def test_the_hdf5_spelling_is_written_by_the_hdf5_writer(tmp_path):
    """`.hdf5` passed validation but reached `ODS.save`, which has no
    `save_omas_hdf5`."""
    from omas import ODS

    ods = ODS()
    ods["magnetics.time"] = [0.0, 1.0, 2.0]
    target = tmp_path / "magnetics.hdf5"
    assert vaft.omas.save(ods, target) == target
    assert list(vaft.omas.load(target)["magnetics.time"]) == [0.0, 1.0, 2.0]


def test_imas_handle_detects_netcdf_and_converts_omas_source(tmp_path):
    with vaft.imas.load(vaft.data.sample_file(39915, "imas.nc")) as handle:
        assert handle.info.format == "imas_netcdf"
        assert "equilibrium" in handle.ids
        assert "equilibrium" in handle.info.available_ids
        assert type(handle.get("equilibrium")).__name__ == "IDSToplevel"

    json_source = tmp_path / "equilibrium.json"
    vaft.omas.save(vaft.omas.load(GFILE), json_source)
    with vaft.imas.load(json_source) as handle:
        assert handle.info.converted is True
        assert type(handle.get("equilibrium")).__name__ == "IDSToplevel"


def test_imas_hdf5_round_trip(tmp_path):
    source = vaft.omas.load(GFILE)
    target = tmp_path / "imas_entry"
    vaft.imas.save(source, target)
    assert (target / "master.h5").exists()
    with vaft.imas.load(target) as handle:
        assert handle.info.format == "imas_hdf5"
        assert type(handle.get("equilibrium")).__name__ == "IDSToplevel"

    # A single external image is usable without a manually prepared master.
    with vaft.imas.load(target / "equilibrium.h5") as handle:
        assert handle.info.format == "imas_images"
        assert handle.ids == ("equilibrium",)
        assert type(handle.get("equilibrium")).__name__ == "IDSToplevel"

    native_target = tmp_path / "native_occurrence"
    with vaft.imas.load(target) as handle:
        native = handle.get("equilibrium")
    vaft.imas.save(native, native_target, occurrence=2)
    with vaft.imas.load(native_target) as handle:
        assert type(handle.get("equilibrium", occurrence=2)).__name__ == "IDSToplevel"


def test_imas_hdf5_discovers_nonzero_occurrence(tmp_path):
    import imas

    top = imas.IDSFactory("3.41.0").new("equilibrium")
    top.ids_properties.homogeneous_time = 1
    top.time = [0.25]
    target = tmp_path / "entry"
    vaft.imas.save(top, target, occurrence=2, imas_version="3.41.0")

    with vaft.imas.load(target, imas_version="3.41.0") as handle:
        assert handle.ids == handle.info.available_ids == ("equilibrium",)
        entry = vaft.imas.IDSEntry(handle, occurrence=2)
        assert list(entry.toplevel("equilibrium").time) == [0.25]
        assert vaft.imas.IDSEntry(handle).toplevel("equilibrium") is None


def test_imas_hdf5_mixed_occurrence_keys():
    # An exact DD name takes precedence even if it looks like an occurrence.
    known = {"equilibrium", "core_profiles", "core_profiles_3"}
    unchanged = ("equilibrium_-1", "equilibrium_0", "equilibrium_2a", "unknown_2")
    keys = ("equilibrium_2", "equilibrium", "core_profiles_12", "core_profiles_3")
    assert _local_io._hdf5_ids_names(unchanged + keys, known) == (
        "core_profiles",
        "core_profiles_3",
        "equilibrium",
        *unchanged,
    )


def test_imas_netcdf_save_round_trip(tmp_path):
    source = vaft.omas.load(GFILE)
    target = tmp_path / "equilibrium.nc"
    vaft.imas.save(source, target, occurrence={"equilibrium": 2})
    # Existing NetCDF targets are replaced with the same occurrence mapping.
    vaft.imas.save(source, target, occurrence={"equilibrium": 2})
    with vaft.imas.load(target) as handle:
        assert type(handle.get("equilibrium", occurrence=2)).__name__ == "IDSToplevel"


def test_unknown_local_source_is_actionable(tmp_path):
    unknown = tmp_path / "unknown.bin"
    unknown.write_bytes(b"not a supported data source")
    with pytest.raises(ValueError, match="Unsupported local source"):
        vaft.omas.load(unknown)


def test_netcdf_without_version_metadata_uses_imas_fallback(tmp_path):
    source = tmp_path / "minimal.nc"
    with _local_io.h5py.File(source, "w") as handle:
        handle.create_group("equilibrium")
    descriptor = _local_io._detect(source)
    assert descriptor.format == "imas_netcdf"
    with pytest.warns(RuntimeWarning, match="using 3.41.0"):
        assert _local_io._resolved_version(descriptor, None) == ("3.41.0", True)


def test_imas_handle_is_available_to_star_import():
    namespace = {}
    exec("from vaft.imas import *", namespace)
    assert namespace["IMASHandle"] is vaft.imas.IMASHandle


def _scratch_count(prefix: str) -> int:
    import tempfile

    return len(list(Path(tempfile.gettempdir()).glob(f"{prefix}*")))


def test_partial_entry_reclaims_its_scratch_tree_when_staging_fails(monkeypatch):
    """mkdtemp has no finalizer, so every failure path must clean up itself.

    A TemporaryDirectory used to reclaim the tree at garbage-collection time;
    without that safety net a mid-loop copy failure would leak megabytes of
    staged IDS images for the life of the machine.
    """
    # Never read: copy2 fails before the first file is touched.
    images = [DATA / "staged" / "magnetics.h5", DATA / "staged" / "wall.h5"]

    def explode(*_args, **_kwargs):
        raise OSError("staging device is full")

    monkeypatch.setattr(_local_io.shutil, "copy2", explode)
    before = _scratch_count("vaft-local-imas-")
    with pytest.raises(OSError, match="staging device is full"):
        _local_io._make_partial_entry(images)
    assert _scratch_count("vaft-local-imas-") == before


@pytest.fixture
def fake_imas_handle(tmp_path, monkeypatch):
    import sys
    import tempfile
    from functools import partial
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from vaft.imas import omas_imas

    source = tmp_path / "source.json"
    source.write_text("{}")
    handle = _local_io.open_imas(source, imas_version="3.41.0")
    monkeypatch.setattr(_local_io, "load_ods", lambda *a, **kw: ({}, None))
    monkeypatch.setattr(omas_imas, "save_omas_imas", lambda *a, **kw: None)
    local_tempfile = SimpleNamespace(mkdtemp=partial(tempfile.mkdtemp, dir=tmp_path))
    monkeypatch.setattr(_local_io, "tempfile", local_tempfile)
    backend = MagicMock()
    monkeypatch.setitem(sys.modules, "imas", backend)
    entry = backend.DBEntry.return_value
    entry.__exit__.side_effect = OSError("backend exit failed")
    return handle, entry


@pytest.mark.parametrize("explicit", [True, False], ids=["close", "clean-context"])
def test_imas_handle_failed_exit_detaches_once_and_reopens(fake_imas_handle, explicit):
    handle, entry = fake_imas_handle
    handle.open()
    scratch = handle._temporary
    assert scratch.is_dir()

    def fail_exit(*args):
        assert handle._entry is handle._temporary is None
        assert scratch.is_dir()
        raise OSError("backend exit failed")

    entry.__exit__.side_effect = fail_exit
    with pytest.raises(OSError, match="backend exit failed"):
        if explicit:
            handle.close()
        else:
            with handle:
                pass
    assert not scratch.exists()
    handle.close()
    entry.__exit__.assert_called_once_with(None, None, None)

    entry.__exit__.side_effect = None
    with handle:
        reopened = handle._temporary
        assert reopened.is_dir() and reopened != scratch
    assert not reopened.exists()
    assert entry.__enter__.call_count == entry.__exit__.call_count == 2


@pytest.mark.parametrize("stage", ["open", "body"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_imas_handle_failed_exit_preserves_primary(fake_imas_handle, tmp_path, stage, error):
    handle, entry = fake_imas_handle
    primary = error("primary failure")

    def fail():
        assert handle._temporary.is_dir()
        raise primary

    if stage == "open":
        entry.__enter__.side_effect = fail
    with pytest.raises(error) as caught, handle:
        assert stage == "body"
        fail()
    assert caught.value is primary
    assert caught.traceback[-1].name == "fail"
    assert handle._entry is handle._temporary is None
    assert not list(tmp_path.glob("vaft-imas-handle-*"))
    handle.close()
    entry.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize("stage", ["open", "body"])
@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_imas_handle_propagates_cleanup_interrupt(
    fake_imas_handle, tmp_path, stage, interrupt
):
    handle, entry = fake_imas_handle
    entry.__exit__.side_effect = interrupt("cleanup interrupted")
    if stage == "open":
        entry.__enter__.side_effect = RuntimeError("open failed")
    with pytest.raises(interrupt, match="cleanup interrupted"), handle:
        raise RuntimeError("body failed")
    assert handle._entry is handle._temporary is None
    assert not list(tmp_path.glob("vaft-imas-handle-*"))
    entry.__exit__.assert_called_once_with(None, None, None)


def test_imas_handle_failed_exit_survives_removal_error(fake_imas_handle, monkeypatch):
    from unittest.mock import Mock

    handle, entry = fake_imas_handle
    handle.open()
    scratch = handle._temporary
    remove = Mock(side_effect=OSError("removal failed"))
    monkeypatch.setattr(_local_io, "remove_directory", remove)
    with pytest.raises(OSError, match="backend exit failed"):
        handle.close()
    handle.close()
    entry.__exit__.assert_called_once_with(None, None, None)
    remove.assert_called_once_with(scratch)


def test_imas_handle_reclaims_its_scratch_tree_when_open_fails(monkeypatch):
    """`__enter__` raising means `__exit__` never runs, so open() must clean up."""
    handle = _local_io.open_imas(
        vaft.data.sample_file(39915, "omas.json.gz"), imas_version="3.41.0"
    )

    def explode(*_args, **_kwargs):
        raise RuntimeError("the DD rejected an IDS")

    import vaft.imas.omas_imas as omas_imas

    monkeypatch.setattr(omas_imas, "save_omas_imas", explode)
    before = _scratch_count("vaft-imas-handle-")
    with pytest.raises(RuntimeError, match="the DD rejected an IDS"):
        handle.open()
    assert _scratch_count("vaft-imas-handle-") == before
