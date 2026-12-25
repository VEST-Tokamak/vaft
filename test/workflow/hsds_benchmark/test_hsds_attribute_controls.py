"""Offline checks for the paired v1 attribute controls (#1271)."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from workflow.hsds_benchmark import check_attributes as controls


@pytest.fixture
def pair(tmp_path):
    paths = tmp_path / "full.h5", tmp_path / "empty.h5"
    controls.create_controls(*paths)
    return paths


def test_v1_schema_and_read_only_handles(pair):
    with h5py.File(pair[0], "r") as full, h5py.File(pair[1], "r") as empty:
        controls.check_controls(full, empty)
        assert full.attrs.get_id("HDF5_BACKEND_VERSION").dtype == np.dtype("S3")
        assert full.attrs["HDF5_BACKEND_VERSION"] == b"1.0"
        for index, path in enumerate(("/", "/control_v1", "/control_v1/data"), 1):
            assert full[path].attrs["index"].dtype == np.dtype("int32")
            assert full[path].attrs["index"] == index
            assert not empty[path].attrs
        for handle in (full, empty):
            np.testing.assert_array_equal(handle["/control_v1/data"][:], [1, 2])
        assert full["/control_v1"].attrs["vector"].dtype == np.dtype("float32")
        np.testing.assert_array_equal(full["/control_v1"].attrs["vector"], [0.25, -1.5])
        np.testing.assert_array_equal(
            full["/control_v1/data"].attrs["vector"], [2.5, 0.5]
        )


@pytest.mark.parametrize(
    "path,key,replacement,reason",
    [
        ("/", "HDF5_BACKEND_VERSION", None, "missing attribute"),
        ("/", "HDF5_BACKEND_VERSION", "1.0", "dtype"),
        ("/control_v1", "index", np.int64(2), "dtype"),
        ("/control_v1", "vector", np.array([0.25, 1.5], "f4"), "value"),
        ("/control_v1/data", "vector", np.array([[2.5, 0.5]], "f4"), "shape"),
        ("/control_v1/data", "index", np.array([3], "i4"), "shape"),
    ],
)
def test_partial_loss_or_changed_attribute(pair, path, key, replacement, reason):
    with h5py.File(pair[0], "r+") as handle:
        del handle[path].attrs[key]
        if replacement is not None:
            handle[path].attrs[key] = replacement
    with pytest.raises(ValueError) as failure:
        controls.check_files(*pair)
    message = str(failure.value)
    assert f"populated {path} " in message and key in message and reason in message


@pytest.mark.parametrize(
    "key,stored",
    [
        ("HDF5_BACKEND_VERSION", np.dtype("S12")),
        ("index", np.dtype(np.int32).newbyteorder("S")),
    ],
)
def test_local_scalar_read_hides_stored_dtype(pair, key, stored):
    target = controls.EXPECTED["/"][key]
    with h5py.File(pair[0], "r+") as handle:
        handle.attrs.create(key, target, dtype=stored)
        observed = np.asarray(handle.attrs[key])
        assert observed.dtype == target.dtype
        np.testing.assert_array_equal(observed, target)
    with pytest.raises(ValueError, match=f"populated / attribute {key} stored dtype"):
        controls.check_files(*pair)


@pytest.mark.parametrize("case", [0, 1])
@pytest.mark.parametrize("path", ["/", "/control_v1", "/control_v1/data"])
def test_unexpected_keys(pair, case, path):
    with h5py.File(pair[case], "r+") as handle:
        handle[path].attrs["stray"] = 1
    with pytest.raises(ValueError, match=f"{path} unexpected attribute stray"):
        controls.check_files(*pair)


@pytest.mark.parametrize("case", [0, 1])
@pytest.mark.parametrize("path", ["/control_v1", "/control_v1/data"])
@pytest.mark.parametrize("replace", [False, True])
def test_missing_or_wrong_object(pair, case, path, replace):
    with h5py.File(pair[case], "r+") as handle:
        del handle[path]
        if replace:
            if path == "/control_v1":
                handle.create_dataset(path, data=1)
            else:
                handle.create_group(path)
    with pytest.raises(ValueError, match=f"{path} cannot inspect"):
        controls.check_files(*pair)


@pytest.mark.parametrize("shape,dtype", [((1, 2), "i2"), ((2,), "i4")])
def test_wrong_empty_dataset(pair, shape, dtype):
    with h5py.File(pair[1], "r+") as handle:
        del handle["control_v1/data"]
        handle.create_dataset("control_v1/data", shape=shape, dtype=dtype)
    with pytest.raises(ValueError, match="empty /control_v1/data .*wrong dataset"):
        controls.check_files(*pair)


def test_empty_control_rejects_external_link(pair):
    with h5py.File(pair[1], "r+") as handle:
        del handle["control_v1"]
        handle["control_v1"] = h5py.ExternalLink("other.h5", "/control_v1")
    with pytest.raises(ValueError, match="non-hard link"):
        controls.check_files(*pair)


class Group(dict):
    """Minimal group interface without any h5py inheritance."""


def fake_handle():
    root = Group()
    root.attrs = {}
    group = root["control_v1"] = Group()
    group.attrs = {}
    group["data"] = SimpleNamespace(attrs={}, shape=(2,), dtype=np.dtype("int16"))
    return root


def test_all_empty_client_and_both_cases_checked():
    empty = fake_handle()
    with pytest.raises(ValueError) as failure:
        controls.check_controls(fake_handle(), empty)
    for path in ("/", "/control_v1", "/control_v1/data"):
        assert f"populated {path} missing attribute index" in str(failure.value)
    empty.attrs["stray"] = 1
    with pytest.raises(ValueError, match="empty / unexpected attribute stray"):
        controls.check_controls(fake_handle(), empty)


def test_unreadable_values_and_key_listing(pair):
    class BrokenRead(dict):
        def __getitem__(self, key):
            raise KeyError(key)

    class BrokenKeys(dict):
        def keys(self):
            raise OSError("cannot list attributes")

    full, empty = fake_handle(), fake_handle()
    with h5py.File(pair[0], "r") as source:
        full.attrs = dict(source.attrs)
        full["control_v1"].attrs = dict(source["control_v1"].attrs)
        data = full["control_v1"]["data"]
        data.attrs = dict(source["control_v1/data"].attrs)
    controls.check_controls(full, empty)
    data.attrs = BrokenRead(data.attrs)
    empty.attrs = BrokenKeys()
    with pytest.raises(ValueError) as failure:
        controls.check_controls(full, empty)
    assert "populated /control_v1/data cannot inspect" in str(failure.value)
    assert "attribute index unreadable" in str(failure.value)
    assert "empty / cannot inspect" in str(failure.value)


def test_create_is_exclusive_and_local(tmp_path):
    first, second = tmp_path / "first.h5", tmp_path / "second.h5"
    second.write_bytes(b"preserve me")
    with pytest.raises(FileExistsError):
        controls.create_controls(first, second)
    assert second.read_bytes() == b"preserve me"
    with pytest.raises(ValueError, match="distinct"):
        controls.create_controls(first, first)
    for action in (controls.create_controls, controls.check_files):
        for path in ("hdf5://example/domain", "https://example/file", "//server/share"):
            with pytest.raises(ValueError, match="local"):
                action(first, path)
    assert not first.exists()


def test_cli(tmp_path, capsys):
    paths = [str(tmp_path / name) for name in ("full.h5", "empty.h5")]
    assert controls.main(["create", *paths]) == 0
    assert controls.main(["check", *paths]) == 0
    assert controls.main(["create", *paths]) != 0
    assert "overwrite" in capsys.readouterr().err
    assert controls.main(["check", paths[1], paths[1]]) != 0
    assert "missing attribute HDF5_BACKEND_VERSION" in capsys.readouterr().err
