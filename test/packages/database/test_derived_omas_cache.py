from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import vaft
from vaft.database import ods as database_ods


@pytest.fixture
def full_shot_reads(monkeypatch):
    derived = Mock(return_value={})
    stage = Mock(return_value={"files": ["master.h5", "equilibrium.h5", "magnetics.h5"]})
    loader = Mock(return_value={})
    monkeypatch.setattr(database_ods, "_load_derived_omas_cache", derived)
    monkeypatch.setattr(database_ods, "stage_imas_shot", stage)
    monkeypatch.setattr(database_ods, "load_omas_imas", loader)
    return derived, stage, loader


@pytest.mark.parametrize("kwargs", [{}, {"occurrence": {}}], ids=["omitted", "empty"])
def test_implicit_occurrence_uses_derived_cache(full_shot_reads, kwargs):
    derived, stage, loader = full_shot_reads
    result = database_ods.load_ods(1, source="public", **kwargs)

    assert result is derived.return_value
    derived.assert_called_once_with("public", 1, True)
    stage.assert_not_called()
    loader.assert_not_called()


@pytest.mark.parametrize("load", [database_ods.load_ods, vaft.database.load])
@pytest.mark.parametrize(
    "occurrence",
    [{"equilibrium": 0}, {"*": 2}, {"*": 2, "equilibrium": 0, "magnetics": 3}],
    ids=["explicit-zero", "wildcard", "per-ids-overrides"],
)
def test_explicit_occurrence_bypasses_derived_cache(full_shot_reads, load, occurrence):
    derived, stage, loader = full_shot_reads
    expected = occurrence.copy()
    result = load(1, source="public", occurrence=occurrence, imas_version="3.41.0")

    derived.assert_not_called()
    stage.assert_called_once()
    loader.assert_called_once()
    assert loader.call_args.kwargs["occurrence"] == expected
    assert result is loader.return_value


class _Dataset:
    def __init__(self, shape=None, dtype=np.uint8, value=None):
        self.value = np.zeros(shape, dtype=dtype) if value is None else np.asarray(value, dtype=dtype)

    def __getitem__(self, selection):
        return self.value[selection]

    def __setitem__(self, selection, value):
        self.value[selection] = value


class _Domain(dict):
    def __init__(self, modified="1", **kwargs):
        super().__init__(**kwargs)
        self.modified = modified
        self.attrs = {"HDF5_BACKEND_VERSION": "1.0"}

    def create_dataset(self, name, shape, dtype, **_kwargs):
        dataset = _Dataset(shape, dtype)
        self[name] = dataset
        return dataset

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None


class _H5PYD:
    def __init__(self):
        self.shot = {"master.h5": _Domain(), "equilibrium.h5": _Domain()}
        self.derived = {}

    def Folder(self, path, mode=None):
        assert path == "/public/1/"
        return list(self.shot)

    def File(self, uri, mode):
        name = uri.rsplit("/", 1)[-1]
        if name in self.shot:
            return self.shot[name]
        if mode == "w":
            domain = _Domain()
            self.derived[name] = domain
            return domain
        return self.derived[name]


def test_derived_omas_cache_is_revision_and_checksum_validated(monkeypatch):
    fake = _H5PYD()
    monkeypatch.setattr(database_ods, "h5pyd", fake)
    monkeypatch.setattr(database_ods, "_require_h5pyd", lambda: None)
    source = vaft.omas.load(Path("vaft/data/efit/g039915.00317"))

    uri = database_ods._publish_derived_omas_cache(source, "public", 1, "3.41.0")
    assert uri == "hdf5://public/1.omas.h5"
    restored = database_ods._load_derived_omas_cache("public", 1, consistency_check=False)
    assert restored is not None
    assert restored["equilibrium.time_slice.0.profiles_2d.0.psi"].shape == source[
        "equilibrium.time_slice.0.profiles_2d.0.psi"
    ].shape

    fake.shot["equilibrium.h5"].modified = "2"
    assert database_ods._load_derived_omas_cache("public", 1, consistency_check=False) is None
