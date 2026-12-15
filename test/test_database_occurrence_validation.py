"""Public occurrence selectors must be validated before any HSDS access."""

import sys
from types import MappingProxyType
from unittest.mock import Mock

import numpy as np
import pytest

from vaft import database


@pytest.fixture
def remote(monkeypatch):
    remote = Mock()
    remote.version.return_value = "3.41.0"
    remote.discover.return_value = ["equilibrium"]
    monkeypatch.setattr(database, "_infer_remote_imas_version", remote.version)
    monkeypatch.setattr(database, "_discover_native_ids", remote.discover)
    monkeypatch.setattr(database, "_is_imas_ids", lambda data: False)
    for module in ("ods", "ids", "lazy_ods", "lazy_imas"):
        monkeypatch.setitem(sys.modules, f"vaft.database.{module}", getattr(remote, module))
    return remote


@pytest.mark.parametrize(
    "api, args, representation",
    [
        (database.load, (39915,), "omas"),
        (database.load, (39915,), "imas"),
        (database.open, (39915,), "omas"),
        (database.open, (39915,), "imas"),
        (database.save, (object(), 39915), "omas"),
    ],
)
@pytest.mark.parametrize("mapped", [False, True], ids=["scalar", "mapping"])
@pytest.mark.parametrize(
    "value",
    [
        -0.7, 0.9, 0.0, np.float64(1), True, np.bool_(False), "0", object(),
        np.array(0), np.timedelta64(1, "ns"),
    ],
)
def test_invalid_occurrence_before_io(remote, api, args, representation, mapped, value):
    occurrence = {"equilibrium": 0, "summary": value} if mapped else value
    with pytest.raises(TypeError, match="occurrence.*integer"):
        api(*args, representation=representation, occurrence=occurrence)
    assert remote.mock_calls == []


@pytest.mark.parametrize(
    "occurrence, message",
    [
        (-1, "occurrence must be non-negative"),
        (np.int64(-1), "occurrence must be non-negative"),
        ({"summary": np.int32(-2)}, "occurrence values must be non-negative"),
    ],
)
def test_negative_occurrence_before_io(remote, occurrence, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        database.load(39915, occurrence=occurrence)
    assert remote.mock_calls == []


def test_integer_selectors_reach_load_as_python_ints(remote):
    database.load(39915, paths="equilibrium.time", occurrence=np.int64(2))
    mapped = remote.ods.load_ods.call_args.kwargs["occurrence"]
    assert mapped == {"equilibrium": 2}
    assert type(mapped["equilibrium"]) is int

    database.load(39915, representation="imas", paths="summary", occurrence={"*": np.uint64(3)})
    mapped = remote.ids.load.call_args.kwargs["occurrence"]
    assert mapped == {"*": 3}
    assert type(mapped["*"]) is int


def test_omas_save_accepts_integer_mapping(remote):
    database.save(object(), 39915, occurrence=MappingProxyType({"summary": np.int32(4)}))
    mapped = remote.ods.save_ods.call_args.kwargs["occurrence"]
    assert mapped == {"summary": 4}
    assert type(mapped["summary"]) is int


@pytest.mark.parametrize("occurrence", [np.int64(0), {"*": 0}])
def test_omas_save_still_requires_named_ids(remote, occurrence):
    with pytest.raises(ValueError, match="occurrence must be a mapping keyed by IDS name"):
        database.save(object(), 39915, occurrence=occurrence)
    assert remote.mock_calls == []


@pytest.mark.parametrize("representation", ["omas", "imas"])
def test_lazy_open_still_requires_zero(remote, representation):
    with pytest.raises(ValueError, match="occurrence 0 only"):
        database.open(39915, representation=representation, occurrence=np.int64(1))
    assert remote.mock_calls == []
    database.open(39915, representation=representation, occurrence=np.int64(0))
    adapter = remote.lazy_ods.open_ods if representation == "omas" else remote.lazy_imas.open_imas
    adapter.assert_called_once()
