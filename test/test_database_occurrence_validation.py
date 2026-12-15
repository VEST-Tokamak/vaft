"""Public occurrence selectors must be validated before any HSDS access."""

import sys
from contextlib import nullcontext
from enum import Enum
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vaft import database
from vaft.database import plotting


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


class Root(str, Enum):
    EQ = "equilibrium"
    ALL = "*"


def test_non_string_key_cannot_replace_explicit_selector(remote):
    class Alias:
        def __str__(self):
            return "equilibrium"

    with pytest.raises(TypeError, match="occurrence.*string"):
        database.save(object(), 39915, occurrence={"equilibrium": 2, Alias(): 0})
    assert remote.mock_calls == []


def test_duplicate_string_contents_rejected_before_io(remote):
    class DistinctName(str):
        __hash__ = str.__hash__

        def __eq__(self, other):
            return self is other

    occurrence = {"equilibrium": 2, DistinctName("equilibrium"): 0}
    with pytest.raises(ValueError, match="duplicate occurrence.*equilibrium"):
        database.load(39915, representation="imas", occurrence=occurrence)
    assert remote.mock_calls == []


def test_load_preserves_selector_contents_as_plain_strings(remote):
    class DisplayName(str):
        def __str__(self):
            return "equilibrium"

    occurrence = {Root.ALL: 3, Root.EQ: 0, np.str_("summary"): 2, DisplayName("custom"): 1}
    database.load(39915, representation="imas", paths="equilibrium", occurrence=occurrence)
    mapped = remote.ids.load.call_args.kwargs["occurrence"]
    assert mapped == {"*": 3, "equilibrium": 0, "summary": 2, "custom": 1}
    assert all(type(key) is str for key in mapped)


@pytest.mark.parametrize(
    "occurrence, expected",
    [({Root.EQ: 2}, 2), ({Root.ALL: 3}, 3), ({Root.ALL: 3, Root.EQ: 0}, 0)],
)
def test_local_imas_save_selects_enum_occurrence(monkeypatch, tmp_path, occurrence, expected):
    imas = pytest.importorskip("imas")
    pytest.importorskip("omas")
    from vaft import imas as local_imas

    data = Mock(spec=imas.ids_toplevel.IDSToplevel)
    data.metadata = SimpleNamespace(name="equilibrium")
    entry = Mock()
    monkeypatch.setattr(imas, "DBEntry", Mock(return_value=nullcontext(entry)))
    local_imas.save(data, tmp_path / "entry", occurrence=occurrence)
    entry.put.assert_called_once_with(data, expected)


def test_integer_selectors_reach_load_as_python_ints(remote):
    database.load(39915, paths="equilibrium.time", occurrence=np.int64(2))
    mapped = remote.ods.load_ods.call_args.kwargs["occurrence"]
    assert mapped == {"equilibrium": 2}
    assert type(mapped["equilibrium"]) is int

    database.load(39915, representation="imas", paths="summary", occurrence={"*": np.uint64(3)})
    mapped = remote.ids.load.call_args.kwargs["occurrence"]
    assert mapped == {"*": 3}
    assert type(mapped["*"]) is int


def test_native_facade_accepts_none(remote):
    database.load(39915, representation="imas", paths="summary", occurrence=None)
    assert remote.ids.load.call_args.kwargs["occurrence"] == {}


@pytest.fixture
def native_io(monkeypatch):
    imas = pytest.importorskip("imas")
    pytest.importorskip("h5pyd")
    pytest.importorskip("omas")
    from vaft.database import ids

    io = Mock()
    io.resolve.return_value = "main"
    io.stage.return_value = {"files": [], "cache_hits": {}}
    io.entry.get.side_effect = lambda name, occurrence: occurrence
    io.backend.return_value = nullcontext(io.entry)
    monkeypatch.setattr(ids, "resolve_source", io.resolve)
    monkeypatch.setattr(ids, "temporary_directory", io.tempdir)
    monkeypatch.setattr(ids, "stage_imas_shot", io.stage)
    monkeypatch.setattr(imas, "DBEntry", io.backend, raising=False)
    return ids.load, io


@pytest.mark.parametrize("names", ["equilibrium", ["equilibrium", "summary"]])
@pytest.mark.parametrize(
    "occurrence, error, message",
    [
        *((value, TypeError, "occurrence.*integer") for value in (
            None, False, np.bool_(True), "1", -0.7, 0.0, np.float64(1),
            MappingProxyType({"equilibrium": 1}),
            {"equilibrium": False}, {"*": "1"}, {"unused": 0.9},
            {"equilibrium": 1, "summary": 2, "*": None},
        )),
        (-1, ValueError, "occurrence must be non-negative"),
        ({"unused": np.int64(-1)}, ValueError, "occurrence values must be non-negative"),
    ],
)
def test_direct_native_occurrence_before_io(native_io, tmp_path, names, occurrence, error, message):
    load, io = native_io
    local_dir = tmp_path / "staging"
    for directory in (None, str(local_dir)):
        with pytest.raises(error, match=message):
            load(39915, names, occurrence=occurrence, local_dir=directory)
    assert not local_dir.exists()
    assert io.mock_calls == []


@pytest.mark.parametrize("names", ["equilibrium", ["equilibrium", "summary"]])
@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, [0, 0]),
        ({"occurrence": 2}, [2, 2]),
        ({"occurrence": np.int64(3)}, [3, 3]),
        ({"occurrence": {"equilibrium": np.uint32(4)}}, [4, 0]),
        ({"occurrence": {"*": np.int32(5), "equilibrium": 0}}, [0, 5]),
    ],
)
def test_direct_native_occurrence_selection(native_io, tmp_path, names, options, expected):
    load, io = native_io
    result = load(39915, names, local_dir=str(tmp_path), **options)
    requested = [names] if isinstance(names, str) else names
    assert io.stage.call_args.kwargs["requested_ids"] == requested
    assert result == (expected[0] if isinstance(names, str) else dict(zip(names, expected)))
    assert all(type(call.args[1]) is int for call in io.entry.get.call_args_list)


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


@pytest.fixture
def plot_io(monkeypatch):
    io = Mock()
    io.stored_ids.return_value = ("dataset_description", "magnetics")
    monkeypatch.setattr(plotting, "stored_ids", io.stored_ids)
    monkeypatch.setattr(database, "open", io.open)
    monkeypatch.setattr(database, "load", io.load)
    return io


@pytest.mark.parametrize("adapter", ["plot_plasma_current_time", "extract_plasma_current_time"])
@pytest.mark.parametrize(
    "occurrence, error, message",
    [
        *((value, TypeError, "occurrence.*integer") for value in (-0.7, 0.9, False, "0")),
        ({"magnetics": 1, "summary": False}, TypeError, "occurrence.*integer"),
        ({"summary": -1}, ValueError, "occurrence values must be non-negative"),
        (np.int64(1), ValueError, "occurrence is available with lazy=False only"),
        (MappingProxyType({"magnetics": 1}), ValueError, "occurrence is available with lazy=False only"),
    ],
)
def test_lazy_plot_occurrence_before_io(plot_io, adapter, occurrence, error, message):
    with pytest.raises(error, match=message):
        getattr(database, adapter)(39915, occurrence=occurrence)
    assert plot_io.mock_calls == []


@pytest.mark.parametrize(
    "adapter, options",
    [
        ("plot_plasma_current_time", {"lazy": False}),
        ("extract_plasma_current_time", {"lazy": False}),
        ("plot_plasma_current_time", {"interactive": True}),
        ("plot_plasma_current_time", {"animation": True}),
        ("plot_equilibrium_interactive", {}),
        ("plot_diagnostics_time_interactive", {}),
        ("compose", {"composition": {"shape": (1, 1), "cells": [{"plot": "plasma_current_time"}]}}),
    ],
)
def test_eager_plot_occurrence_before_io(plot_io, adapter, options):
    with pytest.raises(TypeError, match="occurrence.*integer"):
        getattr(plotting, adapter)(shot=39915, occurrence={"summary": 0.9}, **options)
    assert plot_io.mock_calls == []


@pytest.mark.parametrize("occurrence", [None, {}, np.int64(0), MappingProxyType({"magnetics": np.uint32(0)})])
def test_lazy_plot_accepts_zero_occurrences(plot_io, monkeypatch, occurrence):
    monkeypatch.setattr("vaft.omas.plotting.render", Mock())
    database.plot_plasma_current_time(39915, occurrence=occurrence)
    plot_io.open.assert_called_once()
    plot_io.load.assert_not_called()


def test_eager_plot_forwards_occurrence(plot_io, monkeypatch):
    monkeypatch.setattr("vaft.omas.plotting.render", Mock())
    occurrence = MappingProxyType({"magnetics": np.int64(2)})
    database.plot_plasma_current_time(39915, lazy=False, occurrence=occurrence)
    assert plot_io.load.call_args.kwargs["occurrence"] is occurrence
    plot_io.open.assert_not_called()
