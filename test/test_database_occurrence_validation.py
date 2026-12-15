"""Public occurrence selectors must be validated before any HSDS access."""

import sys
from types import MappingProxyType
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
