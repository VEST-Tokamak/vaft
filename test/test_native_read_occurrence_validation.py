"""Native reads must select one integer occurrence before touching the source."""

import sys
from types import MappingProxyType
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest

from vaft import database, imas
from vaft.database import _local
from vaft.imas.access import IDSEntry


def test_imas_validates_without_database_helpers_or_backend(monkeypatch):
    monkeypatch.delattr(database, "_occurrence_map")
    monkeypatch.delattr(_local, "_read_occurrence")
    monkeypatch.setitem(sys.modules, "imas", None)

    with pytest.raises(TypeError, match="occurrence.*integer"):
        IDSEntry({}, occurrence=0.0)
    with pytest.raises(TypeError, match="occurrence.*integer"):
        imas.save(object(), "unused", occurrence={"*": 0, "summary": False})


@pytest.fixture
def handle():
    # Skip file detection and observe both opening and reading independently.
    handle = _local.IMASHandle.__new__(_local.IMASHandle)
    handle.open = Mock()
    handle._entry = Mock()
    return handle


INVALID_SELECTORS = [
    (0.9, TypeError),
    (-0.7, TypeError),
    (0.0, TypeError),
    (np.float64(1), TypeError),
    (False, TypeError),
    (True, TypeError),
    (np.bool_(False), TypeError),
    ("0", TypeError),
    (np.timedelta64(1, "ns"), TypeError),
    (np.array(0), TypeError),
    ({}, TypeError),
    ({"equilibrium": 1}, TypeError),
    (MappingProxyType({"*": 0}), TypeError),
    (-1, ValueError),
    (np.int32(-1), ValueError),
]


@pytest.mark.parametrize("selector, error", INVALID_SELECTORS)
def test_invalid_selector_before_open_or_read(handle, selector, error):
    with pytest.raises(error, match="occurrence"):
        handle.get("equilibrium", selector)
    handle.open.assert_not_called()
    handle._entry.get.assert_not_called()


@pytest.mark.parametrize("selector, error", [*INVALID_SELECTORS, (None, TypeError)])
def test_invalid_selector_before_source_inspection(selector, error):
    source = Mock()
    ids = PropertyMock(return_value=("equilibrium",))
    type(source).ids = ids
    with pytest.raises(error, match="occurrence"):
        IDSEntry(source, occurrence=selector)
    ids.assert_not_called()
    source.get.assert_not_called()


VALID_SELECTORS = [
    ({}, 0),
    ({"occurrence": 2}, 2),
    ({"occurrence": np.int64(3)}, 3),
    ({"occurrence": np.uint32(4)}, 4),
]


@pytest.mark.parametrize("options, expected", [*VALID_SELECTORS, ({"occurrence": None}, 0)])
def test_handle_selection(handle, options, expected):
    assert handle.get("equilibrium", **options) is handle._entry.get.return_value
    handle._entry.get.assert_called_once_with("equilibrium", expected)
    assert type(handle._entry.get.call_args.args[1]) is int


@pytest.mark.parametrize("options, expected", VALID_SELECTORS)
def test_entry_selection_and_cache(options, expected):
    source = Mock(ids=("equilibrium",))
    entry = IDSEntry(source, **options)
    source.get.assert_not_called()
    for _ in range(2):
        assert entry.toplevel("equilibrium") is source.get.return_value
    source.get.assert_called_once_with("equilibrium", expected)
    assert type(source.get.call_args.args[1]) is int
