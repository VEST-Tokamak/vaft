"""Direct ODS selectors must be checked before dispatch or I/O."""

from types import MappingProxyType
from unittest.mock import MagicMock

import numpy as np
import pytest

from vaft.database import ods


@pytest.fixture
def io(monkeypatch):
    fake = MagicMock()
    fake.resolve_source.return_value = "main"
    fake._load_derived_omas_cache.return_value = None
    fake.stage_imas_shot.return_value = {"files": ["equilibrium.h5"]}
    fake.load_omas_imas.side_effect = lambda **kwargs: {}
    for name in (
        "resolve_source",
        "Path",
        "temporary_directory",
        "_load_derived_omas_cache",
        "stage_imas_shot",
        "external_h5_links",
        "load_omas_imas",
        "save_omas_imas",
        "is_connect",
        "require_source_exists",
        "_publish_staged_shot",
    ):
        monkeypatch.setattr(ods, name, getattr(fake, name))
    return fake


@pytest.mark.parametrize(
    "occurrence, error, message",
    [
        ({"*": -1}, ValueError, "occurrence values must be non-negative"),
        ({"equilibrium": 0, "unused": np.int64(-2)}, ValueError, "non-negative"),
        ({"equilibrium": False}, TypeError, "occurrence.*integer"),
        ({"*": "1"}, TypeError, "occurrence.*integer"),
        ({"equilibrium": 1, "unused": np.bool_(False)}, TypeError, "occurrence.*integer"),
        (MappingProxyType({"unused": 0.5}), TypeError, "occurrence.*integer"),
        ({"unused": None}, TypeError, "occurrence.*integer"),
        (False, TypeError, "occurrence.*integer"),
        ("0", TypeError, "occurrence.*integer"),
        (0.0, TypeError, "occurrence.*integer"),
        (-1, ValueError, "occurrence must be non-negative"),
        (1, TypeError, "occurrence.*mapping"),
    ],
)
def test_invalid_occurrence_before_io(io, monkeypatch, occurrence, error, message):
    with pytest.raises(error, match=message):
        ods.load_ods(39915, occurrence=occurrence, local_dir="staging")
    with pytest.raises(error, match=message):
        ods.load_ods(39915, occurrence=occurrence, path="local", paths=["equilibrium"])
    for env in ("local", "server"):
        with pytest.raises(error, match=message):
            ods.save_ods({}, 39915, env=env, path="output", occurrence=occurrence)

    monkeypatch.setattr(ods, "_load_one_shot", io.dispatch)
    for shots in ([], [39915, 39916]):
        with pytest.raises(error, match=message):
            ods.load_ods(shots, occurrence=occurrence)
    assert io.mock_calls == []


@pytest.mark.parametrize("value", [0, np.int64(2)])
def test_write_rejects_wildcard_before_io(io, value):
    with pytest.raises(ValueError, match="occurrence.*keyed by IDS name"):
        ods.save_ods({}, 39915, occurrence={"*": value})
    assert io.mock_calls == []


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, {}),
        ({"occurrence": None}, {}),
        ({"occurrence": {}}, {}),
        ({"occurrence": MappingProxyType({"equilibrium": np.uint32(3)})}, {"equilibrium": 3}),
    ],
)
def test_selectors_reach_converters(io, options, expected):
    ods.load_ods(39915, path="local", **options)
    ods.save_ods({}, 39915, env="local", path="output", **options)
    for converter in (io.load_omas_imas, io.save_omas_imas):
        converter.assert_called_once()
        mapped = converter.call_args.kwargs["occurrence"]
        assert mapped == expected
        assert all(type(value) is int for value in mapped.values())


@pytest.mark.parametrize("zero", [0, np.int32(0)])
@pytest.mark.parametrize("shots", [39915, [39915, 39916]])
def test_scalar_zero_is_explicit_at_read_dispatch(io, monkeypatch, shots, zero):
    monkeypatch.setattr(ods, "_load_one_shot", io.dispatch)
    ods.load_ods(shots, occurrence=zero)
    expected_shots = shots if isinstance(shots, list) else [shots]
    assert [call.args[0] for call in io.dispatch.call_args_list] == expected_shots
    for call in io.dispatch.call_args_list:
        mapped = call.kwargs["occurrence"]
        assert mapped == {"*": 0}
        assert type(mapped["*"]) is int


@pytest.mark.parametrize("zero", [0, np.int32(0)])
def test_scalar_zero_reaches_only_read_converter_as_wildcard(io, zero):
    ods.load_ods(39915, path="local", occurrence=zero)
    ods.save_ods({}, 39915, env="local", path="output", occurrence=zero)
    io.load_omas_imas.assert_called_once()
    io.save_omas_imas.assert_called_once()
    assert io.load_omas_imas.call_args.kwargs["occurrence"] == {"*": 0}
    assert io.save_omas_imas.call_args.kwargs["occurrence"] == {}


def test_list_read_preserves_wildcard_and_named_override(io):
    occurrence = {"*": np.int64(2), "equilibrium": np.int32(0)}
    ods.load_ods([39915, 39916], occurrence=occurrence, local_dir="staging")
    assert io.load_omas_imas.call_count == 2
    for call in io.load_omas_imas.call_args_list:
        mapped = call.kwargs["occurrence"]
        assert mapped == {"*": 2, "equilibrium": 0}
        assert all(type(value) is int for value in mapped.values())
    assert isinstance(occurrence["*"], np.int64)
