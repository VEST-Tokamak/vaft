"""Local IMAS saves must reject invalid selectors before touching either entry."""

from types import MappingProxyType
from unittest.mock import Mock

import imas
import numpy as np
import pytest
from omas import ODS

import vaft.imas

DD = "3.41.0"


def _equilibrium(ip):
    ids = imas.IDSFactory(DD).equilibrium()
    ids.ids_properties.homogeneous_time = 1
    ids.time = [0.1]
    ids.time_slice.resize(1)
    ids.time_slice[0].global_quantities.ip = ip
    return ids


@pytest.mark.parametrize("target_name", ["entry", "entry.nc"])
@pytest.mark.parametrize("kind", ["ods", "native", "handle"])
@pytest.mark.parametrize(
    "selector, error",
    [
        (0.9, TypeError),
        (False, TypeError),
        ("0", TypeError),
        (np.timedelta64(1, "ns"), TypeError),
        ({"equilibrium": 0.9}, TypeError),
        ({"*": -0.7}, TypeError),
        ({"equilibrium": 0, "summary": np.bool_(True)}, TypeError),
        (-1, ValueError),
        ({"*": np.int32(-1)}, ValueError),
    ],
)
def test_reject_before_dispatch(tmp_path, monkeypatch, target_name, kind, selector, error):
    if kind == "handle":
        data = Mock(spec=vaft.imas.IMASHandle)
        data.to_omas.side_effect = AssertionError("unexpected handle projection")
    elif kind == "native":
        data = _equilibrium(42.0)
    else:
        data = ODS()

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected staging or writer access")

    monkeypatch.setattr(imas, "DBEntry", unexpected)
    monkeypatch.setattr(vaft.imas.omas_imas, "save_omas_imas", unexpected)
    monkeypatch.setattr("vaft.compat.temporary_directory", unexpected)
    with pytest.raises(error, match="occurrence"):
        vaft.imas.save(data, tmp_path / target_name, occurrence=selector)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("target_name", ["entry", "entry.nc"])
def test_invalid_native_save_preserves_existing_entry(tmp_path, target_name):
    target = tmp_path / target_name
    vaft.imas.save(_equilibrium(77.0), target, imas_version=DD)

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    replacement = _equilibrium(42.0)
    for selector in ({"equilibrium": 0.9}, {"*": -0.7}, 0.9):
        with pytest.raises(TypeError, match="occurrence.*integer"):
            vaft.imas.save(replacement, target, imas_version=DD, occurrence=selector)
        assert snapshot() == before

    with vaft.imas.load(target, imas_version=DD) as saved:
        assert saved.get("equilibrium", 0).time_slice[0].global_quantities.ip == 77.0


@pytest.mark.parametrize("target_name", ["entry", "entry.nc"])
@pytest.mark.parametrize("selector", [None, 0, np.int64(2)])
def test_native_scalar_selector(tmp_path, monkeypatch, target_name, selector):
    resolve = Mock(wraps=vaft.imas._occurrence_for)
    monkeypatch.setattr(vaft.imas, "_occurrence_for", resolve)
    target = tmp_path / target_name
    vaft.imas.save(_equilibrium(42.0), target, imas_version=DD, occurrence=selector)
    forwarded, name = resolve.call_args.args
    assert name == "equilibrium"
    assert forwarded is None if selector is None else type(forwarded) is int
    assert forwarded == selector
    with vaft.imas.load(target, imas_version=DD) as saved:
        assert saved.get("equilibrium", selector).time_slice[0].global_quantities.ip == 42.0


@pytest.mark.parametrize(
    "selector",
    [2, np.uint32(3), MappingProxyType({"*": np.int64(1), "equilibrium": np.int32(2)})],
)
def test_ods_writer_receives_normalized_selector(tmp_path, monkeypatch, selector):
    writer = Mock()
    monkeypatch.setattr(vaft.imas.omas_imas, "save_omas_imas", writer)
    vaft.imas.save(ODS(), tmp_path / "entry", occurrence=selector)
    forwarded = writer.call_args.kwargs["occurrence"]
    assert forwarded == selector
    if isinstance(forwarded, dict):
        assert all(type(value) is int for value in forwarded.values())
    else:
        assert type(forwarded) is int
