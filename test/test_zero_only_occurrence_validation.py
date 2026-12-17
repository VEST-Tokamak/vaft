"""Zero-only selectors must be validated before HSDS or filesystem access."""

from types import MappingProxyType
from unittest.mock import Mock

import numpy as np
import pytest

from vaft.database import export, staging
from vaft.database.lazy_imas import HSDSIMASHandle

INVALID = [
    (False, TypeError),
    (True, TypeError),
    (np.bool_(False), TypeError),
    (0.0, TypeError),
    (np.float64(0), TypeError),
    ("0", TypeError),
    (np.array(0), TypeError),
    (np.array([0]), TypeError),
    (np.array([0, 0]), TypeError),
    (np.timedelta64(0, "ns"), TypeError),
    ({}, TypeError),
    ({"equilibrium": 0}, TypeError),
    (MappingProxyType({"*": 0}), TypeError),
    (-1, ValueError),
    (np.int32(-1), ValueError),
]
ZERO_OPTIONS = [{}, {"occurrence": 0}, {"occurrence": np.int64(0)}, {"occurrence": np.uint32(0)}]
POSITIVE = [1, np.int64(2), np.uint32(3)]


@pytest.mark.parametrize(
    "selector, error", [*INVALID, *((value, NotImplementedError) for value in POSITIVE)]
)
def test_get_rejects_before_discovery_cache_or_open(selector, error):
    hsds = Mock()
    hsds.Folder.return_value = ["equilibrium.h5", "magnetics.h5"]
    handle = HSDSIMASHandle(1, imas_version="3.41.0", h5pyd_module=hsds)
    handle._objects["equilibrium"] = object()

    for name in (None, "equilibrium", "magnetics"):
        with pytest.raises(error, match="non-negative" if error is ValueError else "occurrence"):
            handle.get(name, occurrence=selector)
    hsds.Folder.assert_not_called()
    hsds.File.assert_not_called()


@pytest.mark.parametrize("options", [*ZERO_OPTIONS, {"occurrence": None}])
def test_get_zero_returns_cached_object(options):
    hsds = Mock()
    hsds.Folder.return_value = ["equilibrium.h5"]
    handle = HSDSIMASHandle(1, imas_version="3.41.0", h5pyd_module=hsds)
    cached = handle._objects["equilibrium"] = object()

    assert handle.get(**options) is cached
    hsds.Folder.assert_called_once()
    hsds.File.assert_not_called()


@pytest.fixture
def stage(monkeypatch):
    def fake_stage(source, shot, entry, **kwargs):
        (entry / "master.h5").write_bytes(b"staged")

    stage = Mock(side_effect=fake_stage)
    monkeypatch.setattr(staging, "stage_imas_shot", stage)
    return stage


@pytest.mark.parametrize(
    "selector, error", [*INVALID, (None, TypeError), *((value, ValueError) for value in POSITIVE)]
)
def test_export_rejects_before_mkdir_staging_or_overwrite(tmp_path, stage, selector, error):
    missing = tmp_path / "new"
    target = tmp_path / "imas_1_hdf5"
    target.mkdir()
    original = target / "master.h5"
    original.write_bytes(b"original")

    for output in (missing, tmp_path):
        with pytest.raises(error, match="occurrence") as exc:
            export(1, backend="imas-hdf5", output=output, overwrite=True, occurrence=selector)
        if error is ValueError and selector > 0:
            assert str(exc.value) == (
                f"occurrence={selector!r} is not supported; export reads occurrence 0 "
                "('imas-hdf5' copies every stored occurrence as it is)"
            )
        elif error is ValueError:
            assert "non-negative" in str(exc.value)

    stage.assert_not_called()
    assert not missing.exists()
    assert original.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("options", ZERO_OPTIONS)
def test_export_zero_stages_and_writes(tmp_path, stage, options):
    written = export(1, backend="imas-hdf5", output=tmp_path, **options)
    stage.assert_called_once()
    assert (written["imas-hdf5"] / "master.h5").read_bytes() == b"staged"
