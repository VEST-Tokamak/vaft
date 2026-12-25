"""Exception handling for lazy database plots and extraction over fake HSDS."""

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_lazy_ods import FakeDataset, FakeFile, FakeGroup, FakeH5pyd

from vaft import database
from vaft.database import lazy_ods


@pytest.fixture(params=["plot", "extract"])
def adapter(request):
    if request.param == "plot":
        # Keep the figure out of pyplot's registry even if cleanup raises.
        return lambda shots: database.plot_plasma_current_time(shots, ax=Figure().subplots())
    return database.extract_plasma_current_time


def _shots(monkeypatch, *, setup_error=None, read_error=None, close_errors=None):
    """Use real lazy ODS objects and record every close, including failed ones."""
    closed = []
    close_ods = lazy_ods.HSDSODS.close

    def close(ods):
        shot = ods.store.shot
        closed.append(shot)
        close_ods(ods)
        if close_errors and shot in close_errors:
            raise close_errors[shot]

    def infer_version(source, shot, ids, requested):
        # This probe normally uses a separate h5pyd reference in database.utils.
        if shot == 3 and setup_error is not None:
            raise setup_error

    class SecondCurrent(FakeDataset):
        def __getitem__(self, selection):
            if read_error is not None:
                raise read_error
            return super().__getitem__(selection)

    files = {}
    for shot in (1, 2, 3):
        current = SecondCurrent if shot == 2 else FakeDataset
        group = FakeGroup({
            "time": FakeDataset([0.1, 0.2]),
            "ip[]&AOS_SHAPE": FakeDataset([1]),
            "ip[]&data": current([[1e5, 2e5]]),
            "ip[]&data_SHAPE": FakeDataset([[2]]),
            "ip[]&time": FakeDataset([[0.1, 0.2]]),
            "ip[]&time_SHAPE": FakeDataset([[2]]),
        })
        files[f"hdf5://main/{shot}/magnetics.h5"] = FakeFile("magnetics", group)
    monkeypatch.setattr(lazy_ods, "h5pyd", FakeH5pyd(files))
    monkeypatch.setattr(database, "_infer_remote_imas_version", infer_version)
    monkeypatch.setattr(lazy_ods.HSDSODS, "close", close)
    return closed


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("stage", ["setup", "read"])
def test_close_errors_preserve_primary(monkeypatch, adapter, stage, error_type):
    primary = error_type(stage)
    closed = _shots(
        monkeypatch,
        setup_error=primary if stage == "setup" else None,
        read_error=primary if stage == "read" else None,
        close_errors={1: OSError("first"), 2: OSError("second")},
    )
    with pytest.raises(error_type) as caught:
        adapter([1, 2, 3] if stage == "setup" else [1, 2])
    assert caught.value is primary
    assert caught.traceback[-1].name == ("infer_version" if stage == "setup" else "__getitem__")
    assert closed == [2, 1]


def test_close_failure_escapes_inside_unrelated_handler(monkeypatch, adapter):
    failure = OSError("close")
    closed = _shots(monkeypatch, close_errors={2: failure})
    try:
        raise LookupError("unrelated")
    except LookupError:
        with pytest.raises(OSError) as caught:
            adapter([1, 2])
    assert caught.value is failure
    assert closed == [2, 1]


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("read_fails", [False, True])
def test_new_interrupt_during_close_escapes(monkeypatch, adapter, error_type, read_fails):
    interrupt = error_type()
    closed = _shots(
        monkeypatch,
        read_error=ValueError() if read_fails else None,
        close_errors={2: interrupt, 1: OSError()},
    )
    with pytest.raises(error_type) as caught:
        adapter([1, 2])
    assert caught.value is interrupt
    assert closed == [2, 1]


def test_success_closes_in_reverse_order(monkeypatch, adapter):
    closed = _shots(monkeypatch)
    result = adapter([1, 2])
    assert closed == [2, 1]
    values = result[1].lines[1].get_ydata() if isinstance(result, tuple) else result.series[1].y
    np.testing.assert_allclose(values, [100, 200])
