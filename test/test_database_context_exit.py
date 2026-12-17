"""Exception precedence on direct HSDS context exit, without remote I/O."""

from unittest.mock import Mock

import pytest

from vaft import database


@pytest.fixture(params=["omas", "imas"])
def adapter(request, monkeypatch):
    monkeypatch.setattr(database, "_infer_remote_imas_version", lambda *args: "3.41.0")
    handle = database.open(
        1, source="public", representation=request.param, paths="equilibrium"
    )
    close = Mock(side_effect=OSError("close failed"))
    monkeypatch.setattr(type(handle), "close", close)
    return handle, close


@pytest.mark.parametrize("error_type", [ValueError, KeyboardInterrupt, SystemExit])
def test_body_error_keeps_its_traceback_when_close_fails(adapter, error_type):
    handle, close = adapter
    body_error = error_type("body failed")
    with pytest.raises(error_type) as caught, handle as value:
        assert value is handle
        try:
            raise body_error
        except error_type:
            original_tb = body_error.__traceback__
            raise
    assert caught.value is body_error
    assert caught.value.__traceback__ is original_tb
    close.assert_called_once_with()


def test_close_error_propagates_inside_unrelated_except(adapter):
    handle, close = adapter
    try:
        raise ValueError("unrelated")
    except ValueError:
        with pytest.raises(OSError, match="close failed"), handle:
            pass
    close.assert_called_once_with()


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_new_interrupt_from_close_propagates_during_body_failure(adapter, interrupt):
    handle, close = adapter
    close.side_effect = interrupt("interrupted close")
    with pytest.raises(interrupt) as caught, handle:
        raise ValueError("body failed")
    assert caught.value is close.side_effect
    close.assert_called_once_with()
