"""VAFT #2685 WP2: read back requested axis targets without solving.

    VAFT_RUN_TOKAMAKER_AXIS_TARGETS=1 python -m pytest -rx test/packages/code/tokamaker/test_tokamaker_axis_targets_integration.py

OFT v26.9 and source 9951971d copy the scalar in set_targets but read
its .value in the axis property. Only the 26.9 release was run here.
Use --runxfail to surface the original getter tracebacks.
"""

from __future__ import annotations

import os
import traceback
from importlib.util import find_spec

import numpy as np
import pytest

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("VAFT_RUN_TOKAMAKER_AXIS_TARGETS") != "1",
        reason="set VAFT_RUN_TOKAMAKER_AXIS_TARGETS=1 to exercise the real OFT binding",
    ),
    pytest.mark.parametrize("axis,coordinate", [("R0", 1.5), ("Z0", -0.125)]),
    pytest.mark.parametrize("scalar", [float, np.float64]),
]


@pytest.fixture
def solver(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if find_spec("OpenFUSIONToolkit") is None and not os.environ.get("OFT_ROOTPATH"):
        pytest.skip("OpenFUSIONToolkit is not installed")

    from vaft.code.tokamaker import _oft

    oft = _oft.import_oft()
    model = oft.TokaMaker(_oft.get_oft_env(nthreads=1))
    # The native setter needs an equilibrium object. Four triangles suffice.
    points = np.array([[1, -0.5], [2, -0.5], [2, 0.5], [1, 0.5], [1.5, 0]])
    cells = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
    try:
        model.settings.free_boundary = False
        _oft.setup_model(model, points, cells, None)
        yield model
    finally:
        model.reset()


def test_axis_target_reset(solver, axis, coordinate, scalar):
    assert solver.get_targets() == {}
    for reset in ({axis: None}, {}):
        solver.set_targets(**{axis: scalar(coordinate)})
        solver.set_targets(**reset)
        assert solver.get_targets() == {}


class _OFT269AxisGetterError(Exception):
    """OFT 26.9 tried to read .value from the requested axis scalar."""


def test_axis_target_round_trip(solver, axis, coordinate, scalar, request):
    import OpenFUSIONToolkit as oft

    value = scalar(coordinate)
    solver.set_targets(**{axis: value})
    expect_getter_error = (
        getattr(oft, "__version__", None) == "26.9" and not request.config.getoption("runxfail")
    )
    if expect_getter_error:
        request.node.add_marker(
            pytest.mark.xfail(
                reason=f"OFT 26.9 {axis}_target reads .value from a scalar",
                raises=_OFT269AxisGetterError,
                strict=True,
            )
        )

    try:
        targets = solver.get_targets()
    except AttributeError as exc:
        frames = traceback.extract_tb(exc.__traceback__)
        if (
            expect_getter_error
            and [frame.name for frame in frames[-2:]] == ["get_targets", f"{axis}_target"]
            and exc.name == "value"
            and type(exc.obj) is scalar
            and exc.obj == value
        ):
            raise _OFT269AxisGetterError(f"{axis}_target: {exc}") from exc
        raise

    assert targets[axis] == value
    if axis == "R0":
        assert "Z0" not in targets and "V0" not in targets
    else:
        assert "R0" not in targets
        if "V0" in targets:  # Deprecated alias in OFT 26.9.
            assert targets["V0"] == value
