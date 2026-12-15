"""Free-boundary scan commands are validated during materialization."""

import json

import numpy as np
import pytest
from test_tokamaker_inputs import _build_ods
from tokamaker_fakes import make_fake_oft, make_inputs

from vaft.code.tokamaker import TokaMakerConfig
from vaft.code.tokamaker import free_boundary as fb

_TEMPORAL_VALUES = (
    np.datetime64(5, "ns"), np.timedelta64(5, "ns"),
    np.array(5, dtype="datetime64[ns]"), np.array(5, dtype="timedelta64[ns]"),
)


@pytest.fixture
def build_scan(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)

    def build(controls, mode="product", **overrides):
        inputs = make_inputs(tmp_path, **overrides)
        monkeypatch.setattr(fb, "prepare_tokamaker_inputs", lambda ods, config: inputs)
        return fb.scan(
            None, controls=controls, mode=mode, config=TokaMakerConfig(),
            workdir=tmp_path / "scan",
        )

    yield build
    assert not calls
    assert not list(tmp_path.rglob("*manifest.json"))


@pytest.mark.parametrize("mode", ["product", "zip"])
def test_duplicate_normalized_axes(build_scan, mode):
    with pytest.raises(ValueError, match="Duplicate.*PF2"):
        build_scan({"PF2": {"scale": [1, 2]}, "pf2": {"offset_A": [0, 1]}}, mode)


@pytest.mark.parametrize("values", [
    "12", b"12", bytearray(b"12"), memoryview(b"12"), {"12": 3}, 42, np.array(42),
])
def test_invalid_control_container(build_scan, values):
    with pytest.raises(ValueError, match="PF2"):
        build_scan({"pf2": {"absolute_A": values}})


@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False), np.array(True)])
def test_boolean_control(build_scan, value):
    with pytest.raises(ValueError, match="PF2.*boolean"):
        build_scan({"pf2": {"scale": [1, value]}})


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("value", [
    3 + 4j, np.complex128(3 + 4j), np.complex64(3), np.array(3 + 4j),
    np.ma.masked, np.ma.array(3, mask=True), np.array([3]), *_TEMPORAL_VALUES,
])
def test_reject_lossy_control_before_float(build_scan, value):
    with pytest.raises(ValueError, match="PF2"):
        build_scan({"pf2": {"absolute_A": [value]}})


def test_generator_and_vector_controls(build_scan):
    scan = build_scan({
        "PF1": {"absolute_A": (v for v in ("12", np.array(-2.5)))},
        "PF2": {"absolute_A": np.array([3, 4])},
    }, mode="zip")
    assert [case.commanded for case in scan.cases] == [
        {"PF1": 12.0, "PF2": 3.0}, {"PF1": -2.5, "PF2": 4.0},
    ]


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, "1e999", 10**400, None, "bad"])
def test_invalid_control_value(build_scan, value):
    with pytest.raises(ValueError, match="PF2.*finite"):
        build_scan({"PF2": {"absolute_A": [value]}})


@pytest.mark.parametrize("control", ["scale", "offset_A"])
def test_later_command_overflows_with_finite_inputs(build_scan, control):
    with pytest.raises(ValueError, match="Commanded current.*PF2.*finite"):
        build_scan({"PF2": {control: [0, 1e308]}}, coil_currents={"PF2": 1e308})


@pytest.mark.parametrize("baseline", [np.nan, np.inf, -np.inf])
def test_nonfinite_uncontrolled_current(build_scan, baseline):
    with pytest.raises(ValueError, match="Commanded current.*PF1.*finite"):
        build_scan({"PF2": {"absolute_A": [0]}}, coil_currents={"PF1": baseline, "PF2": 2.0})


@pytest.mark.parametrize(("mode", "expected"), [
    ("product", [(0, -2.5), (0, 3), (320, -2.5), (320, 3)]),
    ("zip", [(0, -2.5), (320, 3)]),
])
def test_finite_controls_and_absolute_replacement(build_scan, mode, expected):
    scan = build_scan(
        {"pf2": {"absolute_A": ["-2.5", np.int64(3)]}, "pf1": {"scale": [0, np.float32(-0.5)]}},
        mode, coil_currents={"PF1": -640.0, "PF2": np.nan},
    )
    assert [case.commanded for case in scan.cases] == [
        {"PF1": pf1, "PF2": pf2} for pf1, pf2 in expected
    ]


def _explicit_scan(tmp_path, config):
    return fb.scan(
        _build_ods(), config=config, workdir=tmp_path / "scan",
        controls={"pf2": {"absolute_A": [np.int64(3), "-2.5"]}},
    )


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("value", [
    True, np.bool_(True), np.array(False), 3 + 4j, np.complex128(3 + 4j),
    np.array(3 + 0j), np.ma.masked, np.ma.array(3, mask=True), np.array([3]),
    None, "bad", 10**400, *_TEMPORAL_VALUES,
])
def test_invalid_explicit_baseline_before_preparation(tmp_path, value):
    config = TokaMakerConfig(time=0.32, coil_currents={"pf1": value, "PF2": 2.0})
    with pytest.raises(ValueError, match="PF1"):
        _explicit_scan(tmp_path, config)
    assert not (tmp_path / "scan").exists()


@pytest.mark.parametrize(("currents", "message"), [
    ({"PF1": 1, "pf1": 2, "PF2": 3}, "Duplicate.*PF1"),
    ([("PF1", 1)], "coil_currents.*mapping"),
])
def test_invalid_explicit_mapping(tmp_path, currents, message):
    config = TokaMakerConfig(time=0.32, coil_currents=currents)
    with pytest.raises(ValueError, match=message):
        _explicit_scan(tmp_path, config)


def test_explicit_nonfinite_uncontrolled_current(tmp_path):
    config = TokaMakerConfig(time=0.32, coil_currents={"pf1": np.nan, "PF2": 2})
    with pytest.raises(ValueError, match="Commanded current.*PF1.*finite"):
        _explicit_scan(tmp_path, config)


@pytest.mark.parametrize("value", ["-640", np.float32(-640), np.array(-640)])
def test_explicit_baseline_and_absolute_replacement(tmp_path, value):
    currents = {"pf1": value, "pf2": np.nan}
    config = TokaMakerConfig(time=0.32, coil_currents=currents)
    scan = _explicit_scan(tmp_path, config)
    assert [case.commanded for case in scan.cases] == [
        {"PF1": -640.0, "PF2": 3.0}, {"PF1": -640.0, "PF2": -2.5},
    ]
    assert config.coil_currents is currents
    assert set(currents) == {"pf1", "pf2"}
    assert currents["pf1"] is value
    assert np.isnan(currents["pf2"])


@pytest.mark.parametrize("baseline", [np.nan, np.inf, -np.inf])
def test_dry_run_replaced_baseline_strict_json(tmp_path, baseline):
    def read_manifest(path):
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=pytest.fail)

    config = TokaMakerConfig(time=0.32, coil_currents={"pf1": -640, "pf2": baseline})
    scan = _explicit_scan(tmp_path, config)
    result = scan.dry_run()

    assert read_manifest(result.manifest)["baseline_currents_A"] == {"PF1": -640.0, "PF2": None}
    np.testing.assert_equal(scan.baseline_currents["PF2"], baseline)
    assert [read_manifest(case.manifest)["commanded_currents_A"] for case in result.cases] == [
        {"PF1": -640.0, "PF2": 3.0}, {"PF1": -640.0, "PF2": -2.5},
    ]
