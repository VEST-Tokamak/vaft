"""The per-shot vacuum-window magnetics mapping check (vaft.validation.vacuum_mapping)."""

from __future__ import annotations

import numpy as np
import pytest

from vaft.omas.vacuum_magnetics import B_FIELD_POL_PROBE, FLUX_LOOP, VacuumChannel
from vaft.validation.vacuum_mapping import (
    MAPPING_CHECK_SCHEMA,
    STATUSES,
    check_channels,
    classify,
    fit_gain,
)

TIME = np.linspace(0.0, 0.02, 400)
WINDOW = (0.0, 0.02)


def _shape(k: int) -> np.ndarray:
    """Distinct smooth vacuum waveforms, one per position."""
    return np.sin((k + 1) * np.pi * TIME / 0.02) * (1.0 + 0.3 * k) + 0.2 * k * TIME / 0.02


def _channel(index, model, measured, *, family="outboard", kind=B_FIELD_POL_PROBE, valid=None):
    return VacuumChannel(
        name=f"ch{index}",
        kind=kind,
        family=family,
        index=index,
        r=0.8,
        z=0.1 * index,
        unit="T",
        time=TIME,
        measured=measured,
        coil=0.7 * model,
        coil_eddy=model,
        valid=valid,
    )


def test_fit_recovers_gain_offset_and_a_perfect_correlation():
    model = _shape(1)
    fit = fit_gain(-2.5 * model + 0.3, model)
    assert fit.gain == pytest.approx(-2.5)
    assert fit.offset == pytest.approx(0.3)
    assert fit.correlation == pytest.approx(-1.0)
    assert fit.relative_residual == pytest.approx(0.0, abs=1e-9)


def test_fit_of_a_constant_model_or_measurement_is_nan_not_a_warning():
    with np.errstate(all="raise"):
        assert not fit_gain(_shape(0), np.ones_like(TIME)).finite
        assert not fit_gain(np.zeros_like(TIME), _shape(0)).finite
        assert not fit_gain(np.full(TIME.size, np.nan), _shape(0)).finite


def test_drive_is_judged_within_the_family_with_a_kind_wide_floor():
    """A weakly driven family is still judged; a channel the shot barely
    reaches at all is not."""
    strong = [_channel(k, 10.0 * _shape(k), 10.0 * _shape(k), family="side") for k in range(3)]
    weak = [_channel(k, 0.5 * _shape(k), 0.5 * _shape(k), family="outboard") for k in range(3, 6)]
    faint = [_channel(6, 0.001 * _shape(6), 0.001 * _shape(6), family="inboard")]
    result = check_channels(strong + weak + faint, WINDOW)
    status = {ch.index: ch.status for ch in result.channels}
    assert all(status[k] == "consistent" for k in range(6))
    assert status[6] == "undriven"


@pytest.mark.parametrize(
    ("gain", "noise", "drive", "status"),
    [
        (1.0, 0.0, 1.0, "consistent"),
        (1.2, 0.0, 1.0, "consistent"),
        (-1.0, 0.0, 1.0, "sign_inverted"),
        (3.0, 0.0, 1.0, "gain_off"),
        (0.3, 0.0, 1.0, "gain_off"),
        (1.0, 5.0, 1.0, "uncorrelated"),
        (1.0, 0.0, 0.01, "undriven"),
    ],
)
def test_classification_separates_sign_scale_shape_and_drive(gain, noise, drive, status):
    model = _shape(2)
    rng = np.random.default_rng(1)
    measured = gain * model + noise * rng.standard_normal(TIME.size)
    assert classify(fit_gain(measured, model), relative_drive=drive) == status
    assert status in STATUSES


def _array(measured_by_index):
    models = [_shape(k) for k in range(6)]
    return [
        _channel(k, models[k], measured_by_index.get(k, models[k]))
        for k in range(6)
    ], models


def test_a_crossed_field_code_is_named_as_a_swap_candidate():
    """Position 1 reads position 4's sensor: the check names 4, not just "bad"."""
    models = [_shape(k) for k in range(6)]
    channels, _ = _array({1: models[4]})
    result = check_channels(channels, WINDOW)
    record = {ch.index: ch for ch in result.channels}
    assert record[1].status != "consistent"
    assert record[1].swap is not None and record[1].swap.index == 4
    assert record[1].swap.gain == pytest.approx(1.0)
    assert all(record[k].status == "consistent" for k in (0, 2, 3, 4, 5))


def test_a_sign_flip_is_reported_as_sign_inverted_not_as_a_swap():
    channels, models = _array({})
    channels[3] = _channel(3, models[3], -models[3])
    result = check_channels(channels, WINDOW)
    flipped = [ch for ch in result.channels if ch.index == 3][0]
    assert flipped.status == "sign_inverted"
    assert flipped.swap is None


def test_degenerate_neighbours_never_produce_a_swap_claim():
    """Two positions whose models differ by ~1 % cannot be told apart in vacuum.

    This is the outboard midplane column on VEST: a "best match" there is noise.
    """
    base = _shape(1)
    models = [base * (1.0 + 0.01 * k) + 0.002 * _shape(k) for k in range(4)]
    channels = [_channel(k, models[k], models[k]) for k in range(4)]
    # Position 0 reads garbage; positions 1-3 all explain it equally badly or well.
    channels[0] = _channel(0, _shape(5), models[2])
    result = check_channels(channels, WINDOW)
    first = [ch for ch in result.channels if ch.index == 0][0]
    assert first.status != "consistent"
    assert first.swap is None


def test_family_relative_gain_separates_one_channel_from_a_whole_array():
    """An array reading 0.5 throughout is an array effect, not five bad cables."""
    channels = [_channel(k, _shape(k), 0.5 * _shape(k), family="inboard") for k in range(5)]
    result = check_channels(channels, WINDOW)
    assert all(ch.status == "gain_off" for ch in result.channels)
    assert all(ch.family_relative_gain == pytest.approx(1.0) for ch in result.channels)


def test_swaps_are_only_searched_within_the_same_kind():
    probe_model, loop_model = _shape(0), _shape(3)
    channels = [
        _channel(0, probe_model, loop_model),
        _channel(1, loop_model, loop_model, kind=FLUX_LOOP, family="flux_loop"),
    ]
    result = check_channels(channels, WINDOW)
    assert result.channels[0].swap is None


def test_validity_disagreements_are_reported_both_ways():
    models = [_shape(k) for k in range(4)]
    channels = [
        # Validity keeps a channel whose mapping is inverted ...
        _channel(0, models[0], -models[0], valid=np.ones(TIME.size, bool)),
        # ... and condemns one whose mapping is fine.
        _channel(1, models[1], models[1], valid=np.zeros(TIME.size, bool)),
        _channel(2, models[2], models[2]),
        _channel(3, models[3], models[3]),
    ]
    record = check_channels(channels, WINDOW).record()
    assert record["schema"] == MAPPING_CHECK_SCHEMA
    assert record["disagreements_with_validity"] == {
        "passed_but_inconsistent": ["ch0"],
        "condemned_but_consistent": ["ch1"],
    }
    assert record["counts"]["sign_inverted"] == 1
    assert record["counts"]["consistent"] == 3


def test_the_fit_uses_only_the_half_open_window():
    model = _shape(1)
    measured = model.copy()
    measured[TIME >= 0.01] *= -1.0  # plasma-phase garbage after the window
    channels = [_channel(0, model, measured)] + [_channel(k, _shape(k), _shape(k)) for k in (2, 3)]
    assert check_channels(channels, (0.0, 0.01)).channels[0].status == "consistent"
    assert check_channels(channels, (0.0, 0.02)).channels[0].status != "consistent"


def test_packaged_shot_flags_the_channels_vest_yaml_records_as_broken():
    """Shot 39915: H3-08 and C4-04 are the recorded faults of that era.

    Every flux loop and the U/L arrays read consistently -- the check is not
    simply failing everything on real data.
    """
    import vaft
    from vaft.validation.vacuum_mapping import vacuum_mapping_check

    manifest = vaft.data.sample_manifest(39915)
    sample_root = vaft.data.sample(39915, "omas").parent
    ods = vaft.omas.load(sample_root / manifest["generation"]["canonical_source"])
    result = vacuum_mapping_check(ods)
    status = {ch.name: ch.status for ch in result.channels}
    assert status["MagneticFieldProbe_H3-08_Bz"] == "uncorrelated"
    assert status["MagneticFieldProbe_C4-04"] == "uncorrelated"
    assert all(
        ch.status == "consistent" for ch in result.channels if ch.kind == FLUX_LOOP
    )
    outboard_arrays = [ch for ch in result.channels if "_U-" in ch.name or "_L-" in ch.name]
    assert len(outboard_arrays) == 16
    assert all(ch.status == "consistent" for ch in outboard_arrays)
    assert result.window_end_source == "ip_principal"
    assert 0.27 < result.window[0] < result.window[1] < 0.31
