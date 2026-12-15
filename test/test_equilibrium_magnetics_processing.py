"""Shot-era equilibrium-magnetics acquisition policy.

The pre-43685 expectations below duplicate the legacy hardcoded thresholds
on `VestMagneticsProcessingConfig` on purpose: they prove the migration to
`vest.yaml` is behavior-preserving for every era that already worked.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from vaft.machine_mapping.magnetics import (
    UnsupportedMagneticsGeometryError,
    _pinned_probe_index,
    equilibrium_magnetics_processing_config,
    known_magnetics_faults,
    magnetics_wiring_for_shot,
    require_supported_magnetics_geometry,
    vfit_equilibrium_magnetics,
)
from vaft.machine_mapping.utils import VestConfigurationError
from vaft.process.magnetics import (
    DegenerateBaselineWindowError,
    UnsupportedMagneticsDaqModeError,
    VestMagneticsProcessingConfig,
    b_field_pol_probe_field,
    flux_loop_flux,
    rogowski_coil_ip,
    vest_equilibrium_magnetics_detailed,
    vest_equilibrium_magnetics_signals,
    vest_flux_loop_flux_from_voltage,
    vest_flux_loop_legacy,
    vest_probe_lowpass_taps,
)


def _probe(time, raw, calibration, *, config, baseline_end, **kwargs):
    """One probe through the standard function, as the VEST chain calls it."""
    *_, field, _ = b_field_pol_probe_field(
        time,
        raw,
        np.array([1.0 / calibration]),
        vest_probe_lowpass_taps(config),
        baseline_indices=np.arange(min(baseline_end, np.asarray(raw).size)),
        **kwargs,
    )
    return field[:, 0]


@pytest.mark.parametrize(
    ("shot", "expected_window"),
    [
        (41445, (6000, 8500, 8500)),
        (41446, (6500, 9000, 5000)),
        (41451, (6500, 9000, 5000)),
        (41452, (6000, 8500, 8500)),
        (41659, (6000, 8500, 8500)),
        (41660, (6500, 9000, 5000)),
        (43684, (6500, 9000, 5000)),
    ],
)
def test_yaml_config_reproduces_legacy_windows_for_pre_43685_eras(shot, expected_window):
    config = equilibrium_magnetics_processing_config(shot)
    assert config.window_for_shot(shot) == expected_window
    assert config.window_for_shot(shot) == VestMagneticsProcessingConfig().window_for_shot(shot)
    assert config.flux_baseline_window is None
    assert config.daq_mode == "legacy"


@pytest.mark.parametrize(
    ("shot", "expected_probe_baseline"),
    [
        (43684, 5000),
        (43685, 1750),
    ],
)
def test_bpol_baseline_boundary_43685(shot, expected_probe_baseline):
    config = equilibrium_magnetics_processing_config(shot)
    _, _, probe_baseline_end = config.window_for_shot(shot)
    assert probe_baseline_end == expected_probe_baseline


@pytest.mark.parametrize(
    ("shot", "expected_flux_window", "expected_flux_samples"),
    [
        (43684, None, None),
        # Slow-DAQ era: MATLAB index_FL_start/end = 6001:6500 = 0.24--0.26 s.
        (43685, (0.24, 0.26), None),
        (46403, (0.24, 0.26), None),
        # Native-DAQ era: flux loops moved onto the fast acquisition and take
        # the probes' leading-sample baseline instead.
        (46404, None, 1750),
    ],
)
def test_flux_baseline_rule_switches_with_the_acquisition_era(
    shot, expected_flux_window, expected_flux_samples
):
    config = equilibrium_magnetics_processing_config(shot)
    assert config.flux_baseline_window == expected_flux_window
    assert config.flux_baseline_samples == expected_flux_samples


@pytest.mark.parametrize("shot", [43685, 46403, 46404])
def test_late_eras_output_the_documented_026_to_036_second_window(shot):
    """Indices 6500..9000 on the 4e-5 s grid are exactly 0.26--0.36 s."""
    config = equilibrium_magnetics_processing_config(shot)
    index_start, index_end, _ = config.window_for_shot(shot)
    timebase = config.timebase()
    assert timebase[index_start] == pytest.approx(0.26)
    assert timebase[index_end] == pytest.approx(0.36)


@pytest.mark.parametrize(
    ("shot", "expected_daq_mode"),
    [
        (46402, "legacy"),
        (46403, "legacy"),
        (46404, "native_daq"),
    ],
)
def test_daq_mode_boundary_46404(shot, expected_daq_mode):
    assert equilibrium_magnetics_processing_config(shot).daq_mode == expected_daq_mode


def test_native_daq_era_processes_flux_loops_on_the_fast_acquisition():
    """The native-DAQ path is implemented, not stubbed: it runs and differs
    from the slow-DAQ era only in how the flux-loop baseline is chosen."""
    config = equilibrium_magnetics_processing_config(46404)
    time = np.arange(0.26, 0.36, 4e-6)
    waveform = np.sin(np.linspace(0.0, 10.0, time.size))
    channels = [{"field_code": 1, "kind": "flux_loop", "calibration": 1.0}]

    _target_time, flux, _probes = vest_equilibrium_magnetics_signals(
        46404, channels, lambda _shot, _field: (time, waveform), config=config
    )
    assert len(flux) == 1
    assert np.all(np.isfinite(flux[0]))


def test_unknown_daq_mode_is_rejected():
    config = VestMagneticsProcessingConfig(daq_mode="something_else")
    with pytest.raises(UnsupportedMagneticsDaqModeError, match="daq_mode"):
        vest_equilibrium_magnetics_signals(
            46404, [], lambda _shot, _field: None, config=config
        )


def test_physical_time_flux_baseline_is_sample_rate_independent():
    """A 0.24--0.26 s baseline window must select the same physical interval
    whether the loop is acquired on the slow or the fast grid."""
    slow_time = np.arange(0.20, 0.40, 4e-5)
    fast_time = np.arange(0.20, 0.40, 4e-6)
    config = VestMagneticsProcessingConfig(flux_baseline_window=(0.24, 0.26))

    def _ramp(t):
        return np.linspace(0.0, 1.0, t.size)

    slow_result = vest_flux_loop_legacy(
        slow_time, _ramp(slow_time), 1.0, flux_loop_number=1, config=config
    )
    fast_result = vest_flux_loop_legacy(
        fast_time, _ramp(fast_time), 1.0, flux_loop_number=1, config=config
    )

    # Both baselines are removed over the same physical window, so the
    # processed waveform crosses zero at the same physical times.
    slow_at_025 = np.interp(0.25, slow_time, slow_result)
    fast_at_025 = np.interp(0.25, fast_time, fast_result)
    assert slow_at_025 == pytest.approx(fast_at_025, abs=1e-6)


# --------------------------------------------------------------------------
# Probe wiring history
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shot", "layout", "plus_006", "minus_042"),
    [
        (29350, "pre-39438", (170, 0.004539265), (225, -0.00452284)),
        (39204, "pre-39438", (170, 0.004539265), (225, -0.00452284)),
        (39437, "pre-39438", (170, 0.004539265), (225, -0.00452284)),
        (39438, "2409", (225, 0.004543389), (170, -0.00452284)),
        (48000, "2409", (225, 0.004543389), (170, -0.00452284)),
        (49196, "2409", (225, 0.004543389), (170, -0.00452284)),
        (49197, "pre-39438", (170, 0.004539265), (225, -0.00452284)),
        (49304, "pre-39438", (170, 0.004539265), (225, -0.00452284)),
    ],
)
def test_the_outboard_wiring_switches_overnight_to_39438(shot, layout, plus_006, minus_042):
    """Z=+0.06 and Z=-0.42 trade fields 170 and 225 (with their signs)
    between 2023-05-29 (39437) and 2023-05-30 (39438), and trade them back
    from 49197 (vacuum-model gain -1.00 on both); see vest.yaml."""
    wiring = magnetics_wiring_for_shot(shot)
    channels = wiring.channels

    assert wiring.layout == layout
    assert (channels[35]["field_code"], channels[35]["calibration"]) == plus_006
    assert (channels[47]["field_code"], channels[47]["calibration"]) == minus_042


def test_only_the_two_outboard_positions_are_rewired():
    """The other rows where VFIT's 2302 file differs (field 197 sign, fields
    179/180 calibration) are not supported by the raw signals and stay."""
    before = magnetics_wiring_for_shot(39437).channels
    after = magnetics_wiring_for_shot(39438).channels

    changed = {index for index, (a, b) in enumerate(zip(before, after)) if a != b}
    assert changed == {35, 47}
    assert [c["kind"] for c in before] == [c["kind"] for c in after]
    assert sorted(c["field_code"] for c in before) == sorted(c["field_code"] for c in after)


def test_an_override_names_the_position_it_rewires():
    """Pinned by r and z, so a reordered asset cannot rewire the wrong probe."""
    with pytest.raises(VestConfigurationError, match="not the probe at"):
        _pinned_probe_index({"index": 35, "r": 0.796, "z": -0.42}, context="test")


@pytest.mark.parametrize(
    ("shot", "faulted"),
    [
        (29350, True),
        (36480, True),
        (36481, False),
        (36821, False),
        (36822, True),
        (36905, True),
        (36906, False),
        # Neighbour-gain windows: first and last bad plasma shot of each
        (37559, False),
        (37586, True),
        (37800, True),
        (37801, False),
        (38125, False),
        (38126, True),
        (38252, True),
        (38253, False),
        (38254, True),
        (38622, True),
        (38623, False),
        (38691, False),
        (38692, True),
        (38740, True),
        (38741, False),
        (39039, False),
        (39040, True),
        (39098, True),
        (39099, False),
        (39438, False),
    ],
)
def test_the_z_plus_006_probe_is_recorded_broken_where_the_scan_found_it(shot, faulted):
    faults = known_magnetics_faults(shot)
    assert (("b_field_pol_probe", 35) in faults) is faulted
    assert set(faults) <= {("b_field_pol_probe", 25), ("b_field_pol_probe", 35), ("b_field_pol_probe", 45)}


@pytest.mark.parametrize("shot", [29350, 36480, 36481, 36822, 36905, 36906, 37586, 38126, 38254, 38692, 39040, 39437, 39915, 41524, 41672, 48000])
def test_c4_04_is_recorded_broken_on_every_shot(shot):
    """Anticorrelated with the vacuum model on every reference shot and 70% of
    a statistical-sigma chi-square. Revisions replace ``probes``
    rather than extend it, so an era with its own faults must repeat the entry;
    the parametrization crosses both such eras and the base."""
    faults = known_magnetics_faults(shot)
    assert "C4-04" in faults[("b_field_pol_probe", 45)]
    assert "#977" in faults[("b_field_pol_probe", 45)]


def test_39204_is_processed_with_the_layout_of_its_neighbours():
    """VFIT's `shot == 39204 -> ver_2310` override does not survive the raw
    signals; 39204 is no longer refused."""
    require_supported_magnetics_geometry(39204)
    assert magnetics_wiring_for_shot(39204).channels == magnetics_wiring_for_shot(39203).channels


def test_the_processing_reads_the_shots_wiring(monkeypatch):
    import vaft.machine_mapping.magnetics as magnetics

    seen = {}

    def record(shot, channels, *args, **kwargs):
        seen[shot] = [int(channel["field_code"]) for channel in channels]
        raise RuntimeError("stop")

    monkeypatch.setattr(magnetics, "vest_equilibrium_magnetics_detailed", record)
    for shot in (39437, 39438):
        with pytest.raises(RuntimeError, match="stop"):
            magnetics.vfit_equilibrium_magnetics_detailed(shot, raw_source="/nonexistent/raw.json.gz")

    assert (seen[39437][35], seen[39437][47]) == (170, 225)
    assert (seen[39438][35], seen[39438][47]) == (225, 170)


def test_the_guard_still_refuses_a_shot_whose_layout_is_unknown(monkeypatch):
    """No shot needs it today; the mechanism stays, and fires before any raw
    data is touched (`raw_source` does not exist)."""
    import vaft.machine_mapping.magnetics as magnetics

    monkeypatch.setitem(magnetics.UNSUPPORTED_MAGNETICS_GEOMETRY_SHOTS, 12345, "9999")
    with pytest.raises(UnsupportedMagneticsGeometryError, match="9999"):
        vfit_equilibrium_magnetics(12345, raw_source="/nonexistent/raw.json.gz")


def test_native_flux_baseline_matches_the_matlab_leading_sample_fit():
    """Pin the donor semantics from VEST_MagneticSignalProcessing2.m:

        coeff   = polyfit(timeFastFL(1:1750), inttemp(1:1750), 1);
        inttemp = inttemp - polyval(coeff, timeFastFL);

    i.e. a linear fit over the first 1750 samples of the *fast* flux
    acquisition, not the 0.24--0.26 s slow-DAQ window of the era before it.
    """
    from vaft.compat import cumtrapz_compat

    time = np.arange(0.26, 0.36, 4e-6)
    raw = np.sin(np.linspace(0.0, 12.0, time.size)) + 0.3
    calibration = 2.0
    config = VestMagneticsProcessingConfig(flux_baseline_samples=1750)

    result = vest_flux_loop_legacy(
        time, raw, calibration, flux_loop_number=1, config=config
    )

    integrated = -cumtrapz_compat(raw / calibration, x=time, initial=0) / (2 * np.pi)
    fit = np.polyfit(time[:1750], integrated[:1750], 1)
    expected = integrated - np.polyval(fit, time)

    np.testing.assert_allclose(result, expected)


def test_native_and_slow_daq_flux_baselines_actually_differ():
    """Guard against the two era rules silently collapsing into one."""
    time = np.arange(0.20, 0.40, 4e-6)
    raw = np.sin(np.linspace(0.0, 12.0, time.size)) + 0.3

    native = vest_flux_loop_legacy(
        time, raw, 1.0, flux_loop_number=1,
        config=VestMagneticsProcessingConfig(flux_baseline_samples=1750),
    )
    slow = vest_flux_loop_legacy(
        time, raw, 1.0, flux_loop_number=1,
        config=VestMagneticsProcessingConfig(flux_baseline_window=(0.24, 0.26)),
    )
    assert not np.allclose(native, slow)


def test_daq_mode_must_agree_with_the_flux_baseline_rule():
    """`daq_mode` must not be decorative. A config claiming the native era
    while carrying no native flux rule would silently process flux loops the
    legacy way, so the mismatch is rejected in both directions."""
    with pytest.raises(UnsupportedMagneticsDaqModeError, match="flux_baseline_samples"):
        vest_equilibrium_magnetics_signals(
            46404, [], lambda _s, _f: None,
            config=VestMagneticsProcessingConfig(daq_mode="native_daq"),
        )

    with pytest.raises(UnsupportedMagneticsDaqModeError, match="native-DAQ rule"):
        vest_equilibrium_magnetics_signals(
            46403, [], lambda _s, _f: None,
            config=VestMagneticsProcessingConfig(
                daq_mode="legacy", flux_baseline_samples=1750
            ),
        )


@pytest.mark.parametrize("shot", [41445, 43685, 46403, 46404])
def test_configs_built_from_vest_yaml_are_always_self_consistent(shot):
    """Every era the YAML can produce must pass the consistency check."""
    config = equilibrium_magnetics_processing_config(shot)
    vest_equilibrium_magnetics_signals(shot, [], lambda _s, _f: None, config=config)


# ---------------------------------------------------------------------------
# Degenerate baseline window error handling
# ---------------------------------------------------------------------------

def test_b_field_pol_probe_degenerate_baseline_raises():
    time = np.linspace(0.0, 0.01, 1000)
    raw = np.sin(np.linspace(0.0, 10.0, 1000))
    cfg = VestMagneticsProcessingConfig(window_override=(0, 500, 1))

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        _probe(time, raw, 1.0, config=cfg, baseline_end=1, shot=41445, channel="probe_test")

    msg = str(exc_info.value)
    assert "shot 41445" in msg
    assert "probe_test" in msg
    assert "1 valid sample(s)" in msg
    assert "requires >= 2" in msg
    assert "time span: [0, 0.01] s" in msg


def test_b_field_pol_probe_allow_zero_fallback():
    time = np.linspace(0.0, 0.01, 1000)
    raw = np.sin(np.linspace(0.0, 10.0, 1000))
    cfg = VestMagneticsProcessingConfig(window_override=(0, 500, 1))

    with pytest.warns(UserWarning, match="Degenerate baseline window.*allow_zero_fallback=True"):
        result = _probe(time, raw, 1.0, config=cfg, baseline_end=1, allow_zero_fallback=True)

    assert result.shape == raw.shape


def test_flux_loop_degenerate_window_raises():
    time = np.linspace(0.0, 0.1, 1000)
    raw = np.cos(np.linspace(0.0, 5.0, 1000))
    cfg = VestMagneticsProcessingConfig(flux_baseline_window=(0.5, 0.6))

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        vest_flux_loop_legacy(
            time, raw, 1.0, flux_loop_number=3, config=cfg, shot=43685
        )

    msg = str(exc_info.value)
    assert "shot 43685" in msg
    assert "flux_loop_3" in msg
    assert "0 valid sample(s)" in msg
    assert "requires >= 2" in msg
    assert "time window [0.5, 0.6] s" in msg


def test_flux_loop_degenerate_window_allow_zero_fallback():
    time = np.linspace(0.0, 0.1, 1000)
    raw = np.cos(np.linspace(0.0, 5.0, 1000))
    cfg = VestMagneticsProcessingConfig(
        flux_baseline_window=(0.5, 0.6), allow_zero_fallback=True
    )

    with pytest.warns(UserWarning, match="Degenerate baseline window.*allow_zero_fallback=True"):
        result = vest_flux_loop_legacy(
            time, raw, 1.0, flux_loop_number=3, config=cfg, shot=43685
        )

    assert result.shape == raw.shape


def test_flux_loop_flux_from_voltage_degenerate_samples_raises_and_fallback():
    time = np.linspace(0.0, 0.1, 1000)
    voltage = np.ones(1000)
    cfg = VestMagneticsProcessingConfig(flux_baseline_samples=1)

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        vest_flux_loop_flux_from_voltage(
            time, voltage, flux_loop_number=2, config=cfg, shot=46404
        )
    assert "1 valid sample(s)" in str(exc_info.value)

    with pytest.warns(UserWarning, match="Falling back to zero baseline"):
        result = vest_flux_loop_flux_from_voltage(
            time, voltage, flux_loop_number=2, config=cfg, allow_zero_fallback=True
        )
    assert result.shape == voltage.shape


def test_flux_loop_two_segment_out_of_bounds_raises_and_fallback():
    # Signal with fewer samples than flux_baseline_first_start (3499)
    time = np.linspace(0.0, 0.01, 500)
    raw = np.sin(np.linspace(0.0, 5.0, 500))
    cfg = VestMagneticsProcessingConfig()

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        vest_flux_loop_legacy(time, raw, 1.0, flux_loop_number=1, config=cfg)
    assert "0 valid sample(s)" in str(exc_info.value)

    with pytest.warns(UserWarning, match="allow_zero_fallback=True"):
        result = vest_flux_loop_legacy(
            time, raw, 1.0, flux_loop_number=1, config=cfg, allow_zero_fallback=True
        )
    assert result.shape == raw.shape


def test_vest_equilibrium_magnetics_detailed_channel_raises_and_fallback():
    shot = 41445
    # Signal too short for default probe baseline (8500 samples), but long
    # enough for the zero-phase low pass (3 * 251 + 1 samples)
    time = np.linspace(0.0, 0.01, 1000)
    data = np.ones(1000)
    channels = [
        {"field_code": 1, "calibration": 1.0, "kind": "b_field_pol_probe", "name": "Bpol_1"},
    ]
    loader = lambda s, f: (time, data)
    cfg = VestMagneticsProcessingConfig(window_override=(0, 200, 1))

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        vest_equilibrium_magnetics_detailed(
            shot, channels, loader, config=cfg
        )
    assert "Bpol_1" in str(exc_info.value)
    assert "shot 41445" in str(exc_info.value)

    # With allow_zero_fallback=True, it succeeds with warning
    with pytest.warns(UserWarning, match="Falling back to zero baseline"):
        res = vest_equilibrium_magnetics_detailed(
            shot, channels, loader, config=cfg, allow_zero_fallback=True
        )
    assert len(res.probes) == 1
    assert res.probes[0].size > 0


def test_a_probe_record_too_short_for_zero_phase_is_a_missing_channel():
    """One truncated probe must not fail the shot when missing channels are allowed.

    3 * 251 + 1 samples is the shortest record the zero-phase low pass takes;
    a causal fallback would delay the probe by 0.5 ms, so the channel is
    reported missing (an empty array) and the other channels are processed.
    """
    shot = 41445
    long_time = np.linspace(0.0, 0.01, 1000)
    short_time = np.linspace(0.0, 0.002, 500)
    channels = [
        {"field_code": 1, "calibration": 1.0, "kind": "b_field_pol_probe", "name": "Bpol_1"},
        {"field_code": 2, "calibration": 1.0, "kind": "b_field_pol_probe", "name": "Bpol_2"},
    ]
    records = {1: (long_time, np.ones(1000)), 2: (short_time, np.ones(500))}
    cfg = VestMagneticsProcessingConfig(window_override=(0, 200, 100))

    with pytest.raises(ValueError, match="zero-phase"):
        vest_equilibrium_magnetics_detailed(
            shot, channels, lambda s, f: records[f], config=cfg
        )
    with pytest.warns(RuntimeWarning, match="Bpol_2: 500 samples"):
        res = vest_equilibrium_magnetics_detailed(
            shot, channels, lambda s, f: records[f], config=cfg, allow_missing=True
        )
    assert res.probes[0].size > 0
    assert res.probes[1].size == 0


def test_b_field_pol_probe_is_not_delayed_by_its_low_pass():
    """The probe low pass is zero-phase, as in the donor's ``filtfilt``.

    A causal 251-tap FIR delays the field by 0.5 ms against the undelayed PF
    coil currents, which doubled the vacuum-model residual of every stored
    probe. A 2 ms Gaussian bump is well inside the 2.5 kHz pass band, so the
    processed field must reproduce it in place.
    """
    cfg = VestMagneticsProcessingConfig(window_override=(0, 0, 1750))
    time = np.arange(25_000) / cfg.fast_sample_rate
    center, width = 0.05, 2e-3
    field = 0.01 * np.exp(-0.5 * ((time - center) / width) ** 2)
    raw = -np.gradient(field, time)  # calibration 1, "divide": B = -integral(raw)

    result = _probe(time, raw, 1.0, config=cfg, baseline_end=1750)

    assert np.max(np.abs(result - field)) < 1e-3 * field.max()
    assert time[np.argmax(result)] == pytest.approx(center, abs=1 / cfg.fast_sample_rate)


def test_b_field_pol_probe_refuses_a_record_too_short_for_zero_phase():
    cfg = VestMagneticsProcessingConfig(window_override=(0, 0, 10))
    time = np.linspace(0.0, 0.002, 500)
    with pytest.raises(ValueError, match="zero-phase"):
        _probe(time, np.zeros(500), 1.0, config=cfg, baseline_end=10)


def test_b_field_pol_probe_integer_channel_zero():
    time = np.linspace(0.0, 0.01, 1000)
    raw = np.sin(np.linspace(0.0, 10.0, 1000))
    cfg = VestMagneticsProcessingConfig(window_override=(0, 500, 1))

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        _probe(time, raw, 1.0, config=cfg, baseline_end=1, channel=0)
    assert "channel 0" in str(exc_info.value)


def test_nan_contaminated_baseline_window_raises():
    time = np.linspace(0.0, 0.01, 1000)
    raw = np.full(1000, np.nan)
    # Even if 500 samples are in-bounds, they are all NaN
    cfg = VestMagneticsProcessingConfig(window_override=(0, 500, 500))

    with pytest.raises(DegenerateBaselineWindowError) as exc_info:
        _probe(time, raw, 1.0, config=cfg, baseline_end=500)
    assert "1 valid sample(s)" in str(exc_info.value)


@pytest.mark.parametrize(
    ("shot", "plus_006", "minus_042"),
    [
        (37000, "MagneticFieldProbe_C2-04_Bz", "MagneticFieldProbe_C4-05"),
        (39438, "MagneticFieldProbe_C4-05", "MagneticFieldProbe_C2-04_Bz"),
        (0, "MagneticFieldProbe_C4-05", "MagneticFieldProbe_C2-04_Bz"),
    ],
)
def test_a_probe_is_named_after_the_channel_it_reads_on_that_shot(shot, plus_006, minus_042):
    """Names label DAQ channels (the registry name of each field code), so on a discharge they
    follow the wiring; the era inventory (shot 0) keeps the 2409 labels."""
    from omas import ODS

    from vaft.machine_mapping.magnetics import vfit_magnetics_static

    ods = ODS(consistency_check=False)
    vfit_magnetics_static(ods, shot)

    assert ods["magnetics.b_field_pol_probe.35.identifier"] == plus_006
    assert ods["magnetics.b_field_pol_probe.47.identifier"] == minus_042
    assert ods["magnetics.b_field_pol_probe.35.position.z"] == pytest.approx(0.06)


ROUTINE_CONFIG = (
    Path(__file__).resolve().parents[1]
    / "workflow" / "automatic_pipeline_1_routine_data_processing" / "config.yaml"
)

#: The ``vest.magnetics.processing`` block the routine config once carried:
#: the dataclass defaults, restated. Kept here as the regression input.
LEGACY_ROUTINE_BLOCK = {
    "time_start": 0.0, "time_end": 0.99996, "sample_count": 25000, "fast_sample_rate": 250000.0,
    "lowpass_cutoff": 2500.0, "lowpass_taps": 251, "default_index_start": 6000, "default_index_end": 8500,
    "default_probe_baseline_end": 8500, "late_shot_min": 41660, "transient_shot_min": 41446,
    "transient_shot_max": 41451, "late_index_start": 6500, "late_index_end": 9000,
    "late_probe_baseline_end": 5000, "flux_baseline_first_start": 3499, "flux_baseline_first_end": 5000,
    "flux_baseline_second_start": 11999, "flux_baseline_second_end": 15000,
    "flux_baseline_late_start": 5999, "flux_baseline_late_end": 7000,
    "flux_baseline_late_loop_numbers": [9, 10, 11], "calibration_mode": "divide",
    "flux_output_per_radian": True,
}


def _routine_magnetics_override():
    import yaml

    config = yaml.safe_load(ROUTINE_CONFIG.read_text(encoding="utf-8"))
    return ((config.get("vest") or {}).get("magnetics") or {}).get("processing") or {}


def test_the_routine_config_leaves_magnetics_processing_to_the_era():
    """With the workflow config loaded, the stage gets no override at all."""
    import json

    from vaft.omas.vest_upstream import magnetics_processing_for_shot

    override = _routine_magnetics_override()
    # The Snakefile passes json.dumps of this mapping; the stage json.loads it back.
    assert magnetics_processing_for_shot(47946, json.loads(json.dumps(override))) is None


@pytest.mark.parametrize("shot", [39916, 44043, 47946, 48927])
def test_the_legacy_routine_block_keeps_the_shots_acquisition_era(shot):
    """The old block, applied as an override, must not move a shot off its era.

    It restates the dataclass defaults; applied as a replacement it ran every
    native-DAQ shot through the slow-DAQ path with the wrong baselines.
    """
    from vaft.omas.vest_upstream import magnetics_processing_for_shot

    era = equilibrium_magnetics_processing_config(shot)
    applied = magnetics_processing_for_shot(shot, LEGACY_ROUTINE_BLOCK)
    for key in ("daq_mode", "flux_baseline_samples", "flux_baseline_window", "window_override"):
        assert getattr(applied, key) == getattr(era, key), key
    assert applied.window_for_shot(shot) == era.window_for_shot(shot)


def test_an_override_still_changes_what_it_names():
    from vaft.omas.vest_upstream import magnetics_processing_for_shot

    assert magnetics_processing_for_shot(47946, None) is None
    assert magnetics_processing_for_shot(47946, {}) is None
    applied = magnetics_processing_for_shot(47946, {"flux_baseline_samples": 1000})
    assert applied.flux_baseline_samples == 1000
    assert applied.daq_mode == "native_daq"


def test_an_override_the_era_would_silently_drop_is_refused():
    """A shadowed legacy key set off its default must not be ignored quietly (cold review)."""
    from vaft.omas.vest_upstream import magnetics_processing_for_shot

    with pytest.raises(ValueError, match="default_index_start"):
        magnetics_processing_for_shot(39916, {"default_index_start": 5000})
    with pytest.raises(ValueError, match="flux_baseline_first_start"):
        magnetics_processing_for_shot(47946, {"flux_baseline_first_start": 100})
    # Restating the default (as the old routine block did) stays inert.
    assert magnetics_processing_for_shot(47946, {"flux_baseline_late_loop_numbers": [9, 10, 11]}).daq_mode == "native_daq"


@pytest.mark.parametrize("shot", [46403, 46404, 48927])
def test_a_grid_key_that_would_move_the_era_window_is_refused(shot):
    """The era window is indices into linspace(time_start, time_end, sample_count);
    an override moving the grid alone moved the native-DAQ window to 0.325-0.45 s
    with no error (cold review 0.8.0 delta-absorb-16 V1). Every era sets the
    window, so 46403 (slow-DAQ) is governed exactly as 46404 (native-DAQ) is."""
    from vaft.omas.vest_upstream import magnetics_processing_for_shot
    from vaft.process.magnetics import vest_magnetics_time_window

    era = equilibrium_magnetics_processing_config(shot)
    for key, value in (("sample_count", 20000), ("time_end", 0.9), ("time_start", 0.1)):
        with pytest.raises(ValueError, match=key):
            magnetics_processing_for_shot(shot, {key: value})

    # Restating the era's grid (as the legacy routine block does) stays inert.
    restated = magnetics_processing_for_shot(
        shot, {"time_start": 0.0, "time_end": 0.99996, "sample_count": 25000}
    )
    np.testing.assert_array_equal(
        vest_magnetics_time_window(shot, restated), vest_magnetics_time_window(shot, era)
    )
    # A scan that moves the grid and names the indices into it owns both.
    coupled = magnetics_processing_for_shot(
        shot, {"sample_count": 20000, "window_override": [5200, 7200, 1400]}
    )
    assert coupled.sample_count == 20000
    assert tuple(coupled.window_override) == (5200, 7200, 1400)


#: Production raw dumps (vestserver FileDB layout); the test skips without them.
RAW_ROOT = Path(os.environ.get("VAFT_TEST_RAW_ROOT", "/srv/vest.filedb/raw"))


def test_47946_flux_loops_reproduce_the_era_values_with_the_legacy_block():
    """Value-level regression on a native-DAQ shot, where the raw dump exists.

    Era-correct flux loop #3/#4 at 0.33 s are -77.2/-117.2 mWb; the products
    processed with the legacy block as a replacement stored +57.4/+77.5 mWb.
    """
    raw = RAW_ROOT / "47946" / "vest_47946_daq_raw.json.gz"
    if not raw.is_file():
        pytest.skip(f"no raw dump at {raw}")
    from vaft.omas.vest_upstream import magnetics_processing_for_shot

    def loops_at(config, instant=0.33):
        time, a, b = vfit_equilibrium_magnetics(47946, processing_config=config, raw_source=raw,
                                                allow_missing_channels=True)
        loops = a if len(a) < len(b) else b
        index = int(np.argmin(np.abs(np.asarray(time) - instant)))
        return np.array([np.asarray(loop)[index] for loop in loops]) * 2 * np.pi * 1e3  # mWb

    era = loops_at(None)
    fixed = loops_at(magnetics_processing_for_shot(47946, LEGACY_ROUTINE_BLOCK))
    np.testing.assert_allclose(fixed, era, atol=1e-9)
    np.testing.assert_allclose(era[:2], [-77.2, -117.2], atol=0.5)
    replaced = loops_at(VestMagneticsProcessingConfig(**LEGACY_ROUTINE_BLOCK))
    assert np.max(np.abs(replaced - era)) > 50.0  # the defect this guards against


# ---------------------------------------------------------------------------
# The two-sided baseline is taken around the discharge, not at the record's end
# (cold review 0.7.0 process F5)
# ---------------------------------------------------------------------------

_F5_TIME = np.arange(0.0, 1.0, 4e-5)
# A drift that is not linear, so a line fitted through the wrong stretch of
# the record does not happen to describe the right one.
_F5_DRIFT = 5.0 + 3.0 * _F5_TIME + 20.0 * _F5_TIME**2
_F5_PULSE = 1e3 * np.exp(-((_F5_TIME - 0.31) / 0.01) ** 2)
# The windows define_baseline selects for onset 0.27 s / offset 0.35 s with
# the default 500 / 100 samples: quiet on both sides of the pulse.
_F5_QUIET = ((_F5_TIME >= 0.25) & (_F5_TIME < 0.27)) | ((_F5_TIME >= 0.35) & (_F5_TIME < 0.354))


def test_rogowski_baseline_straddles_the_discharge():
    """The kernels handed `define_baseline` sample *indices* for its time
    arguments, so it searched the time axis for t = 6750 s and fitted the last
    500 samples of the record instead of the window around the discharge."""
    _, ip = rogowski_coil_ip(
        _F5_TIME, _F5_PULSE + _F5_DRIFT, np.zeros_like(_F5_TIME),
        baseline_onset=0.27, baseline_offset=0.35,
    )
    assert np.max(np.abs(ip[_F5_QUIET])) < 1.0
    assert ip[np.argmin(np.abs(_F5_TIME - 0.31))] == pytest.approx(1e3, rel=1e-2)


def _f5_reference(integrated):
    """What the kernels must produce: the fit through the intended windows."""
    from vaft.process.signal_processing import define_baseline, subtract_baseline

    indices = define_baseline(_F5_TIME, 0.27, 500, 0.35, 100)
    assert _F5_QUIET[indices].all() and np.count_nonzero(_F5_QUIET) == indices.size
    corrected, _ = subtract_baseline(_F5_TIME, integrated, indices, fitting_opt="linear")
    return corrected


def test_flux_loop_baseline_straddles_the_discharge():
    from vaft.compat import cumtrapz_compat

    _, flux, _ = flux_loop_flux(
        _F5_TIME, _F5_DRIFT[:, None], np.array([1.0]), baseline_onset=0.27, baseline_offset=0.35
    )
    integrated = -cumtrapz_compat(_F5_DRIFT, x=_F5_TIME, initial=0) / (2 * np.pi)
    np.testing.assert_allclose(flux[:, 0], _f5_reference(integrated), atol=1e-12)


def test_probe_field_baseline_straddles_the_discharge():
    from vaft.compat import cumtrapz_compat

    *_, field, _ = b_field_pol_probe_field(
        _F5_TIME, _F5_DRIFT[:, None], np.array([1.0]), [1.0], baseline_onset=0.27, baseline_offset=0.35
    )
    integrated = -cumtrapz_compat(_F5_DRIFT, x=_F5_TIME, initial=0)
    # The probe chain fits its linear baseline with polyfit, the reference with
    # curve_fit: the same line to rounding (~4e-12 here), while a wrong window
    # is off by orders of magnitude more.
    np.testing.assert_allclose(field[:, 0], _f5_reference(integrated), atol=1e-10)
