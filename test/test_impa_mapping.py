"""IMPA mapping tests against archived VEST raw data.

Shot 39204 is the reference IMPA case: `Run_EFITlikeProfileFitting.m` in the
legacy VFIT repository keeps separate tuning for "39204 with impa".  Shot 44740
is the negative control -- fields 114-121 exist but carry no IMPA signal.
"""

from pathlib import Path

import numpy as np
import pytest
from omas import ODS

from vaft.database import raw as raw_db
from vaft.machine_mapping.impa import (
    HALL_PROBE_TYPE_INDEX,
    IMPA_IDENTIFIER_PREFIX,
    impa,
    impa_expected_fields,
    impa_probe_indices,
    impa_probe_node,
    load_impa_inputs,
    process_impa_shot,
    resolve_impa_config,
)
from vaft.machine_mapping.magnetics import vfit_magnetics_static
from vaft.process.impa import (
    impa_calibrate_signals,
    legacy_impa_compensation,
    legacy_impa_position,
)
from vaft.validation.model import ValidationStatus

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMPA_SAMPLE = str(REPOSITORY_ROOT / "vaft" / "data" / "sample" / "legacy" / "shot_{shot}_impa.json.gz")
NO_SIGNAL_SAMPLE = str(REPOSITORY_ROOT / "vaft" / "data" / "legacy" / "shot_{shot}.json.gz")

pytestmark = pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=39204)).is_file(),
    reason="archived IMPA sample for shot 39204 is not available",
)

IMPA_FIELDS = (114, 115, 116, 117, 118, 119, 120, 121)

#: 2022-04-23 IMPA alignment block: the verified reference condition.  Seven
#: channels are wired and the rigid 5 cm array fits the TF 1/R profile.
REFERENCE_SHOT = 35376
REFERENCE_CHANNELS = 7


@pytest.fixture(scope="module")
def inputs_39204():
    return load_impa_inputs(39204, resolve_impa_config(39204), raw_source=IMPA_SAMPLE)


@pytest.fixture(scope="module")
def result_39204():
    result, _ = process_impa_shot(39204, raw_source=IMPA_SAMPLE)
    return result


# ---------------------------------------------------------------------------
# configuration and raw data
# ---------------------------------------------------------------------------
def test_configuration_lists_the_eight_canonical_raw_fields():
    config = resolve_impa_config(39204)

    fields = [int(channel["field"]) for channel in config["channels"].values()]
    assert fields == list(IMPA_FIELDS)
    # -2/15 T/V, from the DAQ wiring datasheet's "Data gain" column (-0.13333),
    # not either legacy MATLAB script's convention.
    assert config["calibration"]["gain"] == pytest.approx(-2.0 / 15.0)
    assert config["tf_compensation"]["tf_turns"] == 24


def test_all_eight_raw_channels_and_the_tf_are_present_and_finite(inputs_39204):
    assert inputs_39204["raw"].shape[0] == len(IMPA_FIELDS)
    assert np.all(inputs_39204["channel_valid"])
    assert np.all(np.isfinite(inputs_39204["raw"]))
    assert np.all(np.diff(inputs_39204["time"]) > 0)
    assert np.max(np.abs(inputs_39204["i_tf"])) > 10_000.0
    assert inputs_39204["ip"] is not None
    assert inputs_39204["pf_currents"] is not None


def test_raw_impa_channels_decrease_monotonically_with_channel_index(inputs_39204):
    """Channel 1 sits innermost, so its TF pickup must be the largest."""
    calibrated = impa_calibrate_signals(
        inputs_39204["raw"], gain=2.0 / 15.0, cutoff_hz=250.0, sample_rate=25_000.0
    )
    index = int(np.argmax(np.abs(inputs_39204["i_tf"])))
    profile = calibrated[:, index]

    assert np.all(profile > 0)
    assert np.all(np.diff(profile) < 0)


# ---------------------------------------------------------------------------
# clean-window selection replaces the fixed legacy time
# ---------------------------------------------------------------------------
def test_calibration_window_is_found_from_signal_criteria_not_a_fixed_time(result_39204):
    window = result_39204.window

    assert window is not None
    # The legacy routines calibrated at 0.29-0.30 s, where the TF is flat.  The
    # automatic selection instead lands on the ramp, which actually constrains
    # a slope.
    assert not (window.start_time <= 0.29 <= window.end_time and window.metrics["tf_dynamic_range"] < 0.1)
    assert window.metrics["tf_dynamic_range"] >= 0.45
    assert window.n_samples > 1_000
    assert window.metrics["ip_peak"] <= 10_000.0


# ---------------------------------------------------------------------------
# the calibration verdict
# ---------------------------------------------------------------------------
def test_39204_does_not_meet_the_reference_conditions(result_39204):
    """39204 fails the rigid-array and alignment checks, and says why.

    Its two innermost channels return couplings far from unity and the rigid
    5 cm fit leaves a ~34% residual, against 9-12% on the 2022-04-23 alignment
    shots.  The shot is reported invalid rather than silently accepted.
    """
    assert result_39204.quality.status == ValidationStatus.FAIL
    assert result_39204.quality.checks["tf_coupling"] == ValidationStatus.FAIL
    assert any("toroidally aligned" in reason for reason in result_39204.quality.reasons)
    assert result_39204.geometry.nrmse > 0.2

    alpha = np.abs(result_39204.coupling.alpha)
    assert np.nanmax(alpha) > 0.9        # most channels do face the TF
    assert np.nanmin(alpha) < 0.5        # but the innermost ones do not


def test_only_the_ratio_of_coupling_to_radius_is_constrained(result_39204, inputs_39204):
    """A TF-only window fixes alpha/R, never alpha and R independently.

    Refitting against a deliberately shifted geometry moves every fitted
    coupling but leaves alpha/R untouched, which is why configured shot-era
    geometry always takes precedence over self-calibration.
    """
    from vaft.process.impa import fit_impa_tf_coupling

    baseline = result_39204.coupling
    np.testing.assert_allclose(
        baseline.coupling_ratio, baseline.alpha / result_39204.geometry.r, rtol=1e-9
    )

    shifted = fit_impa_tf_coupling(
        result_39204.b_measured,
        inputs_39204["i_tf"],
        result_39204.geometry.r + 0.1,
        result_39204.window,
    )

    assert np.all(np.abs(shifted.alpha - baseline.alpha) > 0.05)
    np.testing.assert_allclose(shifted.coupling_ratio, baseline.coupling_ratio, rtol=1e-6)


def test_uniform_pitch_geometry_does_not_describe_39204(result_39204):
    assert result_39204.geometry.method == "tf_profile_fit"
    assert result_39204.geometry.r0 == pytest.approx(0.341, abs=0.02)
    assert result_39204.geometry.nrmse > 0.2
    assert result_39204.quality.checks["geometry"] == ValidationStatus.WARN


# ---------------------------------------------------------------------------
# legacy parity
# ---------------------------------------------------------------------------
def test_legacy_position_reproduces_its_documented_single_sample_fit(inputs_39204):
    tf_raw = raw_db.vest_load(39204, 1, sample_opt=IMPA_SAMPLE)[1]

    legacy = legacy_impa_position(inputs_39204["time"], inputs_39204["raw"], tf_raw)

    assert legacy["time"] == pytest.approx(0.30, abs=1e-4)
    assert legacy["r0"] == pytest.approx(0.343785, abs=1e-4)
    np.testing.assert_allclose(legacy["r"], legacy["r0"] + np.arange(8) * 0.05, atol=1e-9)
    assert not legacy["bound_hit"]


def test_legacy_tilt_fit_saturates_on_every_channel_for_this_shot(inputs_39204):
    """The legacy +/-10 degree tilt model cannot explain a toroidal probe.

    Saturating at the bound yields a "compensated Bz" of order 0.1 T, which is
    two orders of magnitude larger than VEST's vertical field -- the concrete
    reason this implementation gates on bound saturation.
    """
    tf_raw = raw_db.vest_load(39204, 1, sample_opt=IMPA_SAMPLE)[1]
    position = legacy_impa_position(inputs_39204["time"], inputs_39204["raw"], tf_raw)

    legacy = legacy_impa_compensation(
        inputs_39204["time"], inputs_39204["raw"], tf_raw, position["r"]
    )

    assert np.all(legacy["bound_hit"])
    np.testing.assert_allclose(legacy["tilt_deg"], 10.0, atol=1e-3)
    target = legacy["b_z"][:, legacy["index"]]
    assert np.all(np.abs(target) > 0.05)


def test_the_two_legacy_sign_conventions_differ_only_in_polarity(inputs_39204):
    """`VEST_IMPAProcessing` used -2/15 with +3e4, `vest_impa_position` +2/15 with -3e4."""
    raw = inputs_39204["raw"]
    processing = impa_calibrate_signals(raw, gain=-2.0 / 15.0, cutoff_hz=250.0, sample_rate=25_000.0)
    position = impa_calibrate_signals(raw, gain=+2.0 / 15.0, cutoff_hz=250.0, sample_rate=25_000.0)

    np.testing.assert_allclose(processing, -position, atol=1e-12)

    tf_raw = np.asarray(raw_db.vest_load(39204, 1, sample_opt=IMPA_SAMPLE)[1], dtype=float)
    np.testing.assert_allclose(tf_raw * 3.0e4, -(tf_raw * -3.0e4), atol=1e-9)


# ---------------------------------------------------------------------------
# ODS mapping
# ---------------------------------------------------------------------------
def test_impa_channels_are_appended_without_moving_existing_probe_indices():
    ods = ODS(consistency_check=False)
    vfit_magnetics_static(ods)
    pol_before = len(ods["magnetics.b_field_pol_probe"])
    names_before = [ods[f"magnetics.b_field_pol_probe.{i}.name"] for i in range(pol_before)]

    impa(ods, REFERENCE_SHOT, raw_source=IMPA_SAMPLE)

    # The Hall channels land in b_field_tor_probe and the vertical-field
    # sensors are appended after the existing poloidal probes; either way no
    # existing index moves.
    assert [ods[f"magnetics.b_field_pol_probe.{i}.name"] for i in range(pol_before)] == names_before
    assert impa_probe_node(ods) == "magnetics.b_field_tor_probe"
    assert impa_probe_indices(ods, "magnetics.b_field_tor_probe") == list(range(REFERENCE_CHANNELS))
    assert impa_probe_indices(ods, "magnetics.b_field_pol_probe") == list(
        range(pol_before, pol_before + REFERENCE_CHANNELS)
    )


def test_mapped_impa_probes_carry_hall_metadata_and_geometry():
    ods = ODS(consistency_check=False)
    status = impa(ods, REFERENCE_SHOT, 0.10, 0.60, 4.0e-5, raw_source=IMPA_SAMPLE)

    node = status["ids_node"]
    indices = impa_probe_indices(ods)
    assert status["orientation"] == "toroidal"
    assert len(indices) == REFERENCE_CHANNELS
    for index in indices:
        prefix = f"{node}.{index}"
        assert ods[f"{prefix}.type.index"] == HALL_PROBE_TYPE_INDEX
        assert ods[f"{prefix}.type.name"] == "hall"
        assert str(ods[f"{prefix}.identifier"]).startswith(IMPA_IDENTIFIER_PREFIX)
        assert ods[f"{prefix}.position.z"] == pytest.approx(0.0)
        assert 0.1 <= ods[f"{prefix}.position.r"] <= 0.9
        assert ods[f"{prefix}.voltage.data"].size > 1_000

    radii = [ods[f"{node}.{i}.position.r"] for i in indices]
    assert radii == sorted(radii)
    # The array is rigid: the configured pitch must survive the fit.
    np.testing.assert_allclose(np.diff(radii), 0.05, atol=1e-9)
    assert status["provenance"]["reference_shot_used"] is False


def test_midplane_bz_leakage_tilts_toward_phi_in_the_3d_sensitive_axis(monkeypatch):
    import dataclasses
    from importlib import import_module

    from vaft.plot.machine_geometry import machine_geometry_registry

    mapper = import_module("vaft.machine_mapping.impa")
    result, inputs = mapper.process_impa_shot(REFERENCE_SHOT, raw_source=IMPA_SAMPLE)
    angles = np.zeros_like(result.crosstalk.angle_deg)
    angles[:2] = [10.0, -10.0]
    fit = dataclasses.replace(result.crosstalk, angle_deg=angles, sin_angle=np.sin(np.deg2rad(angles)))
    monkeypatch.setattr(mapper, "process_impa_shot", lambda *args, **kwargs: (
        dataclasses.replace(result, crosstalk=fit), inputs,
    ))
    monkeypatch.setattr(mapper, "_bz_channel_status", lambda *args: (0, "accepted test fit"))
    ods = ODS()
    status = mapper.impa(ods, REFERENCE_SHOT, raw_source=IMPA_SAMPLE)
    axes = [record for record in machine_geometry_registry(ods, families=("b_field_pol_probe",))
            if record.semantic == "directed_axis"]
    assert len(axes) == REFERENCE_CHANNELS
    for index, angle in enumerate(angles[:2]):
        axis = axes[index]
        phi = axis.phi[0]
        radial = np.array([np.cos(phi), np.sin(phi), 0])
        toroidal = np.array([-np.sin(phi), np.cos(phi), 0])
        assert axis.direction_xyz @ radial == pytest.approx(0.0, abs=1e-12)
        assert axis.direction_xyz @ toroidal == pytest.approx(np.sin(np.deg2rad(angle)))
        assert ods[f"magnetics.b_field_pol_probe.{index}.toroidal_angle"] == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(
        list(status["bz_channels"].values())[0]["sensitive_axis_r_phi_z"],
        [0, np.sin(np.deg2rad(10)), np.cos(np.deg2rad(10))],
    )


def test_upper_impa_reference_limits_are_only_assigned_to_documented_shots():
    from vaft.machine_mapping.impa import resolve_upper_impa_geometry

    old = resolve_upper_impa_geometry(45803)
    assert old["reported_r_m"] == .32 and old["installation_alignment"] is None
    settings = resolve_upper_impa_geometry(48449)
    alignment = settings["installation_alignment"]
    assert settings["reported_r_m"] == .50
    assert alignment["yaw_magnitude_deg"] == [2, 5]
    assert alignment["maximum_pitch_magnitude_deg"] == .15
    assert alignment["roll_deg"] is None and alignment["signed_angles"] is False
    assert resolve_upper_impa_geometry(48453) is None


def test_a_valid_shot_gets_a_field_waveform_and_a_rejected_one_does_not():
    good = ODS(consistency_check=False)
    good_status = impa(good, REFERENCE_SHOT, 0.10, 0.60, 4.0e-5, raw_source=IMPA_SAMPLE)
    assert good_status["checks"]["geometry"] == "valid"
    for index in impa_probe_indices(good, "magnetics.b_field_tor_probe"):
        prefix = f"{good_status['ids_node']}.{index}"
        assert good[f"{prefix}.field.validity"] >= 0
        assert good[f"{prefix}.field.data"].size > 1

    bad = ODS(consistency_check=False)
    bad_status = impa(bad, 39204, raw_source=IMPA_SAMPLE)
    assert bad_status["status"] == "invalid"
    for index in impa_probe_indices(bad, "magnetics.b_field_tor_probe"):
        prefix = f"{bad_status['ids_node']}.{index}"
        assert bad[f"{prefix}.field.validity"] < 0
        # A zero-filled trace would be indistinguishable from a measurement.
        assert f"{prefix}.field.data" not in bad


def test_status_records_the_calibration_provenance():
    ods = ODS(consistency_check=False)
    status = impa(ods, REFERENCE_SHOT, 0.10, 0.60, 4.0e-5, raw_source=IMPA_SAMPLE)

    window = status["provenance"]["calibration_window"]
    assert window["n_samples"] > 1_000
    assert status["provenance"]["orientation"] == "toroidal"
    assert status["geometry_method"] == "tf_profile_fit"
    for channel in status["channels"].values():
        assert channel["field"] in IMPA_FIELDS
        assert np.isfinite(channel["implied_radius_alpha_unity"])


# ---------------------------------------------------------------------------
# negative control
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not Path(NO_SIGNAL_SAMPLE.format(shot=44740)).is_file(),
    reason="archived raw dump for shot 44740 is not available",
)
def test_a_shot_without_a_real_impa_signal_is_reported_invalid():
    """Shot 44740 has fields 114-121 wired but no IMPA installed."""
    result, _ = process_impa_shot(44740, raw_source=NO_SIGNAL_SAMPLE)

    assert result.quality.status == ValidationStatus.FAIL
    assert result.quality.reasons


# ---------------------------------------------------------------------------
# cross-shot comparison
# ---------------------------------------------------------------------------
SECOND_REFERENCE = 39923


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=SECOND_REFERENCE)).is_file(),
    reason=f"archived IMPA sample for shot {SECOND_REFERENCE} is not available",
)
def test_a_low_tf_shot_still_yields_a_calibration_window():
    """Shot 39923 peaks at 1.3 kA against 39204's 12.7 kA.

    The clean-window criterion is a fraction of each shot's own TF peak, so a
    legitimately weak shot is not silently rejected by a threshold tuned on a
    strong one.
    """
    result, inputs = process_impa_shot(SECOND_REFERENCE, raw_source=IMPA_SAMPLE)

    assert np.max(np.abs(inputs["i_tf"])) < 5_000.0  # would fail a fixed 5 kA cut
    assert result.window is not None
    assert result.window.metrics["tf_current_threshold"] < 1_000.0
    assert result.window.metrics["tf_dynamic_range"] > 0.4


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=SECOND_REFERENCE)).is_file(),
    reason=f"archived IMPA sample for shot {SECOND_REFERENCE} is not available",
)
def test_channel_ordering_is_reproducible_across_both_reference_shots():
    """Wiring order is hardware, and it does reproduce: R increases with index.

    The sign of the measured field follows the configured Hall gain polarity
    and is not itself a check; only the monotonic *magnitude* falloff with
    channel index is the wiring-order signature.
    """
    for shot in (39204, SECOND_REFERENCE):
        result, inputs = process_impa_shot(shot, raw_source=IMPA_SAMPLE)
        peak = int(np.argmax(np.abs(inputs["i_tf"])))
        profile = np.abs(result.b_measured[:, peak])

        assert np.all(profile > 0), shot
        assert np.all(np.diff(profile) < 0), shot


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=SECOND_REFERENCE)).is_file(),
    reason=f"archived IMPA sample for shot {SECOND_REFERENCE} is not available",
)
def test_geometry_is_a_per_shot_quantity_for_this_insertable_array():
    """The array is inserted per shot, so fitted positions legitimately differ.

    Cross-shot agreement is therefore *not* a correctness criterion: the probe
    really did move between 39204 and 39923.  Under the ``alpha = 1`` reading
    the implied radii sit roughly 0.16-0.27 m further out on 39923, broadly a
    radial translation.  This test records that the difference is real and
    ordered, so nobody later mistakes it for a calibration bug.
    """
    implied, r0 = {}, {}
    for shot in (39204, SECOND_REFERENCE):
        result, inputs = process_impa_shot(shot, raw_source=IMPA_SAMPLE)
        peak = int(np.argmax(np.abs(inputs["i_tf"])))
        # Response per unit TF drive, free of any assumed radius; its
        # reciprocal is the radius implied by a toroidally aligned probe.
        # Sign is the configured gain's polarity, not physical -- compare
        # magnitudes.
        kappa = np.abs(result.b_measured[:, peak] / (2.0e-7 * 24 * inputs["i_tf"][peak]))
        implied[shot] = 1.0 / kappa
        r0[shot] = result.geometry.r0

    shift = implied[SECOND_REFERENCE] - implied[39204]
    assert np.all(shift > 0.1)          # moved outward on every channel
    assert np.ptp(shift) < 0.2          # by a broadly similar amount
    assert r0[SECOND_REFERENCE] > r0[39204]


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=SECOND_REFERENCE)).is_file(),
    reason=f"archived IMPA sample for shot {SECOND_REFERENCE} is not available",
)
def test_no_static_model_certifies_a_single_shot_yet():
    """Both reference shots are classified invalid, for reasons they state.

    The open problem is within one shot, not between shots: a static
    ``alpha_i * Bt(R_i) + beta_i`` model does not describe a whole clean-TF
    window, so neither shot can be certified.  The pipeline must say so rather
    than emit a plausible-looking waveform.
    """
    for shot in (39204, SECOND_REFERENCE):
        result, _ = process_impa_shot(shot, raw_source=IMPA_SAMPLE)

        assert result.quality.status == ValidationStatus.FAIL, shot
        assert result.quality.reasons, shot
        assert result.window is not None, shot


# ---------------------------------------------------------------------------
# the verified reference condition (2022-04-23 alignment block)
# ---------------------------------------------------------------------------
ALIGNMENT_SHOTS = (35376, 35385)
PROBE_OUT_SHOT = 35325


@pytest.mark.skipif(
    not all(Path(IMPA_SAMPLE.format(shot=s)).is_file() for s in ALIGNMENT_SHOTS),
    reason="archived 2022-04-23 IMPA alignment samples are not available",
)
@pytest.mark.parametrize("shot", ALIGNMENT_SHOTS)
def test_alignment_shots_classify_as_valid(shot):
    """The reference condition: a rigid 5 cm array facing the toroidal field.

    On these shots the fitted coupling is unity to within a few percent and the
    rigid-array fit lands well inside tolerance, so the shot is certified.
    """
    result, _ = process_impa_shot(shot, raw_source=IMPA_SAMPLE)

    # The Hall-side calibration -- position and alignment -- is what these
    # shots certify.  The vertical-field sensors are judged separately.
    assert result.quality.checks["geometry"] == ValidationStatus.PASS, result.quality.reasons
    assert result.quality.checks["tf_coupling"] == ValidationStatus.PASS, result.quality.reasons
    assert result.quality.is_usable
    assert result.geometry.n_channels_fitted == REFERENCE_CHANNELS
    assert 0.45 <= result.geometry.r0 <= 0.52
    assert result.geometry.nrmse < 0.15
    # Unity to within a few percent. Since the TF current is low-passed
    # zero-phase -- it used to lag the Hall probes by 0.5 ms -- the
    # fitted coupling sits 1.02-1.07 (was 1.01-1.05) and the coupling residual
    # is lower on the four channels with the largest residual.
    np.testing.assert_allclose(np.abs(result.coupling.alpha[:REFERENCE_CHANNELS]), 1.0, atol=0.08)
    # A purely radial insertion in the midplane.
    assert result.geometry.incident_angle_deg == pytest.approx(0.0, abs=1.0)


@pytest.mark.skipif(
    not all(Path(IMPA_SAMPLE.format(shot=s)).is_file() for s in ALIGNMENT_SHOTS),
    reason="archived 2022-04-23 IMPA alignment samples are not available",
)
def test_the_rigid_five_centimetre_pitch_holds_on_the_alignment_shots():
    """Spacing is hardware; the fit must not need to bend it."""
    for shot in ALIGNMENT_SHOTS:
        result, _ = process_impa_shot(shot, raw_source=IMPA_SAMPLE)
        wired = result.geometry.r[result.channel_valid]
        np.testing.assert_allclose(np.diff(wired), 0.05, atol=1e-9)


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=PROBE_OUT_SHOT)).is_file(),
    reason="archived TF-reference sample is not available",
)
def test_a_shot_with_the_probe_withdrawn_is_rejected():
    """35325 is a TF reference taken without the array inserted."""
    result, _ = process_impa_shot(PROBE_OUT_SHOT, raw_source=IMPA_SAMPLE)

    assert result.quality.status == ValidationStatus.FAIL
    assert np.nanmedian(np.abs(result.coupling.alpha)) < 0.1
    assert any("toroidally aligned" in reason for reason in result.quality.reasons)


@pytest.mark.skipif(
    not all(Path(IMPA_SAMPLE.format(shot=s)).is_file() for s in ALIGNMENT_SHOTS),
    reason="archived 2022-04-23 IMPA alignment samples are not available",
)
def test_a_reference_shot_calibration_transfers_to_another_shot():
    """The legacy two-shot arrangement, kept optional.

    Calibrating on one alignment shot and applying it to another reproduces
    that shot's own geometry, because the array did not move between them.
    """
    own, _ = process_impa_shot(35385, raw_source=IMPA_SAMPLE)
    borrowed, _ = process_impa_shot(35385, raw_source=IMPA_SAMPLE, reference_shot=35376)

    assert borrowed.provenance["reference_shot_used"] is True
    assert borrowed.geometry.method == "reference_shot:35376"
    assert borrowed.quality.is_usable
    assert borrowed.quality.checks["tf_coupling"] == ValidationStatus.PASS
    assert abs(borrowed.geometry.r0 - own.geometry.r0) < 0.02


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=PROBE_OUT_SHOT)).is_file(),
    reason="archived TF-reference sample is not available",
)
def test_an_unusable_reference_shot_is_refused():
    """A reference with the probe withdrawn must not calibrate anything."""
    with pytest.raises(ValueError, match="not usable as a calibration"):
        process_impa_shot(35376, raw_source=IMPA_SAMPLE, reference_shot=PROBE_OUT_SHOT)


# ---------------------------------------------------------------------------
# dedicated vertical-field sensors (fields 122-129)
# ---------------------------------------------------------------------------
BZ_FIELDS = (122, 123, 124, 125, 126, 127, 128, 129)
RETIRED_BR_FIELDS = (130, 131, 132, 133, 134, 135, 136, 137)


def test_the_configuration_maps_the_bz_sensors_and_retires_br():
    config = resolve_impa_config(REFERENCE_SHOT)

    assert [int(c["field"]) for c in config["bz_channels"].values()] == list(BZ_FIELDS)
    assert tuple(config["br_channels_retired"]) == RETIRED_BR_FIELDS


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=REFERENCE_SHOT)).is_file(),
    reason="archived IMPA sample is not available",
)
def test_bz_sensors_are_mapped_at_the_positions_the_hall_channels_resolved():
    """Position comes from the Hall array; the Bz sensors inherit it."""
    ods = ODS(consistency_check=False)
    status = impa(ods, REFERENCE_SHOT, 0.10, 0.60, 4.0e-5, raw_source=IMPA_SAMPLE)

    tor = impa_probe_indices(ods, "magnetics.b_field_tor_probe")
    pol = impa_probe_indices(ods, "magnetics.b_field_pol_probe")
    assert len(tor) == REFERENCE_CHANNELS
    assert len(pol) == REFERENCE_CHANNELS

    for hall_index, bz_index in zip(tor, pol):
        hall_r = ods[f"magnetics.b_field_tor_probe.{hall_index}.position.r"]
        bz_r = ods[f"magnetics.b_field_pol_probe.{bz_index}.position.r"]
        # Per the DAQ wiring datasheet, the Bz sensor in a probe housing sits
        # 1 cm further out than its same-index Hall sensor, not co-located.
        assert bz_r == pytest.approx(hall_r + 0.01)
        assert ods[f"magnetics.b_field_pol_probe.{bz_index}.type.name"] == "hall"

    assert [c["field"] for c in status["bz_channels"].values()] == list(BZ_FIELDS[:REFERENCE_CHANNELS])


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=REFERENCE_SHOT)).is_file(),
    reason="archived IMPA sample is not available",
)
def test_inactive_bz_sensors_are_flagged_on_the_reference_shots():
    """The Bz sensors are wired and digitising but show no toroidal bleed.

    A sensor that is really in the field must pick up some crosstalk; these
    show r^2 well below the threshold, so they are reported rather than
    turned into a physics waveform without comment.
    """
    result, _ = process_impa_shot(REFERENCE_SHOT, raw_source=IMPA_SAMPLE)

    assert result.crosstalk is not None
    finite = np.isfinite(result.crosstalk.r_squared)
    assert np.nanmax(result.crosstalk.r_squared[finite]) < 0.5
    assert result.quality.checks["bz_sensors"] == ValidationStatus.WARN
    assert any("may be inactive" in reason for reason in result.quality.reasons)


# ---------------------------------------------------------------------------
# regressions: cross-era channel-count mismatches
# ---------------------------------------------------------------------------
def test_expected_fields_are_narrowed_for_the_seven_channel_era():
    """The preflight field list must match what the mapper actually reads.

    The 2022-04-23 block wires seven Hall channels, not eight (field 121 is
    absent).  A preflight built from the unfiltered default channel map would
    expect 121 too and record a perfectly valid shot as missing a channel.
    """
    assert impa_expected_fields(REFERENCE_SHOT) == [114, 115, 116, 117, 118, 119, 120]
    assert impa_expected_fields(39204) == list(IMPA_FIELDS)


@pytest.mark.skipif(
    not Path(IMPA_SAMPLE.format(shot=REFERENCE_SHOT)).is_file(),
    reason="archived IMPA sample is not available",
)
def test_a_reference_from_a_different_era_channel_count_does_not_crash():
    """process_impa_shot(39204, reference_shot=35376) used to raise.

    35376 (2022, seven channels: 114-120) calibrating 39204 (eight channels,
    114-121) previously broadcast a length-7 array against a length-8 one and
    crashed. The reference must instead be aligned onto the target's own
    channel layout by field code, leaving 39204's field 121 -- which 35376
    never wired -- uncalibrated rather than crashing the whole shot.
    """
    result, _ = process_impa_shot(39204, raw_source=IMPA_SAMPLE, reference_shot=REFERENCE_SHOT)

    assert result.geometry.r.size == 8
    assert result.coupling.alpha.size == 8
    # Channels 0-6 (fields 114-120) got 35376's calibration transferred...
    # (tolerance as in test_alignment_shots_classify_as_valid)
    np.testing.assert_allclose(np.abs(result.coupling.alpha[:7]), 1.0, atol=0.08)
    # ...and channel 7 (field 121, unwired in the reference) is uncalibrated,
    # not silently reused from a neighbour.
    assert np.isnan(result.geometry.r[7])
    assert np.isnan(result.coupling.alpha[7])
    assert not result.channel_valid[7] or np.isnan(result.b_z[7]).all()


def test_a_reference_with_no_shared_field_code_is_rejected_clearly():
    """A reference sharing no channel at all with the target must not crash."""
    from vaft.process.impa import ImpaGeometryFit, ImpaResult
    from vaft.validation.impa import ImpaAssessment

    fake_time = np.zeros(4)
    fake_reference = ImpaResult(
        time=fake_time,
        b_measured=np.zeros((2, 4)),
        tf_pickup=np.zeros((2, 4)),
        b_z=np.zeros((2, 4)),
        channel_valid=np.ones(2, dtype=bool),
        geometry=ImpaGeometryFit(r=np.array([0.5, 0.55]), z=np.zeros(2), method="configured"),
        coupling=None,
        window=None,
        quality=ImpaAssessment(status=ValidationStatus.PASS, checks={}),
        provenance={"shot": 99999},
    )
    from vaft.machine_mapping.impa import _align_reference_to_target

    with pytest.raises(ValueError, match="no raw field code"):
        _align_reference_to_target(
            fake_reference,
            reference_specs=[{"field": 999}, {"field": 998}],
            target_specs=[{"field": 114}, {"field": 115}],
        )


def test_toroidal_hall_channels_declare_a_toroidal_normal_per_the_dd():
    """toroidal_angle must say grad(phi), not grad(R) (release review, 0.6.0).

    The IMAS DD defines b_field_tor_probe.toroidal_angle as the angle of the
    sensor normal's horizontal projection from grad(R), counter-clockwise
    from above. A toroidal-field sensor's normal is parallel to grad(phi), so
    the value is pi/2; writing 0.0 declared these Hall channels as radial
    (B_R) sensors to every DD-conformant reader.
    """
    import math

    from vaft.machine_mapping.impa import (
        IMPA_TOROIDAL_PROBE_POLOIDAL_ANGLE,
        IMPA_TOROIDAL_PROBE_TOROIDAL_ANGLE,
    )

    assert IMPA_TOROIDAL_PROBE_TOROIDAL_ANGLE == pytest.approx(math.pi / 2)
    # The normal lies in the horizontal plane, which is what poloidal_angle 0
    # declares; only the toroidal angle distinguishes grad(phi) from grad(R).
    assert IMPA_TOROIDAL_PROBE_POLOIDAL_ANGLE == pytest.approx(0.0)


def test_resolve_gain_fallback_is_canonical_negative():
    from vaft.machine_mapping.impa import _resolve_gain

    # When no gain is present in calibration dictionary, fallback must be -2.0 / 15.0
    assert _resolve_gain({}, 39204) == pytest.approx(-2.0 / 15.0)


def test_window_criteria_matches_vest_yaml_without_max_relative_noise():
    from vaft.machine_mapping.impa import _window_criteria

    config = resolve_impa_config(39204)
    criteria = _window_criteria(config)
    assert not hasattr(criteria, "max_relative_noise")
    assert "max_relative_noise" not in (config.get("calibration_window") or {})
