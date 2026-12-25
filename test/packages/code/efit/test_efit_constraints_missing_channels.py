"""Missing-diagnostic-channel handling in the EFIT constraints/k-file stage.

`vfit_equilibrium_form_constraints` and `generate_kfile` read
`magnetics.b_field_pol_probe`/`magnetics.flux_loop` under the assumption
that every AoS index has data. OMAS array-of-structures grow contiguously
from index 0, so a real shot with even one missing channel (a normal DAQ
dropout, not a bug) used to crash the constraints stage outright, or -- if
naively patched to just skip the missing index -- would have silently
shrunk the channel count and shifted every later channel's identity against
EFIT's fixed-geometry tables and the legacy `broken`-index numbering.

These tests build one fully-populated diagnostics/eddy ODS from a synthetic
raw dump (the same technique as test_vest_upstream.py), then delete specific
`field.data`/`flux.data` entries to simulate real missing channels at
chosen positions, and verify the constraints and k-file stages handle every
case: missing-first, missing-middle, and multiple missing channels, for
both `bpol_probe` and `flux_loop`.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from omas import load_omas_json

from vaft.code.efit import generate_constraints_ods, generate_kfile
from vaft.code.efit.config import (
    EFITScientificConfig,
    routine_constraint_config,
    routine_profile_config,
    routine_scientific_config,
)
from vaft.machine_mapping.magnetics import (
    LIMITER_SHUNT_CHANNELS,
    TOROIDAL_MIRNOV_REFERENCE_CHANNELS,
    toroidal_mirnov_reference_channels,
    vest_equilibrium_magnetics_channel_definitions,
)
from vaft.database.composition import compose_stage_products
from vaft.omas.vest_upstream import (
    build_diagnostics_ods,
    build_eddy_ods,
    build_static_ods,
    machine_era_for_shot,
    write_stage_product,
)


SHOT = 43016
SLOW_DT = 4e-5
DEFAULT_UNCERTAINTY = [1e-4, 1e-4, 5e-2, 3e-2, 1e-2, 1e-1, 1e-2, 1e-1, 1e-2]
DEFAULT_WEIGHTING = [1, 1, 1, 0.1, 0.1, 0.1, 0.01, 0.01]


def _efit_bpol_probe_count() -> int:
    return sum(
        channel["kind"] == "b_field_pol_probe"
        for channel in vest_equilibrium_magnetics_channel_definitions()
    )


def _all_magnetics_field_codes() -> list[int]:
    defs = vest_equilibrium_magnetics_channel_definitions()
    codes = {int(d["field_code"]) for d in defs}
    codes |= {int(c["field_code"]) for c in TOROIDAL_MIRNOV_REFERENCE_CHANNELS}
    codes |= {int(c["field_code"]) for c in LIMITER_SHUNT_CHANNELS}
    return sorted(codes)


def _write_raw_dump(path: Path, shot: int, n_samples: int) -> None:
    """A raw archive covering every field the diagnostics stage needs.

    Real sampling: the loader recomputes time as `arange(n)*SLOW_DT`
    regardless of any time array supplied here, so `n_samples` must be large
    enough for the dump to cover the diagnostics window (0.26-0.36 s).
    """
    codes = _all_magnetics_field_codes() + [1, 5, 25, 59, 62, 65, 109, 257]
    t = np.arange(n_samples) * SLOW_DT
    fields = {}
    for code in sorted(set(codes)):
        if code == 109:
            # A plasma-current-like waveform so the Ip>20kA constraint
            # time-selection window is non-empty.
            data = 6.0e9 * np.clip(np.sin((t - 0.26) / 0.1 * np.pi), 0, None)
        else:
            data = np.sin(t * 10) * 0.01 + 0.02
        fields[str(code)] = {"data": data.tolist(), "type": "slow"}
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=1) as handle:
        json.dump({"shot": shot, "fields": fields}, handle)


def _gate_excluded(ods, times, kind):
    """Channels the diagnostics-stage quality gate marks unusable at the first time.

    EFIT zeroes their weight through ``apply_validity_exclusions``, so
    a channel present in the IDS but condemned there is excluded exactly like
    a missing one.  Read from the projected validity, as that function does,
    rather than restated: the gate's verdicts move (a known fault in vest.yaml, the array review),
    and this test is about missing
    channels, not about which synthetic waveforms the gate accepts.
    """
    from vaft.validation.magnetics import unusable_channels_at

    return {
        index
        for (_kind, index), unusable in unusable_channels_at(
            ods, times, min_validity=0, kinds=(kind,)
        ).items()
        if unusable[0]
    }


@pytest.fixture(scope="module")
def full_constraints_input_ods(tmp_path_factory):
    """What the constraint builder is actually given: diagnostics + eddy.

    Built once per test module (the raw->static->diagnostics->eddy chain is
    expensive); each test takes a deep copy so it can delete channels
    without affecting other tests.  Diagnostic-only phase-reference probes
    retain their natural empty waveforms.

    The two products are composed rather than taken from eddy alone, because
    the eddy stage stores only the `pf_passive` it owns.  That is the same
    composition `generate_constraints_ods.py` performs, so this fixture
    exercises the real input shape.
    """
    tmp = tmp_path_factory.mktemp("constraints_fixture")
    raw_path = tmp / "raw.json.gz"
    _write_raw_dump(raw_path, SHOT, n_samples=10_000)

    era = machine_era_for_shot(SHOT)
    static, static_manifest = build_static_ods(era.name)
    static_path = tmp / "static.json"
    write_stage_product(static, static_manifest, output=static_path, metadata=tmp / "static-manifest.json")

    diag_ods, diag_manifest = build_diagnostics_ods(
        shot=SHOT, raw_source=raw_path, static_ods=static_path,
        tstart=0.26, tend=0.36, dt=4e-5, run=1,
    )
    diag_path = tmp / "diagnostics.json"
    write_stage_product(diag_ods, diag_manifest, output=diag_path, metadata=tmp / "diagnostics-manifest.json")

    eddy_ods, eddy_manifest = build_eddy_ods(
        shot=SHOT, diagnostics_ods=diag_path, static_ods=static_path,
        filament_r=[0.35, 0.35, 0.35], filament_z=[0.25, 0.0, -0.25],
        filament_fraction=[1 / 3, 1 / 3, 1 / 3], dt_sub=5e-5,
    )
    eddy_path = tmp / "eddy.json"
    write_stage_product(
        eddy_ods, eddy_manifest, output=eddy_path, metadata=tmp / "eddy-manifest.json"
    )

    ods, _ = compose_stage_products(
        diagnostics=diag_path, eddy=eddy_path, eddy_manifest=tmp / "eddy-manifest.json"
    )

    # Any trailing toroidal-Mirnov probes are intentionally outside EFIT's
    # dprobe/mhdin geometry and must not enter constraint construction. 43016
    # has none of its own: 207/209/241 end at 35520 and field 171 is published
    # once, as equilibrium probe 36. The clamp test appends one.
    assert len(ods["magnetics.b_field_pol_probe"]) == _efit_bpol_probe_count() + len(
        toroidal_mirnov_reference_channels(SHOT)
    )
    assert "pf_passive.time" in ods
    return ods


def _extract_array(text: str, name: str, next_name: str) -> list[float]:
    start = text.index(f"{name}=") + len(f"{name}=")
    end = text.index(f"{next_name}=")
    chunk = text[start:end]
    return [float(x) for x in chunk.replace("\n", " ").split(",") if x.strip()]


def _build_kfile_config(nbcoil: int) -> EFITScientificConfig:
    # A trivial coil constraint matrix of the right shape, so generate_kfile's
    # own unrelated shape guard doesn't block a test that isn't exercising
    # PF-coil constraints. The shape comes from the constraint tree rather than
    # a literal: it is the coilset's size, which can change.
    return routine_scientific_config(
        profile=routine_profile_config(kppcur=2, kffcur=2),
        constraints=routine_constraint_config(
            coil_constraint_matrix=tuple((1.0,) for _ in range(nbcoil)),
            coil_constraint_targets=(0.0,),
        ),
    )


@pytest.mark.parametrize(
    ("missing_probes", "missing_flux", "case_id"),
    [
        ((0,), (), "bpol-missing-first"),
        ((33,), (), "bpol-missing-middle"),
        ((0, 5, 10, 30, 63), (), "bpol-missing-multiple"),
        ((), (0,), "flux-missing-first"),
        ((), (5,), "flux-missing-middle"),
        ((), (0, 3, 10), "flux-missing-multiple"),
        ((0, 63), (0, 10), "both-missing"),
    ],
)
def test_constraints_and_kfile_survive_missing_channels(
    full_constraints_input_ods, tmp_path, missing_probes, missing_flux, case_id
):
    ods = copy.deepcopy(full_constraints_input_ods)
    n_probes = _efit_bpol_probe_count()
    n_flux = len(ods["magnetics.flux_loop"])

    probe_identifiers = {
        i: ods[f"magnetics.b_field_pol_probe.{i}.identifier"] for i in missing_probes
    }
    flux_identifiers = {i: ods[f"magnetics.flux_loop.{i}.identifier"] for i in missing_flux}
    for i in missing_probes:
        del ods[f"magnetics.b_field_pol_probe.{i}.field.data"]
    for i in missing_flux:
        del ods[f"magnetics.flux_loop.{i}.flux.data"]

    times = np.array([0.30, 0.301])
    ods["equilibrium.time"] = times
    gated_probes = _gate_excluded(ods, times, "b_field_pol_probe") - set(missing_probes)
    gated_flux = _gate_excluded(ods, times, "flux_loop") - set(missing_flux)
    # C4-04 is a known fault on every shot; the gate must
    # carry it, and enough channels must survive for the test to mean anything.
    assert 45 in gated_probes or 45 in missing_probes
    assert n_probes - len(gated_probes) - len(missing_probes) >= n_probes // 2

    # (1) generate_constraints_ods must not crash, and must preserve the
    # full, contiguous channel count regardless of which are missing.
    generate_constraints_ods(
        ods, SHOT, str(tmp_path), "", times,
        DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING,
        broken=[], fit=0,
    )

    EQ = ods["equilibrium"]
    assert len(EQ["time_slice.0.constraints.bpol_probe"]) == n_probes
    assert len(EQ["time_slice.0.constraints.flux_loop"]) == n_flux
    # The profile model is the k-file configuration's choice, made later; the
    # constraints product does not claim one.
    stored_in1 = EQ["code.parameters.time_slice.0.IN1"]
    for key in ("KFFCUR", "KPPCUR", "KFFFNC", "KPPFNC", "FCURBD", "PCURBD", "FWTBP", "IVESEL", "IFITVS"):
        assert key not in stored_in1, key

    for i in missing_probes:
        for t_idx in (0, 1):
            entry = EQ[f"time_slice.{t_idx}.constraints.bpol_probe.{i}"]
            assert entry["measured"] == 0.0
            assert entry["weight"] == 0.0
            assert entry["source"] == probe_identifiers[i]
    for i in missing_flux:
        for t_idx in (0, 1):
            entry = EQ[f"time_slice.{t_idx}.constraints.flux_loop.{i}"]
            assert entry["measured"] == 0.0
            assert entry["weight"] == 0.0
            assert entry["source"] == flux_identifiers[i]

    # Valid channels keep their identity: nonzero weight, unchanged index,
    # and a finite (not accidentally zeroed) measured value.
    for i in gated_probes:
        assert EQ[f"time_slice.0.constraints.bpol_probe.{i}.weight"] == 0.0
    for i in gated_flux:
        assert EQ[f"time_slice.0.constraints.flux_loop.{i}.weight"] == 0.0
    for i in range(n_probes):
        if i in missing_probes or i in gated_probes:
            continue
        entry = EQ[f"time_slice.0.constraints.bpol_probe.{i}"]
        assert entry["weight"] != 0.0, (i, entry["source"])
        assert np.isfinite(entry["measured"])
        assert entry["source"] == ods[f"magnetics.b_field_pol_probe.{i}.identifier"]
    for i in range(n_flux):
        if i in missing_flux or i in gated_flux:
            continue
        entry = EQ[f"time_slice.0.constraints.flux_loop.{i}"]
        assert entry["weight"] != 0.0, (i, entry["source"])
        assert np.isfinite(entry["measured"])

    # (2) OMAS must accept the result through a full consistency-checked
    # save/reload round trip.
    constraints_path = tmp_path / f"{case_id}-constraints.json"
    from omas import save_omas_json

    save_omas_json(ods, str(constraints_path))
    reloaded = load_omas_json(str(constraints_path), consistency_check=True)
    assert len(reloaded["equilibrium.time_slice.0.constraints.bpol_probe"]) == n_probes
    assert len(reloaded["equilibrium.time_slice.0.constraints.flux_loop"]) == n_flux
    for i in missing_probes:
        assert reloaded[f"equilibrium.time_slice.0.constraints.bpol_probe.{i}.weight"] == 0.0
    for i in missing_flux:
        assert reloaded[f"equilibrium.time_slice.0.constraints.flux_loop.{i}.weight"] == 0.0

    # (3) The generated k-file itself: FWTMP2/FWTSI must be 0 exactly at
    # the missing positions and 1 everywhere else, with unchanged indices;
    # EXPMP2/COILS must stay finite (never NaN) at those positions too.
    kfile_dir = tmp_path / f"{case_id}-kfile"
    config = _build_kfile_config(nbcoil=len(EQ["time_slice.0.constraints.pf_current"]))
    generate_kfile(ods, SHOT, save_dir=str(kfile_dir), config=config)
    kfiles = sorted((kfile_dir / "kfile").glob("*"))
    assert kfiles, "generate_kfile produced no k-file"
    text = kfiles[0].read_text(encoding="utf-8")

    expmp2 = _extract_array(text, "EXPMP2", "BITMPI")
    fwtmp2 = _extract_array(text, "FWTMP2", "PLASMA")
    coils = _extract_array(text, "COILS", "PSIBIT")
    fwtsi = _extract_array(text, "FWTSI", "FWTMP2")

    assert len(expmp2) == n_probes
    assert len(fwtmp2) == n_probes
    assert len(coils) == n_flux
    assert len(fwtsi) == n_flux

    for i in range(n_probes):
        assert np.isfinite(expmp2[i])
        assert fwtmp2[i] == (0 if i in missing_probes or i in gated_probes else 1)
    for i in range(n_flux):
        assert np.isfinite(coils[i])
        assert fwtsi[i] == (0 if i in missing_flux or i in gated_flux else 1)


def test_kfile_clamps_bpol_probe_to_the_real_machine_probe_count(full_constraints_input_ods, tmp_path):
    """Constraint generation and EXPMP2/FWTMP2 use EFIT's real probe count.

    VAFT's magnetics IDS carries the 64 EFIT-fitted probes
    (vest_equilibrium_magnetics_channel_definitions()) followed by the
    toroidal-mirnov phase-reference channels this shot actually has. Those are
    not part of EFIT's B-pol fitting set (`magpri` in dprobe.dat/mhdin.dat is
    64), so they must not be materialized into the equilibrium constraint IDS.

    How many trail the 64 is a fact about the shot, not a constant. The registry gates
    each reference channel at its `last_operational_shot`: fields 207, 209 and
    241 end at 35520, and field 171 is published once, as equilibrium probe
    36, never as a trailing twin. So 43016 has no trailing channel of
    its own; the count is still derived from that table rather than assumed.
    A trailing entry is appended here -- the shape a pre-35521 shot's phase
    references or a post-44156 shot's fluctuation array takes -- because the
    clamp is what this tests, and without one there is nothing to remove.
    """
    from vaft.data.resources import data_path

    ods = copy.deepcopy(full_constraints_input_ods)
    efit_probes = _efit_bpol_probe_count()
    trailing = len(toroidal_mirnov_reference_channels(SHOT))
    n_probes = len(ods["magnetics.b_field_pol_probe"])
    assert n_probes == efit_probes + trailing
    if n_probes == efit_probes:
        extra = copy.deepcopy(ods["magnetics.b_field_pol_probe.0"])
        extra["identifier"] = "OutMirnov_130_Bz:phase_reference"
        extra["name"] = "OutMirnov_130_Bz"
        extra["field.data"] = 1.5 * np.asarray(extra["field.data"])
        ods[f"magnetics.b_field_pol_probe.{n_probes}"] = extra
        n_probes += 1
    assert n_probes > efit_probes

    # A missing channel inside the real 64-probe range must still show up
    # as a zero-weight placeholder within the clamped array.
    del ods["magnetics.b_field_pol_probe.10.field.data"]

    times = np.array([0.30, 0.301])
    ods["equilibrium.time"] = times
    gated = _gate_excluded(ods, times, "b_field_pol_probe") | {10}
    efit_table_dir = str(data_path("efit"))
    generate_constraints_ods(
        ods, SHOT, str(tmp_path), efit_table_dir, times,
        DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING,
        broken=[], fit=0,
    )

    assert len(ods["equilibrium.time_slice.0.constraints.bpol_probe"]) == efit_probes

    config = _build_kfile_config(
        nbcoil=len(ods["equilibrium.time_slice.0.constraints.pf_current"])
    )
    # A constraints product from before #2331 stores the packaged directory,
    # which no longer holds the tables; the k-file writer resolves it too.
    parameters = ods["equilibrium.code.parameters"]
    for index in range(len(times)):
        parameters[f"time_slice.{index}.IN1.INPUT_DIR"] = efit_table_dir + "/"
        parameters[f"time_slice.{index}.IN1.TABLE_DIR"] = efit_table_dir + "/"
    kfile_dir = tmp_path / "magpri-kfile"
    generate_kfile(ods, SHOT, save_dir=str(kfile_dir), config=config)
    kfiles = sorted((kfile_dir / "kfile").glob("*"))
    assert kfiles, "generate_kfile produced no k-file"
    text = kfiles[0].read_text(encoding="utf-8")

    expmp2 = _extract_array(text, "EXPMP2", "BITMPI")
    fwtmp2 = _extract_array(text, "FWTMP2", "PLASMA")

    # vaft/data/efit holds no Green tables since #2331: the k-file names the
    # verified baseline view resolved for its mhdin.dat.
    from vaft.code.efit.tables import green_table_dir

    assert f"TABLE_DIR = '{green_table_dir()}'" in text

    assert len(expmp2) == efit_probes
    assert len(fwtmp2) == efit_probes
    assert all(np.isfinite(value) for value in expmp2)
    assert fwtmp2[10] == 0
    assert all(value == (0 if i in gated else 1) for i, value in enumerate(fwtmp2)), [
        i for i, value in enumerate(fwtmp2) if value != (0 if i in gated else 1)
    ]


def test_constraints_and_kfile_without_a_diamagnetic_flux(full_constraints_input_ods, tmp_path):
    """A shot whose diamagnetic loop carried nothing has no diamagnetic_flux
    node. It is fitted without that row: no measured value is
    invented, and the k-file switches the row off."""
    ods = copy.deepcopy(full_constraints_input_ods)
    assert "magnetics.diamagnetic_flux.0.data" in ods
    del ods["magnetics.diamagnetic_flux"]
    times = np.array([0.30, 0.301])
    ods["equilibrium.time"] = times

    generate_constraints_ods(
        ods, SHOT, str(tmp_path), "", times,
        DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING,
        broken=[], fit=0,
    )

    EQ = ods["equilibrium"]
    for t_idx in (0, 1):
        assert "measured" not in EQ[f"time_slice.{t_idx}.constraints.diamagnetic_flux"]
        assert EQ[f"time_slice.{t_idx}.constraints.diamagnetic_flux.weight"] == 0.0
    assert "magnetics.diamagnetic_flux" not in ods

    kfile_dir = tmp_path / "kfile"
    config = _build_kfile_config(nbcoil=len(EQ["time_slice.0.constraints.pf_current"]))
    with pytest.warns(RuntimeWarning, match="no diamagnetic flux measurement"):
        generate_kfile(ods, SHOT, save_dir=str(kfile_dir), config=config)
    text = sorted((kfile_dir / "kfile").glob("*"))[0].read_text(encoding="utf-8")
    assert "FWTDLC= 0" in text
    assert "DFLUX= 0.0" in text


def test_constraints_without_a_tf_waveform_refuse_by_name(full_constraints_input_ods, tmp_path):
    """42675: the raw dump had no TF coil current, so the diagnostics
    product had no ``tf``. OMAS answers a read of the missing path with an
    empty ODS, and the builder failed deep inside as ``float * ODS``. It now
    refuses before reading anything, naming the input."""
    ods = copy.deepcopy(full_constraints_input_ods)
    assert "tf.b_field_tor_vacuum_r.data" in ods
    del ods["tf"]
    times = np.array([0.30, 0.301])
    ods["equilibrium.time"] = times

    # ValueError, not the TypeError the arithmetic used to raise.
    with pytest.raises(ValueError, match=r"tf\.b_field_tor_vacuum_r\.data") as error:
        generate_constraints_ods(
            ods, SHOT, str(tmp_path), "", times,
            DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING,
            broken=[], fit=0,
        )
    assert type(error.value).__name__ == "MissingConstraintInputError"
    assert list(error.value.missing) == ["tf.b_field_tor_vacuum_r.data"]
    assert "tf" not in ods  # the refusal read nothing, so it created nothing


def test_diamagnetic_baseline_window_reads_back_what_the_mapping_writes():
    from vaft.machine_mapping.magnetics import (
        PlasmaWindowChoice,
        _diamagnetic_method_name,
        diamagnetic_baseline_window,
    )

    report = {"field": 33, "n_saturated": 0}
    window = PlasmaWindowChoice(start=0.3175, end=0.3345, source="h_alpha_raw", flags=("ip_before_halpha",))
    assert diamagnetic_baseline_window(_diamagnetic_method_name(report, window)) == (0.3175, 0.3345)
    assert diamagnetic_baseline_window(_diamagnetic_method_name(report)) is None  # no window recorded
    assert diamagnetic_baseline_window(None) is None


def test_slices_whose_box_reaches_a_diamagnetic_anchor_are_the_anchored_ones():
    """42914: window 0.3175-0.3345 s, slices 0.319..0.335 at 1 ms with a
    0.5 ms half-width box. 0.335 averages the zeroed tail only; 0.334's box ends
    on the anchor sample. Neither is a measurement."""
    from vaft.code.efit.kfile import diamagnetic_anchored_slices

    method = "Rogowski ...; plasma window 0.3175-0.3345 s from h_alpha_raw"
    times = np.round(np.arange(0.319, 0.3355, 0.001), 6)
    anchored = diamagnetic_anchored_slices(times, method, average_window=0.0005)
    assert [round(float(times[i]), 3) for i in anchored] == [0.334, 0.335]
    # 45663: the first slice's box reaches the start anchor as well.
    early = diamagnetic_anchored_slices(
        np.round(np.arange(0.295, 0.3035, 0.001), 6),
        "x; plasma window 0.2948-0.3024 s from h_alpha_raw (ip_before_halpha)",
        average_window=0.0005,
    )
    assert early == [0, 7, 8]
    assert diamagnetic_anchored_slices(times, "no window here", average_window=0.0005) == []


def test_a_slice_past_the_diamagnetic_anchor_is_fitted_without_the_row(full_constraints_input_ods, tmp_path):
    """42914/45663: a slice past the baseline window's end measured a
    diamagnetic flux of 0 by construction, so its relative sigma was 0 and the
    k-file writer refused the shot under standard_deviation. The row is now
    left out on that slice and kept on the others."""
    ods = copy.deepcopy(full_constraints_input_ods)
    method = ods["magnetics.diamagnetic_flux.0.method_name"]
    before = method.split("; plasma window")[0]
    ods["magnetics.diamagnetic_flux.0.method_name"] = f"{before}; plasma window 0.2800-0.3015 s from h_alpha_raw"
    # The mapping zeroes the stored flux from the window end onwards.
    flux_time = np.asarray(ods["magnetics.diamagnetic_flux.0.time"], dtype=float)
    flux = np.array(ods["magnetics.diamagnetic_flux.0.data"], dtype=float)
    flux[flux_time >= 0.3015] = 0.0
    ods["magnetics.diamagnetic_flux.0.data"] = flux
    times = np.array([0.30, 0.302])
    ods["equilibrium.time"] = times

    with pytest.warns(RuntimeWarning, match=r"left out at 0\.3020 s"):
        generate_constraints_ods(
            ods, SHOT, str(tmp_path), "", times,
            DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING,
            broken=[], fit=0,
        )
    EQ = ods["equilibrium"]
    assert EQ["time_slice.0.constraints.diamagnetic_flux.weight"] > 0.0
    assert EQ["time_slice.1.constraints.diamagnetic_flux.weight"] == 0.0

    # A weight-0 row is switched off in the k-file and is not asked for a sigma
    # (the standard_deviation check covers enabled rows only).
    config = _build_kfile_config(nbcoil=len(EQ["time_slice.0.constraints.pf_current"]))
    kfile_dir = tmp_path / "kfile"
    generate_kfile(ods, SHOT, save_dir=str(kfile_dir), config=config)
    first, second = sorted((kfile_dir / "kfile").glob("*"))
    assert "FWTDLC= 0\n" not in first.read_text(encoding="utf-8")
    assert "FWTDLC= 0" in second.read_text(encoding="utf-8")


def test_the_profile_basis_arguments_are_deprecated_and_ignored():
    """FFCUR/PPCUR no longer reach any record; passing them says so."""
    from omas import ODS

    from vaft.code.efit.kfile import MissingConstraintInputError

    with pytest.warns(DeprecationWarning, match="FFCUR"):
        # Fails on the missing inputs right after the warning; the warning is the point.
        with pytest.raises(MissingConstraintInputError):
            generate_constraints_ods(ODS(), SHOT, ".", "", [0.3], DEFAULT_UNCERTAINTY, DEFAULT_WEIGHTING, FFCUR=3)
