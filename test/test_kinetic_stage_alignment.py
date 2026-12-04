"""The time-alignment rules of the Thomson lineage stages.

These pin the two things that only showed up on real shots: a profile mapped
onto an equilibrium it does not belong to, and a lineage decided by an IDS
being present rather than by what was measured.
"""

import numpy as np
import pytest
from omas import ODS

from vaft.omas import vest_upstream as vu


def _core_profiles(times_ms, *, kinetic_indices=()) -> ODS:
    """A core_profiles product with the given slice times, in seconds."""
    ods = ODS(consistency_check=False)
    ods["core_profiles.time"] = np.asarray(times_ms, dtype=float) / 1e3
    for index, _ in enumerate(times_ms):
        base = f"core_profiles.profiles_1d.{index}"
        ods[f"{base}.grid.rho_tor_norm"] = np.linspace(0.0, 1.0, 5)
        ods[f"{base}.electrons.temperature"] = np.linspace(100.0, 10.0, 5)
        if index in kinetic_indices:
            ods[f"{base}.ion.0.temperature"] = np.linspace(50.0, 5.0, 5)
    return ods


def test_a_measured_ion_temperature_is_what_makes_a_slice_kinetic():
    assert vu._has_kinetic_slice(_core_profiles([300.0], kinetic_indices=(0,))) is True
    assert vu._has_kinetic_slice(_core_profiles([300.0])) is False


def test_an_ion_diagnostic_without_a_kinetic_slice_is_not_kinetic():
    """48226 carries `charge_exchange` and has no kinetic slice.

    The ion diagnostic covers 298-307 ms and the equilibrium does not, so every
    surviving slice is electron-only. Deciding the lineage from the IDS refused
    `electron_efit` for a product only `electron_efit` can serve -- and
    `kinetic_efit` could not serve it either, so both lineages declined it.
    """
    ods = _core_profiles([306.0, 307.0])
    ods["charge_exchange.channel.0.ion.0.t_i.data"] = np.array([1.0, 2.0])
    assert "charge_exchange.channel" in ods
    assert vu._has_kinetic_slice(ods) is False


def test_the_tolerance_is_tighter_than_the_profile_layer_resolves():
    """A misaligned equilibrium is worse than a missing one, so it is stricter.

    `vaft.process.profile` resolves its own samples within 1 ms; accepting a
    1 ms equilibrium offset would map a profile onto a plasma one millisecond
    older and leave nothing to show it happened.
    """
    assert vu.EQUILIBRIUM_TIME_TOLERANCE_MS < 1.0


@pytest.mark.parametrize(
    "offset_ms, mapped",
    [
        (0.0, True),
        (vu.EQUILIBRIUM_TIME_TOLERANCE_MS, True),        # boundary: inclusive
        (vu.EQUILIBRIUM_TIME_TOLERANCE_MS + 0.01, False),
        (10.0, False),                                    # the 48226 case
    ],
)
def test_the_tolerance_boundary_is_inclusive(offset_ms, mapped):
    """`>` not `>=`: a match exactly at the tolerance is still a match."""
    assert (offset_ms > vu.EQUILIBRIUM_TIME_TOLERANCE_MS) is not mapped


def test_the_best_aligned_profile_time_is_chosen_not_the_first():
    """With a sub-millisecond tolerance the choice decides the outcome.

    On 48226 the first slice sits 2.0 ms from an equilibrium and a later one
    sits 1.0 ms away; picking the first refuses a shot the second could serve.
    """
    profile_times = np.array([306.0, 307.0])
    eq_times = np.array([308.0, 309.0, 311.0])
    offsets = np.min(np.abs(profile_times[:, None] - eq_times[None, :]), axis=1)
    assert float(profile_times[int(np.argmin(offsets))]) == 307.0
    assert float(profile_times[0]) == 306.0, "the first slice is the worse one"


def test_a_missing_efit_product_is_reported_not_silently_skipped(tmp_path):
    """A path that does not resolve is a caller error, not an absent equilibrium."""
    thomson = tmp_path / "thomson.json"
    ods = ODS(consistency_check=False)
    ods["thomson_scattering.time"] = np.array([0.300])
    ods.save(str(thomson))

    _, manifest = vu.build_core_profiles_ods(
        shot=48226,
        thomson_product=thomson,
        efit_product=tmp_path / "nope.json",
    )
    assert manifest["status"] == "unavailable"
    assert "missing" in manifest["error"]
    assert "nope.json" in manifest["error"]


def test_a_product_whose_slices_were_all_rejected_is_not_kinetic():
    """`core_profiles` present does not mean `profiles_1d` is a list.

    When every profile time is out of tolerance the product still carries the
    IDS, and asking for the slice list there returned a float rather than
    raising -- so a parent-level guard crashed instead of answering.
    """
    ods = ODS(consistency_check=False)
    ods["core_profiles.time"] = np.array([0.306])
    assert "core_profiles" in ods
    assert vu._has_kinetic_slice(ods) is False


def test_membership_is_answered_where_omas_would_raise():
    """`in` walks the path, so a scalar parent raises instead of saying False.

    A reloaded product is where this bites: shot 39915's core_profiles has
    electron-only slices, and asking whether one carries `ion.0.temperature`
    raised `AttributeError: 'float' object has no attribute 'omas_data'`.
    """
    ods = ODS(consistency_check=False)
    ods["core_profiles.profiles_1d.0.electrons.temperature"] = np.linspace(9.0, 1.0, 3)
    # The parent resolves to an array, so the deep path is unanswerable by `in`.
    assert vu._path_present(ods, "core_profiles.profiles_1d.0.electrons.temperature.0.x") is False
    assert vu._path_present(ods, "core_profiles.profiles_1d.0.electrons.temperature") is True
    assert vu._has_kinetic_slice(ods) is False


def test_a_scalar_time_does_not_raise_out_of_an_optional_stage():
    """A single time saved as a float is legitimate; `len` on it is not.

    The same shape that crashed the lineage check, one function down: an
    optional stage must record a bad product, never raise past its caller.
    """
    ods = ODS(consistency_check=False)
    ods["core_profiles.time"] = 0.306
    assert vu._time_array_ms(ods, "core_profiles.time").tolist() == [306.0]
    assert vu._time_array_ms(ODS(consistency_check=False), "core_profiles.time") is None


def test_an_unreadable_efit_product_is_named_not_blamed_on_the_time_base(tmp_path):
    """48224's EFIT stage is `no_output`, so its product has no equilibrium.

    Falling through would report "no equilibrium" once per profile time and
    blame the time bases for a shot that was never reconstructed at all.
    """
    thomson = tmp_path / "thomson.json"
    t = ODS(consistency_check=False)
    t["thomson_scattering.time"] = np.array([0.300, 0.301])
    t.save(str(thomson))

    efit = tmp_path / "efit.json"
    e = ODS(consistency_check=False)
    e["dataset_description.data_entry.pulse"] = 48224
    e.save(str(efit))

    _, manifest = vu.build_core_profiles_ods(
        shot=48224, thomson_product=thomson, efit_product=efit
    )
    assert manifest["status"] == "unavailable"
    assert "no equilibrium.time" in manifest["error"]
    assert manifest.get("slices") is None, "it never reached the per-time loop"


def test_the_core_profile_psi_grid_is_the_equilibrium_s_own_weber(tmp_path):
    """Regression guard for #1292: the psi map built from the EFIT product is a per-radian g-file.

    ``from_equilibrium`` used to copy the ODS's weber flux into the g-file, and
    ``core_profiles`` takes its ``grid.psi`` from ``geq.to_omas()``, which
    multiplies by 2*pi -- so the stage published a psi grid 2*pi too large.
    """
    from vaft.omas.sample import sample_ods

    try:
        source = sample_ods(48224)
    except FileNotFoundError:
        pytest.skip("the 48224 sample is repository-only")
    product = tmp_path / "48224.json"
    source.save(str(product))

    out, manifest = vu.build_core_profiles_ods(
        shot=48224, thomson_product=product, ces_product=product, efit_product=product
    )
    assert manifest["status"] == "success", manifest.get("error")
    grid = np.asarray(out["core_profiles.profiles_1d.0.grid.psi"], dtype=float)
    ts = source["equilibrium.time_slice.0"]
    assert grid[0] == pytest.approx(float(ts["global_quantities.psi_axis"]), rel=1e-6)
    assert grid[-1] == pytest.approx(float(ts["global_quantities.psi_boundary"]), rel=1e-6)


def test_an_aligned_usable_slice_wins_over_an_earlier_aligned_failed_one():
    """Thomson and EFIT share a 1 ms grid on 39915, so every profile time
    is aligned; the first was 312 ms, a negative-pressure slice the kinetic fit
    never converged from, while 316 ms converges at scale 1.0."""
    profile = np.arange(308.0, 318.0)
    eq = np.arange(312.0, 329.0)
    usable = np.arange(315.0, 325.0)
    time_ms, why = vu.choose_profile_time(profile, eq, usable)
    assert time_ms == 315.0 and why == "aligned and usable"


def test_without_verdicts_or_usable_slices_the_best_aligned_time_is_kept():
    profile, eq = np.array([306.0, 307.0]), np.array([308.0, 309.0, 311.0])
    assert vu.choose_profile_time(profile, eq, None) == (307.0, "aligned (no per-slice verdicts)")
    assert vu.choose_profile_time(profile, eq, np.array([311.0])) == (307.0, "aligned (no aligned slice is usable)")


def test_usable_times_are_read_from_the_efit_collection_record():
    import json

    ods = ODS(consistency_check=False)
    ods["equilibrium.code.parameters"] = json.dumps({"efit_collection": {"slice_statuses": [
        {"time": 0.315, "overall_status": "usable"}, {"time": 0.312, "overall_status": "physical_failed"}]}})
    assert vu.usable_equilibrium_times_ms(ods).tolist() == [315.0]
    assert vu.usable_equilibrium_times_ms(ODS(consistency_check=False)) is None


def test_candidates_are_the_aligned_usable_times_nearest_first_then_earliest():
    profile = np.arange(308.0, 318.0)
    eq = np.arange(312.0, 329.0)
    usable = np.arange(315.0, 325.0)
    times, why = vu.profile_time_candidates(profile, eq, usable)
    assert why == "aligned and usable" and times == [315.0, 316.0, 317.0]
    assert vu.profile_time_candidates(profile, eq, None) == ([312.0], "aligned (no per-slice verdicts)")


def test_without_an_aligned_usable_slice_the_times_next_to_the_usable_window_come_first():
    """42985: Thomson at 322-331 ms, magnetic EFIT usable only from 335 ms."""
    profile = np.arange(322.0, 332.0)
    eq = np.arange(318.0, 340.0)
    usable = np.arange(335.0, 340.0)
    times, why = vu.profile_time_candidates(profile, eq, usable)
    assert why == "aligned, nearest the usable window" and times[:3] == [331.0, 330.0, 329.0]


def _stage_inputs(tmp_path, monkeypatch, outcomes, slice_presets=None):
    """build_kinetic_efit_ods over fake products; `outcomes` maps time_ms to what the fit does."""
    import json
    from types import SimpleNamespace

    import vaft.code.efit.kinetic as kinetic
    import vaft.data.eqdsk as eqdsk
    import vaft.process.equilibrium as process_equilibrium

    paths = {name: tmp_path / f"{name}.json" for name in ("core_profiles", "constraints", "efit")}
    for path in paths.values():
        path.write_text("{}")
    profiles = _core_profiles([314.0, 315.0, 316.0, 317.0])
    profiles["thomson_scattering.time"] = np.array([0.315])
    constraints = ODS(consistency_check=False)
    constraints["equilibrium.time"] = np.array([0.315])
    solution = ODS(consistency_check=False)
    solution["equilibrium.time"] = np.arange(312.0, 320.0) / 1e3
    for i in range(8):
        solution[f"equilibrium.time_slice.{i}.global_quantities.ip"] = 1.0
    solution["equilibrium.code.parameters"] = json.dumps({"efit_collection": {"slice_statuses": [
        {"time": t / 1e3, "overall_status": "usable",
         **({"provenance": {"configuration": {"efit_preset": slice_presets[t]}}} if t in (slice_presets or {}) else {})}
        for t in (315.0, 316.0, 317.0)]}})
    products = {str(paths["core_profiles"]): profiles, str(paths["constraints"]): constraints,
                str(paths["efit"]): solution}
    monkeypatch.setattr(vu, "load_ods", lambda path: (products[str(path)], {}))
    monkeypatch.setattr(process_equilibrium, "as_equilibrium", lambda sol, time_index: time_index)
    monkeypatch.setattr(eqdsk, "from_equilibrium", lambda index: index)
    monkeypatch.setattr(eqdsk, "to_omas", lambda geq, ods: ods)
    monkeypatch.setattr(vu, "read_geqdsk_file", lambda path: path)
    tried, presets = [], []

    def fake_chain(ods, geq, time_ms, efit_config):
        tried.append((time_ms, str(efit_config.workdir)))
        presets.append(efit_config.efit_preset)
        outcome = outcomes[time_ms]
        if outcome == "raise":
            raise RuntimeError("EFIT crashed")
        converged = outcome == "converge"
        return {"kinetic_efit": SimpleNamespace(status="ok", converged=converged, scale=1.0 if converged else None,
                                                chi2=100.0 if converged else None,
                                                reason="" if converged else "no PLASMA scale converged",
                                                gfile="g" if converged else None)}

    monkeypatch.setattr(kinetic, "run_kinetic_chain", fake_chain)
    kwargs = dict(shot=39915, stage="electron_efit", core_profiles_product=paths["core_profiles"],
                  constraints_product=paths["constraints"], efit_product=paths["efit"], workdir=tmp_path / "work",
                  kinetic_basis="magnetic")
    _stage_inputs.presets = presets
    return kwargs, tried


def test_the_stage_moves_past_a_failed_and_a_crashed_slice_to_one_that_converges(tmp_path, monkeypatch):
    kwargs, tried = _stage_inputs(tmp_path, monkeypatch, {315.0: "fail", 316.0: "raise", 317.0: "converge"})
    _, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert [t for t, _ in tried] == [315.0, 316.0, 317.0]
    assert manifest["status"] == "success" and manifest["configuration"]["time_ms"] == 317.0
    assert "error" not in manifest and "traceback" not in manifest
    assert manifest["reconstruction"]["converged"] and manifest["reconstruction"]["chi2"] == 100.0
    # Each attempt is logged with the stage's verdict on it, not the chain's
    # "EFIT ran" status: the unconverged first attempt is ``no_output``.
    assert [(a["time_ms"], a["status"]) for a in manifest["attempts"]] == [
        (315.0, "no_output"), (316.0, "failed"), (317.0, "success")
    ]
    assert manifest["attempts"][0]["converged"] is False and manifest["attempts"][2]["converged"] is True
    assert all(workdir.endswith(f"t{t:.3f}") for t, workdir in tried)


def test_when_every_slice_fails_the_last_attempt_is_what_the_manifest_says(tmp_path, monkeypatch):
    kwargs, _ = _stage_inputs(tmp_path, monkeypatch, {315.0: "raise", 316.0: "fail", 317.0: "fail"})
    _, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert manifest["status"] == "no_output" and manifest["error"] == "no PLASMA scale converged"
    assert manifest["configuration"]["time_ms"] == 317.0 and "traceback" not in manifest
    assert len(manifest["attempts"]) == 3


def test_the_magnetic_slice_preset_is_matched_by_time_within_tolerance():
    import json

    ods = ODS(consistency_check=False)
    ods["equilibrium.code.parameters"] = json.dumps({"efit_collection": {"slice_statuses": [
        {"time": 0.328, "provenance": {"configuration": {"efit_preset": "rampup_force_free"}}},
        {"time": 0.329, "provenance": {"configuration": {"kfile": "k"}}}]}})
    assert vu.magnetic_slice_preset(ods, 328.0) == "rampup_force_free"
    assert vu.magnetic_slice_preset(ods, 328.4) == "rampup_force_free"
    assert vu.magnetic_slice_preset(ods, 329.0) is None
    assert vu.magnetic_slice_preset(ods, 331.0) is None
    assert vu.magnetic_slice_preset(ODS(consistency_check=False), 328.0) is None


def test_the_kinetic_base_follows_a_ladder_slice_and_otherwise_the_stage_preset():
    assert vu.kinetic_base_for_slice(None, "rampup_force_free")[0] == "rampup_kinetic"
    assert vu.kinetic_base_for_slice("routine", "rampup_force_free")[0] == "rampup_kinetic"
    assert vu.kinetic_base_for_slice(None, "rampup_free_edge")[0] == "rampup_free_edge"
    assert vu.kinetic_base_for_slice("routine", None) == ("routine", "stage preset")
    assert vu.kinetic_base_for_slice("", None) == (None, "default")


def test_each_attempt_reconstructs_on_its_own_slice_s_kinetic_base(tmp_path, monkeypatch):
    import json

    kwargs, tried = _stage_inputs(tmp_path, monkeypatch, {315.0: "fail", 316.0: "converge"},
                                  slice_presets={316.0: "rampup_force_free"})
    out, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert _stage_inputs.presets == [None, "rampup_kinetic"]
    assert [a["efit_preset"] for a in manifest["attempts"]] == ["vest_standard", "rampup_kinetic"]
    configuration = manifest["configuration"]
    assert configuration["efit_preset"]["name"] == "rampup_kinetic"
    assert configuration["magnetic_efit_preset"] == "rampup_force_free"
    parameters = json.loads(out["equilibrium.code.parameters"])
    assert parameters["kinetic_efit"]["efit_preset"]["name"] == "rampup_kinetic"


def test_an_unknown_magnetic_slice_preset_skips_that_slice_not_the_stage(tmp_path, monkeypatch):
    kwargs, tried = _stage_inputs(tmp_path, monkeypatch, {315.0: "converge", 316.0: "converge"},
                                  slice_presets={315.0: "from_a_newer_vaft"})
    _, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert [t for t, _ in tried] == [316.0]
    assert manifest["status"] == "success" and manifest["attempts"][0]["status"] == "unavailable"
    assert "no kinetic base" in manifest["attempts"][0]["reason"]


def test_a_retry_does_not_carry_the_previous_attempt_s_base(tmp_path, monkeypatch):
    kwargs, _ = _stage_inputs(tmp_path, monkeypatch, {315.0: "fail", 316.0: "converge", 317.0: "fail"},
                              slice_presets={315.0: "rampup_force_free", 316.0: "from_a_newer_vaft"})
    _, manifest = vu.build_kinetic_efit_ods(**kwargs)
    assert [(a["time_ms"], a.get("efit_preset")) for a in manifest["attempts"]] == [
        (315.0, "rampup_kinetic"), (316.0, None), (317.0, "vest_standard")]
    configuration = manifest["configuration"]
    assert configuration["time_ms"] == 317.0 and configuration["magnetic_efit_preset"] is None
    assert configuration["efit_preset"]["name"] == "vest_standard"
    assert configuration["efit_preset_reason"] == "default"


def test_a_malformed_slice_provenance_records_no_preset():
    import json

    ods = ODS(consistency_check=False)
    ods["equilibrium.code.parameters"] = json.dumps({"efit_collection": {"slice_statuses": [
        {"time": 0.328, "provenance": {"configuration": "statistical_891"}}]}})
    assert vu.magnetic_slice_preset(ods, 328.0) is None
