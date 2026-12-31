"""The TGLF-NN surrogate backend.

Three things are under test, and only the first needs a network to exist at all:

* **resolution** -- VAFT vendors no weights, so it must find artifacts the user already
  has, refuse ambiguity rather than choosing a version silently, and say where it
  looked when it finds nothing;
* **the domain audit** -- which runs without ``onnxruntime`` and without a prediction,
  because "does this model apply to this plasma" is the question that comes first;
* **the arithmetic** -- exercised against `data/gacode/tglf_surrogate/synthetic_linear`,
  a ~500-byte two-member ensemble whose answer is hand-computable (see its README).

The upstream models are not fixtures here. Where a test needs them it says so and skips
when they are absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vaft.code.gacode.tglf import TGLFConfig, TGLFInput
from vaft.code.gacode.tglf.surrogate import (
    METADATA_FILES,
    DomainAudit,
    ModelContractError,
    ModelResolutionError,
    SurrogatePrediction,
    TrainingDomainError,
    audit_training_domain,
    available_models,
    build_features,
    ensemble_predict,
    load_metadata,
    parse_model_name,
    resolve_model,
    run_surrogate,
)

SYNTHETIC = Path(__file__).parent / "data" / "gacode" / "tglf_surrogate" / "synthetic_linear"


def isolated(tmp_path, **overrides) -> dict:
    """An environment with no model roots, so a test sees only what it creates."""
    environment = {"JULIA_DEPOT_PATH": str(tmp_path / "no-julia-depot")}
    environment.update(overrides)
    return environment


def local_input(**overrides) -> TGLFInput:
    """A minimal two-species local input; the fields tests vary are keywords."""
    values = dict(
        rho=0.5,
        rmin_loc=1.0, rmaj_loc=3.0, drmajdx_loc=0.0, zmaj_loc=0.0, dzmajdx_loc=0.0,
        q_loc=3.0, q_prime_loc=16.0, p_prime_loc=0.0,
        kappa_loc=1.0, s_kappa_loc=0.0, delta_loc=0.0, s_delta_loc=0.0,
        zeta_loc=0.0, s_zeta_loc=0.0,
        zs=np.array([-1.0, 1.0]), mass=np.array([2.7e-4, 1.0]),
        as_=np.array([1.0, 1.0]), taus=np.array([1.0, 1.0]),
        rlns=np.array([1.0, 1.0]), rlts=np.array([3.0, 3.0]),
        betae=10.0, xnue=1.0, zeff=1.0, debye=1.0, sign_bt=1.0, sign_it=1.0,
    )
    values.update(overrides)
    return TGLFInput(**values)


def write_model(
    directory: Path,
    *,
    xnames=("Q_LOC", "RMIN_LOC"),
    ynames=("OUT_Q_elec",),
    xm=(0.0, 0.0),
    xsigma=(1.0, 1.0),
    ym=(0.0,),
    ysigma=(1.0,),
    members=("a.onnx", "b.onnx"),
    payload=b"not a real graph",
) -> Path:
    """A model directory shaped like upstream's, for the paths that never run a graph."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, values in (
        ("xnames.txt", xnames), ("ynames.txt", ynames),
        ("xm.txt", xm), ("xsigma.txt", xsigma), ("ym.txt", ym), ("ysigma.txt", ysigma),
    ):
        (directory / name).write_text("\n".join(str(value) for value in values) + "\n")
    for member in members:
        (directory / member).write_bytes(payload)
    return directory


# --------------------------------------------------------------------------
# what the upstream naming convention states
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, sat_rule, electromagnetic, devices, tags",
    [
        ("sat3_em_d3d+mastu+nstx_azf-1", 3, True, ("d3d", "mastu", "nstx"), ("azf-1",)),
        ("sat1_es_ukstep_azf-1", 1, False, ("ukstep",), ("azf-1",)),
        ("sat0quench_em_mastu_azf+1", 0, True, ("mastu",), ("quench", "azf+1")),
        ("sat1geo_es_nstx_azf-1", 1, False, ("nstx",), ("geo", "azf-1")),
        ("sat1_em_fpp_d3d", 1, True, ("fpp", "d3d"), ()),
        ("sat3_em_d3d_azf-1_withnegD", 3, True, ("d3d",), ("azf-1", "withnegD")),
    ],
)
def test_the_model_name_is_read_for_the_physics_it_states(
    name, sat_rule, electromagnetic, devices, tags
):
    parsed = parse_model_name(name)
    assert parsed["sat_rule"] == sat_rule
    assert parsed["electromagnetic"] is electromagnetic
    assert parsed["devices"] == devices
    assert parsed["tags"] == tags


def test_a_name_that_states_no_physics_claims_none():
    """A parsed filename must not become a physics claim it never made."""
    parsed = parse_model_name("synthetic_linear")
    assert parsed["sat_rule"] is None
    assert parsed["electromagnetic"] is None
    assert parsed["devices"] == ()


def test_identity_records_that_the_physics_came_from_the_name(tmp_path):
    identity = resolve_model(write_model(tmp_path / "sat3_em_mastu_azf-1"))
    assert identity.sat_rule == 3
    assert identity.devices == ("mastu",)
    assert "name" in identity.physics_source


# --------------------------------------------------------------------------
# resolution
# --------------------------------------------------------------------------


def test_an_explicit_directory_resolves_and_is_hashed(tmp_path):
    """The digest covers the normalisation too: the moments are part of the model."""
    directory = write_model(tmp_path / "family", members=("m1.onnx", "m2.onnx"))
    identity = resolve_model(directory)
    assert identity.resolved_by == "explicit path"
    assert identity.members == ("m1.onnx", "m2.onnx")
    assert set(identity.sha256) == {"m1.onnx", "m2.onnx", *METADATA_FILES}
    assert len(identity.sha256["m1.onnx"]) == 64


def test_copies_differing_only_in_their_normalisation_are_refused(tmp_path):
    """Same weights read through different moments is a different model.

    Upstream's `models/SEMVER` calls a patch bump "training data / space ... updated",
    which is exactly a change to these files and to nothing else.
    """
    write_model(tmp_path / "a" / "models" / "family", payload=b"same weights")
    write_model(
        tmp_path / "b" / "models" / "family", payload=b"same weights", xm=(0.0, 1.0),
    )
    with pytest.raises(ModelResolutionError, match="not the same bytes"):
        resolve_model(
            "family",
            model_dir=tmp_path / "a" / "models",
            env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(tmp_path / "b")),
        )


def test_the_upstream_version_is_recorded_on_the_route_the_readme_recommends(tmp_path):
    checkout = tmp_path / "checkout"
    write_model(checkout / "models" / "family")
    (checkout / "Project.toml").write_text('name = "TurbulentTransport"\nversion = "9.9.9"\n')
    identity = resolve_model(
        "family", env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(checkout))
    )
    assert identity.resolved_by == "TURBULENTTRANSPORTHOME"
    assert identity.upstream_version == "9.9.9"


def test_a_configured_model_directory_resolves_by_name(tmp_path):
    write_model(tmp_path / "models" / "family")
    identity = resolve_model(
        "family", model_dir=tmp_path / "models", env=isolated(tmp_path)
    )
    assert identity.resolved_by == "model directory"


@pytest.mark.parametrize("variable", ["TURBULENTTRANSPORTHOME", "TURBULENTTRANSPORT_ROOT"])
def test_the_environment_root_resolves_by_name(tmp_path, variable):
    """VAFT's own ``<CODE>HOME`` spelling, with the issue's ``_ROOT`` form accepted."""
    write_model(tmp_path / "checkout" / "models" / "family")
    identity = resolve_model(
        "family", env=isolated(tmp_path, **{variable: str(tmp_path / "checkout")})
    )
    assert identity.resolved_by == variable


def test_a_missing_model_names_every_place_that_was_searched(tmp_path):
    write_model(tmp_path / "models" / "other")
    with pytest.raises(ModelResolutionError) as error:
        resolve_model("absent", model_dir=tmp_path / "models", env=isolated(tmp_path))
    message = str(error.value)
    assert str(tmp_path / "models") in message
    assert "TURBULENTTRANSPORTHOME" in message
    assert "other" in message, "the resolvable names are the actionable part"


def test_a_directory_without_the_normalisation_files_is_refused(tmp_path):
    directory = tmp_path / "family"
    directory.mkdir()
    (directory / "m.onnx").write_bytes(b"x")
    with pytest.raises(ModelResolutionError, match="xnames.txt"):
        resolve_model(directory)


def test_a_bson_only_family_says_so_rather_than_resolving_empty(tmp_path):
    """Upstream ships most families as Julia .bson; those have no ONNX to run."""
    directory = write_model(tmp_path / "family", members=())
    with pytest.raises(ModelResolutionError, match="bson"):
        resolve_model(directory)


def test_identical_copies_in_two_roots_resolve_and_record_the_other(tmp_path):
    for root in ("a", "b"):
        write_model(tmp_path / root / "models" / "family", payload=b"same bytes")
    identity = resolve_model(
        "family",
        model_dir=tmp_path / "a" / "models",
        env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(tmp_path / "b")),
    )
    assert identity.directory == str(tmp_path / "a" / "models" / "family")
    assert identity.alternatives == (str(tmp_path / "b" / "models" / "family"),)


def test_two_different_models_sharing_a_name_are_refused_not_chosen_between(tmp_path):
    """A Julia depot carries several installed versions; upstream's SEMVER says a
    version bump can change the training set behind an unchanged family name."""
    write_model(tmp_path / "a" / "models" / "family", payload=b"version one")
    write_model(tmp_path / "b" / "models" / "family", payload=b"version two")
    with pytest.raises(ModelResolutionError) as error:
        resolve_model(
            "family",
            model_dir=tmp_path / "a" / "models",
            env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(tmp_path / "b")),
        )
    message = str(error.value)
    assert str(tmp_path / "a" / "models" / "family") in message
    assert str(tmp_path / "b" / "models" / "family") in message


def test_a_bare_name_stays_a_name_beside_a_folder_that_shares_it(tmp_path, monkeypatch):
    """A stray directory in the working tree must not shadow a family name."""
    (tmp_path / "family").mkdir()  # not a model: no normalisation files
    write_model(tmp_path / "models" / "family")
    monkeypatch.chdir(tmp_path)
    identity = resolve_model(
        "family", model_dir=tmp_path / "models", env=isolated(tmp_path)
    )
    assert identity.resolved_by == "model directory"


def test_available_models_answers_what_a_name_would_resolve_to(tmp_path):
    write_model(tmp_path / "a" / "models" / "family", payload=b"first")
    write_model(tmp_path / "b" / "models" / "family", payload=b"second")
    write_model(tmp_path / "b" / "models" / "only-in-b")
    found = available_models(
        model_dir=tmp_path / "a" / "models",
        env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(tmp_path / "b")),
    )
    assert found["family"] == tmp_path / "a" / "models" / "family"
    assert found["only-in-b"] == tmp_path / "b" / "models" / "only-in-b"


#: The header macOS writes at the start of every AppleDouble ``._`` sidecar.
APPLEDOUBLE = bytes((0x00, 0x05, 0x16, 0x07, 0x00, 0x02, 0x00, 0x00))


def add_appledouble_sidecars(directory: Path) -> None:
    """What a macOS copy to exFAT leaves beside every file it writes."""
    for path in sorted(directory.iterdir()):
        (directory / f"._{path.name}").write_bytes(APPLEDOUBLE + b"\x00" * 74 + b"Mac OS X")


def test_appledouble_sidecars_are_neither_members_nor_digested(tmp_path):
    clean = resolve_model(write_model(tmp_path / "clean" / "family", members=("m1.onnx", "m2.onnx")))
    copied = write_model(tmp_path / "exfat" / "family", members=("m1.onnx", "m2.onnx"))
    add_appledouble_sidecars(copied)
    identity = resolve_model(copied)
    assert identity.members == ("m1.onnx", "m2.onnx")
    assert identity.sha256 == clean.sha256


def test_a_family_holding_only_appledouble_sidecars_has_no_member(tmp_path):
    directory = write_model(tmp_path / "family", members=())
    (directory / "._m1.onnx").write_bytes(APPLEDOUBLE)
    with pytest.raises(ModelResolutionError, match="bson"):
        resolve_model(directory)


@pytest.mark.parametrize(
    "name, payload",
    [
        ("._m.onnx", b"not a real graph"),             # genuine ._ name, no header
        ("._m.onnx", APPLEDOUBLE[:4] + b"\x00\x01\x00\x00"),  # wrong version
        ("._m.onnx", APPLEDOUBLE[:7]),                 # truncated header
        ("._m.onnx", b""),
        (".m.onnx", APPLEDOUBLE),                      # hidden, but not a ._ sidecar
        ("m._onnx.onnx", APPLEDOUBLE),                 # header without the prefix
    ],
)
def test_only_a_confirmed_appledouble_header_is_skipped(tmp_path, name, payload):
    directory = write_model(tmp_path / "family", members=("a.onnx",))
    (directory / name).write_bytes(payload)
    identity = resolve_model(directory)
    assert identity.members == tuple(sorted(("a.onnx", name)))
    assert name in identity.sha256


def test_an_unreadable_dot_underscore_member_fails_closed(tmp_path):
    directory = write_model(tmp_path / "family", members=("a.onnx",))
    (directory / "._a.onnx").mkdir()  # opening it for reading raises OSError
    with pytest.raises(ModelResolutionError, match="AppleDouble"):
        resolve_model(directory)


def test_a_copy_with_appledouble_sidecars_is_the_same_model_in_another_root(tmp_path):
    for root in ("a", "b"):
        write_model(tmp_path / root / "models" / "family", payload=b"same bytes")
    add_appledouble_sidecars(tmp_path / "b" / "models" / "family")
    for model_root, home in (("a", "b"), ("b", "a")):
        identity = resolve_model(
            "family",
            model_dir=tmp_path / model_root / "models",
            env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(tmp_path / home)),
        )
        assert identity.members == ("a.onnx", "b.onnx")
        assert identity.directory == str(tmp_path / model_root / "models" / "family")
        assert identity.alternatives == (str(tmp_path / home / "models" / "family"),)


def test_a_differing_copy_is_still_refused_beside_appledouble_sidecars(tmp_path):
    write_model(tmp_path / "a" / "models" / "family", payload=b"version one")
    write_model(tmp_path / "b" / "models" / "family", payload=b"version two")
    add_appledouble_sidecars(tmp_path / "b" / "models" / "family")
    with pytest.raises(ModelResolutionError, match="not the same bytes"):
        resolve_model(
            "family",
            model_dir=tmp_path / "a" / "models",
            env=isolated(tmp_path, TURBULENTTRANSPORTHOME=str(tmp_path / "b")),
        )


@pytest.mark.parametrize("environment", [{}, {"TURBULENTTRANSPORTHOME": "/nonexistent"}])
def test_a_passed_environment_isolates_the_julia_depot_too(environment):
    """``env=`` that the depot search reached past would be a half-truth.

    Neither of these names ``JULIA_DEPOT_PATH`` or ``HOME``, and the machine running
    this very likely has a real depot holding that family.
    """
    with pytest.raises(ModelResolutionError):
        resolve_model("sat3_em_d3d+mastu_azf-1", env=environment)


# --------------------------------------------------------------------------
# the feature vector
# --------------------------------------------------------------------------


def test_features_follow_the_models_own_order_and_log_convention(tmp_path):
    metadata = load_metadata(
        resolve_model(write_model(
            tmp_path / "family",
            xnames=("BETAE_log10", "Q_LOC"), xm=(0.0, 0.0), xsigma=(1.0, 1.0),
        ))
    )
    values, _ = build_features(local_input(betae=100.0, q_loc=7.0), metadata)
    assert values == pytest.approx([2.0, 7.0])


def test_a_channel_no_tglf_key_supplies_is_refused_not_filled(tmp_path):
    """A NaN feature normalises to NaN and the network answers anyway."""
    metadata = load_metadata(resolve_model(write_model(
        tmp_path / "family", xnames=("Q_LOC", "NO_SUCH_KEY"),
    )))
    with pytest.raises(ModelContractError, match="NO_SUCH_KEY"):
        build_features(local_input(), metadata)


def test_a_non_finite_plain_channel_is_not_blamed_on_the_log_transform(tmp_path):
    """ZEFF is never logged; a message about logarithms sends the reader elsewhere."""
    metadata = load_metadata(resolve_model(write_model(
        tmp_path / "family", xnames=("ZEFF", "Q_LOC"),
    )))
    with pytest.raises(ModelContractError) as error:
        build_features(local_input(zeff=float("nan")), metadata)
    assert "ZEFF (ZEFF=nan)" in str(error.value)
    assert "log10 of ZEFF" not in str(error.value)


def test_a_density_fraction_record_is_matched_despite_its_field_spelling(tmp_path):
    """The array is `as_`, not `as`; a candidate list that missed it would say nothing."""
    metadata = load_metadata(resolve_model(write_model(
        tmp_path / "family", xnames=("AS_2", "Q_LOC"),
    )))
    absent = {"kind": "unavailable", "reason": "no ion density fractions on the profile"}
    _, assumed = build_features(local_input(provenance={"as_": absent}), metadata)
    assert assumed == ("AS_2",)


def test_a_non_positive_value_under_the_log_transform_is_refused(tmp_path):
    metadata = load_metadata(resolve_model(write_model(
        tmp_path / "family", xnames=("XNUE_log10", "Q_LOC"),
    )))
    with pytest.raises(ModelContractError, match="XNUE_log10"):
        build_features(local_input(xnue=0.0), metadata)


def test_a_feature_resting_on_an_unavailable_quantity_is_reported(tmp_path):
    """The native run writes the same default; the surrogate must not hide it."""
    metadata = load_metadata(resolve_model(write_model(
        tmp_path / "family", xnames=("VEXB_SHEAR", "Q_LOC"),
    )))
    absent = {"kind": "unavailable", "reason": "no w0 on the profile"}
    _, assumed = build_features(
        local_input(provenance={"vexb_shear": absent}), metadata
    )
    assert assumed == ("VEXB_SHEAR",)


def test_a_two_stage_correction_network_is_refused_with_its_reason(tmp_path):
    """The ``*_gknn*`` families take a base model's fluxes as inputs."""
    directory = write_model(
        tmp_path / "family_gknn31",
        xnames=("Q_LOC", "OUT_Q_elec"), xm=(0.0, 0.0), xsigma=(1.0, 1.0),
    )
    with pytest.raises(ModelContractError, match="two-stage"):
        load_metadata(resolve_model(directory))


def test_a_normalisation_that_does_not_match_its_names_is_refused(tmp_path):
    with pytest.raises(ModelContractError, match="inconsistent"):
        load_metadata(resolve_model(write_model(
            tmp_path / "family", xnames=("Q_LOC", "RMIN_LOC"), xm=(0.0,), xsigma=(1.0,),
        )))


def test_a_zero_sigma_channel_is_refused_because_no_z_score_exists(tmp_path):
    with pytest.raises(ModelContractError, match="sigma is zero"):
        load_metadata(resolve_model(write_model(
            tmp_path / "family", xnames=("Q_LOC", "RMIN_LOC"), xsigma=(1.0, 0.0),
        )))


# --------------------------------------------------------------------------
# the domain audit -- no onnxruntime, no prediction
# --------------------------------------------------------------------------


def audited(tmp_path, *, threshold=3.0, **input_overrides) -> DomainAudit:
    identity = resolve_model(write_model(
        tmp_path / "family",
        xnames=("Q_LOC", "RMIN_LOC"), xm=(2.0, 0.5), xsigma=(0.5, 0.25),
    ))
    return audit_training_domain(
        local_input(**input_overrides), identity, load_metadata(identity),
        threshold=threshold,
    )


def test_the_audit_is_the_standard_deviation_distance_from_the_training_mean(tmp_path):
    audit = audited(tmp_path, q_loc=3.0, rmin_loc=1.0)
    assert audit.z_scores["Q_LOC"] == pytest.approx(2.0)
    assert audit.z_scores["RMIN_LOC"] == pytest.approx(2.0)
    assert audit.max_abs_z == pytest.approx(2.0)
    assert audit.in_domain is True


def test_violations_are_listed_worst_first(tmp_path):
    audit = audited(tmp_path, q_loc=4.0, rmin_loc=2.0)  # z = 4 and 6
    assert audit.violations == ("RMIN_LOC", "Q_LOC")
    assert audit.in_domain is False


def test_the_threshold_is_what_decides_and_it_is_honoured(tmp_path):
    assert audited(tmp_path, q_loc=4.0, threshold=3.0).in_domain is False
    assert audited(tmp_path, q_loc=4.0, threshold=5.0).in_domain is True


def test_a_non_positive_threshold_is_a_programming_error(tmp_path):
    with pytest.raises(ValueError):
        audited(tmp_path, threshold=0.0)


def test_the_audit_never_claims_to_be_a_containment_test(tmp_path):
    """True min/max bounds ship only inside the Julia .bson, not beside the ONNX."""
    audit = audited(tmp_path)
    assert audit.bounds_available is False
    assert "sigma" in audit.measure or "deviation" in audit.measure


def test_the_summary_names_the_offending_inputs(tmp_path):
    summary = audited(tmp_path, q_loc=4.0, rmin_loc=2.0).summary()
    assert "RMIN_LOC" in summary and "Q_LOC" in summary


def test_importing_the_surrogate_does_not_import_onnxruntime():
    """The ML runtime stays optional and unimported."""
    import subprocess
    import sys

    completed = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import vaft.code.gacode.tglf.surrogate as s;"
            " print('onnxruntime' in sys.modules)",
        ],
        capture_output=True, text=True, check=True,
    )
    assert completed.stdout.strip() == "False"


# --------------------------------------------------------------------------
# the arithmetic, against a hand-computable ensemble
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic():
    pytest.importorskip("onnxruntime")
    identity = resolve_model(SYNTHETIC)
    return identity, load_metadata(identity)


def test_the_ensemble_reproduces_the_fixtures_hand_computed_answer(synthetic):
    identity, metadata = synthetic
    features = np.array([3.0, 1.0, 1.0])  # z = [2, 2, 1]; see the fixture README
    mean, spread = ensemble_predict(features, identity, metadata)
    assert mean["OUT_Q_elec"] == pytest.approx(4.5, abs=1e-5)
    assert mean["OUT_Q_ions"] == pytest.approx(1.125, abs=1e-5)
    assert spread["OUT_Q_elec"] == pytest.approx(1.5, abs=1e-5)
    assert spread["OUT_Q_ions"] == pytest.approx(0.375, abs=1e-5)


def test_a_feature_vector_of_the_wrong_length_is_refused(synthetic):
    identity, metadata = synthetic
    with pytest.raises(ModelContractError, match="3 inputs"):
        ensemble_predict(np.array([1.0, 2.0]), identity, metadata)


def test_a_run_outside_the_training_distribution_is_refused_by_default(synthetic):
    identity, _ = synthetic
    with pytest.raises(TrainingDomainError) as error:
        run_surrogate(local_input(q_loc=99.0), SYNTHETIC)
    assert error.value.audit.violations[0] == "Q_LOC"
    assert "allow_extrapolation" in str(error.value)


def test_an_extrapolated_prediction_is_returned_marked_not_qualified(synthetic):
    prediction = run_surrogate(local_input(q_loc=99.0), SYNTHETIC, allow_extrapolation=True)
    assert isinstance(prediction, SurrogatePrediction)
    assert prediction.qualified is False
    assert prediction.provenance["extrapolation_allowed"] is True
    assert prediction.provenance["training_bounds_available"] is False
    assert np.isfinite(prediction.outputs["OUT_Q_elec"]), (
        "the point is that the network answers confidently; qualified is what says not to"
    )


def test_an_in_domain_prediction_is_qualified_and_matches_the_ensemble(synthetic):
    identity, metadata = synthetic
    prediction = run_surrogate(local_input(q_loc=3.0, rmin_loc=1.0, betae=10.0), SYNTHETIC)
    assert prediction.qualified is True
    assert prediction.outputs["OUT_Q_elec"] == pytest.approx(4.5, abs=1e-5)
    assert prediction.model.ensemble_size == 2
    assert prediction.provenance["sha256"] == dict(identity.sha256)


def test_the_saturation_rule_the_run_asked_for_is_recorded_against_the_models_own(
    tmp_path, synthetic
):
    """Fidelity, not domain: SAT_RULE is no input channel, so the audit cannot see it.

    A SAT3-trained network standing in for a SAT1 run is a real mismatch and belongs in
    the provenance -- but not in ``qualified``, which is
    about whether the *input* was one the model was trained for.
    """
    import shutil

    target = tmp_path / "sat2_em_d3d_azf-1"
    shutil.copytree(SYNTHETIC, target)

    matched = run_surrogate(local_input(), target, config=TGLFConfig(sat_rule=2))
    assert matched.provenance["requested_sat_rule"] == 2
    assert matched.provenance["sat_rule_matches_model"] is True

    mismatched = run_surrogate(local_input(), target, config=TGLFConfig(sat_rule=1))
    assert mismatched.provenance["sat_rule_matches_model"] is False
    assert mismatched.qualified is True
    # The plasma-formalism record names the trained variant, never the request.
    record = mismatched.provenance["plasma_formalism"]
    assert record["extensions"]["sat_rule"] == 2 and record["field_model"] == "electromagnetic"
    assert record["solver"] == "tglf-nn" and record["extensions"]["realization"] == "learned_surrogate"


def test_a_model_whose_name_states_no_rule_claims_no_match_either_way(synthetic):
    prediction = run_surrogate(local_input(), SYNTHETIC, config=TGLFConfig(sat_rule=1))
    assert prediction.provenance["sat_rule_matches_model"] is None


def test_relative_spread_does_not_report_zero_where_the_ratio_is_undefined():
    prediction = SurrogatePrediction(
        outputs={"a": 0.0, "b": 2.0},
        uncertainty={"a": 0.5, "b": 1.0},
        model=resolve_model(SYNTHETIC),
        domain=DomainAudit(model="x", z_scores={}, threshold=3.0, violations=(), max_abs_z=0.0),
        features={},
    )
    spread = prediction.relative_spread()
    assert spread["a"] == float("inf")
    assert spread["b"] == pytest.approx(0.5)


# --------------------------------------------------------------------------
# against the real upstream models, when the machine has them
#
# These are the tests that answer whether a public model
# qualifies for VEST -- and they are the reason the audit exists. They need artifacts
# VAFT does not vendor, so they skip rather than fail when those are absent.
# --------------------------------------------------------------------------

UPSTREAM = available_models()
D3D_FAMILY = "sat3_em_d3d+mastu+nstx_azf-1"

requires_upstream = pytest.mark.skipif(
    D3D_FAMILY not in UPSTREAM,
    reason="needs a TurbulentTransport.jl checkout; VAFT vendors no model weights",
)

SAMPLE = None
try:  # pragma: no cover - depends on the repository-only sample being present
    from vaft.data.resources import data_path

    _candidate = Path(data_path("kineticEfit/ods_48224_300ms.json"))
    SAMPLE = _candidate if _candidate.exists() else None
except Exception:
    SAMPLE = None

requires_sample = pytest.mark.skipif(
    SAMPLE is None, reason="the packaged 48224 kinetic sample is a repository-only asset"
)


@pytest.fixture(scope="module")
def vest_local():
    from omas import load_omas_json

    from vaft.code.gacode.inputs import prepare_gacode_profile
    from vaft.code.gacode.tglf import prepare_tglf_input

    ods = load_omas_json(str(SAMPLE), consistency_check=False)
    profile = prepare_gacode_profile(ods, rho_max=0.95, z_eff=2.0, impurity="C")
    return prepare_tglf_input(profile, 0.5)


@requires_upstream
def test_upstreams_own_sample_is_in_domain_for_the_model_trained_on_it():
    """The oracle for the feature convention.

    ``test/data/sample_input.tglf`` is upstream's DIII-D case, and this family was
    trained on DIII-D among others. If the log transform, the key naming or the
    channel order were wrong, that sample would not land inside its own training
    distribution -- ``BETAE_log10`` alone would be tens of sigma out.
    """
    from vaft.code.gacode.tglf.surrogate.resolver import load_metadata as _load

    directory = UPSTREAM[D3D_FAMILY]
    sample = directory.parent.parent / "test" / "data" / "sample_input.tglf"
    if not sample.is_file():
        pytest.skip("this checkout carries no sample_input.tglf")

    keys = {}
    for line in sample.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "=" in line:
            name, _, raw = line.partition("=")
            try:
                keys[name.strip()] = float(raw)
            except ValueError:
                continue

    identity = resolve_model(directory)
    metadata = _load(identity)
    values = np.array([
        np.log10(keys[name[: -len("_log10")]]) if name.endswith("_log10") else keys[name]
        for name in metadata.xnames
    ])
    z = (values - metadata.xm) / metadata.xsigma
    assert np.max(np.abs(z)) < 3.0, (
        f"upstream's own sample is out of its own training distribution on "
        f"{[metadata.xnames[i] for i in np.where(np.abs(z) >= 3.0)[0]]}; the feature "
        f"convention is wrong"
    )


@requires_upstream
@requires_sample
def test_no_public_model_has_the_ces_sample_in_domain_and_the_temperature_ratio_is_why(vest_local):
    """A number is not qualification -- on ONE slice.

    Every public TGLF-NN family was trained where the ions are about as hot as the
    electrons. This sample (48224, 300 ms, r/a = 0.5) carries a CES-measured ion
    temperature an order of magnitude below T_e, which is what ``TAUS`` measures,
    so no agreement in the other thirty inputs makes any of these models applicable
    to *it*.

    This is a statement about this slice and its T_i, not about VEST: the pipeline
    assumes T_i = T_e where no T_i is measured, and the magnetics pressure partition
    gives T_i/T_e near or above one. The population verdict, under each T_i
    scenario, is ``workflow/transport_atlas/audit_tglf_nn.py``'s.
    """
    from vaft.code.gacode.tglf.surrogate.resolver import load_metadata as _load

    audited_families = 0
    for name, directory in UPSTREAM.items():
        identity = resolve_model(directory)
        try:
            metadata = _load(identity)
            audit = audit_training_domain(vest_local, identity, metadata)
        except ModelContractError:
            continue  # two-stage families and differing input conventions
        audited_families += 1
        assert not audit.in_domain, f"{name} unexpectedly reports VEST in domain"
        assert any(entry.startswith("TAUS") for entry in audit.violations), (
            f"{name} is out of domain on {audit.violations}, but not on the "
            f"temperature ratio; the physics reason has changed and this test's "
            f"claim needs rechecking"
        )
    assert audited_families >= 3, "too few families audited for the claim to mean much"


@requires_upstream
@requires_sample
def test_running_a_public_model_on_vest_refuses_before_it_predicts(vest_local):
    with pytest.raises(TrainingDomainError) as error:
        run_surrogate(vest_local, D3D_FAMILY)
    assert any(name.startswith("TAUS") for name in error.value.audit.violations)


@requires_upstream
@requires_sample
def test_the_ensemble_disagrees_with_itself_where_it_was_never_trained(vest_local):
    """The spread is not calibrated, but it is not blind either."""
    prediction = run_surrogate(vest_local, D3D_FAMILY, allow_extrapolation=True)
    spread = prediction.relative_spread()
    assert max(spread.values()) > 0.5, (
        f"an out-of-domain prediction whose members agree to within "
        f"{max(spread.values()):.0%} would leave nothing at all to warn on"
    )


# --------------------------------------------------------------------------
# the true training range, when it has been exported beside the ensemble
# --------------------------------------------------------------------------


def _with_bounds(tmp_path, rows, name="sat2_em_d3d_azf-1"):
    """The synthetic ensemble plus an ``xbounds.txt`` (Q_LOC, RMIN_LOC, BETAE_log10)."""
    import shutil

    target = tmp_path / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SYNTHETIC, target)
    (target / "xbounds.txt").write_text("\n".join(" ".join(str(v) for v in row) for row in rows) + "\n")
    return target


#: Q_LOC in [1, 4], RMIN_LOC in [0, 2], BETAE_log10 in [-3, 3]: z-threshold 3 allows Q_LOC
#: up to 3.5, so Q_LOC = 4.5 is outside the range but within 5 sigma, and Q_LOC = 3.4 is
#: inside both.
BOUNDS = ((1.0, 4.0), (0.0, 2.0), (-3.0, 3.0))


def test_an_exported_training_range_is_read_and_enters_the_models_digest(tmp_path):
    target = _with_bounds(tmp_path, BOUNDS)
    identity = resolve_model(target)
    metadata = load_metadata(identity)
    assert metadata.xbounds.shape == (3, 2)
    assert np.allclose(metadata.xbounds[0], (1.0, 4.0))
    assert "xbounds.txt" in identity.sha256, "the bounds change the verdict, so they define the model"


def test_without_an_exported_range_containment_is_unknown_not_assumed():
    identity = resolve_model(SYNTHETIC)
    audit = audit_training_domain(local_input(q_loc=3.0), identity, load_metadata(identity))
    assert audit.bounds_available is False
    assert audit.contained is None and audit.bound_positions == {}
    assert audit.applicable == audit.in_domain


def test_an_input_inside_the_range_reports_its_position_on_it(tmp_path):
    target = _with_bounds(tmp_path, BOUNDS)
    identity = resolve_model(target)
    audit = audit_training_domain(local_input(q_loc=3.4, rmin_loc=1.0, betae=10.0),
                                  identity, load_metadata(identity))
    assert audit.bounds_available and audit.contained is True and audit.applicable
    assert audit.bound_positions["Q_LOC"] == pytest.approx((3.4 - 1.0) / 3.0)
    assert audit.bound_positions["BETAE_log10"] == pytest.approx((1.0 + 3.0) / 6.0)
    assert "inside the training range" in audit.summary()


def test_outside_the_range_but_within_the_z_threshold_is_not_applicable(tmp_path):
    """The case the z-score alone cannot see: 5 sigma is allowed, 4.5 > max is not."""
    target = _with_bounds(tmp_path, BOUNDS)
    identity = resolve_model(target)
    audit = audit_training_domain(local_input(q_loc=4.5, rmin_loc=1.0, betae=10.0), identity,
                                  load_metadata(identity), threshold=6.0)
    assert audit.in_domain is True
    assert audit.contained is False and audit.applicable is False
    assert audit.bound_violations == ("Q_LOC",)
    assert audit.bound_positions["Q_LOC"] == pytest.approx(3.5 / 3.0)
    assert "outside the training range" in audit.summary()


def test_a_run_outside_the_range_is_refused_and_an_allowed_one_is_unqualified(tmp_path):
    pytest.importorskip("onnxruntime")
    target = _with_bounds(tmp_path, BOUNDS)
    local = local_input(q_loc=4.5, rmin_loc=1.0, betae=10.0)
    with pytest.raises(TrainingDomainError) as error:
        run_surrogate(local, target, threshold=6.0)
    assert error.value.audit.bound_violations == ("Q_LOC",)
    prediction = run_surrogate(local, target, threshold=6.0, allow_extrapolation=True)
    assert prediction.qualified is False
    assert prediction.provenance["training_bounds_available"] is True


@pytest.mark.parametrize("rows, match", [
    (((1.0, 4.0), (0.0, 2.0)), "shape"),
    (((4.0, 1.0), (0.0, 2.0), (-3.0, 3.0)), "min above its max"),
])
def test_a_malformed_training_range_is_refused(tmp_path, rows, match):
    target = _with_bounds(tmp_path, rows)
    with pytest.raises(ModelContractError, match=match):
        load_metadata(resolve_model(target))


def test_an_odd_count_of_bounds_is_refused(tmp_path):
    target = _with_bounds(tmp_path, BOUNDS)
    (target / "xbounds.txt").write_text("1 4\n0 2\n-3\n")
    with pytest.raises(ModelContractError, match="pair"):
        load_metadata(resolve_model(target))


def test_an_exported_copy_beside_the_original_resolves_to_the_copy(tmp_path):
    """The exporter needs the depot, so both roots always exist: same network, more file."""
    import shutil

    name = "sat2_em_d3d_azf-1"
    plain = tmp_path / "depot" / "models"
    plain.mkdir(parents=True)
    shutil.copytree(SYNTHETIC, plain / name)
    exported = tmp_path / "export"
    (exported / "models").mkdir(parents=True)
    _with_bounds(exported / "models", BOUNDS, name=name)

    identity = resolve_model(name, model_dir=plain, env={"TURBULENTTRANSPORTHOME": str(exported)})
    assert Path(identity.directory) == exported / "models" / name
    assert identity.alternatives == (str(plain / name),)
    assert load_metadata(identity).xbounds is not None

    # two exports of the same network with different bounds are still a choice to refuse
    other = tmp_path / "other" / "models"
    other.mkdir(parents=True)
    _with_bounds(other, ((0.0, 9.0), (0.0, 2.0), (-3.0, 3.0)), name=name)
    with pytest.raises(ModelResolutionError, match="different training bounds"):
        resolve_model(name, model_dir=other, env={"TURBULENTTRANSPORTHOME": str(exported)})


def test_a_violation_is_marked_as_past_the_data_only_when_the_edge_is_not_the_clip(tmp_path):
    """Upstream clips its bounds at xm +/- 3.3 xsigma; Q_LOC has xm 2.0, xsigma 0.5."""
    from vaft.code.gacode.tglf.surrogate import UPSTREAM_BOUND_CLIP_SIGMA

    clip = (2.0 - UPSTREAM_BOUND_CLIP_SIGMA * 0.5, 2.0 + UPSTREAM_BOUND_CLIP_SIGMA * 0.5)
    local = local_input(q_loc=4.5, rmin_loc=1.0, betae=10.0)
    clipped = _with_bounds(tmp_path / "a", (clip, (0.0, 2.0), (-3.0, 3.0)))
    audit = audit_training_domain(local, resolve_model(clipped), load_metadata(resolve_model(clipped)))
    assert audit.bound_violations == ("Q_LOC",) and audit.bound_violations_at_data_edge == ()

    data = _with_bounds(tmp_path / "b", ((1.0, 3.0), (0.0, 2.0), (-3.0, 3.0)))
    audit = audit_training_domain(local, resolve_model(data), load_metadata(resolve_model(data)))
    assert audit.bound_violations_at_data_edge == ("Q_LOC",), "the data ended at z = +2"


def test_bounds_that_exclude_their_own_training_mean_are_reported_not_used(tmp_path):
    """RMIN_LOC has xm 0.5; bounds [0.6, 2] describe some other data."""
    target = _with_bounds(tmp_path, ((1.0, 4.0), (0.6, 2.0), (-3.0, 3.0)))
    identity = resolve_model(target)
    audit = audit_training_domain(local_input(q_loc=3.0, rmin_loc=0.55, betae=10.0),
                                  identity, load_metadata(identity))
    assert audit.bounds_inconsistent == ("RMIN_LOC",)
    assert audit.bound_violations == () and audit.contained is True


def test_a_prediction_keeps_which_input_left_the_range(tmp_path):
    pytest.importorskip("onnxruntime")
    target = _with_bounds(tmp_path, ((1.0, 3.0), (0.0, 2.0), (-3.0, 3.0)))
    prediction = run_surrogate(local_input(q_loc=3.4, rmin_loc=1.0, betae=10.0), target,
                               allow_extrapolation=True)
    assert prediction.provenance["contained"] is False
    assert prediction.provenance["bound_violations"] == ("Q_LOC",)
    assert prediction.provenance["bound_violations_at_data_edge"] == ("Q_LOC",)
