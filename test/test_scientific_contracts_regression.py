"""Semantic regression sentinels for the scientific contracts (the five end-to-end cases A-E).

Each test pins a fact whose silent change would change what a VAFT number
means: a kernel sign, a storage family, a quantity distinction, the axis a
check reports on.  The generated catalogs and ontology must expose the same
facts as the code that owns them, since both are derived, never maintained.
"""
from __future__ import annotations

import itertools

import pytest

from vaft.data.representation import Compatibility, Representation, assess_compatibility


@pytest.fixture(scope="module")
def ontology():
    from vaft import _ontology_graph

    snapshot = _ontology_graph.ontology_snapshot()
    nodes = {node["id"]: node for node in snapshot["nodes"]}
    edges = {(e["source"], e["target"], e["kind"]) for e in snapshot["edges"]}
    return snapshot, nodes, edges


# --- Case A: COCOS ------------------------------------------------------------


def test_storage_families_and_the_internal_convention_are_pinned():
    from vaft.data.cocos import COCOS_INDICES, VAFT_INTERNAL_COCOS, psi_is_per_radian

    assert VAFT_INTERNAL_COCOS == 11
    assert [i for i in COCOS_INDICES if psi_is_per_radian(i)] == list(range(1, 9))


def test_vest_polarity_stays_unresolved_until_its_evidence_arrives():
    from vaft.machine_mapping.conventions import (
        equilibrium_orientation_is_resolved,
        unresolved_orientation_assumptions,
    )

    # Flipping either SignTransformation to confirmed must come with measured polarity evidence, not with this suite.
    assert equilibrium_orientation_is_resolved() is False
    assert len(unresolved_orientation_assumptions()) == 2


# --- Case B: units ----------------------------------------------------------------


@pytest.mark.parametrize("source, target, factor", [
    ("A", "MA", 1e-6), ("MW", "W", 1e6), ("T", "G", 1e4), ("%", "-", 1e-2), ("1e20 m^-3", "1e19 m^-3", 10.0),
])
def test_engineering_unit_factors_are_pinned(source, target, factor):
    from vaft.formula.units import unit_conversion_factor

    assert unit_conversion_factor(source, target) == pytest.approx(factor, rel=1e-15)


def test_the_formula_catalog_exposes_the_parsed_unit_of_a_parameter():
    from vaft.formula import catalog

    row = catalog.describe("greenwald_density").as_dict()
    (current,) = [p for p in row["parameters"] if p["name"] == "I_p"]
    assert current["unit"] == "MA"
    assert current["unit_spec"]["scale"] == 1e6
    assert current["unit_spec"]["dimensions"] == {"L": 0, "M": 0, "T": 0, "I": 1}
    assert row["returns"][0]["unit_spec"]["si"] == "1e+19 m^-3"


def test_an_unparsed_unit_is_shown_as_written_never_guessed():
    from vaft.formula.units import _snapshot_unit

    assert _snapshot_unit("varies") is None and _snapshot_unit("any") is None
    assert _snapshot_unit("Wb/rad")["angle"] == -1


def test_a_symbolic_tag_is_not_read_as_a_physical_unit():
    """The predator-prey intensities are arbitrary units, not newtons, though ``N`` is a symbol."""
    from vaft.formula import catalog
    from vaft.formula.units import _snapshot_unit

    assert _snapshot_unit("N")["si"] == "1 m kg s^-2"
    row = catalog.describe("predator_prey_fixed_point").as_dict()
    assert row["returns"] and all(r["unit_spec"] is None for r in row["returns"])


def test_the_process_catalog_carries_unit_specs_too():
    from vaft.process import catalog

    rows = catalog.documentation_snapshot()["functions"]
    items = [item for row in rows for item in (*row["parameters"], *row["returns"])]
    assert all("unit_spec" in item for item in items)
    assert any(item["unit_spec"] for item in items)


# --- Case C: Fourier ---------------------------------------------------------------


def test_fourier_kernels_are_pinned_to_their_functions():
    from vaft.data.fourier import COIL_SECTOR_DECOMPOSITION, GPEC_HARMONIC, HELICAL_HARMONIC

    assert (COIL_SECTOR_DECOMPOSITION.kernel_sign, COIL_SECTOR_DECOMPOSITION.coefficient_scale) == (-1, 1.0)
    assert (GPEC_HARMONIC.kernel_sign, GPEC_HARMONIC.coefficient_scale) == (+1, 2.0)
    assert (HELICAL_HARMONIC.kernel_sign, HELICAL_HARMONIC.poloidal_angle) == (+1, "pest")


def test_the_ontology_links_each_fourier_convention_to_its_kernel(ontology):
    _, nodes, edges = ontology
    for name, api in (
        ("coil_sector_decomposition", "api:vaft.process.coils_non_axisymmetric.toroidal_mode_decomposition"),
        ("gpec_harmonic", "api:vaft.process.perturbation.toroidal_phase_audit"),
        ("helical_harmonic", "api:vaft.formula.stability.helical_harmonic"),
    ):
        node = nodes[f"convention:fourier_{name}"]
        assert node["kind"] == "convention" and node["facets"]["kernel_sign"] in (-1, 1)
        assert (api, node["id"], "uses_convention") in edges


# --- Case D: applicability -------------------------------------------------------------


def test_adapter_modes_assume_their_contracts_statically(ontology):
    _, nodes, edges = ontology
    assert ("code:gpec", "model:ideal_single_fluid_mhd", "assumes") in edges
    assert ("code:gacode", "model:gyrokinetic_delta_f", "assumes") in edges
    assert any("rdcon_rmatch: resistive_mhd (layer_solution)" == row
               for row in nodes["code:gpec"]["facets"]["contract_modes"])
    # What no contract covers stays on the code, with its reason, instead of vanishing.
    assert any(row.startswith("tglf: ") for row in nodes["code:gacode"]["facets"]["unmapped_modes"])
    # A static graph holds no per-state outcome: no status, margin or evaluation on a model or on
    # a code that assumes one.
    runtime = {"status", "margin", "margins", "evaluation", "supported"}
    for node in nodes.values():
        if node["kind"] in ("model", "code"):
            assert not runtime & set(node["facets"]), node["id"]
            assert all("SUPPORTED" not in row and "OUTSIDE" not in row
                       for row in node["facets"].get("contract_modes", ())), node["id"]


def test_transformation_checks_report_on_t_and_appear_in_the_ontology(ontology):
    from vaft.validation.credibility import CATEGORY_AXES, CHECK_AXES

    _, nodes, edges = ontology
    for key, provider in (
        ("verification.cocos_transform_invariants", "api:vaft.validation.cocos.check_cocos_transform"),
        ("verification.harmonic_phase_convention", "api:vaft.validation.perturbation_phase.phase_convention_verdict"),
    ):
        assert CHECK_AXES[key] == "transformation" != CATEGORY_AXES["verification"]
        assert (f"validation:{key}", provider, "provided_by") in edges
        assert nodes[f"validation:{key}"]["facets"]["axis"] == "transformation"
    # Every check carries the axis credibility places it on, refined or by category.
    for node in nodes.values():
        if node["kind"] == "validation":
            key = node["id"].split(":", 1)[1]
            assert node["facets"]["axis"] == CHECK_AXES.get(key, CATEGORY_AXES[node["facets"]["category"]])


# --- Case E: identity ---------------------------------------------------------------------


@pytest.mark.parametrize("family, members", [
    ("density_average", {"edge_density", "line_averaged_density", "separatrix_density", "volume_averaged_density"}),
    ("perturbed_field", {"plasma_response_field", "vacuum_perturbed_field"}),
    ("beta", {"beta_n", "beta_n_volume", "beta_p", "beta_t"}),
])
def test_same_unit_distinctions_are_separate_concepts_in_one_family(ontology, family, members):
    _, nodes, edges = ontology
    for member in members:
        assert nodes[f"concept:{member}"]["kind"] == "concept"
        assert (f"concept:{member}", f"concept_family:{family}", "member_of") in edges
    for a, b in itertools.permutations(sorted(members), 2):
        assert assess_compatibility(Representation(a, "-"), Representation(b, "-")).status is Compatibility.INCOMPATIBLE


def test_no_new_distinction_became_an_alias():
    from vaft.plot import taxonomy

    for name in ("line_averaged_density", "separatrix_density", "edge_density", "volume_averaged_density",
                 "psi_n", "beta_n_volume", "vacuum_perturbed_field", "plasma_response_field"):
        assert taxonomy.resolve_quantity(name) == name
        assert name not in taxonomy.QUANTITY_ALIASES
