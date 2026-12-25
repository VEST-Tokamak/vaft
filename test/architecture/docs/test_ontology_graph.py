"""The generated scientific ontology behind /reference/ontology/.

These pin the ontology's contract rather than its current coverage: identity
is strict (aliases resolve, families never merge, unknown terms are audited,
not invented), ids are namespaced, relations come from the fixed vocabulary,
every fact comes from the registry that owns it, and generation is offline.
"""

from __future__ import annotations

import hashlib
import importlib.util
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from vaft import _ontology_graph as ontology

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
PROVENANCE = {"commit": "0" * 40, "ref": "test"}


@pytest.fixture(scope="module")
def snapshot():
    return ontology.ontology_snapshot(PROVENANCE)


def _nodes(snapshot):
    return {node["id"]: node for node in snapshot["nodes"]}


def _edges(snapshot, kind):
    return {(e["source"], e["target"]) for e in snapshot["edges"] if e["kind"] == kind}


def test_the_snapshot_is_deterministic(snapshot):
    assert ontology._dump(ontology.ontology_snapshot(PROVENANCE)) == ontology._dump(snapshot)


def test_ids_are_unique_and_namespaced_by_kind(snapshot):
    ids = [node["id"] for node in snapshot["nodes"]]
    assert len(ids) == len(set(ids))
    for node in snapshot["nodes"]:
        assert node["kind"] in ontology.KINDS
        assert node["id"].split(":", 1)[0] == ontology.NAMESPACES.get(node["kind"], node["kind"])
        assert node["origins"], node["id"]


def test_edges_are_unique_typed_and_closed(snapshot):
    keys = [(e["source"], e["target"], e["kind"]) for e in snapshot["edges"]]
    assert len(keys) == len(set(keys))
    known = {node["id"] for node in snapshot["nodes"]}
    for edge in snapshot["edges"]:
        assert edge["kind"] in ontology.RELATIONS
        assert edge["source"] in known and edge["target"] in known
        assert edge["origins"]


def test_every_strict_alias_resolves_to_exactly_one_canonical_concept(snapshot):
    from vaft.plot import taxonomy

    nodes = _nodes(snapshot)
    owners = {}
    for node in snapshot["nodes"]:
        for alias in node["facets"].get("aliases", []):
            assert alias not in owners, f"{alias} is an alias of both {owners[alias]} and {node['id']}"
            owners[alias] = node["id"]
    for subject in taxonomy.SUBJECTS.values():
        for alias in subject.aliases:
            assert ontology.resolve_term(alias) == ontology.node_id_for_subject(subject.name)
    assert ontology.resolve_term("ip") == ontology.resolve_term("I_p") == "concept:plasma_current"
    assert "ip" in nodes["concept:plasma_current"]["facets"]["aliases"]


def test_family_membership_is_not_synonymy(snapshot):
    assert len({ontology.resolve_term(term) for term in ("beta_n", "beta_n_volume", "beta_p", "beta_t")}) == 4
    members = {source for source, target in _edges(snapshot, "member_of") if target == "concept_family:beta"}
    assert members == {"concept:beta_n", "concept:beta_n_volume", "concept:beta_p", "concept:beta_t"}
    assert ontology.resolve_term("beta") is None  # a family name is not a concept


def test_unknown_terms_are_audited_never_canonicalized(snapshot):
    for term in ("electron temperature", "Electron_Temperature", "temperature_e", "plasma current"):
        assert ontology.resolve_term(term) is None
    audited = {(row["term"], row["origin"]) for row in snapshot["unresolved"]}
    # registry terms the vocabulary does not define are listed, with where they came from ...
    assert ("line_den", "vaft.machine_mapping.registry") in audited
    assert ("rogowski_current", "vaft.machine_mapping.registry") in audited
    # ... a composite subject is not a measured quantity, so "current" is audited too ...
    assert ("current", "vaft.machine_mapping.registry") in audited
    # ... and a term the vocabulary does define never is
    assert not {term for term, _ in audited} & {"electron_density", "electron_temperature", "plasma_current", "ip"}
    assert all(row["contexts"] for row in snapshot["unresolved"])


def test_diagnostic_identity_is_the_registrys_declared_subject(snapshot):
    from vaft.machine_mapping.registry import load_diagnostic_registry

    nodes = _nodes(snapshot)
    part_of = _edges(snapshot, "part_of")
    # one record per subject is that diagnostic; the B-probe set is one node, not two
    assert nodes["diagnostic:b_field_probe"]["facets"]["registry_id"] == "magnetics.b_field_pol_probe"
    assert "diagnostic:magnetics.b_field_pol_probe" not in nodes
    assert ("diagnostic:b_field_probe", "validation:diagnostic_fit.bpol_probe") in _edges(snapshot, "assessed_by")
    # several records naming one subject are its parts
    assert ("diagnostic:charge_exchange.ces", "diagnostic:charge_exchange") in part_of
    assert ("diagnostic:magnetics.ip", "diagnostic:magnetics") in part_of
    # and a record without a subject keeps its own node rather than being matched by spelling
    plain = [rid for rid, record in load_diagnostic_registry().items() if not record.get("subject")]
    assert plain and all(f"diagnostic:{rid}" in nodes for rid in plain)


def test_an_alias_that_shares_a_bare_name_with_another_namespace_is_kept(snapshot):
    # cold review 0.8.0 delta-absorb-19-docs F2: ids are namespaced, so `tf` being both an alias
    # of machine:tf_coil and the name of ids:tf is no ambiguity -- the alias resolves to one subject.
    # (This replaces the test that pinned dropping these aliases as "also naming another node".)
    nodes = _nodes(snapshot)
    expected = {
        "coils_non_axisymmetric": "machine:coil_3d", "gyrokinetics_local": "concept:gyrokinetics",
        "nubeam": "machine:nbi", "pf_active": "machine:pf_coil", "pf_passive": "machine:passive_structure",
        "tf": "machine:tf_coil", "vacuum_field": "concept:vacuum",
    }
    unresolved = {row["term"] for row in snapshot["unresolved"]}
    for alias, node_id in expected.items():
        assert ontology.resolve_term(alias) == node_id
        assert alias in nodes[node_id]["facets"]["aliases"], alias
        assert alias not in unresolved, alias
    assert not [row for row in snapshot["unresolved"] if row["origin"] == "vaft.plot.taxonomy"]


def test_an_alias_that_identifies_two_subjects_is_dropped_and_audited():
    graph = ontology._Graph()
    origin = "test"
    graph.node("machine:a", "machine", "a", origin, aliases=["shared", "ip", "only_a"])
    graph.node("machine:b", "machine", "b", origin, aliases=["shared"])
    graph.node("ids:only_a", "ids", "only_a", origin)
    ontology._ambiguous_aliases(graph)
    # claimed by two nodes: dropped from both ...
    assert graph.nodes["machine:a"]["facets"]["aliases"] == ["only_a"]
    assert graph.nodes["machine:b"]["facets"]["aliases"] == []
    # ... resolving to a different concept than the node listing it: dropped ...
    audited = {(row["term"], context) for row in graph.unresolved.values() for context in row["contexts"]}
    assert ("shared", "alias of machine:a also identifies machine:b") in audited
    assert ("shared", "alias of machine:b also identifies machine:a") in audited
    assert ("ip", "alias of machine:a also identifies concept:plasma_current") in audited
    # ... and a bare-name collision with another namespace is not an ambiguity
    assert "only_a" not in {term for term, _ in audited}


def test_the_generator_rejects_a_registry_subject_outside_the_vocabulary(monkeypatch):
    # cold review 0.8.0 delta-absorb-19-docs F3: the vocabulary check moved out of the registry
    # loader (machine_mapping never imports vaft.plot); the generator must still enforce it.
    from vaft.machine_mapping import registry as registry_module

    records = registry_module.load_diagnostic_registry()
    records["pf_active"] = {**records["pf_active"], "subject": "not_a_subject"}
    monkeypatch.setattr(registry_module, "load_diagnostic_registry", lambda path=None: records)
    with pytest.raises(registry_module.DiagnosticRegistryError, match="not a vaft.plot.taxonomy subject"):
        ontology._diagnostics(ontology._Graph())


def test_plot_quantities_are_quantities_not_overview_subjects(snapshot):
    visualized = _edges(snapshot, "visualized_by")
    assert ("concept:current", "plot:pf_coil_time_current") not in visualized
    assert ("machine:pf_coil", "plot:pf_coil_time_current") in visualized


def test_a_measured_quantity_must_be_a_quantity():
    # "current" is a composite overview subject, not the quantity a coil measures
    assert ontology.resolve_term("current", quantities_only=True) is None
    assert ontology.resolve_term("electron_density", quantities_only=True) == "concept:electron_density"


def test_every_plot_visualizes_its_registered_subject(snapshot):
    import vaft.plot  # noqa: F401
    from vaft.plot import registry

    visualized = _edges(snapshot, "visualized_by")
    for spec in registry.specs(status=None):
        assert (ontology.node_id_for_subject(spec.subject), f"plot:{spec.name}") in visualized


def test_diagnostics_measure_what_the_registry_says(snapshot):
    measures = _edges(snapshot, "measures")
    assert ("diagnostic:thomson_scattering", "concept:electron_density") in measures
    assert ("diagnostic:thomson_scattering", "concept:electron_temperature") in measures
    assert ("diagnostic:magnetics.ip", "concept:plasma_current") in _edges(snapshot, "derives")
    assert ("diagnostic:thomson_scattering", "ids:thomson_scattering") in _edges(snapshot, "represented_by")


def test_dd_paths_are_canonical_and_carry_the_dd_resolvers_metadata(snapshot):
    from vaft.plot.backend import dd

    for node in snapshot["nodes"]:
        if node["kind"] != "dd_path":
            continue
        path = node["label"]
        assert path == ontology.canonical_dd(path)  # every index written (:)
        assert ontology.canonical_dd(dd.parse(path).canonical) == path
        info = dd.resolve(path, cross_check=False)
        assert node["facets"].get("units", "") == info.units
        assert node["facets"].get("data_type", "") == info.data_type
    measured = _edges(snapshot, "measured_by")
    assert ("concept:plasma_current", "dd:magnetics/ip(:)/data") in measured


def test_validation_and_conventions_come_from_their_registries(snapshot):
    from vaft.data import cocos
    from vaft.validation.credibility import CATEGORY_AXES, CHECK_AXES
    from vaft.validation.registry import CHECKS

    nodes = _nodes(snapshot)
    provided = _edges(snapshot, "provided_by")
    assert {n["id"] for n in nodes.values() if n["kind"] == "validation"} == {f"validation:{key}" for key in CHECKS}
    for key, spec in CHECKS.items():
        check_id = f"validation:{key}"
        facets = nodes[check_id]["facets"]
        assert facets["category"] == spec.category
        assert facets["axis"] == CHECK_AXES.get(key, CATEGORY_AXES[spec.category]), key
        assert {"result", "status"}.isdisjoint(facets), key
        assert (check_id, f"api:{spec.provider}") in provided
    assert ("concept:plasma_current", "validation:diagnostic_fit.ip") in _edges(snapshot, "assessed_by")
    conventions = _edges(snapshot, "uses_convention")
    for name in cocos.known_codes():
        number = cocos.convention_for(name).cocos
        source = f"data_format:{name}" if f"data_format:{name}" in nodes else f"code:{name}"
        assert ((source, f"convention:cocos_{number}") in conventions) == (number is not None), name


def test_transformation_checks_override_the_verification_axis(snapshot):
    from vaft.validation.credibility import CATEGORY_AXES, CHECK_AXES

    nodes = _nodes(snapshot)
    provided = _edges(snapshot, "provided_by")
    for key, provider in (
        ("verification.cocos_transform_invariants", "api:vaft.validation.cocos.check_cocos_transform"),
        ("verification.harmonic_phase_convention", "api:vaft.validation.perturbation_phase.phase_convention_verdict"),
    ):
        assert CHECK_AXES[key] == "transformation" != CATEGORY_AXES["verification"]
        assert nodes[f"validation:{key}"]["facets"]["axis"] == "transformation"
        assert (f"validation:{key}", provider) in provided


def test_fourier_kernels_use_their_declared_conventions(snapshot):
    from vaft.data.fourier import CONVENTIONS

    nodes = _nodes(snapshot)
    links = _edges(snapshot, "uses_convention")
    for key, source in (
        ("coil_sector_decomposition", "vaft.process.coils_non_axisymmetric.toroidal_mode_decomposition"),
        ("gpec_harmonic", "vaft.process.perturbation.toroidal_phase_audit"),
        ("helical_harmonic", "vaft.formula.stability.helical_harmonic"),
    ):
        convention = CONVENTIONS[key]
        node_id = f"convention:fourier_{key}"
        node = nodes[node_id]
        assert node["kind"] == "convention"
        assert "vaft.data.fourier" in node["origins"]
        assert convention.source == source
        assert {api for api, target in links if target == node_id} == {f"api:{source}"}
        facets = node["facets"]
        assert facets["family"] == "toroidal Fourier"
        assert facets["kernel_sign"] == convention.kernel_sign
        assert facets["coefficient_scale"] == convention.coefficient_scale
        assert facets["toroidal_angle"] == convention.toroidal_angle
        assert facets["phase_origin"] == convention.phase_origin
        assert facets.get("poloidal_angle") == convention.poloidal_angle


def test_external_codes_come_from_the_ecosystem_catalog(snapshot):
    from vaft import _ecosystem

    implemented = _edges(snapshot, "implemented_by")
    for code in _ecosystem.EXTERNAL_CODES:
        assert (f"code:{code.id}", f"api:{code.adapter}") in implemented
    assert ("code:chease", "ids:equilibrium") in _edges(snapshot, "produces")


def test_reductions_connect_a_formula_only_to_quantities_the_vocabulary_resolves(snapshot):
    from vaft.formula import _taxonomy
    from vaft.formula.catalog import describe

    nodes = _nodes(snapshot)
    consumes, produces = _edges(snapshot, "consumes"), _edges(snapshot, "produces")
    audited = {(row["term"], row["origin"]) for row in snapshot["unresolved"]}
    origin = "vaft.formula._taxonomy"
    def concept(key):
        declared = _taxonomy.QUANTITIES[key].concept
        return ontology.resolve_term(declared, quantities_only=True) if declared else None

    for relations in _taxonomy.REDUCTION_FAMILIES.values():
        for relation in relations:
            for key in (*relation.sources, relation.target):
                if concept(key) is None:
                    assert (key, origin) in audited, key
            if not relation.formula:
                continue
            spec = describe(relation.formula)
            api = f"api:{spec.module}.{spec.qualname.rsplit('.', 1)[-1]}"
            target = concept(relation.target)
            sources = [concept(key) for key in relation.sources]
            assert ((api, target) in produces) == bool(target and api in nodes), relation
            for source in filter(None, sources):
                assert (api, source) in consumes, relation
    assert ("api:vaft.formula.equilibrium.shear_from_r_q", "concept:q") in consumes
    # s_hat is magnetic_shear because its Quantity says so, not because of its spelling
    assert ("api:vaft.formula.equilibrium.shear_from_r_q", "concept:magnetic_shear") in produces
    assert ("q_features", origin) in audited  # a composite declares no concept: audited, not invented


def test_a_reduction_step_outside_a_formula_derives_the_target_from_the_source(monkeypatch):
    from vaft.formula import _taxonomy

    families = {"synthetic": (
        _taxonomy.Relation(("q",), "I_p", kind="integral"),  # both ends declare a concept
        _taxonomy.Relation(("alpha",), "q_features", "stability.kadomtsev_mixing_radius"),  # neither does
    )}
    monkeypatch.setattr(_taxonomy, "REDUCTION_FAMILIES", families)
    snapshot = ontology.ontology_snapshot()
    assert ("concept:plasma_current", "concept:q") in _edges(snapshot, "derived_from")  # target <- source
    assert ("concept:q", "concept:plasma_current") not in _edges(snapshot, "derived_from")
    # a formula whose quantities the vocabulary does not know is audited, not drawn as an island
    assert "api:vaft.formula.stability.kadomtsev_mixing_radius" not in _nodes(snapshot)
    audited = {row["term"] for row in snapshot["unresolved"] if row["origin"] == "vaft.formula._taxonomy"}
    assert {"alpha", "q_features"} <= audited


def test_a_formula_node_carries_its_reduction_section(snapshot):
    from vaft.formula.catalog import describe

    for node in snapshot["nodes"]:
        if node["kind"] != "api" or node["facets"].get("role") != "formula":
            continue
        module, _, name = node["label"].rpartition(".")
        spec = describe(f"{module.rsplit('.', 1)[-1]}.{name}")
        reduction = spec.reduction
        if reduction is None:
            assert "reduction_kind" not in node["facets"]
            continue
        facets = node["facets"]
        assert "vaft.formula.catalog" in node["origins"]  # the catalog owns the Reduction section
        assert (facets["reduction_input"], facets["reduction_output"], facets["reduction_kind"],
                facets["locality"], facets["physical_role"]) == (
            list(reduction.input), reduction.output, reduction.kind, reduction.locality, reduction.role)


def test_model_contracts_and_ordering_quantities_come_from_the_orderings_registry(snapshot):
    from vaft.formula.catalog import describe
    from vaft.validation import orderings

    nodes = _nodes(snapshot)
    assumes, provided = _edges(snapshot, "assumes"), _edges(snapshot, "provided_by")
    assert assumes == {
        (f"model:{name}", f"ordering_quantity:{a.quantity}")
        for name, contract in orderings.CONTRACTS.items() for a in contract.assumptions
    }
    for name, contract in orderings.CONTRACTS.items():
        node = nodes[f"model:{name}"]
        assert node["facets"]["physical_model"] == contract.physical_model
    for name, quantity in orderings.ORDERING_QUANTITIES.items():
        kernels = {f"api:{describe(k).module}.{describe(k).qualname.rsplit('.', 1)[-1]}" for k in quantity.kernels}
        assert {target for source, target in provided if source == f"ordering_quantity:{name}"} == kernels
    # a contract is a model of its own registry, never folded into a taxonomy subject by spelling
    assert not {n.split(":", 1)[1] for n in nodes if n.startswith("model:")} & {
        n.split(":", 1)[1] for n in nodes if n.startswith("concept:")}


def test_contract_uses_match_the_adapter_modes_and_roles(snapshot):
    from vaft.validation import model_contracts

    nodes = _nodes(snapshot)
    expected = {}
    contracts, gaps = {}, {}
    for mode in model_contracts.ADAPTER_MODES:
        code = f"code:{mode.adapter}"
        assert model_contracts.__name__ in nodes[code]["origins"]
        uses, reasons = mode.contracts()
        for use in uses:
            expected.setdefault((code, f"model:{use.contract}"), []).append((mode.mode, use.role))
            contracts.setdefault(code, []).append(f"{mode.mode}: {use.contract} ({use.role})")
        for reason in reasons:
            gaps.setdefault(code, set()).add(f"{mode.mode}: {reason}")

    assert _edges(snapshot, "uses_contract") == set(expected)
    for edge in snapshot["edges"]:
        if edge["kind"] == "uses_contract":
            assert edge["origins"] == [model_contracts.__name__]
            pairs = sorted(expected[edge["source"], edge["target"]])
            assert edge["uses"] == [{"mode": mode, "role": role} for mode, role in pairs]
        else:
            assert "uses" not in edge
    for code, node in nodes.items():
        if node["kind"] == "code":
            assert node["facets"].get("contract_modes", []) == sorted(contracts.get(code, ())), code
            assert node["facets"].get("unmapped_modes", []) == sorted(gaps.get(code, ())), code


def test_gpec_modes_use_distinct_contracts_with_distinct_orderings(snapshot):
    by_mode = {}
    for edge in snapshot["edges"]:
        if edge["source"] == "code:gpec" and edge["kind"] == "uses_contract":
            for use in edge["uses"]:
                by_mode.setdefault(use["mode"], set()).add((edge["target"], use["role"]))
    ideal, resistive = "model:ideal_single_fluid_mhd", "model:resistive_mhd"
    assert by_mode["dcon_ideal"] == {(ideal, "governing")}
    assert by_mode["rdcon_rmatch"] == {(ideal, "outer_solution"), (resistive, "layer_solution")}
    assert "thresholds" not in by_mode
    assert any(row.startswith("thresholds: ") for row in _nodes(snapshot)["code:gpec"]["facets"]["unmapped_modes"])
    assumes = _edges(snapshot, "assumes")
    assert (ideal, "ordering_quantity:lundquist_number") in assumes
    assert (resistive, "ordering_quantity:lundquist_number") not in assumes
    assert (resistive, "ordering_quantity:ion_skin_depth_over_layer") in assumes
    assert (ideal, "ordering_quantity:ion_skin_depth_over_layer") not in assumes


def test_adapter_contracts_keep_partial_coverage_without_run_outcomes(snapshot):
    nodes = _nodes(snapshot)
    assert ("code:gacode", "model:gyrokinetic_delta_f") in _edges(snapshot, "uses_contract")
    gacode = nodes["code:gacode"]["facets"]
    assert "tglf: gyrokinetic_delta_f (inherited)" in gacode["contract_modes"]
    assert any(row.startswith("tglf: ") for row in gacode["unmapped_modes"])
    runtime = {"status", "margin", "margins", "evaluation", "supported"}
    for node in nodes.values():
        if node["kind"] in ("model", "code"):
            assert runtime.isdisjoint(node["facets"]), node["id"]
            assert all("SUPPORTED" not in row and "OUTSIDE" not in row
                       for row in node["facets"].get("contract_modes", ())), node["id"]


def test_source_receipt_covers_adapter_modes_and_their_formalism_builders(snapshot):
    assert {row["path"] for row in snapshot["source"]} >= {
        "vaft/validation/model_contracts.py", "vaft/code/formalism.py", "vaft/code/gacode/_formalism.py",
        "vaft/code/gacode/cgyro/_types.py", "vaft/code/gacode/neo/_types.py", "vaft/code/gacode/tglf/_types.py",
    }


def test_generation_is_offline(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("ontology generation opened a network socket")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    assert ontology.ontology_snapshot()["nodes"]


def test_import_vaft_does_not_build_the_ontology():
    result = subprocess.run([sys.executable, "-c", "import sys, vaft; print('vaft._ontology_graph' in sys.modules)"],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"


def test_the_source_receipt_build_py_checks(snapshot):
    spec = importlib.util.spec_from_file_location("vaft_docs_build_for_ontology", DOCS / "build.py")
    build = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = build
    spec.loader.exec_module(build)
    pairs = build._SOURCE_PAIR.findall(ontology._dump(snapshot))
    assert {path for path, _ in pairs} >= {"vaft/_ontology_graph.py", "vaft/plot/taxonomy.py",
                                           "vaft/machine_mapping/vest.yaml", "vaft/formula/_taxonomy.py",
                                           "vaft/validation/orderings.py", "vaft/validation/credibility.py",
                                           "vaft/data/fourier.py"}
    for relative, digest in pairs:
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == digest
    assert snapshot["provenance"] == PROVENANCE


def test_the_docs_build_declares_the_generator_page_and_endpoint():
    generators = yaml.safe_load((DOCS / "generators.yml").read_text(encoding="utf-8"))["generators"]
    assert {"module": "vaft._ontology_graph", "output": "_data/ontology_graph.yml"} in generators
    page = (DOCS / "_guide" / "Ontology.md").read_text(encoding="utf-8")
    assert "permalink: /reference/ontology/" in page and 'adapter="ontology"' in page
    endpoint = (DOCS / "assets" / "graph" / "ontology-graph.json").read_text(encoding="utf-8")
    for field in ("kinds", "relations", "views", "nodes", "edges", "provenance"):
        assert f"o.{field} | jsonify" in endpoint
    for linking in ("API_reference.md", "Formula_reference.md", "Process_reference.md", "Plot_reference.md",
                    "Dependency_graph.md", "Pipeline_graph.md"):
        assert "/reference/ontology/" in (DOCS / "_guide" / linking).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# phase 3: the Semantics docstring section and the shared quantity vocabulary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("text", "expected"), [
    ("consumes: plasma_current, b_t\nproduces: q95", (("plasma_current", "b_t"), ("q95",))),
    ("produces: energy_confinement_time", ((), ("energy_confinement_time",))),
    ("  consumes :  q ,  b_t ,\r\nproduces: q95", (("q", "b_t"), ("q95",))),  # spacing, trailing comma, CRLF
    (None, None),  # no section at all
])
def test_a_semantics_section_parses_its_two_keys(text, expected):
    from vaft._semantics import parse_semantics

    semantics, errors = parse_semantics(text)
    assert errors == ()
    assert (None if semantics is None else (semantics.consumes, semantics.produces)) == expected


@pytest.mark.parametrize("text", [
    "inputs: q", "consumes q", "consumes:", "consumes: q\nconsumes: q95", "consumes: q, q",
    "produces: q-95", "Consumes: q",
    "",  # a heading with nothing under it is an error, not an absent section
])
def test_a_malformed_semantics_section_is_rejected_whole(text):
    from vaft._semantics import parse_semantics

    semantics, errors = parse_semantics(text)
    assert semantics is None and errors


def test_a_malformed_semantics_section_makes_the_formula_nonconforming():
    from vaft.formula import catalog

    def toy(x):
        """Toy.

        Parameters
        ----------
        x : float [m]
            A length.

        Returns
        -------
        float [m]
            The length.

        Semantics
        ---------
        consumes minor_radius
        """
        return x

    spec = catalog._spec(toy, "toy", "utils", "vaft.formula.utils", ())
    assert spec.semantics is None and any("Semantics" in error for error in spec.errors)


def test_every_semantics_term_is_a_quantity_of_the_vocabulary_and_becomes_an_edge(snapshot):
    from vaft.formula.catalog import list_formulas
    from vaft.process.catalog import list_processes

    consumes, produces = _edges(snapshot, "consumes"), _edges(snapshot, "produces")
    annotated = [spec for spec in [*list_formulas(), *list_processes()] if spec.semantics is not None]
    assert annotated  # the pilot set
    for spec in annotated:
        api = f"api:{spec.module}.{spec.name}"
        for term in spec.semantics.consumes:
            assert (api, ontology.resolve_term(term, quantities_only=True)) in consumes, (spec.name, term)
        for term in spec.semantics.produces:
            assert (api, ontology.resolve_term(term, quantities_only=True)) in produces, (spec.name, term)
    # a scaling estimate is its own concept, not the reconstructed q95
    assert ("api:vaft.formula.equilibrium.estimated_q95", "concept:estimated_q95") in produces
    assert ("api:vaft.formula.equilibrium.estimated_q95", "concept:q95") not in produces
    assert ("api:vaft.process.langmuir.electron_density", "concept:electron_temperature") in consumes


def test_an_unknown_semantics_term_fails_generation(monkeypatch):
    from vaft._semantics import Semantics
    from vaft.formula import catalog

    spec = catalog.describe("equilibrium.estimated_q95")
    broken = type(spec)(**{**spec.__dict__, "semantics": Semantics(produces=("estimated_q95_value",))})
    monkeypatch.setattr(catalog, "list_formulas", lambda *a, **k: [broken])
    with pytest.raises(ontology.OntologyError, match="no term of the vocabulary"):
        ontology.ontology_snapshot()


def test_every_declared_reduction_concept_is_a_quantity_of_the_vocabulary():
    from vaft.formula import _taxonomy

    for key, quantity in _taxonomy.QUANTITIES.items():
        if quantity.concept is not None:
            assert ontology.resolve_term(quantity.concept, quantities_only=True) == f"concept:{quantity.concept}", key
    # representations of one quantity share one concept; a composite declares none
    assert _taxonomy.QUANTITIES["j_phi"].concept == _taxonomy.QUANTITIES["j_phi_field"].concept == "j_tor"
    assert _taxonomy.QUANTITIES["q_features"].concept is None
    # a key that is a different definition of a vocabulary quantity is not mapped onto it:
    # the virial l_i is the Lao/EFIT normalisation, concept:li is the IMAS li_3
    assert _taxonomy.QUANTITIES["l_i"].concept is None


# ---------------------------------------------------------------------------
# representations as stored, data routines and operational boundaries
# ---------------------------------------------------------------------------


def test_a_path_a_plot_rescales_is_not_a_representation_of_the_plotted_quantity(snapshot):
    """tf.b_field_tor_vacuum_r is R0 B0 [T m]; the b_t plot divides it by tf.r0."""
    represented = _edges(snapshot, "represented_by")
    assert ("concept:b_t", "dd:tf/b_field_tor_vacuum_r/data") not in represented
    assert ("concept:b_t_vacuum_r", "dd:tf/b_field_tor_vacuum_r/data") in _edges(snapshot, "measured_by")
    assert ("concept:b_t", "concept:b_t_vacuum_r") in _edges(snapshot, "derived_from")


def test_every_data_routine_declares_its_semantics_and_reaches_the_vocabulary(snapshot):
    consumes, produces = _edges(snapshot, "consumes"), _edges(snapshot, "produces")
    for dotted in ontology.DATA_ROUTINES:
        api = f"api:{dotted}"
        assert any(source == api for source, _ in produces), dotted
    routine = "api:vaft.omas.edge_q.edge_q_estimate"
    assert {target for source, target in consumes if source == routine} == {
        "concept:plasma_current", "concept:b_t", "concept:minor_radius", "concept:major_radius",
        "concept:elongation", "concept:triangularity"}
    # the routine returns the equilibrium q95 beside the estimate; it does not produce it
    assert (routine, "concept:estimated_q95") in produces
    assert (routine, "concept:q95") not in produces


def test_a_data_routine_without_a_semantics_section_fails_generation(monkeypatch):
    monkeypatch.setattr(ontology, "DATA_ROUTINES", {"vaft.omas.edge_q.EdgeQEstimate": {"applies": (), "reads": ()}})
    with pytest.raises(ontology.OntologyError, match="Semantics section is missing"):
        ontology.ontology_snapshot(PROVENANCE)


def test_boundaries_bound_only_the_concept_their_quantity_declares(snapshot):
    from vaft.formula import boundaries

    nodes, bounds = _nodes(snapshot), _edges(snapshot, "bounds")
    for key in boundaries.list_boundaries():
        entry = boundaries.get_boundary(key)
        node = nodes[f"boundary:{key}"]
        assert node["facets"]["references"], key
        targets = {target for source, target in bounds if source == node["id"]}
        if entry.target.concept is None:
            assert not targets
        else:
            assert targets == {f"concept:{entry.target.concept}"}
    # the scaling estimate and the equilibrium q95 carry different guidelines
    assert ("boundary:akers_2000_q95_estimate_min", "concept:estimated_q95") in bounds
    assert ("boundary:iter_1991_q95_estimate_min", "concept:estimated_q95") in bounds
    assert ("boundary:iter_1991_q95_min", "concept:q95") in bounds
    assert ("boundary:akers_2000_q95_estimate_min", "concept:q95") not in bounds
    start = nodes["boundary:akers_2000_q95_estimate_min"]["facets"]
    assert start["machine_class"].startswith("spherical tokamak") and start["assumptions"]


def test_a_boundary_magnitude_is_not_the_signed_concept(snapshot):
    """|I_p| in MA declares no concept: no edge to plasma_current, and the boundary says so."""
    assert not any(source.startswith("boundary:") and target == "concept:plasma_current"
                   for source, target in _edges(snapshot, "consumes") | _edges(snapshot, "bounds"))
    current = _nodes(snapshot)["boundary:akers_2000_q95_current"]["facets"]
    assert "plasma_current" in current["unlinked"] and "toroidal_field" in current["unlinked"]


def test_a_proxy_approximates_its_quantity_and_is_never_its_alias(snapshot):
    from vaft.plot import taxonomy

    approximates = _edges(snapshot, "approximates")
    assert ("concept:estimated_q95", "concept:q95") in approximates
    assert ontology.resolve_term("estimated_q95") != ontology.resolve_term("q95")
    for proxy, quantity in taxonomy.APPROXIMATIONS.items():
        assert proxy not in taxonomy.QUANTITY_ALIASES and quantity not in taxonomy.QUANTITY_ALIASES
        assert (f"concept:{proxy}", f"concept:{quantity}") in approximates
    # an approximation is not a representation: the estimate has no Data Dictionary path of q95
    assert ("concept:estimated_q95", "dd:equilibrium/time_slice(:)/global_quantities/q_95") not in \
        _edges(snapshot, "represented_by")


def test_q95_is_reached_from_the_reconstructed_flux_through_the_q_profile(snapshot):
    produces, consumes = _edges(snapshot, "produces"), _edges(snapshot, "consumes")
    routine = "api:vaft.process.equilibrium.calculate_q_profile_from_psi"
    assert (routine, "concept:psi") in consumes
    # q needs F = R B_phi as well as psi (q = F/(2 pi) oint dl_p / (R^2 B_p))
    assert (routine, "concept:poloidal_current_function") in consumes
    assert ("concept:poloidal_current_function", "dd:equilibrium/time_slice(:)/profiles_1d/f") in \
        _edges(snapshot, "represented_by")
    assert {(routine, "concept:q"), (routine, "concept:q95")} <= produces
    assert ("concept:q95", "concept:q") in _edges(snapshot, "derived_from")
    assert ("concept:q", "validation:physical_validity.q_profile") in _edges(snapshot, "assessed_by")


def test_a_data_routine_applies_exactly_the_formulas_it_calls(snapshot):
    import importlib
    import inspect

    from vaft.formula.catalog import describe

    applies = _edges(snapshot, "applies")
    reads = _edges(snapshot, "reads")
    for dotted, declared in ontology.DATA_ROUTINES.items():
        module, _, name = dotted.rpartition(".")
        source = inspect.getsource(importlib.import_module(module))
        for path in declared["reads"]:
            # the routine spells the path the omas way: equilibrium.time_slice.{i}.boundary + .elongation
            leaf = path.rsplit("/", 1)[-1]
            parent = path.split("/")[-2].replace("(:)", "")
            assert f".{leaf}" in source and parent in source, f"{dotted} lists {path} but never reads it"
            assert (f"api:{dotted}", f"dd:{path}") in reads
        for key in declared["applies"]:
            spec = describe(key)
            function = spec.qualname.rsplit(".", 1)[-1]
            assert f"{function}(" in source, f"{dotted} lists {key} but never calls it"
            assert (f"api:{dotted}", f"api:{spec.module}.{function}") in applies
    assert ("api:vaft.omas.edge_q.edge_q_estimate", "api:vaft.formula.equilibrium.estimated_q95") in applies


def test_a_declared_representation_matches_the_data_dictionary(snapshot):
    from vaft.plot.backend import dd

    represented = _edges(snapshot, "represented_by")
    assert ("concept:b_t", "dd:equilibrium/vacuum_toroidal_field/b0") in represented
    for quantity, paths in ontology.DECLARED_REPRESENTATIONS.items():
        for path in paths:
            info = dd.resolve(path, cross_check=False)
            assert (f"concept:{quantity}", f"dd:{path}") in represented
            if quantity == "b_t":
                assert info.units == "T" and info.documentation.startswith("Vacuum toroidal field at R0")
    # the stored product R0 B0 is still not b_t
    assert ("concept:b_t", "dd:tf/b_field_tor_vacuum_r/data") not in represented


def test_efit_is_constrained_by_the_measured_paths_its_kfile_reads(snapshot):
    """Meaning, not lineage: the measured paths EFIT fits, declared in _ecosystem and held to the k-file."""
    import inspect

    from vaft import _ecosystem
    from vaft.code.efit import kfile

    constrained = {target for source, target in _edges(snapshot, "constrained_by") if source == "code:efit"}
    efit = next(code for code in _ecosystem.EXTERNAL_CODES if code.id == "efit")
    assert constrained == {f"dd:{path}" for path in efit.constrained_by}
    for path in kfile.REQUIRED_CONSTRAINT_INPUTS:  # "magnetics.ip.0.data" -> magnetics/ip(:)/data
        canonical = ontology.canonical_dd(path.replace(".", "/").replace("/0/", "(0)/"))
        canonical = canonical.replace("(0)", "(:)")
        assert f"dd:{canonical}" in constrained, path
    source = inspect.getsource(kfile)
    for path in efit.constrained_by:
        parts = [p.replace("(:)", "") for p in path.split("/")[1:]]
        assert all(p in source for p in parts), f"{path} is declared but the k-file never reads it"
    # the measured current and the reconstructed current stay distinct paths of one concept
    assert ("concept:plasma_current", "dd:magnetics/ip(:)/data") in _edges(snapshot, "measured_by")


def test_a_measured_value_and_a_reconstructed_value_of_one_quantity_are_told_apart(snapshot):
    """One quantity, two sources: the diagnostic's path is measured_by, the equilibrium's represented_by."""
    measured, represented = _edges(snapshot, "measured_by"), _edges(snapshot, "represented_by")
    ip = "concept:plasma_current"
    assert (ip, "dd:magnetics/ip(:)/data") in measured and (ip, "dd:magnetics/ip(:)/data") not in represented
    assert (ip, "dd:equilibrium/time_slice(:)/global_quantities/ip") in represented
    assert ("concept:electron_density", "dd:thomson_scattering/channel(:)/n_e/data") in measured
    assert ("concept:electron_density", "dd:core_profiles/profiles_1d(:)/electrons/density") in represented
    # every measured_by path lies under the IDS entry of a system that measures or derives the quantity
    nodes = _nodes(snapshot)
    systems = {}
    for source, target in _edges(snapshot, "measures") | _edges(snapshot, "derives"):
        ids_path = nodes[source]["facets"].get("ids_path")
        if ids_path:
            systems.setdefault(target, set()).add(ids_path.replace(".", "/"))
    for quantity, path in measured:
        plain = path[3:].replace("(:)", "")
        assert any(plain == p or plain.startswith(p + "/") for p in systems[quantity]), (quantity, path)


# --------------------------------------------------------------------------
# reviewed code -> diagram / plot references (#2508)
# --------------------------------------------------------------------------


def _code(code_id):
    from vaft import _ecosystem

    return next(code for code in _ecosystem.EXTERNAL_CODES if code.id == code_id)


def _with_refs(code_id, refs=(), gaps=()):
    import dataclasses

    return dataclasses.replace(_code(code_id), resource_refs=tuple(refs), resource_gaps=tuple(gaps))


def _graph_with_plots():
    graph = ontology._Graph()
    ontology._taxonomy(graph)
    ontology._plots(graph)
    return graph


def test_every_resource_reference_is_a_typed_edge_to_its_canonical_node(snapshot):
    from vaft import _ecosystem

    nodes = _nodes(snapshot)
    edges = {(e["source"], e["target"], e["kind"]): e for e in snapshot["edges"]}
    for code in _ecosystem.EXTERNAL_CODES:
        for ref in code.resource_refs:
            relation = {"diagram": "illustrated_by", "plot": "plottable_by"}[ref.kind]
            edge = edges[(f"code:{code.id}", f"{ref.kind}:{ref.id}", relation)]
            assert {"role": ref.role, "scope": ref.scope, "evidence": ref.evidence,
                    "reviewed": ref.reviewed} in edge["references"]
            # identity only: the label is the canonical id, no title or preview is copied
            assert nodes[f"{ref.kind}:{ref.id}"]["label"] == ref.id
    diagrams = [node for node in snapshot["nodes"] if node["kind"] == "diagram"]
    assert diagrams and all(node["facets"]["diagram_url"] == f"/reference/diagram/#{node['label']}"
                            for node in diagrams)
    assert all("implementations" in node["views"] for node in diagrams)


def test_the_pilot_codes_resolve_to_published_builders_and_registered_plots():
    from vaft.diagram.docs_catalog import builder_names
    from vaft.plot import registry

    builders, plots = set(builder_names()), {spec.name for spec in registry.specs(status=None)}
    for code_id in ("efit", "gpec"):
        code = _code(code_id)
        assert {ref.kind for ref in code.resource_refs} == {"diagram", "plot"}, code_id
        for ref in code.resource_refs:
            assert ref.id in (builders if ref.kind == "diagram" else plots), (code_id, ref.id)


def test_a_shared_resource_is_one_node_reached_from_each_scope(snapshot):
    """dcon_rdcon_stability serves two GPEC-suite capabilities: one node, one edge, two reviewed scopes."""
    nodes = [n for n in snapshot["nodes"] if n["id"] == "diagram:dcon_rdcon_stability"]
    assert len(nodes) == 1
    edge = next(e for e in snapshot["edges"]
                if (e["source"], e["target"], e["kind"]) == ("code:gpec", "diagram:dcon_rdcon_stability",
                                                             "illustrated_by"))
    assert {r["scope"] for r in edge["references"]} == {"vaft.code.gpec._types:DCONOptions",
                                                        "vaft.code.gpec._types:RDCONOptions"}


def test_slayer_is_a_gpec_capability_never_a_code(snapshot):
    assert not any(node["id"].startswith("code:slayer") for node in snapshot["nodes"])
    scopes = {r["scope"] for e in snapshot["edges"] if e["source"] == "code:gpec" for r in e.get("references", [])}
    assert "vaft.code.gpec._types:IdealGPECOptions.singthresh_slayer_flag" in scopes


def test_reverse_lookup_from_a_resource_reaches_its_codes(snapshot):
    sources = {e["source"] for e in snapshot["edges"]
               if e["target"] == "plot:equilibrium_overview_residuals" and e["kind"] == "plottable_by"}
    assert sources == {"code:efit"}


@pytest.mark.parametrize("kind", ["diagram", "plot"])
def test_a_dangling_resource_id_fails_generation(kind):
    from vaft import _ecosystem

    ref = _ecosystem.ResourceRef(kind, "no_such_resource", "output_visualization" if kind == "plot"
                                 else "physical_principle", "vaft/_ecosystem.py", "2026-12-03")
    with pytest.raises(ontology.OntologyError, match="no_such_resource"):
        ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", [ref])])


def test_a_duplicate_reference_fails_generation_but_another_scope_does_not():
    import dataclasses

    from vaft import _ecosystem

    ref = _ecosystem.ResourceRef("diagram", "magnetic_efit", "computational_workflow", "vaft/_ecosystem.py",
                                 "2026-12-03")
    with pytest.raises(ontology.OntologyError, match="twice"):
        ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", [ref, ref])])
    scoped = _ecosystem.ResourceRef("diagram", "magnetic_efit", "computational_workflow", "vaft/_ecosystem.py",
                                    "2026-12-03", "vaft.code.efit:kinetic_pressure_points")
    another = dataclasses.replace(scoped, scope="vaft.code.efit.kfile:REQUIRED_CONSTRAINT_INPUTS")
    ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", [scoped, another])])


@pytest.mark.parametrize("field, value, match", [
    ("role", "output_visualization", "not a diagram role"),
    ("kind", "animation", "unknown resource kind"),
    ("evidence", "no/such/file.py", "not a repository file"),
    ("reviewed", "yesterday", "not YYYY-MM-DD"),
    ("scope", "vaft.code.gpec._types:IdealGPECOptions.singthresh_slayer_flag", "inside vaft.code.efit"),
    ("scope", "vaft.code.efit:no_such_capability", "names nothing"),
    ("scope", "vaft.code.efit:kinetic_pressure_points.__name__", "private or dunder"),
    ("scope", "vaft.code.efit.kfile:dataclass", "imports"),
])
def test_an_invalid_reference_contract_fails_generation(field, value, match):
    import dataclasses

    from vaft import _ecosystem

    ref = dataclasses.replace(_ecosystem.ResourceRef("diagram", "magnetic_efit", "computational_workflow",
                                                     "vaft/_ecosystem.py", "2026-12-03"), **{field: value})
    with pytest.raises(ontology.OntologyError, match=match):
        ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", [ref])])


def test_the_coverage_report_lists_gaps_and_unreviewed_codes(snapshot):
    from vaft import _ecosystem

    rows = {row["code"]: row for row in snapshot["resource_coverage"]}
    assert set(rows) == {f"code:{code.id}" for code in _ecosystem.EXTERNAL_CODES}
    assert rows["code:efit"]["status"] == rows["code:gpec"]["status"] == "reviewed"
    assert rows["code:chease"]["status"] == "unreviewed" and not rows["code:chease"]["covered"]
    slayer = [gap for gap in rows["code:gpec"]["gaps"]
              if gap["scope"] == "vaft.code.gpec._types:IdealGPECOptions.singthresh_slayer_flag"]
    assert {(gap["kind"], gap["role"]) for gap in slayer} >= {("plot", "output_visualization"),
                                                              ("diagram", "mathematical_formulation")}
    assert {"kind": "plot", "role": "numerical_diagnostics", "scope": ""} in rows["code:efit"]["covered"]
    # capability-level coverage: SLAYER has a diagram but no plot
    slayer_scope = "vaft.code.gpec._types:IdealGPECOptions.singthresh_slayer_flag"
    assert {row["kind"] for row in rows["code:gpec"]["covered"] if row["scope"] == slayer_scope} == {"diagram"}


def test_a_gap_must_say_what_is_missing():
    from vaft import _ecosystem

    gap = _ecosystem.ResourceGap("plot", "output_visualization", "", "vaft/_ecosystem.py", "2026-12-03")
    with pytest.raises(ontology.OntologyError, match="what is missing"):
        ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", gaps=[gap])])


def test_validation_evidence_is_refused_until_a_qualified_record_can_be_named():
    from vaft import _ecosystem

    ref = _ecosystem.ResourceRef("plot", "equilibrium_overview_residuals", "validation_evidence",
                                 "vaft/_ecosystem.py", "2026-12-03")
    with pytest.raises(ontology.OntologyError, match="qualified evidence record"):
        ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", [ref])])


def test_an_unscoped_and_a_scoped_claim_of_one_link_fail_generation():
    from vaft import _ecosystem

    plain = _ecosystem.ResourceRef("diagram", "magnetic_efit", "computational_workflow", "vaft/_ecosystem.py",
                                   "2026-12-03")
    scoped = _ecosystem.ResourceRef("diagram", "magnetic_efit", "computational_workflow", "vaft/_ecosystem.py",
                                    "2026-12-03", "vaft.code.efit:kinetic_pressure_points")
    for refs in ([plain, scoped], [scoped, plain]):
        with pytest.raises(ontology.OntologyError, match="both unscoped and scoped"):
            ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", refs)])


def test_a_gap_recorded_twice_fails_generation():
    from vaft import _ecosystem

    gap = _ecosystem.ResourceGap("plot", "output_visualization", "a missing plot", "vaft/_ecosystem.py",
                                 "2026-12-03")
    with pytest.raises(ontology.OntologyError, match="twice"):
        ontology._resource_refs(_graph_with_plots(), [_with_refs("efit", gaps=[gap, gap])])


def test_the_receipt_covers_the_scope_modules_and_evidence_the_references_read(snapshot):
    paths = {row["path"] for row in snapshot["source"]}
    assert {"vaft/code/gpec/_types.py", "vaft/code/efit/__init__.py", "vaft/diagram/docs_catalog.py",
            "vaft/machine_mapping/gpec_ideal.py"} <= paths
