"""The scientific ontology of VAFT, generated from its registries.

``python -m vaft._ontology_graph --output docs/_data/ontology_graph.yml``
writes what ``/reference/ontology/`` renders: the third graph beside the
source dependency graph (what imports what) and the pipeline lineage (what
produced what).  This one answers *what a thing means*: which concept a plot
visualizes, which diagnostic measures a quantity, which Data Dictionary path
represents it, which check assesses it, which convention a code uses.

It is a generated view, not a second scientific database.  Every node and
edge comes from a registry that already owns the fact, and records which:

* :mod:`vaft.plot.taxonomy` -- the controlled vocabulary: canonical subjects
  and their kinds, strict aliases, canonical quantities, families (a
  family is membership, never synonymy: ``beta_n`` is not ``beta_p``) and
  approximations (a proxy estimates a quantity, never equals it);
* :mod:`vaft.plot.registry` -- each plot's subject, quantity, IDS and the
  Data Dictionary paths it reads (through :mod:`vaft.plot.backend.dd`, which
  supplies canonical spellings, units, coordinates and lifecycle);
* :mod:`vaft.machine_mapping.registry` -- each VEST diagnostic, its IDS, what
  it measures and derives, and the mapping function;
* :mod:`vaft.validation.registry` -- named checks and their providers;
* :mod:`vaft.data.cocos` -- the COCOS convention each code or format uses;
* :mod:`vaft._ecosystem` -- external codes, their adapters and the
  IDS they are mapped into, and the reviewed references (#2508) from a code or
  one of its capabilities to canonical :mod:`vaft.diagram` builders and
  :mod:`vaft.plot` specs, checked against both catalogs;
* :mod:`vaft.formula._taxonomy` -- which quantity a formula reduces to
  which, with each formula's ``Reduction`` section as facets;
* the ``Semantics`` sections of :mod:`vaft.formula` and :mod:`vaft.process`
  docstrings -- the quantities a function consumes and produces, in the vocabulary;
* :mod:`vaft.validation.orderings` -- the physical models' approximation
  contracts, the ordering quantities they assume and the kernels computing them;
* :mod:`vaft.validation.model_contracts` -- the contracts each adapter mode
  uses, their roles and any parts of the formalism they leave uncovered;
* :mod:`vaft.formula.boundaries` -- published and derived operational
  boundaries and design guidelines, the quantity each bounds, its inputs, and
  the domain its source established it on (machine class, ranges, assumptions).

**Identity is strict.**  A term becomes a concept only through
:func:`resolve_term`, which accepts a canonical name or a registered alias
and nothing else.  A term no registry can resolve is not canonicalized: it is
listed in the snapshot's ``unresolved`` audit with where it came from, so a
gap is visible instead of silently becoming a new concept.  Nothing is read
from docstring prose and nothing from Python imports.

Edges use a small, typed vocabulary (:data:`RELATIONS`); node ids are
namespaced (``concept:``, ``diagnostic:``, ``dd:``, ...) so names the
registries legitimately reuse never collide.  Generation is offline: the Data
Dictionary comes with omas, and no database, service or solver is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = 1
_GENERATOR = "python -m vaft._ontology_graph --output docs/_data/ontology_graph.yml"
_PACKAGE = Path(__file__).resolve().parent
_ROOT = _PACKAGE.parent

#: Node kinds, and the views each appears in.
KINDS = {
    "concept": "a scientific quantity, reconstruction, model or composite subject",
    "concept_family": "a family of distinct concepts (membership, not synonymy)",
    "diagnostic": "a measurement system",
    "machine": "a machine component or system",
    "code": "an external scientific code",
    "data_format": "a data model or file format with a fixed convention",
    "plot": "a canonical VAFT plot",
    "diagram": "a canonical VAFT diagram builder (not one of its SVG or animation variants)",
    "api": "a VAFT function: a mapping, a validation provider, a code adapter, a formula or a process",
    "ids": "an IMAS IDS",
    "dd_path": "a Data Dictionary path",
    "validation": "a named validation check",
    "convention": "a COCOS or toroidal Fourier convention",
    "model": "a physical model's approximation contract: the orderings it assumes",
    "ordering_quantity": "a dimensionless ordering quantity a model's validity is judged by",
    "boundary": "a published or derived operational boundary or guideline, with the domain it was established on",
}

#: The relation vocabulary. Every edge is one of these and nothing else.
RELATIONS = {
    "member_of": "a concept belongs to a family",
    "measures": "a diagnostic measures a quantity directly",
    "derives": "a diagnostic's processing derives a quantity",
    "represented_by": "a concept or diagnostic is stored in an IDS or a Data Dictionary path",
    "measured_by": "a quantity is stored as a measurement: at a path under the IDS entry of a diagnostic or machine "
                   "system that measures or derives it (a reconstructed or modelled value stays represented_by)",
    "part_of": "a Data Dictionary path belongs to its IDS; a diagnostic system belongs to a larger one",
    "mapped_by": "a diagnostic is mapped into IMAS by a VAFT function",
    "visualized_by": "a concept is drawn by a canonical plot",
    "reads": "a plot or a data routine reads a Data Dictionary path",
    "assessed_by": "a concept is assessed by a named validation check",
    "provided_by": "a check or an ordering quantity is computed by a VAFT function",
    "uses_convention": "a code, data format or function uses a COCOS or toroidal Fourier convention",
    "implemented_by": "an external code is integrated through a VAFT adapter",
    "produces": "an external code's result is mapped into an IDS; a formula or process computes a quantity",
    "consumes": "a formula, process or boundary takes a quantity as input",
    "derived_from": "a quantity is reduced from another by a step VAFT performs outside a formula",
    "bounds": "a boundary or guideline limits a quantity, on the domain its source established it on",
    "approximates": "a proxy estimates a quantity under its own assumptions; never identity",
    "applies": "a data routine evaluates a formula on inputs it selects from data",
    "constrained_by": "a reconstruction code fits or imposes a measured Data Dictionary path as a constraint",
    "uses_contract": "a code uses a model contract only in the adapter modes and roles listed on this edge",
    "assumes": "a physical model requires an ordering quantity to be small or large",
    "illustrated_by": "a code, or one capability of it, is explained by a canonical diagram in a reviewed role",
    "plottable_by": "a canonical plot can draw what a code, or one capability of it, is given or mapped into, in a "
                    "reviewed role: compatibility, never a rendered run or a validation",
}

#: The id namespace of each kind, where it differs from the kind's name.
NAMESPACES = {"dd_path": "dd"}

#: Which node kinds each view shows. Concepts is the compact default.
VIEWS = {
    "concepts": ("concept", "concept_family", "diagnostic", "machine", "code"),
    "representations": ("concept", "diagnostic", "machine", "ids", "dd_path", "api"),
    "implementations": ("concept", "diagnostic", "machine", "code", "plot", "diagram", "api", "ids"),
    "assessment": ("concept", "diagnostic", "validation", "api", "convention", "code", "data_format",
                   "model", "ordering_quantity", "boundary"),
}

#: Taxonomy subject kind -> ontology node kind.
_SUBJECT_KIND = {
    "quantity": "concept",
    "reconstruction": "concept",
    "model": "concept",
    "composite": "concept",
    "diagnostic": "diagnostic",
    "machine": "machine",
    "code": "code",
}

#: COCOS registry names that are data formats or models rather than codes.
_FORMATS = {"imas", "omas", "geqdsk"}


class OntologyError(ValueError):
    """Two registries disagree in a way the ontology cannot represent."""


def _relative(path: str | Path) -> str:
    return Path(path).resolve().relative_to(_ROOT).as_posix()


# --------------------------------------------------------------------------
# strict identity
# --------------------------------------------------------------------------


def node_id_for_subject(name: str) -> str:
    from vaft.plot import taxonomy

    subject = taxonomy.SUBJECTS[name]
    return f"{_SUBJECT_KIND[subject.kind]}:{name}"


def resolve_term(term: str, *, quantities_only: bool = False) -> Optional[str]:
    """The node id of ``term`` if a registry names it, else ``None`` -- never a guess.

    A canonical subject or one of its strict aliases resolves to that subject;
    a canonical quantity or one of its aliases to that quantity.  Case,
    spacing and near-spellings are not folded: ``"Te"`` resolves only if the
    taxonomy registers it.  ``quantities_only`` refuses subjects that are
    not quantities (a reconstruction, a model, a composite overview).
    """
    from vaft.plot import taxonomy

    if not term:
        return None
    try:
        subject = taxonomy.resolve_subject(term)
    except KeyError:
        subject = None
    if subject is not None:
        # "what a diagnostic measures" must be a quantity, not a reconstruction or an overview
        if quantities_only and subject.kind != "quantity":
            return None
        return node_id_for_subject(subject.name)
    try:
        return f"concept:{taxonomy.resolve_quantity(term)}"
    except KeyError:
        return None


def canonical_dd(path: str) -> str:
    """A Data Dictionary path in canonical spelling, every index as ``(:)``."""
    return re.sub(r"\(\d+\)", "(:)", path)


# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------


class _Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.edges: dict[tuple[str, str, str], dict] = {}
        self.unresolved: dict[tuple[str, str], dict] = {}

    def node(self, node_id: str, kind: str, label: str, origin: str, **facets) -> dict:
        if kind not in KINDS:
            raise OntologyError(f"unknown node kind {kind!r}")
        node = self.nodes.get(node_id)
        if node is None:
            node = self.nodes[node_id] = {"id": node_id, "kind": kind, "label": label, "origins": [], "facets": {}}
        elif node["kind"] != kind:
            raise OntologyError(f"{node_id} is both a {node['kind']} and a {kind}")
        if origin not in node["origins"]:
            node["origins"].append(origin)
        for key, value in facets.items():
            if value not in (None, "", [], ()):
                node["facets"].setdefault(key, value)
        return node

    def edge(self, source: str, target: str, kind: str, origin: str, reference: Optional[dict] = None,
             *, use: Optional[dict] = None) -> None:
        if kind not in RELATIONS:
            raise OntologyError(f"unknown relation {kind!r}")
        for end in (source, target):
            if end not in self.nodes:
                raise OntologyError(f"{kind} edge names {end}, which no registry defined")
        edge = self.edges.setdefault((source, target, kind), {"source": source, "target": target, "kind": kind,
                                                              "origins": []})
        if origin not in edge["origins"]:
            edge["origins"].append(origin)
        if reference is not None:
            edge.setdefault("references", []).append(reference)
        if use is not None:
            edge.setdefault("uses", []).append(use)

    def miss(self, term: str, origin: str, context: str) -> None:
        row = self.unresolved.setdefault((term, origin), {"term": term, "origin": origin, "contexts": []})
        if context not in row["contexts"]:
            row["contexts"].append(context)


def _api(graph: _Graph, dotted: str, origin: str, role: str) -> str:
    """An API node for a dotted function, linked to its API page when it has one."""
    from vaft import _api_catalog

    module, _, name = dotted.replace(":", ".").rpartition(".")
    function = getattr(importlib.import_module(module), name, None)
    if not callable(function):
        raise OntologyError(f"{origin} names {dotted}, which is not a callable")
    page = _api_catalog.page_for(module, _api_catalog.load_inventory()) if _api_catalog.is_public(module) else None
    source = {}
    try:
        from vaft._docstring import source_span

        span = source_span(function, _ROOT, inline=False)
        source = {"path": span["path"], "line": int(span["line"]), "end_line": int(span["end_line"])}
    except Exception:  # noqa: BLE001 - a builtin or a wrapped callable has no span
        source = {}
    node_id = f"api:{module}.{name}"
    graph.node(node_id, "api", f"{module}.{name}", origin, role=role,
               api_url=f"/reference/api/{page}/#{module}.{name}" if page else "", source=source)
    return node_id


def _taxonomy(graph: _Graph) -> None:
    from vaft.plot import taxonomy

    origin = "vaft.plot.taxonomy"
    for subject in taxonomy.SUBJECTS.values():
        graph.node(node_id_for_subject(subject.name), _SUBJECT_KIND[subject.kind], subject.name, origin,
                   concept_kind=subject.kind, aliases=sorted(subject.aliases))
    quantities: dict[str, list[str]] = {name: [] for name in taxonomy.CANONICAL_QUANTITIES}
    for alias, canonical in taxonomy.QUANTITY_ALIASES.items():
        quantities.setdefault(canonical, [])
        if alias != canonical:
            quantities[canonical].append(alias)
    for canonical, aliases in sorted(quantities.items()):
        graph.node(f"concept:{canonical}", "concept", canonical, origin, concept_kind="quantity",
                   aliases=sorted(aliases))
    for proxy, quantity in sorted(taxonomy.APPROXIMATIONS.items()):
        source, target = resolve_term(proxy, quantities_only=True), resolve_term(quantity, quantities_only=True)
        if source is None or target is None or source == target:
            raise OntologyError(f"APPROXIMATIONS pairs {proxy} with {quantity}: both must be distinct quantities")
        graph.edge(source, target, "approximates", origin)
    for family in taxonomy.FAMILIES.values():
        family_id = f"concept_family:{family.name}"
        graph.node(family_id, "concept_family", family.name, origin, aliases=sorted(family.aliases))
        for member in family.members:
            member_id = resolve_term(member)
            if member_id is None:
                raise OntologyError(f"family {family.name} names {member}, which the taxonomy does not define")
            graph.edge(member_id, family_id, "member_of", origin)


def _ids(graph: _Graph, name: str, origin: str) -> str:
    graph.node(f"ids:{name}", "ids", name, origin)
    return f"ids:{name}"


def _dd(graph: _Graph, path: str, origin: str) -> Optional[str]:
    from vaft.plot.backend import dd

    canonical = canonical_dd(path)
    try:
        info = dd.resolve(canonical, cross_check=False)
    except KeyError:
        graph.miss(canonical, origin, "not in the Data Dictionary")
        return None
    ids = canonical.split("/", 1)[0]
    node_id = f"dd:{canonical}"
    graph.node(node_id, "dd_path", canonical, origin, ids=ids, units=info.units,
               coordinates=list(info.coordinates), data_type=info.data_type,
               lifecycle=info.lifecycle_status, dd_version=info.dd_version,
               documentation=(info.documentation or "").split("\n", 1)[0][:240])
    graph.edge(node_id, _ids(graph, ids, origin), "part_of", origin)
    return node_id


def _plots(graph: _Graph) -> None:
    import vaft.plot  # noqa: F401 - registers every renderer
    from vaft.plot import registry
    from vaft.plot.backend import dd

    origin = "vaft.plot.registry"
    rescaled: list[tuple[str, str]] = []
    for spec in sorted(registry.specs(status=None), key=lambda s: s.name):
        plot_id = f"plot:{spec.name}"
        graph.node(plot_id, "plot", spec.name, origin, view=spec.view, domain=spec.domain,
                   quantity=spec.quantity, description=spec.description,
                   plot_url=f"/reference/plot/#{spec.name}")
        subject_id = node_id_for_subject(spec.subject)
        graph.edge(subject_id, plot_id, "visualized_by", origin)
        quantity_id = resolve_term(spec.quantity, quantities_only=True) if spec.quantity else None
        if spec.quantity and quantity_id is None:
            graph.miss(spec.quantity, origin, f"quantity of {spec.name}")
        elif quantity_id and quantity_id != subject_id:
            graph.edge(quantity_id, plot_id, "visualized_by", origin)
        data_paths = []
        transformed = False
        for path in dd.dd_paths(spec.name):
            node = _dd(graph, path.canonical, origin)
            if node is None:
                continue
            graph.edge(plot_id, node, "reads", origin)
            if path.role == "data":
                data_paths.append(node)
            elif path.role == "divisor":
                transformed = True
        # The one unambiguous representation rule: a plot of a single quantity
        # that reads exactly one quantity path, as stored, shows where that
        # quantity lives.  A path the plot divides by another (B_t from
        # tf.b_field_tor_vacuum_r, which is R0 B0 in T m) stores a different
        # quantity: the plotted one is derived from whatever that path represents.
        if spec.quantity:
            drawn = quantity_id  # an unresolved quantity never falls back to the subject
        else:
            drawn = subject_id if subject_id.startswith("concept:") else None
        concept_kind = graph.nodes[drawn]["facets"].get("concept_kind") if drawn else None
        if drawn and concept_kind == "quantity" and len(set(data_paths)) == 1:
            if transformed:
                rescaled.append((drawn, data_paths[0]))
            else:
                graph.edge(drawn, data_paths[0], "represented_by", origin)
    for drawn, path in rescaled:
        stored = sorted(e["source"] for e in graph.edges.values()
                        if e["kind"] == "represented_by" and e["target"] == path and e["source"] != drawn)
        for source in stored:
            graph.edge(drawn, source, "derived_from", origin)


def _diagnostics(graph: _Graph) -> None:
    from vaft.machine_mapping.registry import load_diagnostic_registry, validate_diagnostic_registry
    from vaft.plot import taxonomy

    origin = "vaft.machine_mapping.registry"
    records = load_diagnostic_registry()
    # A record's `subject` must be a vocabulary subject; the registry loader does not
    # know the vocabulary (machine_mapping never imports vaft.plot), so check it here.
    validate_diagnostic_registry(records, subjects=taxonomy.SUBJECTS)
    # Identity is the record's declared taxonomy `subject`, never a spelling match: a
    # record that alone names its subject *is* that diagnostic; several records naming
    # one subject (magnetics.ip, magnetics.internal_probe, ...) are parts of it.
    named: dict[str, list[str]] = {}
    for record_id, record in records.items():
        if record.get("subject"):
            named.setdefault(record["subject"], []).append(record_id)
    for record_id, record in sorted(records.items()):
        subject = record.get("subject")
        parent = None
        if subject and len(named[subject]) == 1:
            node_id = node_id_for_subject(subject)
        else:
            node_id = f"diagnostic:{record_id}"
            if subject:
                parent = node_id_for_subject(subject)
        kind = node_id.split(":", 1)[0]
        graph.node(node_id, kind, record.get("name") or record_id, origin, registry_id=record_id,
                   family=record.get("family"), category=record.get("category"),
                   availability=record.get("availability"), lifecycle=record.get("lifecycle"),
                   mapping_status=record.get("mapping_status"), ids_path=record.get("ids_path"),
                   diagnostics_url="/reference/vest-diagnostics/")
        if parent:
            graph.edge(node_id, parent, "part_of", origin)
        ids = record.get("ids")
        if ids and ids != "not_developed":
            graph.edge(node_id, _ids(graph, ids, origin), "represented_by", origin)
        quantities = record.get("quantities") or {}
        for relation, group in (("measures", "measured"), ("derives", "derived")):
            for term in quantities.get(group) or []:
                target = resolve_term(term, quantities_only=True)
                if target is None:
                    graph.miss(term, origin, f"{group} by {record_id}")
                elif target != node_id:
                    graph.edge(node_id, target, relation, origin)
        mapping = record.get("mapping") or {}
        if mapping.get("module") and mapping.get("entrypoint"):
            api = _api(graph, f"{mapping['module']}.{mapping['entrypoint']}", origin, "mapping")
            graph.edge(node_id, api, "mapped_by", origin)


def _measurements(graph: _Graph) -> None:
    """Tell a measured value from a reconstructed one by where it is stored.

    A ``represented_by`` edge from a quantity to a Data Dictionary path becomes
    ``measured_by`` when the path lies under the IDS entry (``ids_path``) of a
    diagnostic or machine system that ``measures`` or ``derives`` that quantity:
    ``magnetics/ip(:)/data`` under ``magnetics.ip`` for the plasma current, but
    not ``equilibrium/.../global_quantities/ip``, the same quantity reconstructed.
    One quantity, two sources; nothing is inferred from the path's name.
    """
    origin = "vaft.machine_mapping.registry"
    systems: dict[str, list[str]] = {}
    for (source, target, kind) in list(graph.edges):
        if kind in ("measures", "derives"):
            ids_path = graph.nodes[source]["facets"].get("ids_path")
            if ids_path:
                systems.setdefault(target, []).append(ids_path.replace(".", "/"))
    for (source, target, kind), edge in list(graph.edges.items()):
        if kind != "represented_by" or source not in systems or not target.startswith("dd:"):
            continue
        plain = target[3:].replace("(:)", "")
        if any(plain == prefix or plain.startswith(prefix + "/") for prefix in systems[source]):
            del graph.edges[(source, target, kind)]
            graph.edge(source, target, "measured_by", origin)
            for previous in edge["origins"]:
                graph.edge(source, target, "measured_by", previous)


def _validation(graph: _Graph) -> None:
    from vaft.validation.credibility import CATEGORY_AXES, CHECK_AXES
    from vaft.validation.registry import CHECKS

    origin = "vaft.validation.registry"
    for key, spec in sorted(CHECKS.items()):
        check_id = f"validation:{key}"
        # The axis describes what the check assesses, independent of any run's outcome.
        axis = CHECK_AXES.get(key, CATEGORY_AXES[spec.category])
        graph.node(check_id, "validation", key, origin, category=spec.category, unit=spec.unit, axis=axis,
                   method=spec.method, measure=spec.measure,
                   tolerance=list(spec.tolerance) if spec.tolerance else None)
        graph.edge(check_id, _api(graph, spec.provider, origin, "validation provider"), "provided_by", origin)
        # a check key names what it checks: <category>.<checked thing>
        checked = key.split(".", 1)[1]
        target = resolve_term(checked)
        if target and target.split(":", 1)[0] not in {"concept", "diagnostic"}:
            target = None
        if target and target.startswith("concept:") and graph.nodes[target]["facets"].get("concept_kind") != "quantity":
            target = None
        if target is None:
            graph.miss(checked, origin, f"checked by {key}")
        else:
            graph.edge(target, check_id, "assessed_by", origin)


def _code_node(graph: _Graph, name: str, origin: str, label: str = "", **facets) -> str:
    if name in _FORMATS:
        graph.node(f"data_format:{name}", "data_format", label or name, origin, **facets)
        return f"data_format:{name}"
    resolved = resolve_term(name)
    node_id = resolved if resolved and resolved.startswith("code:") else f"code:{name}"
    graph.node(node_id, "code", label or name, origin, **facets)
    return node_id


def _conventions(graph: _Graph) -> None:
    from vaft.data import cocos

    origin = "vaft.data.cocos"
    for name in sorted(cocos.known_codes()):
        convention = cocos.convention_for(name)
        node_id = _code_node(graph, name, origin, psi_unit=convention.psi_unit,
                             convention_confirmed=bool(convention.confirmed),
                             convention_note=convention.notes)
        if convention.cocos is None:
            graph.nodes[node_id]["facets"].setdefault("cocos", "identified per file")
            continue
        convention_id = f"convention:cocos_{convention.cocos}"
        graph.node(convention_id, "convention", f"COCOS {convention.cocos}", origin)
        graph.edge(node_id, convention_id, "uses_convention", origin)


def _fourier_conventions(graph: _Graph) -> None:
    """Link each Fourier kernel to its declared toroidal convention."""
    from vaft.data import fourier

    origin = "vaft.data.fourier"
    for name, convention in sorted(fourier.CONVENTIONS.items()):
        node_id = f"convention:fourier_{name}"
        graph.node(node_id, "convention", name.replace("_", " "), origin, family="toroidal Fourier",
                   kernel_sign=convention.kernel_sign, coefficient_scale=convention.coefficient_scale,
                   toroidal_angle=convention.toroidal_angle, phase_origin=convention.phase_origin,
                   poloidal_angle=convention.poloidal_angle)
        if convention.source:
            graph.edge(_api(graph, convention.source, origin, "Fourier kernel"), node_id, "uses_convention", origin)


def _external_codes(graph: _Graph) -> None:
    from vaft import _ecosystem
    from vaft.database.sources import STAGE_REPLICATION

    origin = "vaft._ecosystem"
    for code in _ecosystem.EXTERNAL_CODES:
        node_id = _code_node(graph, code.id, origin, label=code.name, roles=list(code.roles), mode=code.mode,
                             maturity=code.maturity, code_url=f"/reference/external-codes/#code-{code.id}")
        graph.nodes[node_id]["label"] = code.name  # the catalog names a code, whichever registry met it first
        adapter_id = f"api:{code.adapter}"
        graph.node(adapter_id, "api", code.adapter, origin, role="code adapter",
                   api_url=f"/reference/api/code/#module-{code.adapter}")
        graph.edge(node_id, adapter_id, "implemented_by", origin)
        for path in code.constrained_by:
            dd_node = _dd(graph, path, origin)
            if dd_node is None:
                raise OntologyError(f"{code.id} is constrained by {path}, which is not in the Data Dictionary")
            graph.edge(node_id, dd_node, "constrained_by", origin)
        for entry in code.standardized:
            ids = entry.ids
            if entry.via.startswith("stage:"):
                ids = STAGE_REPLICATION[entry.via.split(":", 1)[1]].ids
            for name in ids:
                graph.edge(node_id, _ids(graph, name, origin), "produces", origin)


def _diagram_builders() -> list[str]:
    """The canonical diagram identities: the public builders the diagram catalog publishes."""
    from vaft.diagram.docs_catalog import builder_names

    return builder_names()


def _resolve_scope(code, scope: str) -> None:
    """A capability scope names the code adapter's own declaration: ``module:Qualname[.attribute]``."""
    import dataclasses

    def inside(name: str) -> bool:
        return name == code.adapter or name.startswith(code.adapter + ".")

    module, _, qualname = scope.partition(":")
    if not qualname or not inside(module):
        raise OntologyError(f"{code.id}: scope {scope!r} is not module:qualname inside {code.adapter}")
    parts = qualname.split(".")
    if any(not part or part.startswith("_") for part in parts):
        raise OntologyError(f"{code.id}: scope {scope!r} names a private or dunder attribute")
    target: Any = importlib.import_module(module)
    for index, part in enumerate(parts):
        if dataclasses.is_dataclass(target) and isinstance(target, type) and part in {
                f.name for f in dataclasses.fields(target)}:
            target = None  # a dataclass field: declared, whatever its default
            continue
        if target is None or not hasattr(target, part):
            raise OntologyError(f"{code.id}: scope {scope!r} names nothing the adapter declares")
        target = getattr(target, part)
        # the capability must be the adapter's own class or function, not something it imports
        owner = getattr(target, "__module__", None) if isinstance(target, type) or callable(target) else None
        if index == 0 and owner is not None and not inside(owner):
            raise OntologyError(f"{code.id}: scope {scope!r} names something {code.adapter} imports, "
                                "not a declaration of its own")


def _check_reference(code, kind: str, role: str, evidence: str, reviewed: str, scope: str) -> None:
    from vaft import _ecosystem

    roles = _ecosystem.RESOURCE_KINDS.get(kind)
    if roles is None:
        raise OntologyError(f"{code.id}: unknown resource kind {kind!r}")
    if role not in roles:
        raise OntologyError(f"{code.id}: {role!r} is not a {kind} role ({', '.join(roles)})")
    if not evidence or not (_ROOT / evidence).is_file():
        raise OntologyError(f"{code.id}: evidence {evidence!r} is not a repository file")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", reviewed or ""):
        raise OntologyError(f"{code.id}: reviewed date {reviewed!r} is not YYYY-MM-DD")
    if role == "validation_evidence":
        # #2508: validation evidence points to a qualified evidence record, which no registry
        # exposes yet; a plot recipe or a source file is not one
        raise OntologyError(f"{code.id}: validation_evidence needs a qualified evidence record, "
                            "which resource references cannot name yet")
    if scope:
        _resolve_scope(code, scope)


def _resource_refs(graph: _Graph, codes=None) -> list[dict]:
    """Reviewed code -> diagram/plot references, and the coverage report of #2508.

    Every reference must name a canonical id its catalog defines (a dangling id
    fails generation, never becomes a node), one of its kind's roles, an
    existing evidence file and, when scoped, a declaration of the code's own
    adapter.  A reference repeated with the same kind, id, role and scope is
    rejected.  Returns one coverage row per code: the roles it references, the
    gaps it records and whether it has been reviewed at all.
    """
    from vaft import _ecosystem

    origin = "vaft._ecosystem"
    codes = _ecosystem.EXTERNAL_CODES if codes is None else codes
    diagrams = set(_diagram_builders())
    plots = {node["label"] for node in graph.nodes.values() if node["kind"] == "plot"}
    coverage = []
    for code in codes:
        node_id = _code_node(graph, code.id, origin, label=code.name)
        seen: set[tuple[str, str, str, str]] = set()
        for ref in code.resource_refs:
            _check_reference(code, ref.kind, ref.role, ref.evidence, ref.reviewed, ref.scope)
            key = (ref.kind, ref.id, ref.role, ref.scope)
            if key in seen:
                raise OntologyError(f"{code.id} references {ref.kind}:{ref.id} as {ref.role} twice"
                                    + (f" in scope {ref.scope}" if ref.scope else ""))
            seen.add(key)
            if (*key[:3], "") in seen and any(k[:3] == key[:3] and k[3] for k in seen):
                raise OntologyError(f"{code.id} references {ref.kind}:{ref.id} as {ref.role} both unscoped and "
                                    "scoped: the unscoped link already covers every capability")
            if ref.kind == "diagram":
                if ref.id not in diagrams:
                    raise OntologyError(f"{code.id} references diagram {ref.id!r}, which vaft.diagram does not publish")
                target = f"diagram:{ref.id}"
                graph.node(target, "diagram", ref.id, "vaft.diagram", diagram_url=f"/reference/diagram/#{ref.id}")
                relation = "illustrated_by"
            else:
                if ref.id not in plots:
                    raise OntologyError(f"{code.id} references plot {ref.id!r}, which vaft.plot does not register")
                target, relation = f"plot:{ref.id}", "plottable_by"
            graph.edge(node_id, target, relation, origin, reference={
                "role": ref.role, "scope": ref.scope, "evidence": ref.evidence, "reviewed": ref.reviewed})
        gaps = []
        wanted: set[tuple[str, str, str, str]] = set()
        for gap in code.resource_gaps:
            _check_reference(code, gap.kind, gap.role, gap.evidence, gap.reviewed, gap.scope)
            if not gap.wanted:
                raise OntologyError(f"{code.id}: a resource gap must say what is missing")
            gap_key = (gap.kind, gap.role, gap.scope, gap.wanted)
            if gap_key in wanted:
                raise OntologyError(f"{code.id} records the gap {gap.wanted!r} twice")
            wanted.add(gap_key)
            gaps.append({"kind": gap.kind, "role": gap.role, "scope": gap.scope, "wanted": gap.wanted,
                         "evidence": gap.evidence, "reviewed": gap.reviewed})
        covered = sorted({(ref.kind, ref.role, ref.scope) for ref in code.resource_refs})
        coverage.append({
            "code": node_id,
            "status": "reviewed" if code.resource_refs or code.resource_gaps else "unreviewed",
            "covered": [{"kind": kind, "role": role, "scope": scope} for kind, role, scope in covered],
            "gaps": sorted(gaps, key=lambda g: (g["kind"], g["role"], g["scope"], g["wanted"])),
        })
    return sorted(coverage, key=lambda row: row["code"])


def _formula_api(graph: _Graph, key: str, origin: str) -> str:
    """The API node of a ``"category.name"`` formula, carrying its ``Reduction`` section."""
    from vaft.formula.catalog import describe

    spec = describe(key)
    node_id = _api(graph, f"{spec.module}.{spec.qualname.rsplit('.', 1)[-1]}", origin, "formula")
    if spec.reduction is not None:
        reduction = spec.reduction
        # the Reduction section is the formula catalog's fact, whichever registry reached the formula
        graph.node(node_id, "api", graph.nodes[node_id]["label"], "vaft.formula.catalog",
                   reduction_input=list(reduction.input),
                   reduction_output=reduction.output, reduction_kind=reduction.kind, locality=reduction.locality,
                   physical_role=reduction.role)
    return node_id


def _reductions(graph: _Graph) -> None:
    """Formula reductions: which quantity is reduced to which, and by which formula.

    The reduction graphs name quantities by their own keys (``s_hat``,
    ``j_phi_field``).  A key becomes an edge only through the ``concept`` its
    ``Quantity`` declares, resolved by :func:`resolve_term`; a key without one
    is audited, never matched by spelling.
    """
    from vaft.formula import _taxonomy

    origin = "vaft.formula._taxonomy"

    def concept(key: str) -> Optional[str]:
        declared = _taxonomy.QUANTITIES[key].concept
        if declared is None:
            return None
        resolved = resolve_term(declared, quantities_only=True)
        if resolved is None:
            raise OntologyError(f"reduction quantity {key} declares concept {declared}, which the vocabulary lacks")
        return resolved

    for family, relations in _taxonomy.REDUCTION_FAMILIES.items():
        for relation in relations:
            target = concept(relation.target)
            sources = [(key, concept(key)) for key in relation.sources]
            step = relation.formula or relation.kind
            if target is None:
                graph.miss(relation.target, origin,
                           f"produced by {step} from {' + '.join(relation.sources)} ({family})")
            for key, source in sources:
                if source is None:
                    graph.miss(key, origin, f"reduced by {step} to {relation.target} ({family})")
            if relation.formula:
                if target is None and not any(source for _, source in sources):
                    continue  # nothing the vocabulary knows: the formula would be an island
                api = _formula_api(graph, relation.formula, origin)
                for _, source in sources:
                    if source:
                        graph.edge(api, source, "consumes", origin)
                if target:
                    graph.edge(api, target, "produces", origin)
            elif target:
                for _, source in sources:
                    if source and source != target:
                        graph.edge(target, source, "derived_from", origin)


def _semantics(graph: _Graph) -> None:
    """The ``Semantics`` sections of formulas and processes.

    Every term must be a quantity of the vocabulary: the section is a contract,
    so an unknown term is an error here, not an audit row.
    """
    from vaft.formula.catalog import list_formulas
    from vaft.process.catalog import list_processes

    for origin, specs in (("vaft.formula.catalog", list_formulas()), ("vaft.process.catalog", list_processes())):
        for spec in specs:
            if spec.semantics is None:
                continue
            if origin == "vaft.formula.catalog":
                api = _formula_api(graph, spec.qualname, origin)  # with its Reduction facets
            else:
                api = _api(graph, f"{spec.module}.{spec.name}", origin, "process")
            for relation, terms in (("consumes", spec.semantics.consumes), ("produces", spec.semantics.produces)):
                for term in terms:
                    target = resolve_term(term, quantities_only=True)
                    if target is None:
                        named = resolve_term(term)
                        what = (f"a {graph.nodes[named]['facets'].get('concept_kind') or named.split(':', 1)[0]} "
                                "subject, not a quantity") if named in graph.nodes else "no term of the vocabulary"
                        raise OntologyError(f"{spec.module}.{spec.name} Semantics {relation} {term!r}, which is "
                                            f"{what} (vaft.plot.taxonomy)")
                    graph.edge(api, target, relation, origin)


#: Data Dictionary paths that store exactly one vocabulary quantity, as stored, where the plot rule
#: cannot see it because no single-quantity plot reads the path alone.  ``quantity -> paths``.  The
#: tests hold each path to the Data Dictionary's own unit and definition.
DECLARED_REPRESENTATIONS = {
    # "Vacuum toroidal field at R0 [T]": B0 itself, whereas tf/b_field_tor_vacuum_r is R0 B0 [T m]
    "b_t": ("equilibrium/vacuum_toroidal_field/b0", "core_profiles/vacuum_toroidal_field/b0"),
}


def _declared_representations(graph: _Graph) -> None:
    origin = "vaft._ontology_graph"
    for quantity, paths in DECLARED_REPRESENTATIONS.items():
        target = resolve_term(quantity, quantities_only=True)
        if target is None:
            raise OntologyError(f"DECLARED_REPRESENTATIONS names {quantity}, which is no quantity of the vocabulary")
        for path in paths:
            node = _dd(graph, path, origin)
            if node is None:
                raise OntologyError(f"DECLARED_REPRESENTATIONS names {path}, which is not in the Data Dictionary")
            graph.edge(target, node, "represented_by", origin)


#: Data-facing routines outside the formula and process catalogs: the formulas
#: (``"category.name"``) each *applies* and the Data Dictionary paths it *reads*
#: to select their inputs.  Their ``Semantics`` section says what they consume
#: and produce.  The tests check that each routine calls every formula and
#: names every path listed here.
DATA_ROUTINES = {
    "vaft.omas.edge_q.edge_q_estimate": {
        "applies": (
            "equilibrium.estimated_q95",
            "equilibrium.normalized_plasma_current",
            "equilibrium.q_star_cylindrical",
            "equilibrium.q_star_kink",
        ),
        # source="equilibrium": the boundary shape (or its outline), I_p and R0 B0 of each time slice;
        # source="magnetics": the measured I_p and the tf field R0 B0; q_95 is returned beside the estimate
        "reads": (
            "equilibrium/time_slice(:)/boundary/minor_radius",
            "equilibrium/time_slice(:)/boundary/geometric_axis/r",
            "equilibrium/time_slice(:)/boundary/elongation",
            "equilibrium/time_slice(:)/boundary/triangularity",
            "equilibrium/time_slice(:)/boundary/outline/r",
            "equilibrium/time_slice(:)/boundary/outline/z",
            "equilibrium/time_slice(:)/global_quantities/ip",
            "equilibrium/time_slice(:)/global_quantities/q_95",
            "equilibrium/vacuum_toroidal_field/b0",
            "equilibrium/vacuum_toroidal_field/r0",
            "magnetics/ip(:)/data",
            "tf/b_field_tor_vacuum_r/data",
        ),
    },
}


def _data_routines(graph: _Graph) -> None:
    """The ``Semantics`` sections of :data:`DATA_ROUTINES`, held to the same contract."""
    from vaft._semantics import parse_semantics
    from vaft.process._docstring import parse_docstring

    origin = "vaft.omas"
    for dotted, declared in DATA_ROUTINES.items():
        module, _, name = dotted.rpartition(".")
        function = getattr(importlib.import_module(module), name)
        semantics, errors = parse_semantics(parse_docstring(function.__doc__).section("Semantics"))
        if errors or semantics is None:
            raise OntologyError(f"{dotted} is listed in DATA_ROUTINES but its Semantics section "
                                f"is {'missing' if not errors else '; '.join(errors)}")
        api = _api(graph, dotted, origin, "data routine")
        for key in declared["applies"]:
            graph.edge(api, _formula_api(graph, key, origin), "applies", origin)
        for path in declared["reads"]:
            node = _dd(graph, path, origin)
            if node is None:
                raise OntologyError(f"{dotted} reads {path}, which is not in the Data Dictionary")
            graph.edge(api, node, "reads", origin)
        for relation, terms in (("consumes", semantics.consumes), ("produces", semantics.produces)):
            for term in terms:
                target = resolve_term(term, quantities_only=True)
                if target is None:
                    raise OntologyError(f"{dotted} Semantics {relation} {term!r}, which is no quantity of the "
                                        "vocabulary (vaft.plot.taxonomy)")
                graph.edge(api, target, relation, origin)


def _boundaries(graph: _Graph) -> None:
    """Operational boundaries and guidelines: what each bounds, from what, and where it holds.

    A boundary quantity reaches the vocabulary only through the ``concept`` it
    declares (#2163), never through its name: ``concept=None`` is a statement
    (|I_p| in MA is a magnitude, not the signed ``plasma_current``), so such a
    quantity gets no edge and is listed on the boundary as ``unlinked``.
    """
    from vaft.formula import boundaries

    origin = "vaft.formula.boundaries"

    def concept(quantity) -> Optional[str]:
        if quantity.concept is None:
            return None
        resolved = resolve_term(quantity.concept, quantities_only=True)
        if resolved is None:
            raise OntologyError(f"boundary quantity {quantity.name} declares concept {quantity.concept}, "
                                "which the vocabulary lacks")
        return resolved

    for key in boundaries.list_boundaries():
        entry = boundaries.get_boundary(key)
        if not isinstance(entry, boundaries.Boundary):
            continue  # a window pairs two boundaries; it bounds nothing of its own
        node_id = f"boundary:{key}"
        applicability = entry.applicability
        unlinked = [q.name for q in (entry.target, *entry.inputs) if q.concept is None]
        graph.node(node_id, "boundary", key, origin, family=entry.family, boundary_kind=entry.kind,
                   form=entry.form, allowed_side=entry.allowed_side, hardness=entry.hardness,
                   coefficient=entry.coefficient if entry.form == "threshold" else None,
                   source_origin=entry.origin, basis=entry.basis, event=entry.event,
                   bounded_quantity=entry.target.name, unit=entry.target.unit, unlinked=unlinked,
                   machine_class=applicability.machine_class,
                   ranges={name: list(bounds) for name, bounds in sorted(applicability.ranges.items())} or None,
                   assumptions=list(applicability.assumptions),
                   references=[source.citation + (f", doi:{source.doi}" if source.doi else "")
                               for source in entry.sources])
        target = concept(entry.target)
        if target:
            graph.edge(node_id, target, "bounds", origin)
        for quantity in entry.inputs:
            source = concept(quantity)
            if source:
                graph.edge(node_id, source, "consumes", origin)


def _orderings(graph: _Graph) -> None:
    """Approximation contracts, the ordering quantities they assume and their kernels."""
    from vaft.validation import orderings

    origin = "vaft.validation.orderings"
    for name, quantity in sorted(orderings.ORDERING_QUANTITIES.items()):
        node_id = f"ordering_quantity:{name}"
        graph.node(node_id, "ordering_quantity", name, origin, definition=quantity.definition,
                   scale=quantity.scale, scope=quantity.scope, group=quantity.group)
        for kernel in quantity.kernels:
            graph.edge(node_id, _formula_api(graph, kernel, origin), "provided_by", origin)
    for name, contract in sorted(orderings.CONTRACTS.items()):
        node_id = f"model:{name}"
        graph.node(node_id, "model", name, origin, physical_model=contract.physical_model,
                   assumptions=[f"{a.quantity} {a.ordering} ({a.scope}): {a.meaning}" for a in contract.assumptions],
                   limitations=list(contract.limitations), references=list(contract.references))
        for assumption in contract.assumptions:
            target = f"ordering_quantity:{assumption.quantity}"
            if target not in graph.nodes:
                raise OntologyError(f"contract {name} assumes {assumption.quantity}, which is no ordering quantity")
            graph.edge(node_id, target, "assumes", origin)


def _model_contracts(graph: _Graph) -> None:
    """Link codes to models by adapter mode and role, without evaluating a run."""
    from vaft.validation.model_contracts import ADAPTER_MODES

    origin = "vaft.validation.model_contracts"
    mapped: dict[str, list[str]] = {}
    unmapped: dict[str, set[str]] = {}
    for mode in ADAPTER_MODES:
        code_id = _code_node(graph, mode.adapter, origin)
        uses, reasons = mode.contracts()
        for use in uses:
            target = f"model:{use.contract}"
            if target not in graph.nodes:
                raise OntologyError(f"adapter mode {mode.key} names contract {use.contract}, which is no model")
            graph.edge(code_id, target, "uses_contract", origin, use={"mode": mode.mode, "role": use.role})
            mapped.setdefault(code_id, []).append(f"{mode.mode}: {use.contract} ({use.role})")
        # A reduced model can inherit a contract and still have an uncovered closure.
        for reason in reasons:
            unmapped.setdefault(code_id, set()).add(f"{mode.mode}: {reason}")
    for code_id, rows in mapped.items():
        graph.nodes[code_id]["facets"]["contract_modes"] = sorted(rows)
    for code_id, reasons in unmapped.items():
        graph.nodes[code_id]["facets"]["unmapped_modes"] = sorted(reasons)


def _adapter_formalism_files() -> list[Path]:
    """Track the builders behind the public adapter exports used by ADAPTER_MODES."""
    import inspect

    from vaft.code.formalism import PlasmaFormalism
    from vaft.code.gacode import cgyro, neo, tglf
    from vaft.code.gacode._formalism import tglf_surrogate_plasma_formalism

    sources = (PlasmaFormalism, cgyro.plasma_formalism, neo.plasma_formalism,
               tglf.plasma_formalism, tglf_surrogate_plasma_formalism)
    return [Path(inspect.getfile(source)).resolve() for source in sources]


def _ambiguous_aliases(graph: _Graph) -> None:
    """An alias that identifies two different subjects identifies nothing; drop and audit it.

    Ids are namespaced, so an alias may share its bare spelling with a node of
    another kind (``tf`` is an alias of ``machine:tf_coil`` and the name of
    ``ids:tf``): the alias still resolves to exactly one subject.  What makes an
    alias ambiguous is resolving elsewhere -- two nodes claiming it, or the
    vocabulary resolving it to a different concept than the node that lists it.
    """
    claims: dict[str, set] = {}
    for node in graph.nodes.values():
        for alias in node["facets"].get("aliases") or []:
            claims.setdefault(alias, set()).add(node["id"])
    for node in graph.nodes.values():
        aliases = node["facets"].get("aliases") or []
        if not aliases:
            continue
        kept = []
        for alias in aliases:
            resolved = resolve_term(alias)
            others = (claims[alias] - {node["id"]}) | ({resolved} if resolved not in (None, node["id"]) else set())
            if others:
                graph.miss(alias, node["origins"][0],
                           f"alias of {node['id']} also identifies {', '.join(sorted(others))}")
            else:
                kept.append(alias)
        node["facets"]["aliases"] = kept


def _views(graph: _Graph) -> None:
    for node in graph.nodes.values():
        node["views"] = sorted(view for view, kinds in VIEWS.items() if node["kind"] in kinds)


def ontology_snapshot(provenance: Mapping[str, str] | None = None) -> dict:
    """The ontology as one deterministic, documentation-ready mapping."""
    graph = _Graph()
    _taxonomy(graph)
    _plots(graph)
    _declared_representations(graph)
    _diagnostics(graph)
    _measurements(graph)
    _validation(graph)
    _conventions(graph)
    _external_codes(graph)
    coverage = _resource_refs(graph)
    from vaft import _ecosystem

    read_by_references = set()
    for code in _ecosystem.EXTERNAL_CODES:
        for item in (*code.resource_refs, *code.resource_gaps):
            read_by_references.add(_ROOT / item.evidence)
            if item.scope:
                read_by_references.add(Path(importlib.import_module(item.scope.split(":", 1)[0]).__file__).resolve())
    _reductions(graph)
    _semantics(graph)
    _data_routines(graph)
    _orderings(graph)
    _model_contracts(graph)
    _boundaries(graph)
    _fourier_conventions(graph)
    _ambiguous_aliases(graph)
    _views(graph)

    import vaft.data.cocos as cocos_module
    import vaft.data.fourier as fourier_module
    import vaft.formula._taxonomy as reduction_module
    import vaft.formula.boundaries as boundaries_module
    import vaft.plot.taxonomy as taxonomy_module
    import vaft.validation.credibility as credibility_module
    import vaft.validation.orderings as orderings_module
    import vaft.validation.registry as validation_module

    files = [
        Path(__file__).resolve(), Path(taxonomy_module.__file__).resolve(),
        Path(validation_module.__file__).resolve(), Path(cocos_module.__file__).resolve(),
        Path(credibility_module.__file__).resolve(),
        Path(fourier_module.__file__).resolve(),
        _ROOT / "vaft" / "machine_mapping" / "vest.yaml", _ROOT / "vaft" / "_ecosystem.py",
        _ROOT / "vaft" / "plot" / "registry.py", _ROOT / "vaft" / "plot" / "backend" / "dd.py",
        Path(reduction_module.__file__).resolve(), Path(orderings_module.__file__).resolve(),
        _ROOT / "vaft" / "validation" / "model_contracts.py", *_adapter_formalism_files(),
        Path(boundaries_module.__file__).resolve(), _ROOT / "vaft" / "diagram" / "__init__.py",
        _ROOT / "vaft" / "diagram" / "docs_catalog.py", *sorted(read_by_references),
    ]
    nodes = sorted(graph.nodes.values(), key=lambda n: n["id"])
    for node in nodes:
        node["origins"] = sorted(node["origins"])
        node["facets"] = {key: node["facets"][key] for key in sorted(node["facets"])}
    edges = sorted(graph.edges.values(), key=lambda e: (e["source"], e["target"], e["kind"]))
    for edge in edges:
        edge["origins"] = sorted(edge["origins"])
        if "references" in edge:
            edge["references"] = sorted(edge["references"], key=lambda r: (r["role"], r["scope"], r["evidence"]))
        if "uses" in edge:
            edge["uses"].sort(key=lambda use: (use["mode"], use["role"]))
    unresolved = sorted(graph.unresolved.values(), key=lambda r: (r["origin"], r["term"]))
    snapshot: dict = {
        "schema_version": SCHEMA_VERSION,
        "generator": _GENERATOR,
        "source": [
            {"path": _relative(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in sorted(set(files), key=_relative)
        ],
        "kinds": dict(KINDS),
        "relations": dict(RELATIONS),
        "views": {view: list(kinds) for view, kinds in VIEWS.items()},
        "nodes": nodes,
        "edges": edges,
        "unresolved": unresolved,
        "resource_coverage": coverage,
    }
    if provenance:
        snapshot["provenance"] = {key: provenance[key] for key in sorted(provenance)}
    return snapshot


def _dump(snapshot: Mapping[str, Any]) -> str:
    import yaml

    return yaml.safe_dump(dict(snapshot), allow_unicode=True, sort_keys=False, default_flow_style=False, width=100)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export VAFT's generated scientific ontology for the documentation site.")
    parser.add_argument("--output", required=True, help="YAML destination for the snapshot")
    parser.add_argument("--provenance-commit", help="Commit the source tree was taken from, recorded in the snapshot")
    parser.add_argument("--provenance-ref", help="Ref that commit was resolved from, recorded in the snapshot")
    parser.add_argument("--check", action="store_true",
                        help="Do not write; exit 1 unless --output already holds what this tree derives")
    arguments = parser.parse_args(argv)
    try:
        if arguments.check:
            import yaml

            recorded = yaml.safe_load(Path(arguments.output).read_text(encoding="utf-8"))
            if ontology_snapshot(recorded.get("provenance")) != recorded:
                raise SystemExit(f"{arguments.output} is stale: regenerate it with {_GENERATOR}")
            return
        provenance = {
            key: value
            for key, value in (("commit", arguments.provenance_commit), ("ref", arguments.provenance_ref))
            if value
        }
        destination = Path(arguments.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(_dump(ontology_snapshot(provenance or None)), encoding="utf-8")
    except OntologyError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":  # pragma: no cover - exercised through the module CLI
    main()
