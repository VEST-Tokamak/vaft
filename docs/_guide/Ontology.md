---
title: VAFT scientific ontology explorer
author: VEST team
date: 2026-10-04 12:00
category: guide
layout: post
permalink: /reference/ontology/
exclude_from_search: true
guide:
  architecture: What VAFT's objects mean scientifically, generated from the plot taxonomy and registry, the Data Dictionary bridge, the diagnostic registry, the validation registry, the COCOS registry and the external-code catalog (python -m vaft._ontology_graph, issue 1702).
  prerequisites: None.
  expected: For a concept such as plasma current, which diagnostics measure it, which Data Dictionary paths represent it, which plots draw it, which checks assess it, and which conventions apply.
related:
  api: []
---

{%- assign o = site.data.ontology_graph -%}
Use the generated **ontology graph** to find which diagnostics measure plasma current, which
paths represent it, which plots draw it and which checks assess it. Use the guidance below
to decide where to propose a change.

The [dependency explorer]({{ site.baseurl }}/reference/dependency-graph/) traces source imports.
The [pipeline lineage explorer]({{ site.baseurl }}/reference/pipeline-graph/) traces execution
dependencies and artifacts. The ontology shows typed scientific relations. These three graphs
share no edges. Connectivity alone cannot establish a scientific relation or validate a result.
See [Scientific architecture]({{ site.baseurl }}/reference/scientific-architecture/) and
[Research domains]({{ site.baseurl }}/reference/research-domains/) for context.

## Where to make a change

| What do you want to change? | Where to propose it |
| --- | --- |
| A shared concept ID or strict alias | `vaft.plot.taxonomy` owns the vocabulary today. `vaft._ontology_graph.resolve_term` resolves graph references against it. |
| A scientific definition or assumption | Edit the canonical definition in [`vaft.formula` or `vaft.process`]({{ site.baseurl }}/reference/computational-layers/). Follow the [scientific contracts]({{ site.baseurl }}/reference/scientific-contracts/) for units and conventions. |
| A data path or state selection | Check paths against the [IMAS Data Dictionary]({{ site.baseurl }}/reference/imas-concepts/). Select the IDS occurrence through `vaft.imas`. The planned `DDView` would select one state from a `DD`. |
| A working representation | Change the domain record, such as [`vaft.data.EquilibriumData`]({{ site.baseurl }}/reference/equilibrium-representations/), or its conversion in `vaft.process.as_equilibrium`. |
| What a solver supports | Record [integration capabilities]({{ site.baseurl }}/reference/external-codes/) in `vaft._ecosystem`. |
| How VAFT interprets a run | Check the actual inputs and provenance. For example, `vaft.code.gpec` derives the run's [`PlasmaFormalism`]({{ site.baseurl }}/reference/plasma-model-guide/) from its namelists. |
| A validation verdict | Change how `vaft.validation` [assesses evidence]({{ site.baseurl }}/reference/credibility-applicability/). The workflow decides how to act on the verdict. |
| How a fact appears in the graph | Change the projection in `vaft._ontology_graph`. Review any candidate relation at the source that owns the fact before projecting it. |
| How researchers find or display a result | Adapt the relevant interface (`vaft.help`, plots, [GUI]({{ site.baseurl }}/workflows/gui/) or [MCP]({{ site.baseurl }}/reference/mcp/)) to read the owner's definition. |

**Should a passing DCON check be labelled “stable”?** No.
`vaft.validation.stability.validate_stability` checks whether the calculation ran as intended.
Keep that verdict separate from a physical criterion such as
[`ballooning_stability_criterion`]({{ site.baseurl }}/reference/formula/stability/),
the [solver settings]({{ site.baseurl }}/workflows/mhd-stability/) in `dcon.in` and a mode
number estimated from coil signals by [`toroidal_mode_analysis`]({{ site.baseurl }}/reference/process/magnetics/).
None is an alias for the others.

**Planned Phase B.** Move shared identity and aliases into a lightweight `vaft.ontology`
while preserving existing IDs and import paths. Avoid importing domain packages when the
vocabulary loads. Collect their registries only on demand.

## How the graph is generated

The *From* field in the detail panel identifies the source of each generated node or edge.
Use it to trace a fact back to its owner.

| Source | Contributes |
| --- | --- |
| `vaft.plot.taxonomy` | the vocabulary: concepts, their kinds, strict aliases and families |
| `vaft.plot.registry` and `vaft.plot.backend.dd` | which concept each plot draws, the Data Dictionary paths it reads, with units, coordinates and lifecycle |
| `vaft.machine_mapping.registry` | each VEST diagnostic, its IDS, what it measures and derives, and its mapping function |
| `vaft.validation.registry` | named checks, what they check and the function that computes them |
| `vaft.validation.credibility` | each check's credibility axis, with check-specific overrides taking precedence over category defaults |
| `vaft.data.cocos` | the COCOS convention of each code and data format |
| `vaft.data.fourier` | the toroidal Fourier convention each function uses, including kernel sign, coefficient scale, toroidal angle, phase origin and, where defined, poloidal angle |
| `vaft._ecosystem` | external codes, their adapters, the IDS their results are mapped into, and the measured Data Dictionary paths a reconstruction code is *constrained by* (EFIT's k-file inputs) |
| `vaft.formula._taxonomy` | which quantity a formula reduces to which, through the vocabulary concept each reduction quantity declares; each formula's `Reduction` section (input and output representation, reduction kind, locality, physical role) as facets |
| `Semantics` sections of formula and process docstrings | the vocabulary quantities a function consumes and produces, where nothing else connects it; an unknown term fails generation |
| `vaft.validation.orderings` | each physical model's approximation contract, the ordering quantities it assumes small or large, and the formula kernels that compute them |
| `vaft.validation.model_contracts` | the model contracts each adapter mode uses, their roles and the parts of the formalism no registered contract covers |
| `vaft.formula.boundaries` | each published or derived operational boundary or design guideline, the quantity it *bounds* and the quantities it takes, through the vocabulary concept each boundary quantity declares, with the machine class, ranges, assumptions and references its source established it on |
| `DATA_ROUTINES` of `vaft._ontology_graph` | data-facing routines that select inputs from an ODS: the Data Dictionary paths each *reads*, the formulas it *applies*, and its `Semantics` section, such as `vaft.omas.edge_q.edge_q_estimate` |

The reduction graphs name quantities by their own keys (`s_hat`, `j_phi_field`, `p_profile`). A key becomes
an edge only through the vocabulary concept its quantity declares (`s_hat` is `magnetic_shear`; `j_phi`
and `j_phi_field` are both `j_tor` in two representations); a composite such as `q_features` declares
none and is listed as unresolved, so the remaining gap is visible rather than assumed.

In **Assessment**, follow **uses contract in listed modes** (`uses_contract`) from a
code to a model, then **assumes** from the model to its ordering quantities. The two
relations can be filtered independently. Each code-to-model link lists the adapter
modes and their roles in both directions. A link does not imply support across all
modes or establish that a run satisfies the model's assumptions.

For example, GPEC's `rdcon_rmatch` uses ideal MHD for the outer solution and resistive
MHD for the layer. The large Lundquist number assumption belongs to the ideal MHD
contract. **Unmapped modes** lists gaps even when a mode uses a contract. TGLF
inherits the gyrokinetic delta-f contract, but its own closure remains uncovered.

Broader applicability and assumption audits remain open (#1628).
A boundary quantity reaches a concept only through the concept it declares:
a magnitude such as \|I_p\| in MA declares none, so it is not linked to the signed `plasma_current`
and the boundary lists it as *unlinked*. Learned-model metadata (Open: #669, a VAFT-native model registry) lives in an external model checkout rather than in the
package, so it cannot be read offline.

**Identity is strict.** `ip` and `I_p` are registered aliases of `plasma_current` and resolve to
it; `beta_n`, `beta_p` and `beta_t` are three concepts in one family, not synonyms. A proxy *approximates* a quantity and stays a
separate concept: `estimated_q95`, from an empirical scaling, approximates `q95` of a reconstructed
equilibrium, and is never resolved to it. `f` and `fpol` are aliases of `poloidal_current_function` (F = R B_φ), which the q-profile process consumes with `psi`. A term that
no registry resolves is never turned into a new concept by guessing: it is listed below as
unresolved, with where it came from, so a gap in the vocabulary is visible. Ids are namespaced, so
an alias may share its bare spelling with a node of another kind (`tf` is an alias of the toroidal
field coil and the name of the `tf` IDS) and still resolve to exactly one subject; only an alias
that identifies two different subjects is dropped and listed as unresolved. A concept is linked to
a Data Dictionary path (*represented by*) only where that is unambiguous: a plot of that single
quantity that reads exactly one quantity path, as stored. A plot that rescales the path draws a
different quantity: `b_t` divides `tf/b_field_tor_vacuum_r` (R0 B0, in T m) by `tf/r0`, so `b_t` is
*derived from* `b_t_vacuum_r`, which that path represents. A path under the IDS entry of a diagnostic or machine system that measures or derives a
quantity stores a *measurement* of it: the edge is *measured by*, not *represented by*. The plasma current is
measured by `magnetics/ip(:)/data` and represented by `equilibrium/time_slice(:)/global_quantities/ip`, the
same quantity reconstructed by EFIT, which is in turn *constrained by* the measured path. A path that stores a quantity as it is but
that no single-quantity plot reads alone is declared in `DECLARED_REPRESENTATIONS` and checked against
the Data Dictionary's unit and definition: `equilibrium/vacuum_toroidal_field/b0`, the vacuum field at
R0 in T, represents `b_t`.

Start from the compact **Concepts** view, search for a concept or an alias (`ip`, `ne`, `q95`,
`thomson`, `resistive_mhd`), and switch views to see its representations, implementations or assessment.

{% include graph/viewer.html adapter="ontology" src="/assets/graph/ontology-graph.json" label="VAFT scientific ontology graph" placeholder="Search a concept, alias, diagnostic, IDS, Data Dictionary path or check" %}

{% if o %}<p class="vg-meta">{{ o.nodes | size }} nodes and {{ o.edges | size }} typed relations in this snapshot; {{ o.unresolved | size }} unresolved terms.</p>{% endif %}

<noscript><p class="vg-noscript">The explorer is interactive and needs JavaScript. The registries
it reads are documented in the <a href="{{ site.baseurl }}/reference/plot/">plot reference</a>,
the <a href="{{ site.baseurl }}/reference/vest-diagnostics/">VEST diagnostics</a> page and the
<a href="{{ site.baseurl }}/reference/api/">API reference</a>.</p></noscript>

## Relations

| Relation | Meaning |
| --- | --- |
{% for r in o.relations %}| `{{ r[0] }}` | {{ r[1] }} |
{% endfor %}

## Unresolved terms

{% if o.unresolved.size > 0 %}These terms appear in a registry but resolve to no single concept of the vocabulary: nothing
defines them, or an alias identifies two different subjects. They are kept here, not merged by
similarity, until the vocabulary or the registry is changed on purpose.

<details><summary>{{ o.unresolved | size }} unresolved terms</summary>

| Term | From | Where |
| --- | --- | --- |
{% for u in o.unresolved %}| `{{ u.term }}` | `{{ u.origin }}` | {{ u.contexts | join: "; " }} |
{% endfor %}
</details>{% else %}None.{% endif %}

Regenerate the snapshot locally with:

```bash
python -m vaft._ontology_graph --output docs/_data/ontology_graph.yml
```
