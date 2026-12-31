# Quantity-aware relation plots: architecture review and implementation matrix

Design note, revised 2026-12-12 (first version 2026-12-11, at 3d5fd3c6d).
Base: `develop` at 688479ae6, rechecked 2026-12-12 with no new commits.

Governing issues:

* #936: the `relation` view;
* #2669: shared scalar quantity extraction;
* #2670: quantity-based colour encoding and reference annotations;
* #2671: the layout bug.

Constraints come from #250, #1242, #2325/#2324, #2449, #2457, #944, #2301,
#2270, #1886/#940, #2665/#2666 and #2623.

The first version of this note proposed a table-driven `plot_scan_overview`
and five plot functions. That direction is **withdrawn**. A *scan* is how data
were generated. A **relation** is how quantities are compared: one physical or
model quantity against another, across entries, time slices, formula
evaluations or database rows. The goal is one quantity-aware capability
inside the existing extraction, registry and rendering architecture, not new
figure functions.

## 1. Motivation

Family and scan studies re-implement the same panels in separate scripts:

* ideal-response scans over a family of equilibria;
* fixed-boundary to free-boundary conversions of such a family;
* free-boundary scans of dR_sep;
* summary figures that combine the three.

The figure inventory is in §7. Removing that duplication without changing
physical meaning, units, selection or validity is the main practical
acceptance test (§6, step 6).

## 2. What develop already has

These were found in the audit, with `file:line` on 688479ae6. Several of them
make a new mechanism redundant.

| Capability | Where | Consequence |
| --- | --- | --- |
| Colour by a numeric column: `Normalize` from explicit limits or the finite span; colormap with a visible missing colour; colourbar with `extend`. A stable categorical palette with a missing-category grey; `marker=` as a second categorical encoding | `vaft/plot/operational_space.py:1096-1159` (`operational_space_population`, table input, unregistered) | The colour **policy** already exists. #2670 should lift it into shared plot code that the line, profile and geometry renderers can call, not rewrite it. |
| y against another quantity within each entry's own history | `x=` abscissa on every slice-indexed equilibrium `LineRecipe` (`ABSCISSA_NAMES = ("time", "index", "ip")`, `vaft/plot/backend/recipes.py:9931`, `:9489-9506`) | A precursor of `relation` for one x quantity. Keep it for compatibility; `relation` generalises it across entries and to any resolved x. |
| Per-entry scalar table with validity, units and conventions | `vaft.omas.equilibrium_state.equilibrium_state_table` (`vaft/omas/equilibrium_state.py:413`; `state_status`/`state_reason`, `attrs["units"]`, `attrs["conventions"]`, COCOS) | The natural #2669 provider for equilibrium scalars. Wrap it; do not write a second extractor. |
| Per-slice summary presets with provenance | `vaft.database.summary_from_ods` (`vaft/database/_summary.py:2497`; presets `:2046-2136`; NaN plus `attrs["skipped"]`, `provenance=True`) | A second provider. Its column names carry units (`ip_kA`), so each needs an explicit quantity mapping, never a guessed one. |
| Signed dR_sep with a state per slice | `vaft.process.separatrix_balance_series` → `SeparatrixBalanceSeries` (`vaft/process/_separatrix_balance.py:113`; states valid/limited/unavailable/ambiguous/no_plasma/failed; metres; R_L − R_U, LSN < 0, after #2326/#2327) | The dR_sep provider. There is no IDS leaf (DD `distance_inner_outer` is unsigned). Plotting must not recompute it. |
| dR_sep time view across entries | `equilibrium_time_d_r_sep` (`recipes.py:18517`, `:18618`, `multi_entry=True`, `palette(position)`) | Exists. Whether to rename it is #2325's naming decision, not part of this work. |
| Resonant table per surface | `vaft.process.perturbation.resonant_table` (#2276) | The provider for proposal C. |
| Vertical reference line or band on profiles | `ReferenceLine(x, x_end)` on `Profile1D` (#1575) | #2670 generalises this; it does not replace it. |
| Uncertainty band or error bars | `vaft/plot/style.py::draw_series` (`yerr`: band for lines, bars for markers) | Reused unchanged. |
| Quantity names and strict aliases | `vaft/plot/taxonomy.py` (`QUANTITY_ALIASES` :161, `CANONICAL_QUANTITIES` :260, `resolve_quantity` :263, `FAMILIES` :277) | Names only: no paths, no units. It moves to `vaft.ontology` under #2449, so extraction must reach it through a seam that survives the move. |
| Units and display policy | `vaft/plot/display.py` (`QuantityDisplay` :170, `DisplaySpec` :327, `DIMENSIONLESS_DISPLAY` :296) | Reused for axis units and scaling. |
| Quantity identity plus unit for boundaries | `vaft.formula.boundaries.BoundaryQuantity` (33 instances, linked to the vocabulary through `concept`) | Precedent for identity with units, and for the operational-space boundary contract (#944). |
| Generated `dd_* / extract_* / plot_*` adapters for every spec, in both namespaces | `vaft/plot/backend/facade.py:128 install_facades`, called from `vaft/omas/plotting.py:1669` and `vaft/imas/plotting.py:2382` | `relation` must be a registered spec so that DD discovery, extraction, PlotRequest, GUI and CLI work unchanged. |
| Unknown options are refused | `vaft/plot/backend/options.py:381 validate_options` | `color_by=`, quantity-valued `x=`/`y=` and `connect=` each need a declared `OptionSpec`. None of them can pass through silently. |
| Serializable requests and composition | `PlotRequest` (`vaft/plot/request.py:115`; `to_python`, `to_cli`), `FigureComposition` (`vaft/plot/composition.py:177`), CLI `--request` / `--option` | A relation panel is a `PlotRequest(plot=..., options={"x": ..., "y": ...})`. A multi-panel preset is a `FigureComposition`. |

Develop does **not** have any of the following:

* a registered `relation` view;
* per-sample colour on a scatter;
* a generic op-space `x=`/`y=` adapter;
* `campaign_history` (#2301), `annotate_time` (#2623) or `plot_dcon_*` (#940).

## 3. Architecture

```mermaid
flowchart LR
  subgraph providers["providers (vaft.process / vaft.omas / vaft.imas / native and table adapters)"]
    EST[equilibrium_state_table]
    SUM[summary_from_ods]
    SEP[separatrix_balance_series]
    RES[perturbation.resonant_table]
    TAB[explicitly mapped table / native solver output]
  end
  VOC["vocabulary seam<br/>plot.taxonomy → vaft.ontology (#2449)"]
  EQ["extract_quantity (#2669)<br/>long-form scalar records:<br/>entry · state · value · unit · convention · provenance · validity"]
  REL["extract_relation (#936)<br/>align x / y / colour by state identity → LineSeries"]
  FAM["color_by on existing multi-entry recipes (#2670)<br/>→ per-entry colour values on Series / GeometryLayer"]
  R["existing renderers<br/>render_line_series · render_profile_1d · geometry · render_panels"]
  VOC --> EQ
  providers --> EQ
  EQ --> REL --> R
  EQ --> FAM --> R
```

### 3.1 Scalar extraction (#2669)

* **Ownership.** The user-facing adapter belongs to `vaft.imas` (IMAS-first,
  #2457/#434). `vaft.omas` stays compatible through the shared backend. The
  code that turns a quantity name into a provider call lives on the provider
  side, never in `vaft.plot`. Its module name and location are decided in
  #2669's audit.
* **Request.** A request names:
  * the quantity, as a canonical name or strict alias, resolved through the
    vocabulary seam;
  * the source and the entry identity;
  * an explicit state selector: `time_index`, or `time` with a stated
    snapping rule, for time-indexed providers;
  * a mode, channel or rational-surface selector where the quantity is
    multi-valued.

  A multi-valued result without a selector is an **error**. The extractor
  never takes a last or nearest value, or an arbitrary root, on its own.
* **Result.** Long-form records, one row per (entry, state): value, unit,
  convention, provenance, and a validity status. The status keeps missing,
  unavailable, invalid and failed distinct. This is the shape
  `equilibrium_state_table` and `CoilOperatingSpace.to_frame()` (#1925)
  already use. It is a provider result, not a plot model and not a universal
  container.
* **Stored vs derived.** Each quantity declares its producers and their
  precedence. A derived value never silently replaces a missing stored one;
  the record says which producer answered.
* **Target vs achieved.** A requested scan parameter is **input or category
  metadata** of the entry, not a physical-quantity record. Examples: a
  boundary-cut distance, a TokaMaker target dR_sep, a GPEC case label. It
  becomes a record only when the caller maps it explicitly as a named input
  (#2665, #2666).
* **Table and native sources.** A table or native solver output enters
  through an explicit mapping of column → (quantity, unit, convention). No
  artificial ODS is built, and identity is never inferred from a similar
  column name. Category columns (solver, topology, case id, variant) stay
  categories.
* **Initial quantities.**
  * q95, beta_n, elongation and plasma current, from
    `equilibrium_state_table`/`summary`.
  * Signed separatrix separation, from `separatrix_balance_series`, under the
    name #2325 settles. Nothing else waits for that name.

### 3.2 Relation view (#936)

* **Taxonomy.** Add `relation` to `registry.VIEWS`. Definition: *one quantity
  represented against another quantity across states; no functional, causal
  or single-valued relation is implied.*
* **Registration.** One spec per subject that has scalar providers, starting
  with `equilibrium_relation`; not one spec per x/y pair.
  * `x`, `y`, `color` and `connect` are declared options.
  * The spec's `dd_paths` are computed from the resolved quantities. For
    example, `dd_equilibrium_relation(x="q95", y="beta_n")` lists exactly the
    leaves it reads.
  * `vaft.imas.plot_relation(source, x=, y=)` and `extract_relation` are
    hand-written facades. They resolve the subject from the quantities and
    dispatch to `<subject>_relation`. So `PlotRequest`, CLI `--option x=q95`
    and the GUI all reach the same spec.
* **Model.** The model is `LineSeries`, with one `Series` per group (an entry
  family, or a category such as solver or variant). Each Series carries `x`
  and `y` from the aligned records, `entry`/`channel` identity, and a
  `valid_mask` built from the validity columns. No `Relation` model is added.
* **Default encoding.**
  * Points are unconnected (`linestyle="none"`).
  * `connect=True` joins points only in an order the source declares, such as
    continuation order or case index. It never sorts by x.
  * Repeated coordinates stay.
  * Failed and invalid states are drawn as demoted points or gaps through the
    existing validity path; they are never dropped or zeroed.
* **Formula presets.** These are #936's original scope: atomic abundance and
  cooling, breakdown, neoclassical, Greenwald. Each evaluates its formula on
  the producer side with explicit inputs, returns the same `LineSeries`, and
  stays discoverable as a named relation preset.
* **Named overviews.** These become `FigureComposition`s of relation panels
  and existing panels; no new engine. Examples: the pressure-weight scan, the
  op-space presets (#944), null-balance figures. `campaign_history` (#2301)
  keeps its campaign-specific date and coverage logic.

### 3.3 Quantity-based encoding and reference annotations (#2670)

* **Reference annotations.**
  * `ReferenceLine` gains `axis="y"` for horizontal values and bands, and
    `LineSeries` gains `reference_lines`.
  * One shared drawing helper serves Matplotlib, and one serves Plotly.
  * Vertical output and the xarray export stay byte-identical.
  * These are *value* references. Triggers, events and phases on a time axis
    belong to #2623, not here.
* **Per-entry colour (families).**
  * `color_by=<quantity>` becomes a declared option on the existing
    multi-entry recipes: first `equilibrium_geometry_boundary` and
    `equilibrium_profile_q`, then pressure and j_tor.
  * The adapter resolves one scalar per entry through `extract_quantity`. When
    an entry has several slices, a state selector is required.
  * The model stores the scalar as a number.
  * Per-entry assignment goes where entries are already told apart:
    `_build_profile_1d` (`recipes.py:11058`; the series are built at `:10257`
    and `:11141`) and `_build_geometry_entries` (`:11219`, which strips
    colours at `:11250` today; see also `renderers/geometry.py:154
    _entry_colors`).
* **Per-sample colour (relation).** The colour of each point is a third
  quantity at the same aligned state. This is a different encoding from
  family colour, and it comes later.
* **Model additions.** These are the minimum, and are justified because no
  existing field can carry them:
  * a numeric colour value per `Series`/`GeometryLayer` (per entry), or per
    sample (relation);
  * one colour-scale description per model: label, unit, colormap, explicit
    range or centre, and a missing colour.
* **Colour normalisation.**
  * Renderers turn the values into colours with the shared normalisation
    lifted from `operational_space_population`, and draw one labelled
    colourbar.
  * A `FigureComposition` that shows one family in several panels passes the
    same scale to each panel, so a given equilibrium has the same colour
    everywhere.
  * A diverging map centred at 0 for signed balance quantities is a
    documented display default. There is no silent clipping and no forced
    symmetry.
* **Highlight and fade.** Selection is by stable entry or sample identity.
  Linewidth and alpha belong to the theme. The exact field is decided in the
  #2670 PR, after auditing `role` and the `emphasis:*` tokens.

## 4. What happens to the local exploration commit 3d5fd3c6d

The commit stays on `claude/zealous-archimedes-3904cc` for comparison. It is
not pushed as it is.

| Change in 3d5fd3c6d | Verdict | Destination |
| --- | --- | --- |
| `ReferenceLine.axis` ("x"/"y") and its validation | **salvage** | #2670 annotations PR |
| `LineSeries.reference_lines`, with `_reference_lines` validation | **salvage** | same |
| `vaft.plot.style.draw_reference_lines`: shared Matplotlib drawing; `Profile1D` refactored onto it with unchanged output | **salvage** | same |
| `vaft.plot.plotly._style.add_reference_lines`: horizontal `add_hline`/`add_hrect` | **salvage** | same |
| `_xarray._reference_lines_attr`: writes `axis` only for horizontal markers, so the vertical export stays byte-identical | **salvage** | same |
| Tests `test_horizontal_reference_line_on_profiles_and_lines` and `test_vertical_reference_lines_export_as_before` | **salvage** into a reference-annotation test module | same |
| `vaft/plot/scan.py` (`scan_overview_model`, `plot_scan_overview`): table → `Panels` of `LineSeries` | **drop**. It is a parallel DataFrame architecture with no registry, no DD discovery and no `PlotRequest` path | superseded by #2669 + #936 |
| Encoding rules in `scan.py`: variant → palette plus marker, overlaid column → dash, highlight ring in `role:reference`, a NaN uncertainty leaves a gap | **reuse as design input** for the relation builder's group encoding | #936 PR |
| The `_references` "short spelling" parser | **drop**. Callers pass `ReferenceLine`; an adapter-level spelling, if wanted, is a #2670 decision | — |
| The scan tests in `test/test_plot_scan.py`; the `core_selection.py` and `TOKENISED_OUTSIDE_RECIPES` entries for `scan.py` | **drop**, together with `scan.py` | — |
| `vaft.plot.__init__` exports of `plot_scan_overview` and `scan_overview_model` | **drop** | — |
| This design note | **revised** (this version) | kept |

## 5. Implementation matrix

| # | Feature or change | Issue | Existing implementation to reuse | Extension required | Depends on |
| --- | --- | --- | --- | --- | --- |
| M0 | y-label overlap in heterogeneous layouts | #2671 | the `render_panels` spans path (`renderers/panels.py`), `finalize`/`tight_layout`, presentation `_fit_canvas` | Find the root cause on the reproducer below; add a regression test on label extents | — |
| M1 | Horizontal reference lines and bands; `LineSeries.reference_lines` | #2670 (a) | `ReferenceLine` (#1575), the `draw_series` bands | Salvage from 3d5fd3c6d (§4) | — |
| M2 | `extract_quantity` for q95, beta_n, elongation, I_p | #2669 | `equilibrium_state_table`, `summary_from_ods`, `plot.taxonomy` aliases, `display` units | The request/record contract, the vocabulary seam, the IMAS-first adapter, the table mapping | the #2449 seam only; no migration needed first |
| M3 | Signed separatrix separation as a quantity | #2669 + #2325/#2324 | `separatrix_balance_series` (states, metres, sign fixed in #2326) | Register under the name #2325 decides; aliases only where the convention is identical | #2325 naming (blocks M3 only) |
| M4 | `relation` view, `equilibrium_relation`, `plot_relation`/`extract_relation` | #936 | `LineSeries`, `render_line_series`, `install_facades`, `validate_options`, `PlotRequest`, `FigureComposition` | A VIEWS entry, declared options, dynamic `dd_paths`, alignment by state identity, the unconnected default, `connect` | M2 merged |
| M5 | Formula relation presets: abundance, cooling, breakdown, neoclassical, Greenwald | #936 | `vaft.formula.*`, `vaft.data.open_adas` | Evaluation on the producer side, returning `LineSeries` | M4 |
| M6 | `color_by` on boundary and q-profile families; shared colourbar and normalisation | #2670 (b) | the `operational_space_population` colour policy, `_build_profile_1d`, `_build_geometry_entries`, `_entry_colors` | Colour-value and colour-scale fields, a declared `color_by`, a shared colourbar helper | M2 merged |
| M7 | Per-sample colour in relations; highlight and fade | #2670 (c) | the M6 helper, the `emphasis:*` tokens | Per-sample values on `Series` | M4, M6 |
| M8 | Op-space onto the shared extraction and colour | #944 | `operational_space_population`, the projections in `vaft/diagram/_op_space.py` | Optional refactor; the presets keep their contract and boundary rules | M4, M6 |
| M9 | Campaign history | #2301 | `plot_parameter_history` | Campaign-specific functions; reuse M1/M6 only where they fit | M1 |
| C | Resonant response across a family, per surface, total and vacuum | #936 + #1886/#940 | `perturbation.resonant_table`, the vacuum table, the GPEC mapping | A relation over surface-resolved records, with an explicit `(n, m)` or surface selector and normalisation; missing surfaces stay explicit | M4; a qualified GPEC mapping |
| D | Control-surface displacement against poloidal angle | #1886 + #2270 | `vaft.code.gpec.GpecControlOutput` (native only) | Qualify the mapping, the displacement normalisation and the angle convention (geometric angle ≠ straight-field-line angle) before any renderer work | the GPEC mapping decision |
| E | Spatial cut through the magnetic axis | #2270 | `process.equilibrium.psi_to_rz`, `psi_to_radial`, `profiles_2d` | A field-interpolation kernel in `vaft.process`, rendered as `Profile1D` or `LineSeries` against R or Z. A cut is not a flux-surface profile | — |
| V | Port representative scan scripts and compare the figures | #936/#2670/#1242 | the scan scripts behind §7 | Side-by-side figures on the same data | M1, M4, M6 |

**Layout reproducer for M0 (#2671).** A 3 × 3 `Panels` with
`spans=((0,0,3,1),) + ((k//2, 1+k%2, 1, 1) for k in range(6))`:

* one equal-aspect R-Z `GeometryLayers` column;
* six `LineSeries`/`Profile1D` panels;
* `format="double_column"` and per-member legend styles.

`figure.set_layout_engine("constrained")` after `render_panels` works around
the overlap. The overlap has not yet been reproduced on develop.

## 6. Recommended sequence (one issue, one PR, no stacking)

1. **M0** (#2671) and **M1** (#2670 part a), in parallel. Neither depends on
   the other or on extraction. M1 is mostly code salvaged from 3d5fd3c6d.
2. **M2** (#2669): the extraction contract over the existing providers. It
   covers q95, beta_n, elongation and I_p, plus one real table or native
   case. A candidate is the TokaMaker scan's per-case table, with an explicit
   mapping.
3. **M4** (#936): the `relation` view and the equilibrium relation, after M2
   merges. Then **M5**, the presets, in the same PR or the next one.
4. **M6** (#2670 part b): family `color_by`, after M2 merges. It can run in
   parallel with M4, because both depend only on M2.
5. **M3** as soon as #2325 settles the name. The dR_sep examples wait for it;
   nothing else does.
6. **V**: port representative figures from response, fixed-to-free and
   free-boundary scan scripts. Show before and after on the same
   qualified data, with a measured line count. Do not rerun the solver cases.
7. **M7**, **C** and **E** next. **M8** and **M9** when their own issues are
   taken up. **D** waits for the mapping decision.

Every PR extends the plotting sample notebook and re-executes it with stored
outputs. Every PR also gets a context-free cold review and a Package CI run
for its new non-core tests (#1242).

## 7. Where each figure goes

| Panel | Today in vaft | Destination |
| --- | --- | --- |
| q95, q(0.99), qlim against the scan parameter | nothing across entries | M4 relation. The scan parameter is the entry's **target/input** metadata, not a quantity |
| Window-RMS \|Φ_res\| and \|ξ_n\| at the midplane against the scan parameter | nothing | C (the window RMS first becomes a `vaft.process.perturbation` reduction); D for \|ξ_n\| |
| \|Φ_res\| per surface m against the scan parameter, total and vacuum | single-run `mhd_linear_profile_resonant_flux` | C |
| \|ξ_n\| along the control surface against angle | nothing | D (blocked on qualification) |
| ΔR_sep against the scan parameter, with an uncertainty band, a reference range as a band, and reference values | `equilibrium_time_d_r_sep` (time only) | M4 + M1, plus M3 for the qualified name. This is achieved ΔR_sep against its target (#2665) |
| LCFS Z_max and X-point Z against the scan parameter, fixed vs free | nothing | M4, with the quantities taken from the boundary representation through M2 |
| q95, κ, δ_u/δ_l, β_N, I_p, l_i against ΔR_sep: two variants, reference lines, a reference band, a double-null line | nothing | M4 + M1. The variant is a category; the double-null line is `ReferenceLine(0)` |
| LCFS family coloured by ΔR_sep, with a colourbar | `equilibrium_geometry_boundary` overlays entries in palette colours | M6 |
| p, \|q\|, ⟨J_φ⟩ against ψ_N coloured by ΔR_sep, highlighted vs faded | `equilibrium_profile_*` overlays entries | M6, plus M7 for the highlight |
| p, J_φ, q along Z = Z_axis and along R = R_axis | nothing | E |
| Separatrices through each X-point, X-point zooms | `separatrix_balance_layers` | existing |
| TRANSP kinetic profiles, coil n-spectrum, pedestal fits, dR_sep time trace, summary table | `*_temperature_profile`, `coil_3d_spectrum_current`, `*_profile_fit`, `equilibrium_time_d_r_sep`, `equilibrium_table_summary` | existing |
| PF circuit currents grouped by source | nothing | not proposed (one use only) |

## 8. Regression qualification of 3d5fd3c6d

The comparison is between `develop` 688479ae6, checked out clean in a
separate worktree, and the branch at 3d5fd3c6d. The logs are not
in the repository.

* **New tests.** `test/test_plot_scan.py`: 19 passed.
* **Guard and contract subset.** 736 passed, 1 skipped, across
  `test_plot_scan`, `test_no_pyplot_outside_plot`, `test_plot_intent` and
  `test_parameter_history`.
* **Wider run.** This covered contract, docs catalogs, docstrings, gallery,
  panels, and every test that touches reference lines, Plotly or xarray, with
  `-n 2`. Result: 3054 passed, 32 skipped, 13 failed.
* **11 of the 13 failures are pre-existing.** They fail the same way on the
  unmodified baseline when run serially:
  * `test_plot_docstrings` ×3: `nbi_time_daq` has no Interpretation section
    and is not in `PENDING`.
  * `test_validation_verdict_table` ×8: the check registry has 24 entries and
    the test expects 22. The two extras are
    `verification.harmonic_phase_convention` and
    `verification.cocos_transform_invariants`.
* **2 `test_docs_catalogs` failures occur only in parallel runs.** They pass
  serially on both the baseline and the branch, and `test_docs_catalogs.py`
  alone passes under `-n 2` on the baseline (40 passed). They check that
  every imported `vaft.*` module comes from the tree being documented
  (`docs/scripts/catalog_coverage.py:599 foreign_modules`), so they depend on
  which other tests shared the worker and on how `vaft` was put on the path.
  The same mixed `-n 2` set was then rerun with the interpreter isolated to
  each tree (`PYTHONPATH=<tree> python -P`):
  * baseline: 11 failed, 3056 passed, 32 skipped;
  * branch: 11 failed, 3056 passed, 32 skipped;
  * the failure set is identical, and both `docs_catalogs` tests pass on both
    sides.

  The original wider run invoked `python -m pytest` without isolation. A
  `vaft` module could therefore load from another checkout's editable
  install, which `foreign_modules` reports. The two failures come from that
  invocation, not from 3d5fd3c6d. The exact module was not identified.
* **Conclusion.** No regression from 3d5fd3c6d within the tests covered here.
  This is a local qualification only; it is not a CI result, and the full
  suite was not run. Package CI on the eventual PRs (M1, M4) remains the
  gate.
