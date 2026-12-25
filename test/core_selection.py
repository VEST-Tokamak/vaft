"""The `develop` gate's test selection, declared in one place.

VAFT runs two different gates. `main` proves release confidence: the
whole suite, on Linux and on Windows, `slow` tests included. `develop` proves
development confidence -- is this change safe to integrate? -- and that
question does not need thirty-plus minutes of cross-platform scientific
regression to answer.

This module is what `develop` is gated on. `test/conftest.py` marks every item
collected from a module named here with ``pytest.mark.core``, so the selection
is one reviewable list rather than a `pytestmark` line scattered across forty
files: a reviewer can see the entire develop gate in a single diff, and a
module cannot drift into or out of the gate without that diff. The one
exception is a family that grows one file per PR (the diagram tests): it is
selected by a pattern in ``CORE_GLOBS``, and what the pattern leaves out is
listed with a reason in ``CORE_EXCLUDED``.

Membership was chosen from measured per-module wall clock, not from filenames.
The bar is a contract that fails loudly and cheaply -- import and namespace
shape, public API surface, layer boundaries, registries and taxonomies,
serialization round-trips, packaging and documentation policy. What is
deliberately *not* here is the scientific and regression coverage: equilibrium
solves, COCOS conformance, replication, benchmarks, anything that shells out to
an external code or a notebook. Those are release qualification, and they still
run in full -- on the `main` gate, and on the push to `develop` after a PR
lands.

CI runs this as ``pytest -m "core and not perf"``. The `perf` half is there for
the same reason the Windows leg drops it: a `perf` test asserts a wall-clock
ratio, and a job whose whole purpose is to finish in minutes is the last place
such a budget should be believed. It is deselected rather than excluded by
module, because a module like test_formula_catalog.py is twenty API-contract
tests and one timing budget, and the twenty are exactly what develop wants.
`slow` is different -- it is applied module-wide, so those modules are simply
not listed here.

Adding an entry costs every future PR its runtime, so it needs a reason that
fits on one line. `test/architecture/ci/test_core_selection.py` enforces the rest: every entry
must exist, no `slow` module may be listed, the gate expression must still be
what CI runs, and the marker must be applied early enough that ``-m core``
actually selects something.
"""

from __future__ import annotations

from pathlib import Path

TEST_ROOT = Path(__file__).resolve().parent

#: Paths relative to ``test/``, grouped by the contract each group protects.
#: Sorted within each group; ``test_core_selection.py`` enforces that.
CORE_MODULES: tuple[str, ...] = (
    # Import and namespace shape. If these break, nothing downstream is
    # trustworthy -- and they are the cheapest tests in the repository.
    "architecture/packaging/test_compat_libnsl.py",
    "architecture/packaging/test_compat_runtime.py",
    "architecture/test_data_code_namespace.py",
    "architecture/test_import.py",
    "domains/data/test_data_atomic.py",
    "domains/database/test_database_export.py",
    "domains/database/test_database_namespace.py",
    "domains/database/test_local_importers.py",
    "domains/formula/test_formula_lazy_namespace.py",
    "domains/machine_mapping/test_coil_geometry_3d_shim.py",
    "domains/process/test_process_lazy_namespace.py",
    # Public API surface: catalogs, registries and the CLI must keep agreeing
    # with what the packages actually export.
    "domains/cli/test_cli.py",
    "domains/cli/test_help.py",
    "domains/cli/test_hsds_configure.py",
    "domains/cli/test_setup.py",
    "domains/database/test_external_archive.py",
    "domains/formula/test_formula_catalog.py",
    "domains/mcp/test_mcp_execution.py",
    "domains/mcp/test_mcp_phase2.py",
    "domains/mcp/test_mcp_server.py",
    "domains/mcp/test_mcp_tools.py",
    "domains/plot/test_plot_discovery.py",
    "domains/plot/test_plot_registry.py",
    "domains/plot/test_plot_submodule.py",
    "domains/process/test_process_catalog.py",
    # Layer boundaries. Source-level architecture checks -- no solves, no I/O.
    "architecture/test_api_layer_boundaries.py",
    "architecture/test_architecture_guards.py",
    "contracts/test_machine_mapping_boundaries.py",
    # Phase A audit inventories regenerate from the tree and must match (~11 s).
    "architecture/test_architecture_audit_inventory.py",
    "architecture/test_code_parameters_writers.py",
    "architecture/test_no_bare_downsample.py",
    "architecture/test_no_pyplot_outside_plot.py",
    "domains/plot/test_plot_backend_boundaries.py",
    "domains/validation/test_validation_architecture.py",
    # IMPA grading lives in vaft.validation: vocabulary, DD codes, old names; 3 s.
    "domains/validation/test_validation_impa.py",
    # Flux-coordinate conventions, and where a renderer puts a feature because
    # of them. Cheap: a Solov'ev equilibrium and a synthetic GPEC run, no
    # solver. Added after V5P found an island figure drawing its O-points a
    # quarter period and a whole angle convention away from where a Poincare
    # trace puts them, with every shipped test passing -- the kind of defect
    # only an absolute-placement check sees, and which the develop gate has to
    # be able to see.
    "domains/plot/test_gpec_island_geometry.py",
    "domains/process/test_magnetic_island.py",
    # Machine geometry: source vertices, unknown phi, camera units and mask.
    # Registry, taxonomy and display policy: the vocabulary the rest of the
    # package indexes itself by. The beta definitions: closed forms and
    # the packaged sample's volume beta, no solver.
    "domains/machine_mapping/test_diagnostic_registry.py",
    "domains/omas/test_beta_volume.py",
    "domains/plot/test_diagnostics_interactive.py",
    "domains/plot/test_display_policy.py",
    "domains/plot/test_equilibrium_field_2d.py",
    # Read-only monitoring tables: stub backends and tmp FileDB, ~5 s.
    "domains/database/test_equilibrium_monitoring.py",
    # Regime bins, export and cohort cases: hand-built ODS, no solver.
    "domains/machine_mapping/test_machine_geometry_registry.py",
    "domains/plot/test_layout_contract.py",
    "domains/plot/test_line_abscissa.py",
    "domains/validation/test_equilibrium_regime_descriptors.py",
    # Magnetics missing-channel reasons: two synthetic-dump diagnostics
    # builds, no solver, ~15 s.
    "domains/omas/vest_upstream/test_magnetics_missing_channel_reasons.py",
    "domains/plot/test_magnetics_spatial.py",
    "domains/plot/test_mirnov_spatial_phase.py",
    "domains/plot/test_panels_suptitle_placement.py",
    "domains/plot/test_parameter_history.py",
    "domains/plot/test_plot_3d_contract.py",
    "domains/plot/test_plot_contract.py",
    "domains/plot/test_plot_intent.py",
    "domains/plot/test_plot_presentation.py",
    # Sensor geometry, plot reference lines and taxonomy, and profile coordinates.
    "domains/plot/test_plot_reference_lines.py",
    "domains/plot/test_plot_taxonomy.py",
    "domains/plot/test_profile_coordinates.py",
    "domains/process/test_process_magnetics_geometry.py",
    # Raw DAQ sources per registry id: resolver contract, no mapper run.
    "domains/machine_mapping/test_raw_sources.py",
    "domains/plot/test_selection_validity.py",
    "domains/plot/test_spectrogram_methods.py",
    # VEST configuration loading, merge and revision rules, the effective
    # configuration with its overrides and fingerprint, and declared-versus-
    # observed sample-rate checks: tmp YAML, the packaged vest.yaml
    # and synthetic records, no raw data, ~10 s. The revision-overlap and
    # shot-boundary checks across every vest.yaml diagnostic:
    # 33 s before B2's parse cache, ~1-2 s serial after it.
    "domains/machine_mapping/test_vest_config_loading.py",
    "domains/machine_mapping/test_vest_effective_config.py",
    "domains/machine_mapping/test_vest_yaml_boundaries.py",
    "domains/process/test_acquisition_checks.py",
    # Predicted mode-frequency tracks and the Mirnov mode_overlay:
    # analytic fixtures only, a few seconds.
    "domains/plot/test_mode_frequency_overlay.py",
    # Quadratic coil-response algebra of a signed NTV torque: synthetic
    # Hermitian matrices, no solver, about a second.
    "domains/process/test_ntv_coil_response.py",
    # The direct GPEC -> PENTRC NTV reference replayed without a solver: the
    # committed 18 + 4 run table qualifies Q at converged tolerances only.
    "domains/process/test_ntv_coil_reference_1887.py",
    # The verified resonant-field operator Phi = H conj(c) and stages A-D:
    # synthetic operators plus the committed 19-run GPEC reference, no solver.
    "domains/process/test_resonant_coil_response.py",
    # The coil operating-space result schema: synthetic
    # fixtures only, under a second.
    "domains/process/test_coil_operating_space.py",
    # Equilibrium-native Mercier / GGJ indices against DCON tables:
    # packaged VEST g-file, no solver, a few seconds.
    "domains/plot/test_local_mhd_criteria_plots.py",
    "domains/process/test_local_mhd_criteria.py",
    # The launch contract every external-code adapter goes through. Stub
    # programs only (`external_code_stubs`); no physics code is ever run.
    # The in-process memory guard beside it: fake cgroup trees and env only.
    # The process-tree stop behind LocalBackend runs small Python/sh trees.
    # The ssh+Slurm backend runs against fake ssh/rsync/Slurm shims: no network.
    # Its memory admission and RSS limit: a 300 MiB Python child, a
    # limit far below it, and a ledger with a fake MemAvailable.
    # The MITIM adapter runs a stub mitim_tools in this interpreter:
    # availability statuses, the per-run config, launch, timeout and discovery;
    # the r/a <-> rho_tor_norm bridge and the TGLF input comparison are pure.
    "domains/code/execution/test_remote_backend.py",
    "domains/code/execution/test_slurm_backend.py",
    "domains/code/mitim/test_mitim_adapter.py",
    "domains/code/mitim/test_mitim_compare.py",
    "domains/code/test_code_execution.py",
    "domains/code/test_code_resources.py",
    "domains/code/test_memory_gate.py",
    "domains/code/test_process_tree.py",
    # Serialization and schema smoke. The ODS/IMAS shapes everything reads and
    # writes, plus the canonical-IDS contract fixtures and the canonical
    # public-database tables (synthetic rows, mocked network).
    "contracts/test_contract_legacy_rejections.py",
    "contracts/test_contract_samples.py",
    "contracts/test_contract_synthetic.py",
    "contracts/test_models_magnetics.py",
    "contracts/test_models_plasma.py",
    "contracts/test_models_uncertainty.py",
    "domains/data/public/test_public_confinement.py",
    "domains/data/public/test_public_equilibria.py",
    "domains/data/public/test_public_pr08_mhd_state.py",
    "domains/data/public/test_public_profile.py",
    "domains/data/public/test_public_transition.py",
    "domains/data/test_eqdsk_omas_roundtrip.py",
    "domains/database/test_database_summary.py",
    "domains/database/test_turbulent_transport_summary.py",
    "domains/imas/test_code_parameters_entry_payload.py",
    "domains/machine_mapping/test_dataset_description.py",
    "domains/machine_mapping/test_path_exists.py",
    "domains/machine_mapping/test_shotlog.py",
    "integration/test_code_parameters_contract.py",
    # Packaging and documentation policy. Metadata reads; they catch the
    # breakage `package` cannot see until it is already building a wheel.
    "contracts/test_dependency_policy_matrix.py",
    # The issue/PR reference audit's detector and baseline shape. String
    # matching on literals; the tree-wide scan itself is the advisory CI job.
    "architecture/ci/test_audit_issue_refs.py",
    "architecture/docs/test_docstring_engine.py",
    "domains/data/test_data_resources.py",
    # Repository-footprint guard (#207): every rule on synthetic git repositories.
    "domains/workflow/data_asset_audit/test_footprint_guard.py",
    # #207 purge candidate generator: archive status per blob, on a throw-away git repository.
    "domains/workflow/data_asset_audit/test_purge_candidates.py",
    # The plasma-model guide's generated tables and glossary against the
    # formalism record: file read plus two registry imports.
    "architecture/docs/test_docs_plasma_model_guide.py",
    "domains/formula/test_formula_docstrings.py",
    # vaft/data/legacy registry (#2598): every file classified, pinned bytes unchanged.
    "architecture/notebooks/test_notebook_outputs.py",
    "domains/workflow/data_asset_audit/test_legacy_registry.py",
    # Notebook output cleaner, inventory and budget (#2597): JSON reads, small
    # synthetic PNGs and a throw-away git repository; no kernel.
    "architecture/notebooks/test_notebook_output_budget.py",
    "architecture/notebooks/test_notebook_output_cleaner.py",
    "architecture/packaging/test_packaging_issue45.py",
    "domains/process/test_process_docstrings.py",
    # Reference-sample release lock: a reference_id never names new bytes (#2328).
    "domains/data/test_sample_release.py",
    # The vaft/data/legacy release lock and its resolver (#2598).
    "domains/data/test_legacy_release.py",
    # EFIT Green-table baseline lock, calculation identity and resolution order,
    # with EFUND and the Release mocked (#2330).
    "domains/code/efit/test_efit_tables.py",
    # ML backbone. The framework-free lifecycle -- group split, fingerprint,
    # hash-pinned artifact, registry resolution -- on the NumPy backend, and the
    # scikit-learn (ONNX) and PyTorch backends, which skip where not installed;
    # and the checker of the vaft-nn registry they resolve published models from.
    "domains/process/test_check_vaft_nn.py",
    "domains/process/test_ml_data_usage.py",
    "domains/process/test_ml_experiment_store.py",
    "domains/process/test_ml_graph_experiments.py",
    "domains/process/test_process_ml_contract.py",
    "domains/process/test_process_ml_sklearn.py",
    "domains/process/test_process_ml_structured.py",
    "domains/process/test_process_ml_torch.py",
    "domains/validation/test_ml_validation_evidence.py",
    # Documentation drift. File reads and getattr only: what the READMEs claim
    # VAFT is, the site's navigation contract, and whether a documented snippet
    # names an API that exists -- a library rename breaks the last without its
    # author ever opening docs/, which is exactly what develop should catch.
    # The generated import graph is checked against Grimp, which stays optional,
    # the dependency/external-code registry against pyproject and install/,
    # and the generated ontology's identity contract.
    "architecture/docs/test_docs_api.py",
    "architecture/docs/test_docs_catalogs.py",
    "architecture/docs/test_docs_content.py",
    "architecture/docs/test_docs_snippets.py",
    "architecture/docs/test_docs_sources.py",
    "architecture/docs/test_ecosystem_catalog.py",
    "architecture/docs/test_ontology_graph.py",
    "architecture/docs/test_readme_consistency.py",
    "architecture/test_dependency_graph.py",
    "domains/plot/test_docs_thumbnails.py",
    # Pipeline-3 summary sheets: the checked-in xlsx carry every
    # column of their summary preset, so a preset change regenerates its sheet
    # in the same PR instead of failing the main gate weeks later.
    # Reads three small workbooks; no database.
    "domains/workflow/automatic_pipeline_3_data_summary/test_pipeline3_summary_scripts.py",
    # Operational boundaries: every published limit is called and
    # checked against its source's numbers and its permitted side. Pure NumPy.
    "domains/formula/test_formula_boundaries.py",
    # Edge-q estimates: the START/ITER q95 scaling, the q* proxies, the
    # machine policy and their extraction from the packaged sample. Pure NumPy.
    "integration/test_edge_q_estimate.py",
    # Operational-space projections: a boundary is drawn only on its
    # own quantities; the population renderer reads tables, never ODS.
    # Dimensionless-similarity spaces: conventions never mix, missing
    # inputs are counted not imputed. Pure NumPy and Agg.
    "domains/diagram/test_dimensionless_similarity.py",
    # The equilibrium-state adapter builds those tables from the packaged
    # VEST sample and must give the atlas base table's numbers, ~10 s.
    "domains/diagram/test_li_qa.py",
    "domains/diagram/test_operational_space.py",
    "domains/omas/test_equilibrium_state.py",
    # The new-shot worker: SQLite state, fake SQL and a fake runner only.
    # The per-shot master lock: an in-memory HSDS, ~4 s of threads.
    "domains/database/test_hsds_master_lock.py",
    "domains/database/test_pipeline_worker.py",
    # Stability atlas (lane N): real DCON/RDCON output (trimmed netCDF files)
    # read back through the readers, the edge classifier and the ntms mapping,
    # and the edge-scan driver's template patching. No solver runs.
    "domains/code/gpec/test_gpec_dcon_edge_reference.py",
    # The advisory ordering state passed through every suite driver.
    "domains/code/gpec/test_gpec_ordering_passthrough.py",
    "domains/code/gpec/test_gpec_plasma_formalism.py",
    "domains/code/gpec/test_gpec_rdcon_criteria.py",
    "domains/machine_mapping/mhd_linear/test_rdcon_ods_closure.py",
    "domains/machine_mapping/test_mhd_linear_dcon_payload.py",
    "domains/plot/test_stability_atlas_population.py",
    "domains/workflow/stability_atlas/test_stability_atlas_build.py",
    "domains/workflow/stability_atlas/test_stability_atlas_controls.py",
    # Legacy archive vs current pipeline: the DCON/RDCON text readers against one
    # real run's netCDF, slice pairing by time, paired statistics, renderers.
    "domains/code/gpec/test_gpec_text_output.py",
    "domains/validation/test_pipeline_comparison.py",
    "domains/validation/test_stability_validation.py",
    "domains/workflow/stability_atlas/test_stability_rdcon_stride_benchmark.py",
    # GPEC adapter records: how a solver stop is worded and recorded --
    # time limit, memory limit, never admitted -- through stub executables and
    # a recording backend. No solver runs; about 20 s.
    "domains/code/gpec/test_gpec_adapter.py",
    "domains/code/gpec/test_gpec_pentrc_runner.py",
    # PENTRC log cap: head/tail kept, a stalled run stopped. Python
    # child processes only; about 3 s.
    "domains/code/gpec/test_gpec_log_cap.py",
    # Kinetic state (lane K): Thomson against EFIT pressure on
    # synthetic multi-slice equilibria stored out of time order. Pure NumPy.
    "domains/validation/test_kinetic_state.py",
    # Atlas V&V population and snapshot contracts: synthetic tables,
    # mocked product evaluation and offline plot fixtures; no server or solver.
    "domains/plot/test_equilibrium_quality_plots.py",
    "domains/plot/test_kinetic_state_pressure_plots.py",
    "domains/validation/test_validation_kinetic_population.py",
    "domains/workflow/kinetic_state/test_verification_snapshot_capture.py",
    # Transport atlas (lane T): the shared transport-state resolver on the packaged
    # 48224 ODS made multi-slice with offset times, the TGLF spectrum parser on the
    # reg05 fixture, and the routine driver with a fake runner. No solver runs.
    # The atlas renderers draw synthetic tables only. The classical core_transport
    # projection and its summary preset use one packaged state plus synthetic
    # records; the neoclassical summary's bootstrap <-> NEO flux correspondence
    # uses synthetic products plus the recorded 48224 NEO fixture run. The
    # transport-hierarchy writer, its NEO/summary guards and recipes are synthetic.
    "domains/database/test_classical_transport_summary.py",
    "domains/database/test_neoclassical_summary.py",
    "domains/plot/test_plot_transport_atlas.py",
    "domains/process/test_transport_projection.py",
    "domains/process/test_transport_state.py",
    "integration/test_transport_hierarchy.py",
    # Class-shot diagnostics (lane U): the checklist on synthetic ODS,
    # the recorded flux-loop and diagnostic fault boundaries (vest.yaml reads
    # only), the plasma-current Rogowski verdict, the TF excursion repair and
    # the shot-class pickup refusal on synthetic records, and the EFIT
    # not-applicable verdict for sub-CUTIP class shots, whose last test
    # runs the k-file/EFIT/EFIT-ODS scripts as subprocesses (~10 s), and the
    # explicit-drive magnetic decomposition on the packaged 39915
    # product (two eddy solves per case, ~20 s), and magnetics in the shared
    # machine-geometry registry plus the flux-loop top view.
    "domains/machine_mapping/test_barometry_gauge_eras.py",
    "domains/machine_mapping/test_diagnostic_faults.py",
    "domains/workflow/automatic_pipeline_1_routine_data_processing/test_efit_not_applicable.py",
    "domains/workflow/magnetics_quality/test_class_shot_checklist.py",
    # SXR constant-offset baselines, one owner. Synthetic, ~3 s.
    "domains/process/test_sxr_baseline_owner.py",
    # Canonical API ownership matrix is true of the code. AST, ~8 s.
    "architecture/test_api_ownership.py",
    # Projection and top views of the magnetics geometry registry.
    "domains/plot/machine_geometry/test_magnetics_geometry_registry.py",
    # Box average at every sample, one owner.
    "domains/code/efit/test_box_average_series.py",
    "domains/machine_mapping/test_flux_loop_known_faults.py",
    "domains/omas/test_magnetic_decomposition.py",
    # The vest.yaml equilibrium magnetic sensor registry: schema,
    # frozen-fixture equality and output identity with the retired split-file loaders, ~30 s.
    "domains/machine_mapping/magnetics/test_magnetics_registry.py",
    "domains/machine_mapping/test_tf_excursion_repair.py",
    "domains/omas/test_shot_class_pickup.py",
    "domains/validation/test_plasma_current_quality.py",
    # PF coil-current filter: the named composition held to a frozen
    # copy of _legacy_pf_filter, coefficients and phase. Synthetic, ~3 s.
    "domains/process/signal_processing/test_pf_current_filter.py",
    # Short-run anti-alias correction: a run too short for the
    # anti-alias filter is not decimated into an alias. Analytic tones, ~2 s.
    "domains/process/signal_processing/test_resample_short_run_alias.py",
    # Impurity composition (lane L): the mixture algebra against the
    # issue's exact reference values, the precedence resolver on tiny ODSs, and
    # the vest.yaml impurity_model preset it reads. Pure NumPy, under 10 s.
    "domains/formula/test_formula_fast_ion.py",
    "domains/formula/test_formula_impurity.py",
    "domains/process/test_impurity_charge_states.py",
    "domains/process/test_kinetic_closure_nubeam.py",
    "domains/process/test_process_impurity.py",
    "domains/process/test_process_kinetic_closure.py",
    "domains/process/test_process_species.py",
    # The impurity composition and stored Z_eff plots, on
    # synthetic ADF11 tables (no network). Under 10 s.
    "domains/machine_mapping/test_vest_core_profiles_policy.py",
    "domains/plot/test_impurity_plots.py",
    "domains/process/test_zeff_projection.py",
    # Turbulence-zonal-flow predator-prey reduced model: analytic kernels
    # checked against a numerical orbit, and the process layer (intensity split,
    # cycle metrics, trajectory fit) on synthetic orbits. Under 30 s.
    "domains/formula/test_formula_turbulence.py",
    # Transport and turbulence reference relations: analytic limits, sign
    # conventions and the TGLF gyro-Bohm units. Pure NumPy, under 5 s.
    "domains/formula/test_formula_transport.py",
    "domains/process/test_process_gyrokinetics.py",
    # Retained native fields, scientific identity, statistics, comparisons and IMAS round trips.
    "domains/code/gacode/cgyro/test_cgyro_time.py",
    "domains/process/gyrokinetics/test_gyrokinetic_cold_review.py",
    "domains/process/gyrokinetics/test_gyrokinetic_result_contracts.py",
    # Reduced MHD stability kernels: Suydam, circular Mercier, the GGJ
    # D_I/D_R identity, the magnetic well and Bussac against analytic limits.
    "domains/formula/test_formula_reduced_stability.py",
    # Credibility and applicability (lane AP): the six-axis taxonomy and
    # the ordering-margin evaluation on synthetic states, plus two clean-interpreter
    # import checks that keep both off the default processing path. Under 10 s.
    "domains/validation/test_validation_credibility.py",
    # Scientific contract interoperability: unit scale factors, declared
    # Fourier conventions and the identity/unit/COCOS/Fourier compatibility
    # assessment on its reference cases. Metadata and NumPy; under 5 s.
    "domains/data/test_data_fourier_convention.py",
    "domains/formula/test_formula_units.py",
    "integration/test_scientific_compatibility.py",
    # Scientific evidence and transformation provenance (#2165): transformation
    # records, the transformation (T) axis and the result context over a
    # synthetic EFIT -> COCOS -> CHEASE -> GPEC chain. One g-file; under 5 s.
    "integration/test_scientific_provenance.py",
    # Sensitivity contract (lane AP): finite differences against the
    # analytic Green field, J Sigma J^T against Monte Carlo on a closed-form map; per-formula
    # propagation and analytic Jacobians of the pilot formulas. ~3 s.
    "domains/formula/test_formula_uncertainty.py",
    "integration/test_sensitivity_contract.py",
    # Asymptotic ordering parameters: Lundquist, inertial lengths,
    # Braginskii times, Knudsen, magnetization against the NRL formulary.
    "domains/formula/test_formula_ordering.py",
    # Reduced-representation taxonomy: the Reduction vocabulary, its
    # parser, the catalog's exposure and filters, and the family metadata.
    "domains/formula/test_formula_taxonomy.py",
    # Ballooning normalisations: the volume shear and alpha reduce exactly
    # to s-hat and the CHT alpha for circular large-aspect-ratio surfaces.
    "domains/formula/test_formula_ballooning_normalisation.py",
    # Separatrix q asymptotics and X-point geometry: the formulas called, and the
    # q traced on analytic Solov'ev field lines against the X-point coefficient. Under 30 s.
    "domains/formula/test_formula_separatrix.py",
    # DCON local-criterion and edge-scan post-processing (lane N) on the
    # real DCON fixtures mapped through mhd_linear. Under 10 s.
    "domains/process/test_process_mhd_stability.py",
    # Plasma-formalism provenance: the seven audited cases as
    # records, the generic impossibilities, serialization and CGYRO's derived
    # record. Pure Python, ~3 s.
    "domains/code/test_plasma_formalism.py",
    # GACODE-suite formalism: NEO/TGLF/TGLF-NN/CGYRO records derived from the
    # written input, and the distinctions that must not collapse. Pure Python, <1 s.
    "domains/code/gacode/test_gacode_plasma_formalism.py",
    # Cross-backend formalism consistency: schema/semantic/backend layers,
    # reference and future fixtures, pairwise non-conflation, queries, grouping keys. Under 10 s.
    "domains/validation/test_formalism_consistency.py",
    # Ordering contracts: the registry against applicability's rules,
    # the cited kernels against the catalog, and evaluation on synthetic states.
    "domains/validation/test_validation_orderings.py",
    # Ordering spaces and margins: the space registry, the margin bands and both plots
    # on a synthetic population. Under 5 s.
    "domains/plot/test_plot_ordering_space.py",
    # Small preprocessing duplicates: each canonical owner held
    # to a frozen copy of the code it replaced, and the two kept with a reason.
    # Synthetic records, ~5 s.
    "domains/process/signal_processing/test_preprocessing_duplicates.py",
    # Adapter-mode ordering contracts: formalism mapping, registry vs the GPEC resolver and CGYRO,
    # and the advisory check. Under 5 s.
    "domains/validation/test_validation_model_contracts.py",
    # Advisory ordering checks in EFIT, GPEC-suite and CGYRO run provenance. Under 10 s.
    "domains/validation/test_adapter_ordering_provenance.py",
    # Core q / rational / low-shear / boundary context (lane N): synthetic
    # profiles with known answers and the packaged 39915 slice. Under 15 s.
    "domains/process/test_q_profile_context.py",
    # Ordering summary layer: each builder against
    # its textbook definition; missing inputs stay NaN. Pure NumPy, ~3 s.
    "domains/process/test_ordering_state.py",
    # Preprocessing consolidation: each canonical owner held to frozen
    # copies of the helpers it replaced, on synthetic records. Pure NumPy, ~2 s.
    "domains/process/signal_processing/test_baseline_consolidation.py",
    # Architecture, scientific and data contracts that once marked themselves
    # core in-module; declared here so the gate stays one list.
    "domains/database/test_filedb_grammar_relocation.py",
    "domains/database/test_provenance_chain.py",
    "domains/database/test_source_retirement.py",
    "domains/formula/test_formula_undefined_names.py",
    "domains/machine_mapping/test_mhd_linear_product_isolation.py",
    "domains/plot/test_ntms_delta_prime_plot.py",
    "domains/plot/test_plot_facade_generation.py",
    "integration/test_two_branch_stability_regression.py",
    # The gate's own contract.
    "architecture/ci/test_core_selection.py",
)


# Measured and deliberately left out, recorded so they are not re-added by
# someone reading only the group headings:
#
#   test_plot_backend_access.py    loads a sample shot and sweeps every
#                                  registered plot spec against it. A real
#                                  contract, but it was 29% of this gate on its
#                                  own, and it is a conformance sweep rather
#                                  than a cheap boundary check. The import-time
#                                  half of the same contract is
#                                  test_plot_backend_boundaries.py, which is
#                                  here.
#
# It still runs on the main gate and on the push to develop.


#: Patterns, relative to ``test/``, whose every match joins the gate unless it is
#: in :data:`CORE_EXCLUDED`. A family of tests that grows by one file per PR is
#: selected by pattern, so adding a module edits no shared line here.
#:
#: Diagram tests: every drawn O-point, drift and field is the formula's, every
#: registry entry resolves, and the committed SVGs match their TikZ source. A new
#: ``test_diagram_*.py`` too slow for this gate is listed in ``CORE_EXCLUDED`` below
#: (a ``slow`` marker alone fails ``test_core_excludes_slow_modules``).
CORE_GLOBS: tuple[str, ...] = ("domains/diagram/test_diagram_*.py",)

#: Glob matches kept out of the gate, each with the reason that fits on one line.
#: Wall clock measured serially on a developer Mac (2026-12-03). The three
#: cheap ones were simply never listed before the glob existed; they stay out so
#: that introducing the glob leaves the gate's membership unchanged.
CORE_EXCLUDED: dict[str, str] = {
    "domains/diagram/test_diagram_cross_domain.py": "never listed before the glob (~4 s); left for a separate gate decision",
    "domains/diagram/test_diagram_island_animation.py": "renders every animation frame of the island scans, ~19 s",
    "domains/diagram/test_diagram_replay.py": "re-hashes the committed animation artifacts against the source tree, ~18 s; "
                                              "release qualification, regenerated by python -m vaft.diagram._replay",
    "domains/diagram/test_diagram_side_by_side.py": "never listed before the glob (<1 s); left for a separate gate decision",
    "domains/diagram/test_diagram_stability_space.py": "s-alpha ballooning boundary solves, ~40 s locally and ~2.5 min on CI",
    "domains/diagram/test_diagram_stability_transport_io.py": "never listed before the glob (<1 s); left for a separate gate decision",
}


def globbed_modules() -> tuple[str, ...]:
    """Modules ``CORE_GLOBS`` selects, minus :data:`CORE_EXCLUDED`, relative to ``test/`` and sorted."""
    matched = {
        path.relative_to(TEST_ROOT).as_posix()
        for pattern in CORE_GLOBS
        for path in TEST_ROOT.glob(pattern)
        if path.is_file()
    }
    return tuple(sorted(matched - set(CORE_EXCLUDED)))


def core_paths() -> tuple[Path, ...]:
    """Absolute paths of the core modules: :data:`CORE_MODULES`, then the glob-selected ones."""
    return tuple(TEST_ROOT / relative for relative in (*CORE_MODULES, *globbed_modules()))
