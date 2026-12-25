# Reference-sample consumer inventory (#2331)

Who reads the large reference-sample files, how they found them before #2331,
and how they find them now. The goal is the precondition of the history purge
(#207): a checkout **without** the large sample bytes passes the required
regressions, because every consumer obtains the files through the resolver of
#2329 instead of opening `vaft/data/samples/<shot>/...` directly.

Part (a) (sections 1-6) covers `test/`, the `vaft` package, `workflow/` and
CI. Part (b) (section 7) covers notebooks, tutorials, `docs/` and the docs
build. The EFIT Green tables (#2330, PR #2601) and
the legacy raw assets (#2598, PR #2602) are separate and not touched here.

## 1. The assets in scope

The 19 files the Release lock (`vaft/data/samples/release_lock.yaml`) records
for the 7 published references of `samples-v1`: every stored representation
(`omas.json.gz`, `imas.nc`) and every `source/*` file of at least 1 MiB.

| Shot | reference_id | Released files |
| --- | --- | --- |
| 39915 | `vest-39915-until-efit-v5` | `imas.nc`, `omas.json.gz`, `source/pipeline-until-efit.json.gz`, `source/vest_39915_daq_raw.json.gz` |
| 40600 | `vest-40600-camera-fluctuation-v2` | `omas.json.gz` |
| 41524 | `vest-41524-pipeline-full-imas-v6` | `imas.nc`, `omas.json.gz`, `source/pipeline-until-efit.json.gz`, `source/vest_41524_daq_raw.json.gz` |
| 41672 | `vest-41672-pipeline-full-imas-v6` | `imas.nc`, `omas.json.gz`, `source/pipeline-until-efit.json.gz`, `source/vest_41672_daq_raw.json.gz` |
| 42962 | `vest-42962-pipeline-full-imas-v1` | `imas.nc`, `omas.json.gz`, `source/pipeline-until-efit.json.gz`, `source/vest_42962_daq_raw.json.gz` |
| 45531 | `vest-45531-fluctuation-v2` | `omas.json.gz` |
| 48224 | `vest-48224-kinetic-300ms-v2` | `omas.json.gz` |

Not in scope, because they are not Release assets: manifests and small
`source/` provenance records (they stay in Git), `samples/39915/mhd_stability/`,
`samples/vest_tier_a/`, `samples/vest_operational_history/`, `kineticEfit/`,
`wheel_samples/`, the unified diagnostics fixture, `legacy/` (#2598) and the
EFIT `.ddd` tables (#2330).

## 2. Resolution routes

| Route | Resolves through | Since |
| --- | --- | --- |
| `vaft.data.sample(shot, representation)` | `reference_resolver.resolve` (checkout, cache, Release) | #2329 |
| `vaft.omas.sample.sample_ods(shot)` | `vaft.data.sample` | #2329 |
| `vaft.data.sample_file(shot, path)` | `reference_resolver.resolve` | #2329 |
| `test/_sample_fixtures.py` `sample_ods` / `packaged_ods` | `vaft.data.sample` / `sample_file` for `samples/<shot>/...` | this PR (`packaged_ods`) |
| `vaft.data.data_path("samples/<shot>/<file>")`, `Path(__file__)/.../samples/...`, relative strings `"vaft/data/samples/..."` | the checkout only | -- (removed from every consumer below) |

A file absent from the checkout and the cache raises
`ReferenceUnavailableError` (a `FileNotFoundError`) whose message names the
`reference_id`, the SHA-256 and `vaft data fetch <shot>`; with `VAFT_OFFLINE=1`
the resolver never downloads.

## 3. Consumers migrated in this PR

"Required" means the consumer now fails when the file cannot be resolved;
none of them skips any more.

### 3.1 Tests

| Consumer | Asset(s) | Before | After | Class |
| --- | --- | --- | --- | --- |
| `test/_sample_fixtures.py` (`packaged_ods`, used by `test_layout_contract`, `test_plot_discovery`, `test_display_policy`) | 39915 `omas.json.gz`, 41524/41672 `imas.nc` | `data_path(relative)` | `sample_file(shot, rest)` for `samples/<shot>/...` | required |
| `test/_plasma_timing_fixtures.py` | `source/pipeline-until-efit.json.gz` (39915, 41524, 41672) | `data_path`, skip "repository-only" | `resources.sample_file` | required |
| `test/_synthetic_inputs.py` | `source/vest_<shot>_daq_raw.json.gz` | `data_path` | `resources.sample_file` | required |
| `test_quality_gate`, `test_fast_objective`, `test_wall_resistance`, `test_eddy_vacuum_validation` | `source/pipeline-until-efit.json.gz` | `data_path`, two skips | `resources.sample_file` | required |
| `test_impa_stage`, `test_ec_launchers_mapping` | `source/vest_<shot>_daq_raw.json.gz` | `data_path` / `Path(__file__)` + skip | `sample_file` | required |
| `test_diamagnetic_flux_saturation`, `test_diamagnetic_flux_sign`, `test_rogowski_coil_mapping`, `test_fl10_compensation_semantics`, `test_diagnostics_time_policies` | `source/vest_<shot>_daq_raw.json.gz` (39915, 41524, 41672) | cwd-relative string `"vaft/data/samples/{shot}/source/..."` | lazy `sample_file` helper (never at import) | required |
| `test_magnetics_registry`, `test_nice_adapter` | `source/pipeline-until-efit.json.gz` (39915, 41524, 41672, 42962) | `ROOT/"vaft"/"data"/"samples"/...` | `sample_file` | required |
| `test_local_importers`, `contracts/test_contract_samples` | 39915 `imas.nc`, `omas.json.gz` | module-level `DATA/"samples"/...` | `sample_file` at use | required |
| `test_profile_gradient`, `test_probe_orientation_convention`, `test_tutorial05_mhd_sample` (source hash) | 39915 `omas.json.gz` | `data_path` / `require_repository_sample` | `sample_file` | required |
| 25 plotting/table/IMAS modules (`test_cli_plot`, `test_database_plot_adapters`, `test_diagnostics_interactive`, `test_emission_selection`, `test_equilibrium_psi_styles`, `test_grad_shafranov_residual`, `test_imas_omas_plot_equivalence`, `test_imas_plot_adapters`, `test_mirnov_spatial_phase`, `test_plot_3d_adapters`, `test_plot_declared_bridge`, `test_plot_environment`, `test_plot_extract`, `test_plot_geometry_sets`, `test_plot_recipe_reads`, `test_plot_signal_selection`, `test_plotly_backend`, `test_signal_orientation`, `test_table_text_views`, `test_validation_verdict_table`, and the `_load(rel)` helpers of `test_camera_visible_image_api`, `test_equilibrium_interactive`, `test_equilibrium_slice_overview`, `test_plot_backend_access`, `test_synthetic_overlay`) | 39915 `omas.json.gz`/`imas.nc`, 41524 `imas.nc` | `vaft.data.data_path("samples/...")` | `vaft.data.sample_file(shot, file)` | required |
| `test_consolidation_baseline_capture` | raw dumps of 39915, 41524, 41672, 42962 | `is_file()` on the checkout | `capture._raw_dump(shot).is_file()` | required |

### 3.2 Tests that already used the resolver but skipped silently

These called `sample()` / `sample_ods()` (resolver-backed since #2329) inside
`try: ... except (Exception | FileNotFoundError): pytest.skip(...)`. With the
resolver in place the skip hid an unavailable or corrupt reference; the
`try/except` is removed, so they fail with the resolver's message.

`test_beta_volume`, `test_database_summary`, `test_eddy_vacuum_validation`,
`test_equilibrium_2d_current` (2), `test_equilibrium_derived_profiles`,
`test_equilibrium_global_scalars` (3), `test_flux_surface_convergence`,
`test_kinetic_stage_alignment` (48224), `test_kinetic_state_inference`,
`test_magnetics_array_review`, `test_magnetics_signal_quality` (2),
`test_operational_space_atlas_base` (41524), `test_psi_display_convention`
(41524), `test_psi_weber_convention`, `test_resistive_zeff_stage`,
`test_vacuum_benchmark` (41524), `test_wall_mode_basis_ods` (41672),
`test_wall_reduction_packaged` (41672).

The audit's data-dependent-skip search (`SKIP_PATTERN` in
`workflow/data_asset_audit/audit_assets.py`) found 52 sites in 38 test files on
develop 1867d8b06 and finds 21 sites in 17 files after this PR. None of the
remaining ones reads a lock-listed file (section 5).

### 3.3 Package modules

| Consumer | Asset | Before | After | Class |
| --- | --- | --- | --- | --- |
| `vaft/code/nice/validate_reference.py` (`collect_report`, `main`) | `source/pipeline-until-efit.json.gz` | `repo/"vaft/data/samples/{shot}/..."` | `_reference_source(shot)` -> `sample_file` | required |
| `vaft/omas/sample.py` `sample_equilibria` | manifest-declared equilibria (not released) | `require_repository_sample(data_path(...))` | `sample_file` (same checkout-only result, SHA-checked) | required |
| `vaft/_help/_providers.py` (`vaft help data`) | every representation | `data_path(...).is_file()` | `reference_resolver.where(..., verify_hash=False)`: shows *cached* / *not local: vaft data fetch* | listing |

### 3.4 Workflow scripts

| Consumer | Asset | After | Class |
| --- | --- | --- | --- |
| `workflow/architecture_audit/capture_baseline.py` | raw dumps | `_raw_dump(shot)` via `sample_file`; the record keeps the registered repository path | required |
| `workflow/efit_numerics/make_iteration_history_sample.py` | 39915 pipeline product | `_product()` via `sample_file` | required |
| `workflow/tutorial_05_mhd_samples/build_mhd_stability_sample.py` | 39915 `omas.json.gz` | `_source_sample()` via `sample_file` | required |
| `workflow/plasma_onset/review_onset.py` | pipeline products | `resources.sample_file` | required |
| `workflow/reference_validation/build_unified_diagnostics.py` | 39915/48224/45531 `omas.json.gz` | `_file(name)`: `samples/<shot>/...` via `sample_file` | required |
| `workflow/magnetics_quality/scan_magnetics_quality.py` | pipeline products | `sample_file`, `None` when unavailable (as before) | optional |
| `workflow/efit_reference_set/build_reference_set.py` | pipeline products | checkout or cache, no download (a report of what is local) | optional |
| `workflow/reference_validation/audit_portfolio.py` | `omas.json.gz` IDS listing | checkout or cache, no download | optional |

Workflow scripts that take an explicit `--case`/`--source` path
(`vacuum_benchmark`, `efit_channel_selection`, `efit_temporal`,
`validation/studies/nice_issue_666`) keep reading the path they are given.

### 3.5 CI

| Job | Before | After |
| --- | --- | --- |
| `core-test` (develop gate) | full checkout | runs `sample_release --check` on the committed bytes, deletes the released files of current published references (`workflow/reference_samples/drop_released_bytes.py`), runs `--check` again without them, restores `actions/cache` of `$VAFT_CACHE_DIR` keyed on `hashFiles('vaft/data/samples/release_lock.yaml')`, `vaft data fetch`, saves the cache right after the fetch on a miss, then the selection with `VAFT_OFFLINE=1` |
| `test-matrix` (main gate) | full checkout + LFS cache | unchanged LFS steps; restores (never saves) the same reference cache and runs `vaft data fetch`, which verifies the checkout copies until #207. The cache version includes the path, so only the Linux leg can hit core-test's entry; per-OS entries are a #207 follow-up |
| `.github/scripts/tdst_gate.sh` (cluster merge-gate) | full clone | same lock check / drop / lock check / fetch / offline core as `core-test`, cache in `$ROOT/reference-cache`; restores the files before the package build |

## 4. Skip decisions

* **Required, fail:** every consumer of a lock-listed file. All 7 references
  are published, so CI can always fetch them; a skip would only hide a broken
  resolver, a corrupt cache or a removed file.
* **Optional, skip with a stated reason:** consumers of files that are not
  Release assets yet (next section), and skips unrelated to data presence
  (TeX, external solvers, network archives).
* **No `reference_data` marker.** It would select the same set the resolver
  already enforces; with every lock-listed consumer required and CI
  prefetching, a marker adds a second list to keep in sync without changing
  what runs. An offline user without the cache gets one explicit error per
  test naming `vaft data fetch`.

## 5. Remaining data-dependent skips (not lock-listed)

| Test | File | Owner |
| --- | --- | --- |
| `test_diagram_density_semantics`, `test_mitim_adapter`, `test_public_confinement`, `test_adapter_ordering_provenance`, `test_notebook_reliability` (4) | `kineticEfit/ods_48224_300ms.json` | storage policy group `kineticEfit` |
| `test_tutorial05_mhd_sample` | `samples/39915/mhd_stability/` | storage policy group `mhd_stability` |
| `test_digitizer_hdf5`, `test_toroidal_array_eras` | `legacy/` SXR CSV and shot archives | #2598 |
| `test_magnetics_geometry_registry` | archived IMPA sample 35376 | #2598 |
| `test_ti_inferred_archive` | #1839 archive | #2598 |
| `test_shafranov_integral`, `test_tglf_surrogate` | packaged g-file / aeq / TGLF input | small, stay in Git |
| `test_camera_fluctuation_real` | VEST SQL archive (network) | not a packaged file |
| `test_genray_integration` | `GENRAY_SOURCE_DIR` upstream case | external code |
| `test_plot_declared_bridge` | a view the sample's paths cannot build | not a missing file |
| `test_mcp_phase2`, `test_validation_credibility` | symlinks / optional `vaft.plot` | not data |

## 6. Proof

The `core-test` job is the proof: it runs the whole development-confidence
selection on a workspace without the 19 files, offline, from the cache. The
same check locally, in a scratch worktree:

```bash
python -m vaft.data.sample_release --check      # hashes the committed bytes
python workflow/reference_samples/drop_released_bytes.py
python -m vaft.data.sample_release --check      # still valid without them
VAFT_CACHE_DIR=/tmp/vaft-cache vaft data fetch
VAFT_CACHE_DIR=/tmp/vaft-cache VAFT_OFFLINE=1 python -m pytest -q -m "core and not perf" -n 2
git checkout -- vaft/data/samples
```

`sample_release --check` keeps the recorded size and SHA-256 of a published
reference whose bytes are absent (checked against the manifest pin); present
bytes are still hashed, and a pending reference still needs its bytes. That is
why CI runs the check on the full checkout first: the committed bytes are
hashed against the lock before they are removed.

The result of the local run on this branch is recorded in the pull request.

## 7. Part (b): notebooks, tutorials and docs

The scan covered every code cell of every notebook under `notebooks/`
(recursively, including `notebooks/data/`) and `tutorials/`, every page and
generator under `docs/`, and `workflow/` again, for any of the 19 file names
or a `samples/<shot>/` path. Text that only names a file (provenance strings,
captions, the audit script that reads git objects) needs no change.

### 7.1 Consumers migrated

| Consumer | Before | Now |
| --- | --- | --- |
| `notebooks/magnetic_diagnostics_processing.ipynb` (cells 2, 11) | `data_path("samples/{shot}/source/vest_{shot}_daq_raw.json.gz")` | `sample_file(shot, f"source/vest_{shot}_daq_raw.json.gz")` |
| `notebooks/plotting_sample_using_vaft_plot_module.ipynb` (cell 69) | `data_path("samples/39915/imas.nc")` | `sample_file(39915, "imas.nc")` |
| `notebooks/_plotting_revision_review.py` | checkout path of the 39915 OMAS | `sample_file(39915, "omas.json.gz")` |
| `docs/_guide/Examples.md`, `Installation.md`, `Data_structures.md` | "`imas.nc` needs a repository checkout" | still checkout-only from a wheel (the projection's `imas.nc` differs from the released one and is not shipped); in a checkout without the bytes it is fetched once into the cache, SHA-256 checked, and offline with an empty cache the error names `vaft data fetch 39915` |
| `docs/build.py` `_verify_generated_from_track` | a snapshot source missing from the track was a build error | a missing source that the track's Release lock pins for a current published reference is checked against the lock's SHA-256 instead of the file |
| `vaft/data/reference_resolver.py` `expected_files` | an installed package's projection (`vest-39915-until-efit-v5-wheel`) exposed only the two files it ships | files the projection does not list fall back to the published assets of the reference it projects, under that reference's id and status; a file the projection lists (its own bytes) never does |

Only source lines changed in the notebooks: outputs are byte-identical and
`python notebooks/_clean_outputs.py --check --base-ref origin/develop` passes.
The notebooks were not re-executed.

The resolver change was needed for the installed-package proof: before it,
`sample_file(39915, "source/vest_39915_daq_raw.json.gz")` in a wheel install
raised `not a Release asset` although the lock publishes that file.

### 7.2 Already resolver-clean or out of scope

- Tutorials 01-06 use `sample_ods` / `vaft.data.sample` and never name a
  released file; `test/verify_tutorial.py` (no stored outputs) still passes.
- `notebooks/data/` (`pipeline_improvement_public_vs_main`, `tglf_nn_domain`)
  reads no released sample.
- Not lock-listed, left as package data: `vest_tier_a`, `vest_operational_history`,
  the Tutorial 05 MHD-stability sample, the kinetic-EFIT reference ODS.
- EFIT Green tables (`.ddd`, LFS) and `vaft/data/legacy`: separate issues
  (#2330, #2598).

### 7.3 Proof

Built from a commit equal to this branch minus the 19 files (local only), with
`VAFT_OFFLINE=1` and a cache filled by `vaft data fetch`:

- **Docs build.** `docs/build.py` snapshots the development track with
  `git archive` (the 19 files absent), verifies the snapshot sources against
  the lock and regenerates every data page: `DOCS GENERATORS OK`.
- **Installed package.** A wheel of this branch (it ships only the 39915
  projection) installed in a clean virtual environment, run outside the
  checkout through nbclient without writing back:
  `notebooks/magnetic_diagnostics_processing.ipynb` (raw dumps of 39915,
  41524 and 41672 from the cache), `tutorials/01_getting_started_with_vaft.ipynb`
  and `tutorials/04_fluctuation_diagnostics_for_plasma_perturbations_and_transient_events.ipynb`
  all execute. `plotting_sample_using_vaft_plot_module.ipynb` reads `imas.nc`
  and so stays checkout-only (it resolves from the cache in a checkout without
  the bytes, like the docs build).
- **Regression found on the way.** Part (a) routed `vaft.omas.sample`'s
  manifest-declared equilibria through `sample_file`, which refuses the 48224
  manifest's `../../kineticEfit/...` paths; those (never Release assets) take
  the checkout route again.

## 8. EFIT Green tables (#2331 EFIT step)

Since this step the six Green-table files of the published baseline
(`ec129129.ddd`, `ep129129.ddd`, `rv129129.ddd`, `rfcoil.ddd`, `brzgfc.dat`,
`mhdout.dat`, 164.1 MiB) are **not in the Git tree**. They are the
`efit-baseline-v1` Release assets recorded in
`vaft/data/efit/baseline_lock.yaml` (status `published`, #2330/#2636). The
inputs EFIT reads beside them (`mhdin.dat`, `lim.dat`, `dprobe.dat`,
`efund_table_manifest.json`) and the stored reference outputs (`a0*`, `g0*`)
stay in `vaft/data/efit`. The `.gitattributes` LFS rules (including the stale
`vaft/data/efit_table/**` one) are gone, and `.gitignore` keeps a materialized
copy from being committed again. History purge stays #207.

### 8.1 Resolution route

| Route | Resolves through |
| --- | --- |
| `vaft.code.efit.tables.green_table_dir(table_dir=None)` | a directory that holds its own tables (every file its manifest lists; non-strict: any `ec*.ddd`) is used as given; otherwise the tables for its `mhdin.dat` identity: the baseline from `references/efit-baseline` (re-hashed against the lock) or the Release, another identity from `generated/efund`. Returns the `TABLE_DIR` text (trailing separator, 100-character check). EFIT gets a *view* entry: the verified tables plus this package's companions. |
| `green_table_dir(table_dir, strict=False)` | the same, but anything it cannot resolve (an empty string, a placeholder, a directory without `mhdin.dat`) comes back unchanged. Used where a caller's directory is only passed on. |
| `python -m vaft.code.efit.tables dir [table_dir]` | prints `green_table_dir()`; CI's prefetch |
| `resolve_green_table(identity, era=...)` (#2330) | the full resolver, incl. EFUND generation for other eras |

Offline (`VAFT_OFFLINE=1`, now read through `vaft.data.reference_resolver.offline()`)
with an empty cache is a `GreenTableUnavailable` naming the variable, never a
download and never a regeneration (#695).

### 8.2 Consumers

| Consumer | Before | Now |
| --- | --- | --- |
| `vaft.code.efit.kfile.generate_constraints_ods` (every k-file: pipeline 1 `generate_constraints_ods.py`, NICE, all `workflow/efit_*` studies, tests) | wrote the caller's `efit_table_dir` into `IN1.TABLE_DIR`/`INPUT_DIR` | resolves it with `green_table_dir(..., strict=False)` after the era check: `${VAFT_DATA_DIR}/efit/` (pipeline config) becomes the verified view; explicit and era tables are written as given. Snakemake params stay the configured directory, so no product reruns. |
| `vaft.code.efit.kfile.generate_kfile` | wrote the stored `IN1.INPUT_DIR` | resolves it the same way, so a constraints product written before this step (storing `vaft/data/efit/`) still gives a runnable k-file |
| `vaft/code/nice/validate_reference.py` `condition` | `repo/"vaft/data/efit"` | `green_table_dir(table_dir or None)` |
| pipeline 1 `generate_efit_table.py`, `select_efit_table`, Snakefile base manifest | read `efund_table_manifest.json`, `dprobe.dat` from the base directory | unchanged: they need no table bytes |
| `workflow/efit_numerics/{convergence_study,baseline_termination,seed_basin,termination_scan,make_iteration_history_sample}.py`, `workflow/efit_uncertainty_calibration/{sigma_calibration,weight_scan}.py`, `workflow/efit_kfile_ab/compare_kfiles.py`, `workflow/efit_profile_models/profile_model_study.py`, `workflow/efit_constraint_information/constraint_information_study.py`, `workflow/efit_diamagnetic_weight/diamagnetic_weight_scan.py`, `workflow/efit_tables/table_geometry_ab.py` | `Path(data_path("efit"))` as the table | `green_table_dir()` (explicit `--tables` still wins) |
| `workflow/efit_temporal/run_cadence_study.py` | `--tables` defaulted to `vaft/data/efit/` at parse time | default resolved after parsing (`--help` never downloads) |
| `workflow/efit_tables/ab_efit_table.py`, `compare_tables.py` | explicit arm directories | `green_table_dir(arm, strict=False)`: an arm pointed at `vaft/data/efit` reads the view; the stored a/g reference rows still come from the directory given |
| `workflow/efit_tables/regenerate_legacy_table.py` | `base_table_dir=data_path("efit")` | unchanged (manifest and `dprobe.dat` only) |
| `workflow/cluster_regeneration/setup_env.sh` | copied `$ROOT/efit-ddd/*.ddd` checked against the LFS pointer oids | materializes the six lock assets into the pinned worktree: pre-staged copies when they hash to the lock, else downloaded once into `$ROOT/vaft-cache`; `run_lane.sh` then stages a complete table as before |
| `test/lfs_assets.py` (skip on an LFS pointer) | `test_efit_packaged_table`, `test_efund_adapter`, `test_efit_tables_workflow` skipped without LFS | deleted; those tests read `green_table_dir()` and fail, not skip, when the baseline is unavailable |
| `test/packages/code/efit/test_efit_tables.py` (core) | lock vs LFS pointers in `HEAD` | lock `published`, current without the bytes, equal to the manifest pins; no tracked table, no LFS rule; `green_table_dir` branches against a local stand-in Release (no network) |
| `test/packages/code/efit/test_efit_constraints_missing_channels.py` | -- | a k-file written from a product that stores `vaft/data/efit/` names the resolved view |
| CI `core-test`, `test-matrix`, `tdst_gate.sh` | test-matrix: LFS cache + `git lfs pull` | no LFS step; `python -m vaft.code.efit.tables dir` after `vaft data fetch`, into the same `VAFT_CACHE_DIR` cache keyed on both locks' hashes; suites run with `VAFT_OFFLINE=1` |

`vaft.code.efit.tables.build_baseline_lock` (and so `lock --check`) takes an
absent file of a **published** baseline at the size and SHA-256 the manifest
pins, which the comparison with the committed lock holds to the published
bytes; a pending baseline still needs every file.

Not migrated here: notebooks, tutorials and docs (PR #2631 is in that area),
and `docs/architecture/data_assets/inventory.yaml`, a dated measurement of
`audit_assets.py` whose next run records the removal.

## 8. Distributions (#2331 sdist)

The sdist used to require and carry the released `samples/39915/omas.json.gz`
(`MANIFEST.in`, `pyproject.toml` package-data, `test/verify_dist.py`), so a
build needed the released bytes: `tdst_gate.sh` restored them before
`python -m build`, and a checkout after the history rewrite (#207) could not
have built a release.

Now the sdist carries only the 39915 projection (`wheel_samples/39915/`) that
`setup.py`'s `build_py` hook copies into `samples/39915/` of the build. The
wheel keeps exactly what it shipped before (the projection, SHA-256
`85eb39ea...`). `test/verify_dist.py`:

- requires `samples/39915/omas.json.gz` in the wheel and refuses it in the sdist;
- checks that the wheel's copy is byte-for-byte the sdist's projection.

The `package` job now drops the released bytes before it builds, and
`tdst_gate.sh` no longer restores them, so both prove the bytes-free build.
`release-pypi.yml` builds from a normal checkout and needs no change. Local
proof on a scratch tree without the 19 files: `python -m build`, then
`verify_dist.py` (wheel 17.9 MiB, 847 files; sdist 857 files). A wheel install
outside the checkout loads `vaft.data.sample(39915)` (3 slices) and runs
`vaft --help`.
