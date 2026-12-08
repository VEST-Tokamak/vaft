---
title: Notebooks
author: VEST team
date: 2026-07-01 11:10
category: guide
layout: post
permalink: /reference/notebooks/
guide:
  architecture: Executable examples and immutable provenance connecting develop source to published outputs.
  prerequisites: The pinned companion source, its documented environment, and optional public HSDS configuration.
  expected: A complete notebook inventory and verified artifact cards with hashes and execution context.
  status: "Inventory tracks this branch. The nine published output cards are legacy artifacts that predate the current notebooks."
related:
  notebooks: [database-initialization, plotting-sample, fluctuation-diagnostics, kinetic-efit, chease-refinement, confinement-scaling, external-codes, pipeline-overview]
  api: [database, omas, imas, mapping, process, plot, code]
  data_sources: [sample-ods, hsds-public, raw-44740, kinetic-48224, external-codes]
---

# Notebook Examples

This branch contains **38 notebooks**. The page inventories every one of them; the output cards below are published separately and are described under [Verified notebook outputs](#verified-notebook-outputs).

![VAFT overview]({{ site.baseurl }}/assets/images/IMG_3873.jpg)

## How to read this index

The notebooks are at two different levels of maturity, and it saves a lot of time to know which is which before you open one:

- **Runnable** — the notebook contains executable cells and a working data path. 27 notebooks.
- **Design shell** — the notebook is currently a structured markdown outline (objectives, expected inputs and outputs, planned sections) with **no code cells yet**. 11 notebooks. They are useful as specifications of where a pipeline stage is heading, but they will not execute anything.

Design shells are marked *(design shell)* below.

## Verified notebook outputs

The figures below were exported on 2026-08-21 with `MPLBACKEND=Agg` and `VAFT_DOCS_READ_ONLY=1`, from a commit and a branch that no longer exist, by an exporter that has since been removed from the repository. Every image still matches its recorded checksum, but none of them can be tied to the notebook that produced it, because the notebooks have moved on. They are kept as **legacy artifacts** and are labelled as such in `_data/notebook_outputs.yml`; Open: [#156](https://github.com/VEST-Tokamak/vaft/issues/156) (the site does not yet render outputs from the current notebooks). Treat them as illustrative, not as current output.

{% assign verified_output_ids = "first-result,hsds-39915,imas-roundtrip,mirnov-spectrogram,kinetic-profile,equilibrium-inputs,external-readiness,confinement-scaling,pipeline-overview" | split: "," %}
{% include notebook-outputs.html ids=verified_output_ids %}

## Getting started and the database

| Notebook | Purpose |
| --- | --- |
| [`database_initialization_and_load.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/database_initialization_and_load.ipynb) | Install VAFT, verify the HSDS connection, list public shots, and load a shot into an ODS. |
| [`vest_experimental_data_list.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/vest_experimental_data_list.ipynb) | Tour of IMAS/OMAS concepts and of which VEST diagnostics are mapped into the database today. |
| [`vest_raw_signal_sql_database.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/vest_raw_signal_sql_database.ipynb) | Reach the legacy SQL DAQ store: field codes, slow vs fast channels, and raw waveform retrieval. |
| [`verify_exist_shot_and_load.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/verify_exist_shot_and_load.ipynb) | Inspect published-shot status and verify selected read paths without changing the remote namespace. |

Start here. This is the shortest path from a fresh install to a shot in memory.

<!-- docs-snippet: skip needs-database (talks to a VEST database source) -->
```python
import vaft

# Is the HSDS backend reachable?
print(vaft.database.is_connect())

# Which shots are published?
shots = vaft.database.exist_shot("public")

# Load one shot as an OMAS ODS
ods = vaft.database.load(39915, source="public")
```

`vaft.database.load` is the canonical entry point: it returns an OMAS ODS, and it also accepts an explicit `ids_name=` keyword when you want a native IMAS IDS instead. See [Database]({{ site.baseurl }}/guide/Database/) for the full surface.

If you have no network access, every example below can also be driven from the packaged sample data described in the next section.

## Data structures and IMAS

| Notebook | Purpose |
| --- | --- |
| [`read_and_convert_data_structure.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/read_and_convert_data_structure.ipynb) | Walk an equilibrium ODS key by key — `equilibrium.time_slice`, `profiles_1d`, and the rest of the hierarchy. |
| [`imas_omas_data_conversion.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/imas_omas_data_conversion.ipynb) | Bridge OMAS ODS objects and native IMAS AL5 HDF5 storage, in both directions. |

The packaged samples are the fastest way to get a realistic ODS without touching the network:

```python
import vaft

ods = vaft.omas.sample_ods()   # one shot

list(ods.keys())
print(ods["equilibrium.time"])
print(list(ods["equilibrium.time_slice.0"].keys()))
```

To reach another registered shot, or the same shot in a different representation, ask the sample registry:

```python
import vaft

vaft.data.available_samples()                          # (39915, 41524, 41672)
sample_path = vaft.data.sample(39915)                  # packaged OMAS artifact
imas_path = vaft.data.sample(39915, representation="imas")   # repository checkout only
```

A `pip install vaft` carries only the OMAS form of 39915 (`omas.json.gz`, which both adapters read);
its IMAS netCDF twin `imas.nc` is not part of the wheel, so `representation="imas"` raises a
`FileNotFoundError` naming the file from an installed wheel and needs a Git checkout. In a checkout
the file is a published Release asset: when its bytes are absent, it is downloaded once into the
shared cache and its SHA-256 checked
([Reference samples]({{ site.baseurl }}/reference/samples/)); with `VAFT_OFFLINE=1` and an empty
cache the error names `vaft data fetch 39915`.

For the IMAS round trip:

```python
import tempfile

entry_dir = tempfile.mkdtemp(prefix="vest_imas_")
vaft.imas.save(ods, entry_dir)
ods_back = vaft.omas.load(entry_dir)
```

Related reading: [Data structures]({{ site.baseurl }}/guide/Data_structures/) and [Machine mapping]({{ site.baseurl }}/guide/Machine_mapping/).

## Diagnostics

| Notebook | Purpose |
| --- | --- |
| [`magnetic_diagnostics_processing.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/magnetic_diagnostics_processing.ipynb) | *(design shell)* Planned preprocessing, filtering, calibration, and sign conventions for `ip`, flux loops, and poloidal probes. |
| [`soft_x_ray_signal_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/soft_x_ray_signal_analysis.ipynb) | Map digitizer CSVs into a soft X-ray ODS, then plot lines of sight, signals, and spectrograms. |
| [`analytic_island_model_and_synthetic_response_model.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/analytic_island_model_and_synthetic_response_model.ipynb) | Put an analytic m/n magnetic island on an equilibrium (Solov'ev and its CHEASE refinement) and compute the synthetic VEST soft X-ray chord response as it rotates. |
| [`fluctuation_diagnostics_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/fluctuation_diagnostics_analysis.ipynb) | Mirnov coil fluctuation work: spectrograms, toroidal mode spectra, and mode-number fits. |
| [`fast_camera_video_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/fast_camera_video_analysis.ipynb) | *(design shell)* Planned camera image and video loading, plasma-behavior observation, and synchronization. |

![Probe example]({{ site.baseurl }}/assets/images/magnetics/Inboard_B_z.png)

The soft X-ray notebook is a good template for "raw file to ODS to plot" in one pass:

<!-- docs-snippet: skip needs-raw-source (machine_mapping mapper reads the raw MySQL database) -->
```python
import vaft
from vaft.machine_mapping.soft_x_rays import soft_x_rays_from_digitizer_csv

ods = soft_x_rays_from_digitizer_csv(shot, daq_label, digitizer_file=plasma_file)

vaft.omas.plot_soft_x_rays_geometry_lines_of_sight(ods)
vaft.omas.plot_soft_x_rays_geometry_3d(ods)
vaft.omas.plot_soft_x_rays_geometry_topview(ods)
vaft.omas.plot_soft_x_rays_time_power(ods)
vaft.omas.plot_soft_x_rays_spectrogram(ods)
```

The 3D and top views use the mapped IMAS toroidal angle. On VEST that is 0° for
the 17592 arrays and a provisional 240° for the 22577 arrays. A channel needs
complete line-of-sight endpoints to appear in these views.
Use `backend="plotly"` for an interactive 3D view. The top view uses Matplotlib.


See [Magnetics]({{ site.baseurl }}/guide/Magnetics/) and [Processing]({{ site.baseurl }}/guide/Processing/).


The machine-geometry API uses the same registered records in R–Z, top view and
3D. The packaged diagnostic fixture combines different discharges against the
geometry of shot 39915.

```python
from vaft.data import unified_diagnostics_fixture, unified_diagnostics_manifest
from vaft.plot import plot_machine_geometry

ods = unified_diagnostics_fixture()
manifest = unified_diagnostics_manifest()
for view in ("2d", "topview", "3d"):
    plot_machine_geometry(ods, view=view, geometry_manifest=manifest)
```

Use `geometry_families=` to select diagnostic families. Missing toroidal positions
limit a diagnostic to R–Z. The passive structure is drawn from its R–Z outlines.


## Equilibrium and stability

| Notebook | Purpose |
| --- | --- |
| [`equilibrium_refinement_using_chease.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/equilibrium_refinement_using_chease.ipynb) | Refine an EFIT g-file with CHEASE and qualify the result: the boundary and profiles CHEASE is given, the q95 constraint, sign conventions, what the solve changes, solver-mesh convergence, and `target_psin`/`relax` sensitivity. |
| [`fixed_boundary_parametric_scan_using_chease.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/fixed_boundary_parametric_scan_using_chease.ipynb) | Local fixed-boundary sensitivity of a CHEASE equilibrium: pressure, current-peaking and shape scans kept apart as requested, materialized and achieved, a pressure x peaking grid, a response matrix, and failed cases kept as results. |
| [`generate_0d_synthetic_equilibrium_using_chease.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/generate_0d_synthetic_equilibrium_using_chease.ipynb) | A fixed-boundary CHEASE equilibrium from 0D descriptors and explicit source shapes: current or q95 normalization, requested vs achieved, and why one 0D description has many equilibria. |
| [`forward_equilibrium_using_TES.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/forward_equilibrium_using_TES.ipynb) | Forward (Grad-Shafranov) equilibrium solve with TES, driven straight from an ODS. |
| [`forward_equilibrium_using_TokaMaker.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/forward_equilibrium_using_TokaMaker.ipynb) | Forward free-boundary equilibrium with TokaMaker (Open FUSION Toolkit), driven by measured PF coil currents. |
| [`time_dependent_equilibrium_using_TokaMaker.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/time_dependent_equilibrium_using_TokaMaker.ipynb) | Vessel eddy currents, wall eigenmodes, quasi-static shot evolution, and vertical-stability growth rates with TokaMaker. |
| [`free_boundary_pf_coil_scan.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/free_boundary_pf_coil_scan.ipynb) | Free-boundary PF-coil-current scans: commanded against materialized currents, per-case topology classification, and resumable continuation. |
| [`conference_operational_space_atlas.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/conference_operational_space_atlas.ipynb) | The Tier A good and admissible EFIT states (shots whose magnetics are as good as reference shot 39915 and that have Thomson scattering) on literature operational-space projections (β_N–l_i, Troyon, q95–l_i, Wesson l_i–q_ψ), coloured by the kinetic, stability and transport atlas layers. Needs the atlas tables in `$VAFT_ATLAS_DIR` (vestserver campaign outputs). |
| [`stability_atlas_population.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/stability_atlas_population.ipynb) | The Tier A stability atlas population: DCON ideal `W_t` (n = 1–6), RDCON/STRIDE `Δ′_max` (n = 1, 2) and the Mercier/ballooning criteria as three histograms against their stability boundaries. Needs the atlas tables in `$VAFT_ATLAS_DIR` (vestserver campaign outputs). |
| [`analytic_solovev_equilibrium.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/analytic_solovev_equilibrium.ipynb) | Constant-source analytic Solov'ev construction, verified against the gridded field; a VEST-like analytic baseline with Miller characterization, descriptors and geometry/source scans. |
| [`analytic_guazzotto_freidberg_equilibrium.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/analytic_guazzotto_freidberg_equilibrium.ipynb) | Guazzotto–Freidberg analytic equilibria with vanishing edge pressure and current: the paper's Table 4 reproduced, a VEST-like shape in three topologies, and the contrast with Solov'ev. |
| [`analytic_fixed_to_free_boundary.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/develop/notebooks/analytic_fixed_to_free_boundary.ipynb) | Execute 20 analytic fixed-to-free cases with independent direct Green and TokaMaker `get_vfixed()` fits, then compare initial, refined and final current-frozen results. The notebook stores compact tables and figures; fresh native solves require an installed OFT. |
| [`analytic_plasma_state_presets.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/analytic_plasma_state_presets.ipynb) | Synthetic L-mode, H-mode, ITB and H-mode + ITB kinetic states on one fixed Solov'ev geometry: derived pressure and gradients, barrier semantics, the projection onto (R, Z), and why a prescribed state is not a self-consistent equilibrium. |
| [`synthetic_kinetic_profiles_from_equilibrium.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/synthetic_kinetic_profiles_from_equilibrium.ipynb) | Synthetic kinetic profiles from a real and an analytic equilibrium, fidelity Levels 0-3: equilibrium-constrained against kinetic pressure closure with residuals, composition and Z_eff, the core_profiles output, and what is assumed rather than derived. |
| [`equilibrium_kinetic_consistency_and_inference.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/equilibrium_kinetic_consistency_and_inference.ipynb) | Equilibrium–kinetic consistency and inference: pressure-partition `T_i` on a magnetics-only EFIT, kinetic-constrained EFIT with its admissibility verdict and the circular-`T_i` refusal (VEST 39915 and 40326, offline archives), and an assumption-driven CHEASE iteration to a self-consistent equilibrium and kinetic-profile state, with what each approach establishes. |
| [`compact_equilibrium_representation.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/compact_equilibrium_representation.ipynb) | Compact representations of an existing equilibrium with their fidelity: the best Solov'ev fit and the MXH-Chebyshev representation of Xie and Li, and how its error falls with the number of parameters. |
| [`equilibrium_representation_reference.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/equilibrium_representation_reference.ipynb) | One EFIT equilibrium through every representation VAFT has: four radial coordinates, flux map, PEST grid, Miller and Fourier fits, kinetic profiles and a/L_T, rational surfaces, a prescribed island, a 3-D embedding and a camera projection, with the same source, time, COCOS and flux unit checked at each step and the gaps named. |
| [`local_miller_equilibrium_fitting.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/local_miller_equilibrium_fitting.ipynb) | Local Miller fitting, its reconstruction errors, and where it stops working near the separatrix. |
| [`parametric_equilibrium_descriptors.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/parametric_equilibrium_descriptors.ipynb) | Convention-aware global descriptors, and GEQDSK against ODS parity. |
| [`edge_and_boundary_representation.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/edge_and_boundary_representation.ipynb) | Limiter and diverted topology, X-points, gaps, and separatrix balance. |
| [`initialize_external_fusion_codes.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/initialize_external_fusion_codes.ipynb) | Read-only readiness checks for the `GPECHOME`, `CHEASEHOME`, `EFITHOME`, and `TESHOME` conventions. |
| [`electromagnetic_response_modeling_with_efund.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/electromagnetic_response_modeling_with_efund.ipynb) | *(design shell)* Planned EFUND response modeling over wall geometry, PF active and PF passive structures. |
| [`eddy_current_calculation_and_startup_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/eddy_current_calculation_and_startup_analysis.ipynb) | *(design shell)* Planned PF-passive eddy-current ODE solve and tokamak startup / null analysis. |
| [`magnetic_equilibrium_reconstruction_with_efit.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/magnetic_equilibrium_reconstruction_with_efit.ipynb) | *(design shell)* Planned EFIT reconstruction from magnetics, eddy currents, and PF coil information. |
| [`convergence_study_of_efit.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/convergence_study_of_efit.ipynb) | EFIT's Picard trajectory per slice: chi-square, flux increment and magnetic-axis height at every iteration, and `NXITER=1` against `NXITER=3`, read from saved iteration histories without running EFIT. |
| [`mhd_equilibrium_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/mhd_equilibrium_analysis.ipynb) | *(design shell)* Planned equilibrium loading, representative quantities, and coordinate transformations. |
| [`linear_ideal_stability_analysis_with_dcon.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/linear_ideal_stability_analysis_with_dcon.ipynb) | Ideal MHD stability (delta-W by toroidal mode) with DCON, run on the packaged VEST equilibrium and mapped into `mhd_linear`. Needs `$GPECHOME`. |
| [`linear_resistive_stability_analysis_with_rdcon.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/linear_resistive_stability_analysis_with_rdcon.ipynb) | Resistive stability with RDCON: the classical tearing index per rational surface, mapped into `ntms.deltaw`. Needs `$GPECHOME`. |
| [`perturbed_equilibrium_and_3d_response_with_gpec.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/perturbed_equilibrium_and_3d_response_with_gpec.ipynb) | *(design shell, two sections implemented)* Planned perturbed equilibrium and non-axisymmetric 3D response with GPEC. The resonant-response section optimizes coil phasing against a GPEC-verified operator Φ = H·conj(c), with core and edge windows from the fitted pedestal; every optimum is confirmed by a direct GPEC run. The NTV torque section replays a committed GPEC → PENTRC scan offline: it qualifies T = cᴴQc at converged PENTRC tolerances, and confirms the optimal coil phasing by direct runs. |
| [`vest_nbi_analysis_with_nubeam.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/vest_nbi_analysis_with_nubeam.ipynb) | Neutral-beam deposition, heating, current drive and loss accounting for VEST with NUBEAM. Runs the repository's stored case into a temporary directory; needs `$NUBEAMHOME`. |
| [`neoclassical_transport_with_neo.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/neoclassical_transport_with_neo.ipynb) | Neoclassical transport and bootstrap current for VEST with NEO (GACODE). Converts the packaged 48224 kinetic state to `input.gacode`, runs NEO into a temporary directory, maps the result into IMAS, and compares it with the Sauter and Redl analytic models; needs `$GACODEHOME` and `$GACODE_PLATFORM`, and without them each section reports what it would show and the analytic comparison still runs. |
| [`turbulent_transport_with_tglf.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/turbulent_transport_with_tglf.ipynb) | Turbulent transport for VEST with TGLF (GACODE) and the TGLF-NN surrogate. Builds the local TGLF input at five surfaces from the packaged 48224 kinetic state, runs TGLF, and audits every public TGLF-NN family against the same input: none is in domain for that slice, whose measured ion-to-electron temperature ratio is an order of magnitude below every training set. A population section reads a committed snapshot of the Tier A audit and shows that the verdict follows T_i. At T_i = T_e the DIII-D-inclusive SAT3 family contains nearly every surface inside its training bounds, while the MAST-U-only and NSTX families run past where their training data ended. Needs `$GACODEHOME` and `$GACODE_PLATFORM` for the native run and `$TURBULENTTRANSPORTHOME` for the models; the audit needs neither GACODE nor `onnxruntime`, and without any of them the temperature-ratio finding still runs. |
| [`transport_hierarchy_classical_neoclassical_turbulent.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/transport_hierarchy_classical_neoclassical_turbulent.ipynb) | Classical, neoclassical and turbulent transport of one plasma state. Resolves the packaged 48224 slice at 300 ms once, evaluates the Braginskii and Chang-Hinton closed forms on a fine grid, runs NEO and TGLF on their own surfaces, writes all four into one `core_transport` (identifiers -1, 5, 5, 6) and overlays the electron and main-ion energy flux with the `transport_hierarchy_overview` recipe. The energy flux is plotted rather than the diffusivity, because both temperature gradients change sign inside this plasma. Needs `$GACODEHOME` and `$GACODE_PLATFORM` for the solvers; the closed forms run without them. |

CHEASE is the most complete code-coupling example in the repository. The `prepare_*` / `run_*` / `collect_*` triple is the pattern every code wrapper in `vaft.code` follows:

<!-- docs-snippet: skip needs-external-code (runs an external code or pipeline stage) -->
```python
from vaft.data import read_geqdsk
from vaft.data.resources import data_path
from vaft.code.chease import CHEASEConfig, prepare_chease_inputs, find_chease_executable

initial = read_geqdsk(data_path("efit/g039915.00319"))
ods = initial.to_omas()

config = CHEASEConfig(workdir=workdir)
inputs = prepare_chease_inputs(initial, config)   # writes EXPEQ + chease_namelist

executable = find_chease_executable(config)       # None if CHEASE is not installed
```

TES shows the same idea starting from a database shot rather than a file:

<!-- docs-snippet: skip needs-database (talks to a VEST database source) -->
```python
import vaft
from vaft.code import tes

ods = vaft.database.load(39915)

cfg = tes.TESConfig(
    executable=RTES,
    workdir=WORKDIR,
    shot=39915,
    time=0.325,
    bt0=0.15,     # fix the toroidal field; omit to read it from the tf IDS
    eddy=True,    # treat pf_passive as eddy coils
)
inputs = tes.prepare_tes_inputs(ods, cfg)
```

Both binaries are optional: the notebooks degrade to input generation when the executable is absent. See [Equilibrium]({{ site.baseurl }}/guide/Equilibrium/) and [Stability]({{ site.baseurl }}/guide/Stability/).

## Profiles and transport

| Notebook | Purpose |
| --- | --- |
| [`profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb) | Map Thomson scattering onto equilibrium flux surfaces to fit core `Te` and `ne` profiles. |
| [`kinetic_efit_end_to_end.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/kinetic_efit_end_to_end.ipynb) | Build electron and ion profiles from the paired shot 48224 repository inputs at 300 ms. |
| [`confinement_time_scaling.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/confinement_time_scaling.ipynb) | Single-shot workflow test, then a dataset-wide confinement-time scaling and regression study. |
| [`single_machine_confinement_scaling_and_dimensional_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/single_machine_confinement_scaling_and_dimensional_analysis.ipynb) | What a single machine can identify: engineering-fit diagnostics, exact Buckingham-Pi groups, the Connor–Kadomtsev constraint from its assumption, and the engineering/dimensionless equivalence test. |
| [`vest_ordering_and_model_applicability.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/vest_ordering_and_model_applicability.ipynb) | Which asymptotic orderings, and so which reduced models, the VEST Tier A population supports: ordering margins, the 15 ordering contracts of `vaft.validation.orderings.CONTRACTS`, radial and temporal applicability, and representative states for downstream studies. |
| [`tokamak_power_balance.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/tokamak_power_balance.ipynb) | Ohmic input against radiated and conducted losses, with an Aurora-based impurity treatment. |
| [`equilibrium_kinetic_consistency_and_inference.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/equilibrium_kinetic_consistency_and_inference.ipynb) | Matched kinetic states for VEST 39915 (316 ms) and 40326 (322 ms) from archived, hash-pinned cases: pressure-partition T_i on the magnetic equilibrium, and electron-kinetic EFITs that are rejected (negative edge pressure) and admissible respectively, with the equal C/O composition assumption and the circular-T_i refusal made explicit. Also listed under equilibrium. |

The profile notebook is the largest runnable example that stays inside pure VAFT:

<!-- docs-snippet: skip needs-database (talks to a VEST database source) -->
```python
import vaft

ods = vaft.database.load(40330, source="public")

vaft.omas.plot_thomson_scattering_geometry_poloidal(ods)
vaft.omas.plot_thomson_scattering_time_electron_temperature(ods)
vaft.omas.plot_electron_temperature_profile(ods)
```

See [Profiles]({{ site.baseurl }}/guide/Profiles/) and [Formula]({{ site.baseurl }}/guide/Formula/).

## Analysis, V&V, and publication

| Notebook | Purpose |
| --- | --- |
| [`plotting_sample_using_vaft_plot_module.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/plotting_sample_using_vaft_plot_module.ipynb) | The plot module tour: naming conventions, ODS vs ODC input, and time-convention shifts. |
| [`publication_figures.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/publication_figures.ipynb) | Reproduce publication-quality composite figures at print DPI. |
| [`verification_and_validation.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/verification_and_validation.ipynb) | Tier A Atlas V&V, offline from a dated snapshot: Thomson against EFIT pressure (channel sums, TS-covered and full-plasma volume ratios), E1/E2/E3 virial identity residuals, volume vs pair-13 beta_p and l_i, and EFIT constraint quality by cohort, on the population contract of `vaft.validation.kinetic_population`. `VAFT_ATLAS_DIR` selects a newer Atlas. |
| [`pipeline_improvement_public_vs_main.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/pipeline_improvement_public_vs_main.ipynb) | The archived legacy pipeline (`public`) against the current one (`main`), scored with the same kernels on slices paired by time: magnetics against the vacuum model, measured against reconstructed, volume integral against virial, Thomson against EFIT pressure, and the DCON `W_t` / RDCON `Δ′` populations, with paired statistics and a scorecard. Offline from the snapshot in `notebooks/data/pipeline_improvement_public_vs_main`. |
| [`multiple_tokamak_comparison.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/multiple_tokamak_comparison.ipynb) | Licence-verified public equilibria of seven devices (`vaft.data.public.load_public_equilibrium`) plus FUSE.jl JET and MAST-U samples labelled licence-unverified, compared as geometry, global descriptors, COCOS conventions and profiles. Needs network. |
| [`multi_machine_confinement_database.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/multi_machine_confinement_database.ipynb) | Published multi-machine databases in common VAFT semantics: ITPA DB5.2.3 confinement and VEST in one confinement table, TCV and ITPA TC-26 L-H transitions in one event table, ITPA PR08 profiles mapped to ODS and overlaid on VEST, with IMAS mapping coverage and source definitions. Needs network; TC-26 from a local copy. |
| [`multi_machine_operation_space_database.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/multi_machine_operation_space_database.ipynb) | Public equilibria from nine machines (seven licence-verified; the FUSE.jl JET and MAST-U samples are shown but never exported) on every registered operational-space projection the equilibrium alone supplies: one COCOS-11 state table, projections found from the registry, registered boundaries with their basis and calibration machines, ST and conventional populations kept apart; the VEST Tier A atlas joins through `vaft.omas.atlas_state_table` when `$VAFT_ATLAS_DIR` is set. Needs network. |

Canonical plots are named `vaft.omas.plot_{subject}_{view}[_{quantity}]` — the subject is the physical
thing, not the IDS that stores it, so the plasma current is `plot_plasma_current_time`. Any adapter accepts a
single ODS, an ODC, or a list of ODS objects, which is what makes shot overlays trivial:

```python
import vaft
from omas import ODC

ods = vaft.omas.sample_ods()

odc = ODC()
for key, shot in enumerate(vaft.data.available_samples()):
    odc[key] = vaft.omas.load(vaft.data.sample(shot))

vaft.omas.plot_plasma_current_time(ods)
vaft.omas.plot_plasma_current_time(odc)   # overlays every shot in the collection

# Re-zero the time axis on breakdown, then replot
vaft.omas.change_time_convention(ods, convention="breakdown")
vaft.omas.plot_plasma_current_time(ods)
```

![Magnetics example]({{ site.baseurl }}/assets/images/magnetics/plasma_current.png)

Composite figures are single calls — here the vacuum flux map drawn over the machine geometry:

```python
import vaft

ods = vaft.omas.sample_ods()
vaft.omas.plot_equilibrium_field_psi_vacuum(ods, overlay=("coils", "wall"))
```

`vaft.omas.available_plots()` prints the full catalogue, and `available_plots(ods)` narrows it to what one
input can actually draw.

## Operations and monitoring

| Notebook | Purpose |
| --- | --- |
| [`vest_daily_monitoring.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/vest_daily_monitoring.ipynb) | Day-to-day shot health check: load the day's shots into an ODC and compare key signals. |
| [`shot_characteristics_classification.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/shot_characteristics_classification.ipynb) | *(design shell)* Planned representative-signal extraction, shot classification, and summary sheets. |
| [`automated_pipeline_overview.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/automated_pipeline_overview.ipynb) | Deterministic stage and product summary for routine, corrective, and history-table Snakemake paths. |

These pair with the automated Snakemake stages described in [Pipelines]({{ site.baseurl }}/guide/Pipelines/).

## Notebook maturity and remaining legacy APIs

The nine documentation-allowlisted notebooks are repaired on the companion branch. Some other runnable notebooks retained from the `develop` baseline still demonstrate older discovery or file-loading APIs; the working forms below are the migration path.

**1. `vaft.database.exist_ts_file()` does not exist.** It is called by `tokamak_power_balance.ipynb` to discover processed shots. There is no replacement helper in the package; supply the shot list directly, as `profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb` now does:

```python
import pandas as pd

core_profile_shots = [40330]
df = pd.DataFrame({"Shot Number": core_profile_shots, "Status": ["core_profile"]})
```

**2. The packaged data moved.** Sample files are no longer flat under `vaft/data/`, and the interim
`vaft/data/omas/` layout is gone too: each registered shot now lives in `vaft/data/samples/{shot}/` behind
`vaft.data.sample()`. Notebooks that still build a path like
`os.path.join(os.path.dirname(vaft.__file__), "data", "39915.json")` will fail. Use the sample helpers or the
registry instead:

```python
import vaft

ods = vaft.omas.sample_ods()          # preferred
sample_path = vaft.data.sample(39915) # or resolve the artifact explicitly
```

## Recommended order

A newcomer should work through the runnable notebooks in this order:

1. [`database_initialization_and_load.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/database_initialization_and_load.ipynb) — install, connect, load your first shot.
2. [`read_and_convert_data_structure.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/read_and_convert_data_structure.ipynb) — learn the ODS hierarchy before you plot anything.
3. [`plotting_sample_using_vaft_plot_module.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/plotting_sample_using_vaft_plot_module.ipynb) — the plot naming convention pays for itself immediately.
4. [`vest_experimental_data_list.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/vest_experimental_data_list.ipynb) — find out which diagnostics are actually mapped.
5. [`profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/profile_fitting_using_equilibrium_and_kinetic_diagnostics.ipynb) — the first real physics workflow.
6. [`equilibrium_refinement_using_chease.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/equilibrium_refinement_using_chease.ipynb) — how VAFT wraps an external code.
7. [`confinement_time_scaling.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/confinement_time_scaling.ipynb) — scale up from one shot to the whole dataset.

Then branch by interest: [`imas_omas_data_conversion.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/imas_omas_data_conversion.ipynb) for interoperability, [`soft_x_ray_signal_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/soft_x_ray_signal_analysis.ipynb) and [`fluctuation_diagnostics_analysis.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/fluctuation_diagnostics_analysis.ipynb) for diagnostics, [`forward_equilibrium_using_TES.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/forward_equilibrium_using_TES.ipynb) for forward modeling, and [`publication_figures.ipynb`](https://github.com/VEST-Tokamak/vaft/blob/{{ site.data.notebook_outputs.source_commit }}/notebooks/publication_figures.ipynb) when it is time to write the paper.

If you have not installed VAFT yet, start at [Installation]({{ site.baseurl }}/guide/Installation/) and the [Quick start guide]({{ site.baseurl }}/guide/Quick_start_guide/). The complete function list is in the [API reference]({{ site.baseurl }}/guide/API_reference/).

## Scientific ML

- `scientific_ml_lifecycle.ipynb`: Offline CPU training, grouped evaluation, computational graphs and experiment identity. See the [research ML guide]({{ site.baseurl }}/reference/process/ml/research/) for structured sources and GPU qualification.
