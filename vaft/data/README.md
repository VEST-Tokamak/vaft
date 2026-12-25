# vaft/data data catalog

`vaft/data` contains runtime resources, a compact paired reference sample, and
repository-only full-shot examples and regeneration inputs. The PyPI
distribution includes runtime resources, all sample manifests, and both
compact representations of shot 39915. Clone the repository to access the
full native IMAS examples for shots 41524, 41672 and 42962, archived EFIT and
kinetic-EFIT data, and legacy diagnostic and digitizer samples.

## Layout

| Directory | Files | Purpose |
| --- | --- | --- |
| `geometry/` | `Coil_info.mat`, `VEST_DiscretizedCoilGeometry_Full_ver_1906.mat`, `VEST_DiscretizedCoilGeometry_Full_ver_2507.mat`, `VEST_em_coupling_pf_versions.npz`, `VEST_passive_wall_2409.npz`, `VEST_static_geometry.json.gz`, `line_of_sight_endpoints.csv` | VEST PF, electromagnetic-coupling, wall/passive, and soft X-ray geometry metadata (the equilibrium magnetic sensors are in the `vest.yaml` registry) |
| `efit/` | `g039020.031180`, `g039915.00317`, `g039915.00319`, `g040330.00320`, `g040330.00321`, `g040330.00323`, `a039915.00319`, EFIT table files | GEQDSK/AEQDSK samples and EFIT reference tables |
| `samples/39915/` | `manifest.yaml`, `omas.json.gz`, `imas.nc` | One compact logical reference dataset in paired OMAS and native IMAS representations; `omas.json.gz` and `imas.nc` are Release assets (#2331); the wheel ships `manifest.yaml` and the `wheel_samples/39915` projection of `omas.json.gz` (written here by `setup.py`'s build hook), the sdist ships `manifest.yaml` and the projection under `wheel_samples/`; `imas.nc` ships in neither |
| `samples/39915/source/` | frozen raw input, configuration, stage manifests, canonical ODS | Repository-only regeneration inputs through the EFIT stage |
| `samples/41524/` | `manifest.yaml`, `imas.nc` | Complete repository-only native IMAS example composed from the current pipeline through EFIT |
| `samples/41524/source/` | frozen SQL raw input, configuration, stage manifests, canonical ODS | Repository-only regeneration inputs for the 41524 pipeline run through EFIT |
| `samples/41672/` | `manifest.yaml`, `imas.nc` | Complete repository-only native IMAS example composed from the current pipeline through EFIT |
| `samples/41672/source/` | frozen SQL raw input, configuration, stage manifests, canonical ODS | Repository-only regeneration inputs for the 41672 pipeline run through EFIT |
| `samples/42962/` | `manifest.yaml`, `omas.json.gz`, `imas.nc` | Complete repository-only example from a fresh pipeline run through the `vest_standard` EFIT (2026-10-21; then named `statistical_891`, the name its products record), the second offline shot of VEST-Tokamak/vfit#119's R1 set; the manifest carries each slice's equilibrium-quality cohort label |
| `samples/42962/source/` | frozen raw input, effective configuration, stage manifests, canonical ODS | Repository-only regeneration inputs; `compose_until_efit_sample.py` builds the canonical ODS from the static, diagnostics, eddy and EFIT products |
| `samples/48224/` | `manifest.yaml`, `omas.json.gz`, `efit_magnetic_server/`, `equilibria/` | Repository-only kinetic slice (300 ms): the `kineticEfit/` ODS gzipped byte for byte; the server's magnetic EFIT k/g/m/a files; compact magnetic-only and kinetic EFIT equilibria with their constraints (`vaft.omas.sample_equilibria(48224)`) |
| `samples/vest_tier_a/` | `manifest.json`, `v1/`, `confinement/`, `equilibrium_quality/`, `stability/`, `snapshot_manifest.json`, `README.md` | Repository-only **population collection**: the frozen Tier A operational-space Atlas, 150 EFIT states of 32 shots (39906-43002) with Thomson profiles, the confinement table and the stability atlas v2 (see below) |
| `samples/vest_operational_history/` | `manifest.json`, `omas_history_new.xlsx` | Repository-only **population collection**: the archived per-shot operational history, shots 38000-45767 (see below) |
| `kineticEfit/` | `g048224.00300`, `g048224.00300.kinetic_efit`, `g048224.00300.chease`, `NeTe_48224.mat`, `IDS_48224.mat`, `ods_48224_300ms.json` | Paired kinetic-EFIT sample for shot 48224 @ 300 ms (equilibrium + Thomson + ion Doppler) and the stored kinetic-profile ODS |
| `legacy/` | Kept: `sql_table.txt`, `diagnostic-trigger-settings.yaml`, `langmuir_probe_positions.csv`, `sxr_te_ratio_be_al.csv`. To retire: `41514.h5`. To migrate: `46051_NeTe.mat`, `CES_47514.mat`, `IDS_47518.mat`, `NeTe_Shot39915_v9_rev.mat`, `digitizer_17592_45531.csv`, `digitizer_22577_45531.csv`, `47230_056789_LID_1_100.mat`, `47230_ALL_LID_1_100.mat`, `shot_44740.json.gz`, `shot_45531.json.gz`, `langmuir_probes_42699.json.gz`, `39915_*_ms.png` (66), `39915_bmp.txt` | Runtime text resources (`sql_table.txt`, trigger table, probe positions, SXR Te calibration) and, until #2598's migration, raw and processed diagnostic payloads; every file is classified in `docs/architecture/data_assets/legacy_registry.json` |
| `gpec/` | `*.in`, `vest_*.dat` | VEST GPEC-suite namelist templates and canonical 3D coil geometry |

## Access

Discover samples through the representation-neutral registry and pass the
returned path to the adapter being tested:

```python
import vaft

omas_artifact = vaft.data.sample(39915, representation="omas")
imas_artifact = vaft.data.sample(39915, representation="imas")
ods = vaft.omas.load(omas_artifact)
with vaft.imas.load(imas_artifact) as handle:
    equilibrium = handle.get("equilibrium")

# Storage is independent from the consuming adapter. Both calls resolve the
# same repository-only IMAS artifact and either loader can consume it.
legacy_as_omas = vaft.omas.load(vaft.data.sample(41524, "omas"))
with vaft.imas.load(vaft.data.sample(41524, "imas")) as handle:
    legacy_equilibrium = handle.get("equilibrium")
```

Repository-only samples such as `efit/g039915.00319` and
`legacy/46051_NeTe.mat` are available after cloning the repository, not after
`pip install vaft`.

### What `efit/` holds

The directory mixes four kinds of file, and generating versioned Green tables
from the canonical geometry needs them told apart:

| Kind | Files | Status |
| --- | --- | --- |
| Green table (Release asset since #2331; not in the Git tree) | `ec129129.ddd`, `ep129129.ddd`, `rv129129.ddd`, `rfcoil.ddd`, `brzgfc.dat`, `mhdout.dat` | Published once as the `efit-baseline-v1` Release and pinned by size and SHA-256 in `baseline_lock.yaml`; `vaft.code.efit.tables.green_table_dir()` resolves them into the cache on first use (`VAFT_OFFLINE=1` forbids the download). The table the routine pipeline reconstructs with. 16 F-coil groups (PF1 as eight axial segments, PF5/6/9/10 upper and lower, one rectangle each), 950 vessel segments, 11 flux loops, 64 probes, 129×129 on R 0.05–1.2 m, Z ±1.5 m. Which EFUND build produced it, and when, is not recoverable; `vaft.code.efit.efund.table_identity()` reports it as `unrecorded` and identifies it by the hash of its `mhdin.dat`. `brzgfc.dat` is not read by EFIT. |
| EFUND input | `mhdin.dat` | An NSTX-derived header with `device='VEST'`. It lists `islpfc` under `&in5`, which the current EFUND rejects (the variable belongs to `&in3`), so this file cannot be fed to the current EFUND as it stands; `vaft.code.efit.efund.write_mhdin` writes the canonical equivalent. |
| EFIT inputs that are not Green tables | `lim.dat`, `dprobe.dat`, `rfcoil.txt` | `lim.dat` is the limiter outline EFIT reads from `TABLE_DIR`; it must equal the wall outline in `VEST_static_geometry.json.gz`, whose radial faces are at R = 0.105 m and 0.761 m so that no EFIT grid column sits on either (guarded by `test/packages/code/efit/test_limiter_grid_clearance.py`). The packaged samples under `samples/` and database replicas built before the faces moved there still carry the old 0.104–0.760 m wall, because their equilibria were reconstructed against it; apply `vaft.machine_mapping.wall.wall(ods)` before handing one to a solver. `dprobe.dat` is not read by this EFIT. `rfcoil.txt` is a text rendering kept for reference. |
| Reference outputs and stubs | `a039915.00319`, `g039915.*`, `g039020.*`, `g040330.*`, `efund_run_command.sh` | Stored pipeline reconstructions used by tests and the table A/B; the shell stub is superseded by `vaft.code.efit.efund`. |

A freshly generated table carries an `efund_table_manifest.json`; see
`workflow/efit_tables/README.md` for how the bundled table compares with one.

The repository copy of the 39915 pair retains every successful EFIT time
slice. Its wheel build replaces those checkout artifacts with a separately
manifested three-slice variant generated from the same canonical ODS, keeping
the installed package small without making a repository checkout less useful.
`workflow/reference_validation/generate_paired_sample.py` generates both
forms; neither representation is maintained independently. The 39915 sample
carries `pf_passive` geometry only -- all 950 loop outlines, resistances and
resistivities, but no loop currents -- and omits `em_coupling` entirely. Both
are derivable: the coupling matrices come from
`geometry/VEST_em_coupling_pf_versions.npz` through
`vaft.machine_mapping.em_coupling`, keyed by the shot's PF geometry version.
Materializing them into the sample would store a reconstruction rather than a
measurement, so an example that needs them should call that API instead. Shots 41524 and 41672 are
regenerated from frozen current-pipeline products by
`generate_pipeline_imas_sample.py`; each retains its successful EFIT slices
and records unavailable optional channels and unsuccessful EFIT times in its
manifest. Their `em_coupling` is re-mapped at generation from the current
packaged asset (`generation.em_coupling` in the manifest) rather
than carried from the frozen product, whose matrix predates the repair below. Both native samples normalize DD-only metadata and use +Bz probe
direction metadata. The old format-grouped JSON files and unrelated IMAS
NetCDF sample are intentionally not recreated.

`geometry/VEST_em_coupling_pf_versions.npz` is a compact extraction of the
active-active, passive-active, and passive-passive matrices from the legacy
VEST coupling assets. `VEST_static_geometry.json.gz` contains only wall and
passive-loop geometry; it deliberately contains no shot waveform. The source
SHA-256 checksums for the geometry-dependent coupling assets are
`0f0d34ea98a14c32791db7bf5804bce537782993ab1cd7a9ca809b62d925eddf`
(1909) and
`71c10a410b4bb180d5366f1bb7191a1a14e9277142af2cd20246af181f5b6830`
(2507). The 1909 matrix is the coupling counterpart of VAFT's 1906 PF
geometry; the differing suffixes are retained from the source asset names.
The `mutual_passive_passive` block was repaired on 2026-09-06:
the legacy kernel applied the SUS316LN permeability factor 1.04 from the
first conductor only, so the SUS–tungsten cross block violated reciprocity by
1.27e-3; it now carries the SUS-side value throughout and is symmetric to
exactly zero. The asset's `provenance` key (a JSON record: generator, date,
commit, source and geometry digests, the factor, the convention) says so, and
`workflow/em_coupling/regenerate_passive_coupling.py --verify` checks it.
`VEST_passive_wall_2409.npz` holds the fifteen SUS316LN conductors (20 x 6 mm
at Z = -1.164 m, named `W12`) that the passive wall gained at shot 43017, and
their coupling rows against the 950 base loops, each other and both PF
geometries. Only their geometry comes from VFIT
(`VEST_WallLimiterGeometry_ver_2409`); every coupling entry is computed with
the filament Green function, self-term and passive-active routine that
reproduce the 950-loop asset above to 1e-13, and VFIT's own matrices are
compared (agreement 0.05-0.9 %), not copied.
`workflow/em_coupling/import_wall_2409.py --verify` rebuilds and checks it;
`pf_passive(ods, shot=...)` and `em_coupling(ods, shot=...)` append the
additions from 43017 on.
The equilibrium magnetic sensors (probe and flux-loop positions, DAQ fields,
calibration, labels) are no longer files here. They are one
registry in `vaft/machine_mapping/vest.yaml`
(`diagnostics.equilibrium_magnetics.sensors`), and the three YAMLs it replaced
-- `MD.yaml`, `VEST_MagneticsGeometry_Full_ver_2302.yaml` (whose content
declares `ver_2409.mat` despite its filename) and `table.yaml` -- are kept
byte-identical as frozen, non-runtime fixtures in `test/data/legacy_magnetics/`.
Which raw field feeds a position is per shot, from
`equilibrium_magnetics.processing.wiring` (shots up to 39437 swap fields 170
and 225 at Z = +0.06 / -0.42). EFUND table manifests made before the
registry replaced those files still name those files by sha256: that is their historical identity and
is not rewritten.

`gpec/vest_UP.dat`, `gpec/vest_MID.dat`, and `gpec/vest_LOW.dat` are the
canonical VEST non-axisymmetric 3D coil geometries in GPEC coil format. Each
file's header is four fields `ncoil nsec npts nw` (coils per set, sections,
points per coil, winding-turn multiplier), followed by `ncoil * npts` rows of
Cartesian `x y z` coordinates in metres. Each coil is a *single* closed
geometric filament; the physical winding count is carried by `nw = 20`, so
the magnetic effect is 20 x the per-turn current. All three sets have 6
sectors at 60-degree toroidal spacing: `UP` and `LOW` are the upper
(z = +0.62 to +1.12 m) and lower (z = -1.12 to -0.62 m) saddle arrays
(420 points per filament), and `MID` is the mid-plane 12-inch circular coil
array (loop radius = 0.15 m at machine R = 0.80 m, 100 points per filament),
taken from the shot-48226 @ 300 ms ideal-GPEC reference run
(`VEST_3Dcoil_12inch20turn_200A_48226_300ms` bundle, where it was named
`vest_12inch_20turn.dat`). The `UP`/`LOW` headers previously carried an
erroneous `nw = 100.00` (their bodies were already identical to the corrected
files); the geometry and the 20-turn interpretation were reviewed with 3D
coil developer Gwang-geun Seo. `vaft.machine_mapping.coils_non_axisymmetric_geometry` is the
canonical loader; the metadata (identifiers, sector angles, provenance) lives
in its `VEST_3D_COIL_SETS` constant.

`kineticEfit/ods_48224_300ms.json` is the canonical kinetic-profile ODS sample: the
result of running the kinetic chain once on shot 48224 at 300 ms with polynomial
`T_e`/`n_e`/`T_i`/`V_tor` fits. It carries the g-file equilibrium, the mapped
`thomson_scattering` and `charge_exchange` channels, and the generated
`core_profiles.profiles_1d.0`, so notebooks, examples, and tests can use
representative profiles offline without the `.mat` inputs
(`notebooks/kinetic_efit_end_to_end.ipynb` loads it and only rebuilds when it is
absent).

The committed file was produced by an earlier version of the recipe that read
the g-file through `omfit_classes`, which VAFT no longer depends on. The native recipe below is deterministic and produces the same
`core_profiles` content, but **not** the same file: OMFIT supplied its
flux-surface solve's derived equilibrium quantities
(`profiles_1d.gm1`..`gm9`, `dvolume_dpsi`, `b_field_average`, `area`,
`elongation`, `global_quantities.beta_pol`/`li_3`, the X-point locations, and
~550 other leaves). The native `to_omas` writes `psi` in Wb as the IMAS DD
requires; `from_omas` tells legacy Wb/rad artifacts apart
from DD-conformant ones via the `dphi/dpsi` vs `q` slope, so both this OMFIT
sample and older native ODS files read back correctly. The packaged shot
samples under `samples/` and `wheel_samples/` are regenerated through
`vaft.omas.equilibrium_psi_to_weber`: 39915 now stores psi in
Wb and declares COCOS 11 on `equilibrium.code.parameters.cocos`, which every
reader (`ods_psi_to_wb_per_radian_factor`, `as_equilibrium`) honours before
probing the data. 41524 and 41672 (repository-only `imas.nc`) still hold the
legacy Wb/rad and declare COCOS 1, and this frozen ODS (psi in Wb) declares
COCOS 11, the same field. 42962's EFIT stage already wrote psi in Wb, so it
declares COCOS 11 without a conversion. Each manifest records the evidence for its index;
for 41524, 41672 and 42962 `generate_pipeline_imas_sample.py` reads it from
`generation.canonical_equilibrium_cocos`. The committed sample is
kept as a frozen artifact rather than regenerated -- do not overwrite it
casually. Keep `user`
pinned if you do regenerate (`dataset_description` otherwise stamps `$USER`,
turning a regeneration into a spurious 2 MB diff). The recipe:

```python
from omas import save_omas_json

from vaft.code.efit import build_kinetic_core_profiles
from vaft.data import read_geqdsk
from vaft.data.resources import data_path
from vaft.machine_mapping.charge_exchange import charge_exchange
from vaft.machine_mapping.dataset_description import dataset_description
from vaft.machine_mapping.thomson_scattering import thomson_scattering

root = data_path("kineticEfit")
geq = read_geqdsk(root / "g048224.00300")
ods = geq.to_omas()
ods["equilibrium.ids_properties.homogeneous_time"] = 1
dataset_description(
    ods, source=48224,
    options={"source_type": "shot",
             "user": "vaft",  # fixed, so regeneration does not stamp $USER
             "description": "VAFT canonical kinetic-profile sample (shot 48224 @ 300 ms)"},
)
thomson_scattering(ods, 48224, str(root / "NeTe_48224.mat"))
charge_exchange(ods, shotnumber=48224, options="ids", mat_file=str(root / "IDS_48224.mat"))
ods = build_kinetic_core_profiles(
    ods, geq, 300.0,
    te_mode="polynomial", ne_mode="polynomial",
    ti_mode="polynomial", vtor_mode="polynomial",
)
save_omas_json(ods, str(root / "ods_48224_300ms.json"))
```

`legacy/47230_056789_LID_1_100.mat` and `legacy/47230_ALL_LID_1_100.mat` are
downsampled (1/100) postprocessed line-integrated-density samples for shot
47230, used by `vaft.machine_mapping.interferometer` (94 GHz horizontal and
282 GHz vertical systems respectively).

`legacy/langmuir_probe_positions.csv` is the VEST shot-log table of measured
mid/upper triple-Langmuir-probe radial positions (`shot`, `mid TP
position[m]`, `upper TP position[m]`); `vaft.machine_mapping.langmuir_probes`
loads it by default to populate `langmuir_probes.embedded.{0,1}.position.r`.
`legacy/langmuir_probes_42699.json.gz` is a repository-only
sample `langmuir_probes` IDS built from that pipeline against shot 42699's
real SQL-backed raw signals (both mid and upper assemblies present, plasma
pulse near t=0.35-0.46 s).

`legacy/diagnostic-trigger-settings.yaml` is the effective diagnostic trigger
table by shot, on the DAQ clock (ms), that `vaft.machine_mapping.soft_x_rays`
reads for time alignment. It is generated from the VEST ShotLog by
`python -m vaft.cli shotlog triggers --output ...`; regenerate it
rather than editing it. `shotlog/schemas/*.yaml` are the ShotLog template
schemas `vaft.machine_mapping.pulse_schedule` detects and extracts with.

`legacy/sxr_te_ratio_be_al.csv` is the VEST soft X-ray two-filter
electron-temperature calibration table (`te` [eV], `ratio` = Be/Al filtered
signal ratio), used by `vaft.process.soft_x_rays.load_te_ratio_calibration`.
It originates from the validated VEST SXR Viewer analysis tool (`ratio.csv`,
2024-11-22) documented in the 2026 VEST SXR thesis presentation; the ratio ->
Te inversion assumes the Al channel gain correction and validity threshold
applied by `sxr_electron_temperature`.

`legacy/shot_45531.json.gz` is a trimmed raw-signal archive of VEST shot 45531
(the discharge whose soft X-ray digitizer records are packaged alongside it),
holding the 117 field codes used by `notebooks/fluctuation_diagnostics_analysis.ipynb`:
the equilibrium magnetics channels, the 30 outboard fluctuation Mirnov coils
(2 MHz / 500 kHz), the plasma-current Rogowski and reference flux loop, the
diamagnetic-flux and TF signals, and the filterscope set.

Both raw archives (`shot_44740.json.gz`, `shot_45531.json.gz`) use the
self-describing timebase schema: every field records its corrected start time
`t0` and measured cadence `dt`, so loading reproduces the live-DB time axis at
any sampling rate. (The older two-rate schema labeled fields only "fast"/"slow"
and reconstructed every fast channel at 250 kHz, which stretched the 2 MHz
outboard-Mirnov timebase eightfold; `shot_44740.json.gz` was re-dumped from the
VEST SQL database to repair its 52 affected channels.) Data are verified
bit-identical to the DB waveforms at dump time; reconstructed times agree with
the DB's stored time strings to within the DB's own ~0.5 microsecond string
quantization.
## Population collections

Shot directories under `samples/` (`samples/<shot>/manifest.yaml`) are single
discharges that `vaft.data.sample()`, `sample_manifest()` and
`available_samples()` register. The named directories next to them are
**population collections**: frozen multi-shot tables shared by notebooks,
tutorials and tests. They carry a `manifest.json` (never `manifest.yaml`, so
the shot registry and the wheel's `samples/*/manifest.yaml` glob ignore them),
are **repository-only** (neither the wheel nor the sdist contains them), and
are read through `data_path`:

```python
import pandas as pd
from vaft.data import data_path

state = pd.read_csv(data_path("samples/vest_tier_a/v1/state.csv"))
atlas_n = pd.read_csv(data_path("samples/vest_tier_a/stability/atlas_n.csv.gz"))
history = pd.read_excel(data_path("samples/vest_operational_history/omas_history_new.xlsx"))
```

| Collection | Contents | Grain | Origin |
| --- | --- | --- | --- |
| `vest_tier_a/v1/` | `state.csv`, `profiles.csv`, `virial_identity.csv`, schemas | state `(shot, time_efit_s, efit_lineage)`: 133 magnetics + 17 electron-kinetic | Tier A Atlas v1 (2026-10-02), captured 2026-10-14 (`snapshot_manifest.json`) |
| `vest_tier_a/equilibrium_quality/` | #1644 cohort table, constraint points | EFIT slice | same capture |
| `vest_tier_a/confinement/` | `table.csv`, `MANIFEST.json` | magnetics state (133) | Lane D confinement table, same capture |
| `vest_tier_a/stability/` | `atlas_n.csv.gz`, `atlas_surfaces.csv.gz`, `schema.json`, `README.md` | state x n (900); state x n x solver x m (6970) | stability atlas v2 (2026-10-03) |
| `vest_operational_history/` | `omas_history_new.xlsx` | shot (2257) | legacy pipeline-3 sheet (2025-10-17), the source of Yun et al. PPCF 2025 Fig. 6 |

Each collection's `manifest.json` records the original repository path, the
SHA-256 of every file, the generator and the known limitations. Files were
moved byte-for-byte; none were regenerated. Two caveats:

- The stability tables label the lineages `magnetics-only` and
  `electron-kinetic`; `v1/` and `confinement/` use `magnetics` and
  `electron_kinetic` for the same states. Join on
  `round(time_efit_s * 1e6)` after mapping the labels.
- `confinement/vest_tier_a_confinement.csv` (outside `samples/`) is the compact
  runtime input of `vaft.data.public.load_vest_tier_a_confinement`: the same
  133 rows as `vest_tier_a/confinement/table.csv` without its 11 descriptor
  columns, rounded (rtol 5e-6), with `accepted` equal to `selected`. Both are
  kept; neither is regenerated from the other.

## Unified diagnostic fixture

`unified/vest_diagnostics/` contains a small, repository-only, offline **cross-shot composite**;
it is not a physical discharge and has no synthetic pulse number. Use
`vaft.data.unified_diagnostics_manifest()` to inspect the source shot, artifact,
time selection, processing, measurement type, and geometry compatibility for
each family, then `vaft.data.unified_diagnostics_fixture()` to load the OMAS
data. The bundled `omas.json.gz` is regenerated with
`PYTHONPATH=. python workflow/reference_validation/build_unified_diagnostics.py`
from the repository checkout; the source artifacts are not required to load it.

The fixture is excluded from PyPI distributions to respect the wheel size limit.

The machine outline uses shot 39915 (PF geometry 1906, passive wall 1512).
The kinetic subset, including its own equilibrium, is from shot 48224 (PF
geometry 2507). Its equilibrium must not be interpreted as a reconstruction of
the 39915 machine configuration. Interferometer and SXR values are chord
measurements; neither is a local radial profile. SXR values are a relative
calibrated signal proxy, not absolute brightness. Family time axes are retained
independently, so plots comparing them must not imply simultaneous acquisition.
