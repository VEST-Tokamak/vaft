# VEST EFIT spatial resolution qualification (#2596)

The cohort is frozen before reading reduced-grid outcomes.

| Shot | Atlas selection | Atlas eligible times (ms) | Native downstream times (ms) |
| --- | --- | --- | --- |
| 39916 | Nominal case with seven overlapping confinement and transport states | 316–322 | 318, 321 |
| 42929 | High-current elongated state at 330 ms | 330–333 | 330, 332 |
| 42962 | Highest thermal confinement time in the matched cohort at 333 ms | 333–335 | 333, 335 |

Use the campaign eddy, diagnostics and Thomson inputs. The atlas of record
provides the labels and the transport policy. Native reconstruction requests
use the existing automatic plasma window with 1 ms sampling and the routine
scientific configuration. The two-slice smoke explicitly requests the
representative times. Compare production-like runtimes on the full run.

## Run records

The initial 3DST run uses `~/scratch/issue-2596`, with isolated input and output
trees. The three EFUND tasks are array 934796. The three 39916 EFIT smoke
tasks are array 934797, with an `afterok` dependency on EFUND. Each initial
task has one CPU. Pilot requests are 2 GiB for EFUND and 3 GiB for EFIT.
The first table array rejected `fcname` in the current namelist with EFUND
revision `e096f42`, so its smoke and submission dependents were cancelled.
The replacement arrays are 935380 (tables) and 935381 (smoke), and the
replacement submission job is 935382. The retry uses the vestserver
bundle labelled `3b5dae5`. Both bundled native binaries matched its
`SHA256SUMS` file before submission. All three replacement EFUND tasks
completed. The first smoke pass reconstructed both slices per grid, and
then hit the OMAS HDF5 loader's interpretation of a numeric dictionary
key as an array index. The loader now walks raw keys. The smoke and
submission jobs after this fix are 935387 and 935388. The smoke retry
requests 1 GiB per task based on the previous runs' cgroup peaks and room
for the remaining validation stage.

The submission job depends on the smoke array. It sizes the three 39916
full-discharge tasks from their matching smoke tasks and adjusts the remaining
six tasks from the completed full-discharge measurements. The controller stores
its input counts, per-task measured peaks and Slurm IDs in
`full-submission.json`. The first full wave adds a per-slice reserve derived
from the smoke HDF5 dataset sizes for memory retained during collection and
validation. The 25% margin is applied after this extrapolation. The full-grid
comparison, diagnostic profile staging and CHEASE arrays follow the full
cohort. Separate DCON, RDCON, GPEC, NEO and TGLF groups then get one pilot
each. Their remaining jobs use the measured requests from the successful
pilots. The individual job IDs and any blocked pilot group are recorded in
`physics-submission.json`.

The recorded base was `fce00edee4fa27e31e6d1d9b57bc58a8e2fbc4b4`, with
the issue workflow overlaid and the HDF5 loader changed after the first
smoke pass. This history does not establish the exact source tree executed
by each job.

`resolution_3dst.sh` accepts a stage (`tables`, `smoke`, or `full`), a task
list and the study root. Each row gives the grid tag, shot (or `-` for
EFUND), absolute output directory, R min/max, Z min/max, and optionally the
table directory for reconstruction. Array indices start at zero. The worker
runs one scientific task and sets the BLAS/OpenMP thread count from Slurm.
It records a whole-job cgroup peak when available and GNU time statistics.
Request memory explicitly even for short one-CPU jobs.

```bash
sacct -j 934796,934797 -P --format=JobID,State,Elapsed,ReqMem,AllocTRES,MaxRSS,ExitCode
```

Use the measured large-input peak per solver and input-size group for full
arrays. Request 125% of that peak rounded up to the next 256 MiB. Keep RDCON
mesh/mode groups and DCON `match` harmonic bands in separate arrays. For a
retry write a new output directory and record the earlier array element,
failure reason, adjusted request and new Job ID. Keep staging directories
short because EFIT truncates `TABLE_DIR` at 100 characters.

## Output checks

- The case report retains requested milliseconds even if EFIT produces no
  output. It stores solver configuration, parsed grid sizes, per-slice status,
  table identity and input digest. The compressed OMAS HDF5 file includes
  non-grid data and is reopened before its byte count is recorded.
- The two nested 129×129 storage controls retain native 1D, global and
  boundary values. The GEQDSK contract couples the number of 1D samples to
  NR. The case report records the observed counts, and `resolution_compare.py`
  compares profiles on common normalized flux. It reports requested
  denominators, transitions, common-grid GS residuals and paired a-file
  differences. With the staged diagnostics it also applies the atlas
  3 ms confinement derivative to common and case-specific usable times.
- `resolution_downstream.py` supplies per-case staging, CHEASE refinement,
  stability atlas variants, GPEC and native NEO/TGLF entry points. Run each
  solver separately. Use mode 1 and 2 for RDCON and the atlas 256/512 mesh
  pair. For DCON, use the same n-range, edge treatment and variants across
  compared cases, retaining the high-n ballooning checks. Native transport
  uses the atlas SAT3/EM-BPER setup and Ti/Te = 1. Choose fixed refitted
  reference profiles or case-refitted profiles explicitly.
- `resolution_domains.py` reports geometry for both PF eras and ranks the 81
  independent box combinations using the limiter clearance and reference axis
  and separatrix positions. Its limiter mask is a geometric sensitivity
  measure. Confirmation requires matching EFUND and native reconstruction,
  vacuum response and downstream comparisons.

## Qualification record

**Proposed preregistration.** Before evaluating reduced-grid outcomes,
record each metric's units, accepted absolute or relative change, source
uncertainty or measured reference solver error, and the margin for
classifying a transition as near-marginal. Mark
unavailable bounds and missing solver inputs as unassessed. Preserve the
reference cohort in each denominator. A grid or box recommendation requires
the paired validation and downstream evidence as well as the measured cost.
This study hands its configuration to #468 for the separate cadence study.

The record documents the vacuum tolerance, native coverage and LCFS gate,
DCON sign rule and RDCON heuristic. It does not establish that all metric
thresholds and near-marginal bounds were fixed before evaluation.

## Results on 2026-12-05

Retain **129×129** for the #468 cadence study. Both coarser grids lost
otherwise usable reference slices, and both changed the robust DCON n=1
full-edge verdict for shot 42929 at 332 ms from unstable to stable.
Use the routine box as the cadence control and add **b02**, with
(R=[0.05,1.20]) m and (Z=[-1.30,1.30]) m, as the reduced-domain test
arm. b02 passed the native full-discharge gate and preserved all robust
DCON signs in the subsequent physics comparison on this cohort.
Its transport differences need an independent numerical-error bound
before a physics-equivalence claim.

### Spatial resolution

| Native grid | Requested / usable slices | EFIT and collection wall time (s) | Full gzip HDF5 (MB) | Baseline sampled to this grid (MB) |
| --- | ---: | ---: | ---: | ---: |
| 129×129 | 63 / 31 | 52.17 | 31.611 | 31.611 |
| 65×129 | 63 / 30 | 25.76 | 28.540 | 29.674 |
| 65×65 | 63 / 27 | 15.46 | 24.866 | 28.691 |

Runtime is the sum of the three independently timed EFIT adapter calls,
including output collection. HDF5 sizes are file sizes in decimal MB and
include the solver metadata and other non-grid data. The 129×129 storage
controls keep its native 129-point profiles. The two native grids with
NR=65 emit 65-point profiles, so native sensitivity includes the coupling.

| Check | 65×129 vs 129×129 | 65×65 vs 129×129 | b02 vs routine 129×129 |
| --- | --- | --- | --- |
| Usable reference slices lost | 39916 at 329 ms | 39916 at 328 and 329 ms, 42929 at 336 ms, 42962 at 329 ms | 0 of 31 |
| Worst paired LCFS RMS displacement | 1.084 mm | 1.863 mm | 0.598 mm |
| CHEASE axis displacement, max over six slices | 0.557 mm | 0.757 mm | 0.134 mm |
| DCON n=1,2, two edge treatments, mpsi 256/512 | 1 robust sign flip in 24 verdict pairs | 1 robust sign flip in 24 verdict pairs | 24 of 24 robust signs preserved |
| RDCON mpsi 256/512, same-sign and 20% heuristic | 27 consistently paired surfaces, 0 sign flips | 29 consistently paired surfaces, 1 sign flip | 26 consistently paired surfaces, 0 sign flips |
| GPEC n=1 | 6 of 6 run pairs complete, median phase difference 1.13° | 6 of 6, 5.46° | 6 of 6, 0.92° |
| NEO and TGLF | 36 of 36 paired surfaces solved for each solver and kinetic arm | 36 of 36 in each arm | 36 of 36 in each arm |
| Confinement time on finite common pairs, median / max relative change | 0.19% / 1.90%, 28 pairs | 0.75% / 4.56%, 26 pairs | 0.08% / 1.74%, 28 pairs |
| Maximum 10 m field-line end-point displacement on six representative pairs | 16.90 mm | 21.24 mm | 2.20 mm |

Relative changes in this report use (|b-a|/max(|a|,|b|)).
The per-shot reconstruction reports include magnetic diagnostic and
validation verdicts, GS residuals and reasons for non-usable slices.
The paired comparison includes thermal energy, volume, power balance,
R/Z contours, q and rational surfaces. The operation report also includes
near-axis q, local flux mapping, field and toroidal current magnitude,
magnetic shear, X-points, flux-surface integrals and PEST coordinates.
The field-line comparison uses the same convention branch for both
arms. The adapter left the absolute poloidal-field orientation unresolved.

### Computational domain

The 81 configurations combine three values for each of the four edges.
Of these, 24 had less area than the 3.450 m² routine box and passed the
geometric constraints at 129×129. The first five by area were tested.

In `resolution_domain_verify.py`, `check_box` requires no lost usable
reference slices and at least one usable pair. The total LCFS RMS count
must equal the usable pair count, and the worst RMS displacement must be
strictly below 1 mm. `resolution_physics_compare.py` records separate DCON
verdicts for the reference and candidate. Within each arm, `dcon_sign_class`
requires finite `W_t_min` values with matching nonzero signs at mpsi 256
and 512 for a robust verdict, with no magnitude margin. Preservation requires
the same robust sign in both arms. The workflow applies no automatic
cross-arm DCON gate.

| Box | R (m) | Z (m) | Area (m²) | Disposition |
| --- | --- | --- | ---: | --- |
| b00 | 0.03–1.15 | −1.30–1.30 | 2.912 | Lost 42962 at 330 ms |
| b01 | 0.01–1.15 | −1.30–1.30 | 2.964 | Kept 31 slices and passed the 1 mm LCFS gate. Robust n=1 full-edge DCON flip on 42929 at 332 ms |
| b02 | 0.05–1.20 | −1.30–1.30 | 2.990 | Kept 31 slices, passed the 1 mm LCFS gate and preserved all robust DCON signs |
| b03 | 0.03–1.15 | −1.40–1.30 | 3.024 | Lost four usable 39916 slices. Stopped at that gate |
| b04 | 0.03–1.15 | −1.30–1.40 | 3.024 | Lost seven usable 42962 slices. Stopped at that gate |

b02 reduces the box area by 13.3%. The study reported exact agreement with
the routine box for all four fixed-location EFUND PF/passive-to-loop/probe
vacuum response vectors. For each vector, `resolution_vacuum.py` checks
`max(abs(candidate - reference)) <= 2e-9 * max(abs(reference))`.
Passing this tolerance check alone proves neither exact equality nor box
validity. The checked-in record lacks per-vector `max_abs_error` values,
so exact equality cannot be independently verified from that record.

The paired physics runs completed for all six slices. The local ballooning sign
agreed at both resolutions on five of six cases. For 39916 at 318 ms,
the routine sign disagreed between 256 and 512, while b02 was non-negative
at both meshes. The GPEC response phase median was 0.92° over 206 matched
harmonics, with outliers up to 176.5°. RDCON's consistent surface set
changed even though the signs of all 26 shared consistent surfaces agreed.

For fixed kinetic inputs, b02's median TGLF electron and ion heat-flux
changes were 3.64% and 11.02%. With refits they were 3.63% and 13.20%.
The median change in NEO SI bootstrap current density was 0.68% with
fixed profiles and 0.70% with refits. Large relative TGLF changes included
weak-flux cells crossing zero. The comparison records the signed values
and physical flux differences separately. Electron density, temperature
and pressure fits were paired at all six slices. No independent
tolerance for transport equivalence or fit-parameter uncertainty was
established by this run. Static geometry was inventoried in both the
1906 and 2507 eras. All reconstructed states in this qualification use 1906.

### Slurm and artifacts

- Validated EFUND array 935380 and EFIT smoke array 935387. The smoke
  cgroup peaks were 378–412 MiB. Array 935393 used 768 MiB per task for
  the first full discharge. Arrays 935399 and 935400 used 512 MiB per
  coarse-grid task and 768 MiB per 129×129 task for the remaining two
  discharges. All nine full-discharge tasks completed.
- The downstream pilot measurements drove the per-solver requests.
  Examples are 512 MiB for TGLF, 1,024 MiB for NEO and 5,888 MiB for
  RDCON n=2. The three principal final comparison jobs were 935420
  (full reconstruction), 935848 (grid physics and ballooning) and
  935871 (b02 physics). The equilibrium-operation comparison was 935859.
- The run directory on 3DST is `~/scratch/issue-2596`. Its comparison
  files are `full-comparison.json`, `physics-comparison.json` and
  `operation-comparison.json`. Domain evidence is under
  `box/b00` through `box/b04`, including `box/b02/verification.json`,
  `box/b02/vacuum.json`, `box/b02/comparison.json` and
  `box/b02/physics-comparison.json`. The `*.peak-bytes`,
  `*.time` and `*submission.json` records give job-level provenance.
