# #468 cadence comparison at 129×129

This comparison uses the three #2596 discharges and the two verified 1906-era
EFUND tables. The routine box is R 0.05–1.20 m, Z ±1.50 m. b02 keeps the same
radial bounds and reduces Z to ±1.30 m. Within each box the 1 ms and 0.2 ms
runs use the identical EFUND table, diagnostic and eddy products, the
serialized routine EFIT settings and a ±0.5 ms constraint-averaging window.
The fine clock starts and ends on the same 1 ms anchors. The routine current
cut is applied to each clock, and excluded vacuums are counted separately.

## Full-discharge results

| Box | Cadence | Usable / requested | EFIT + result collection (s) | Constraint build (s) | Compressed equilibrium HDF5 (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Routine | 1 ms | 31 / 63 | 50.75 | 10.22 | 31.61 |
| Routine | 0.2 ms | 150 / 309 | 254.03 | 50.07 | 151.74 |
| b02 | 1 ms | 31 / 63 | 54.18 | 10.16 | 31.72 |
| b02 | 0.2 ms | 150 / 309 | 243.64 | 49.46 | 152.36 |

The fine clock preserves every common-time usability decision in both boxes.
In each box it adds 119 usable results and 127 output failures. Each usable
slice has JFLAG=1 and the verified ICONVR=2 exit in the parsed record.
At 0.2 ms printed EFIT times can identify several requests. The comparison
uses native microsecond suffixes for artifacts and leaves solver termination
unassigned when a text-log error has no matching native m-file.

| Shot | 1 ms, either box | 0.2 ms, either box |
| --- | ---: | ---: |
| 39916 | 15 / 25 | 72 / 123 |
| 42929 | 8 / 18 | 38 / 91 |
| 42962 | 8 / 20 | 40 / 95 |

The per-shot comparison preserves shared-time LCFS distances, global
quantities, pressure and magnetic profiles, native axis q and diagnostic
residuals. Added fine points are also compared to linear interpolation
between adjacent usable 1 ms endpoints. A single phase classification from
the routine 0.2 ms constraints is used for all four cases of a shot.

## Interpretation

Within each box, all 31 paired usable common times have zero measured
difference in LCFS RMS, q95 and the native q-axis value at the stored
precision. The fine cadence leaves the ramp-up recovery unchanged at
zero usable slices. It adds 30 usable slow-evolution slices and 89 usable
ramp-down slices in each box. Across 112 added usable points between
usable 1 ms endpoints, the median absolute q95 deviation from linear
interpolation is 0.0261 in the routine box and 0.0240 in b02. The maximum
is approximately 0.33 at 42962, 330.2 ms, in both boxes. The comparison
uses each EFIT output as evidence and does not establish a temporal
ground truth.

The two boxes preserve the same usability decisions at both cadences.
The maximum paired LCFS RMS distance between boxes is 0.598 mm at 1 ms
and 0.843 mm at 0.2 ms. These findings apply to the three 1906-era shots.
The common 1 ms-wide diagnostic average overlaps between neighboring fine
slices. A denser reconstruction clock alone cannot establish a 0.2 ms
effective diagnostic bandwidth.

Keep 1 ms as the routine reference under the current averaging policy.
The fine cadence provides additional within-window trajectory samples
for targeted analysis at approximately five times the EFIT wall time and
4.8 times the compressed storage. The distinct averaging-window scan and
the other #468 cadences remain outside this comparison.

## Execution record

The reference case array on 3DST was 936145. The four job-cgroup peaks
were 470–610 MiB. Submission job 936148 used those peaks with 25% headroom
and rounded to the next 256 MiB. All eight confirmation tasks in array
936153 therefore requested 1 CPU and 768 MiB each, and used 424–464 MiB.
The final comparator was 936154. Raw artifacts, tables via symlink, and
the submission and memory records are under `~/scratch/issue-468`.
