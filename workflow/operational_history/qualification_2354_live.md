# Main census and pipeline 2 verification — #2354, second phase

Status: **main census complete; partial scientific qualification**. This report extends
the earlier [read-only baseline](../hsds_benchmark/qualification_2354.md).
The baseline's date counts and pending-write statements describe that earlier
observation, before the explicitly authorized metadata repairs below.

## Scope and evidence

Only `main` defines the campaign population. A task-owned
`qualification-2354-pipeline2` source is used solely for a positive upload test;
its products are excluded from main coverage. No public-source comparison,
production worker restart, raw SQL write, global deployment or automatic merge
was performed. Large evidence and snapshots remain outside Git, under the
existing #2304 artifact policy.

The server evidence root is
`/home/user1/work/issue2354-qualification-20261126/phase2/`; local evidence is
`~/.cache/vaft/operational-history-2354/phase2/`. A completed snapshot requires
its checksummed `snapshot/manifest.json`; progress files alone are not results.

## Actual main acquisition-time repairs

The original inventory contained 39,476 numeric entries, with 30,704 recorded
dates and 8,772 undated entries. Existing nonempty dates were preserved.
FileDB manifests and bounded diagnostics/EFIT metadata supplied 5,088
consistent acquisition instants. Streaming the remaining canonical raw dump
bodies recovered nine more. All **5,097** were actually written and verified:
5,096 missing scalars and one minimal metadata-only DDS/master initialization
of the existing empty entry 46403. No physics IDS was synthesized by that repair.
The run value 1 for that initialization is the declared main pipeline convention,
not an independently observed raw run number.

Raw clocks are the maintainer-confirmed `Asia/Seoul`; new strings are converted
to UTC with `Z`. Existing 30,704 naive strings remain unchanged and retain an
explicit legacy-clock quality flag. The official DD 3.41/4.0 root field is
`dataset_description.pulse_time_begin`; this is not a DD 4.1 migration.

Every mutation has a write-ahead evidence journal. Verification flushes each
modified domain, checks scalar readback, and waits for changed revision
statistics. An early canary showed that scalar visibility precedes revision
visibility; its initial verification error and later successful verification
are both retained. Pending flush/revision states are not called verified.

After these repairs, 3,675 entries still lack authoritative dates: 3,644 have
a canonical raw dump without `pulse_datetime`, and 31 lack that dump. Dump
remediation was handed to a separate user-requested Codex chat; dates are not
inferred from file modification times, shot order or maintenance boundaries.

## Complete scientific collection

The selected population is 39,476 numeric HSDS entries, including failures and
undated entries, rather than all integers in a shot range or all VEST shots.
The fresh inventory was retained, with three anomalous reads retried:
11119 initially raised `Unexpected Error`, while 11122/11123 temporarily listed
no DDS. All three read normally on retry. Their observations remain auditable.

The first scientific attempt exposed an optional-domain reader defect:
explicit `paths=` roots were treated as proof of existence. A missing
`spectrometer_uv` domain raised 404 before plasma timing could fall back to Ip.
The error path also supplied an incomplete timing object, causing secondary
`AttributeError` messages. The reader now caches **only domain-open 404** as
absence; authentication/server errors and failures inside an existing domain
remain errors. Dependent summary fields retain the original timing failure.
The interrupted attempt is preserved as evidence, and all scientific summaries
are re-extracted with frozen r8 code; incompatible scientific shards are not
reused.

Completed job `main-census-r8-20261126`, frozen source `src-phase2-r8`.
The inventory manifest records its original collection/code identity, unchanged
metadata reader and three retried shots. Summary shards record their own frozen
code identity, observed requests/bytes, per-shot wall times and RSS. Collection
uses one client, one prefetch worker, checkpoint resume and production-writer /
disk guards. This is an observation window, not a server-wide transaction.
The local `phase2/full-main-snapshot/manifest.json` identifies the completed
snapshot generated on 2026-11-26 at 17:11 UTC. Its SHA-256 matches the
offline census summary, and all 18 CSV digests match the manifest. The
frozen extraction code hash matches the one in the qualification record.

Of 39,476 entries, 35,801 have acquisition times and 3,675 remain undated.
The overview classifies 13,569 as plasma, 15,652 as breakdown failures,
7,444 as vacuum and 2,811 as unassessed. Extraction recorded 16,871 failed
overview fields across 2,816 shots. The equilibrium table contains 13,512
rows for 2,692 shots. No entry had the required core_profiles IDS.
These counts describe the observed inventory and its limitations.

The first 27,800 completed summaries issued 761,225 observed GET requests.
The latest 1,000 of those shots produced 1,490 equilibrium slices, with
shot latency p50 0.345 s and p95 6.657 s. One 100-shot shard (36925–37024)
produced 508 equilibrium slices, made 23,866 GETs, and spent 328.1 s in
shot processing. Lazy access still walks IDS metadata on first access and
selects the arrays the extractor needs. The equilibrium preset also traces
flux surfaces and derives area, volume and beta. Request header latency and
end-to-end shot timing do not isolate CPU time from transport. These figures
cover completed shards at the time of observation.

## Pipeline 2: actual operation and actual execution

The deployed routine checkout is older (`5ae43baee`), with a routine worker
running from a user session. No corrective worker was running. Read-only FileDB
inspection found 137 Thomson shots and five CES shots in `/srv/vest.diagnostic`;
96 Thomson shots overlapped successful magnetic-EFIT stage manifests, including
two with CES (48226/48233). Stage success does not establish temporal alignment
or scientific validity. Existing corrective processing covered only a small
subset; main stored no TS, CES or core-profile IDS in the inventory.

Some legacy EFIT products exist only as `.json`, while the current resolver
uses `.json.gz`. The rehearsal made lossless gzip copies into a task-owned
FileDB, verified by uncompressed SHA256. Production archives were not migrated;
encoding compatibility must be resolved before unattended rollout.

An additional isolated batch actually mapped **all 137 Thomson-upload shots**
with the canonical builders and wrote products/manifests in
`pipeline2-population-readiness/filedb`, without HSDS replication:

| Result | Shots | Evidence |
| --- | ---: | --- |
| TS mapped | 132 | canonical mapper returned success |
| Core profiles generated | 79 | 343 electron-only slices; no measured-ion slice |
| Core profiles unavailable | 53 | 18 missing EFIT products; 22 products without `equilibrium.time`; 13 without a time-aligned equilibrium |
| TS input rejected | 5 | four missing relative time axes; one unsupported historical MAT schema |

The four missing-time shots are 41646, 41670, 41717 and 41718; same-shot sibling
files supplied no compatible time axis. Shot 22027 carries the historical
`poly1R1_REM_*` / `poly2R3_*` schema, which the current mapper explicitly does
not support. These five are input/schema limitations, not equilibrium solver
failures. The batch read three legacy plain-JSON EFIT products explicitly;
it does not prove the default resolver can consume them unattended.
Across the profile attempts, 571 individual TS times lacked a matched
equilibrium, including partial failures in otherwise successful shots.
CES mapping succeeded for three shots in this TS population; no measured-ion
core-profile slice could be built. All per-shot failures and input checksums
are preserved. FileDB readiness counts must not be added to HSDS coverage.
An explicit intersection found all 79 successful profile shots in main's
inventory, all 79 with stored equilibrium and all 79 without stored
`core_profiles`. This is direct evidence of an operational processing/upload
gap for a generatable subset, independently of the other unavailable inputs.

All 79 generated CP products also passed sequential **local native IMAS HDF5
roundtrips** against their reference paths, including shape, type, time and
value checks under the existing explicit write-provenance / unwritten-empty
policy. There were zero unexpected differences. Open file descriptors were
four before and after the batch; maximum observed post-case RSS was 254.3 MiB.
Temporary native files were removed per case. This broadens native conversion
and resource-lifetime evidence; it is not 79 live HSDS upload tests or a check
of every DD attribute.

A real CLI and real Snakemake run completed all ten scheduled steps for
39915, 48226 and 48233, scoped to TS, CES and measured core profiles, with
HSDS replication disabled:

| Shot | TS / CES | Core profile result | Observed cause |
| --- | --- | --- | --- |
| 39915 | success / unavailable | six electron-only slices, four without equilibrium | no CES upload; partial equilibrium overlap |
| 48226 | success / success | unavailable, ten times without equilibrium | TS 298–307 ms; stored EQ 308, 309, 311 ms |
| 48233 | success / success | unavailable, ten times without equilibrium | TS 298–307 ms; stored EQ 309, 311 ms |

The 0.5 ms matching tolerance was retained. At every TS time of the two CES
shots, the archived EFIT slice status is `output_failed` / `missing_gfile`.
Original referenced solver logs are absent and convergence is unknown. These
observations do not prove physical nonconvergence, and accepting an unrelated
later equilibrium would be scientifically incorrect.

The positive 39915 upload test exposed and fixed two export defects: native
IMAS empty array-of-structures assignment, and redundant non-DD pressure
aliases / empty ion structures introduced by OMAS helpers before JSON export.
Official electron/ion pressure leaves and nonempty measured ions are preserved.
Actual TS then six-slice CP HSDS writes and strict readback passed in the owned
qualification source; the earlier TS master link survived the CP write.
The two expected write-provenance changes are excluded explicitly by the parity
policy, although the raw comparison classification still says regression.

Composition with `assume_ti_eq_te=false` produced four composed and two skipped
slices and passed local native-IMAS serialization. The actual EFIT executable
and linked libraries are available; the warmed C/O ADF11 files are under
`~/.cache/vaft/open_adas/adf11`. An isolated `electron_efit` run actually invoked
EFIT: 312 ms produced no converged PLASMA scale, then 315 ms produced a g-file
at scale 1, reported chi2 220.1. Its pressure path explicitly used the statistical
Ti=Te fallback (ratio uncertainty 0.5) and composition dilution. This validates
execution/product generation, not independent scientific QA or measured-ion
kinetic reconstruction. Inputs, manifests, k/g files and logs are preserved.

## Remaining qualification limits

- No measured-ion positive kinetic-EFIT case was available in the tested CES
  shots. Composition replacement, inferred Ti and resistive Zeff were not
  qualified by live HSDS writes. Opt-in estimator paths remain unqualified.
- The 39915 q-axis outlier warning (#317) remains; transport parity does not
  resolve equilibrium quality. The measured EFIT chi2 is reported, not certified.
- `data_entry.run` selection defect #1383 remains: stored HSDS run 1 agrees
  with explicit metadata reads, but eager equilibrium-only selection constructs
  run 0. Including DDS avoids that incomplete selection in this workflow.
- Occurrence 0 and native-lazy DD-conversion restrictions still apply. Missing
  native strings materialize as empty strings; missing OMAS leaves remain absent.
- Corrective worker activation, updated production code, explicit stage/preset/
  assumption configuration and legacy product encoding need deployment work.
  The corrective worker notices upload changes, not regenerated pipeline-1
  products; those need an explicit retry. No such deployment is claimed here.

## Validation

Final `core and not perf` passed **17,775 tests**, with 2,778 skips, in 848.11 s
on macOS / Python 3.12. This is not a Linux/Windows release-matrix claim.
New missing-domain / authentication / original-failure history/lazy regressions
passed 75 tests; real canonical current fallback with an absent optical domain
passed separately. Summary/timing regressions passed 160 tests. Earlier full
runs exposed a subprocess importing the old editable checkout and a test-list
ordering error; both were corrected and the complete gate rerun successfully.

Build, `twine check`, distribution allowlist/size verification (17.6 MiB wheel),
installed-wheel API/UTC/offline snapshot smoke with HTTP blocked, changed-file
F821 checks and `git diff --check` passed. The saved full-census notebook under
`phase2/offline-full-main/` matches the recorded SHA-256. The original run
blocked HTTP in the kernel and produced five PNG outputs across 20 cells
with no error outputs. These results apply to the frozen snapshot and
the archived run.

An offline notebook rehearsal used 200 actual main entries from two completed
census shards. It exposed several shot numbers sharing an acquisition timestamp.
The date axis now displays those observed shot numbers on the same secondary
tick. All five figures rendered with no cell errors after the fix. The 56
focused plotting and history tests passed. This plotting change followed the
full core run and does not affect the server's frozen extraction code.
