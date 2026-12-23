# HSDS operational-history qualification — #2354

Status: **partial qualification, not a blanket production qualification**.
Evidence collected on 2026-11-26, source **`main` only** for the results below.
The [machine-readable result](qualification_2354.json) contains the full matrix,
observed I/O, RSS, cache growth, code fingerprints and artifact locations.
Historical PPCF/legacy snapshots were not modified. Public exploratory work
was stopped and is excluded from this assessment.

## Population and coverage

Strict paginated discovery retained all **39,476 numeric entries**, from 58 to
111961. These are HSDS entries, not a census of all experiments. No auth or
transport failures were converted into absence. There were no failed inventory
reads: 30,704 entries had dates, 8,771 had IDS but no date, and one was empty
(46403). Zero invalid timestamp strings were found among the dated entries.
All 30,704 stored timestamps lacked a timezone marker; none met the DD's UTC
`Z` representation. The maintainer confirmed the raw acquisition clock as
**Asia/Seoul**; offline audit retains each original string, derives UTC, and
labels it `legacy_wall_clock`, rather than claiming the original was compliant.

| Stored IDS | Entries | Denominator |
| --- | ---: | ---: |
| dataset_description | 39,475 | 39,476 |
| magnetics | 36,665 | 39,476 |
| tf | 38,840 | 39,476 |
| spectrometer_uv | 23,415 | 39,476 |
| barometry | 38,585 | 39,476 |
| equilibrium | 2,692 | 39,476 |
| thomson_scattering | 0 | 39,476 |
| charge_exchange | 0 | 39,476 |
| core_profiles | 0 | 39,476 |

These are presence counts, not extraction success, applicability, convergence
or scientific validity. In particular, absent `core_profiles` cannot establish
whether profile diagnostics were acquired, processed, replicated or converged.
The complete stored IDS listing also contains no Thomson or CES IDS. The
source catalog declares these optional corrective uploads and `core_profiles`
as requiring Thomson. Thus the required diagnostic IDS are absent in `main`;
raw acquisition, processing and replication outcomes still need separate
evidence, and nonconvergence does not follow. There is no positive `main`
profile path on which to qualify native profile transport in this population. Numeric shot gaps (1,240 intervals) are labeled
unrepresented integers, without an inference of data loss.

The complete scan was **inventory-only**: domain enumeration, IDS presence and
acquisition metadata. It did not materialize every waveform or extract canonical
summaries for all 39,476 entries. It resumed immutable completed rows from
checkpoints while benchmarks ran separately. Final-attempt metrics are 431.24 s,
64,152 observed GETs, zero observed request errors, and 239,442,891 observed
response bytes; **these are not totals for the entire resumed scan**. HTTP
header p50/p95 were 5.09/8.90 ms, with 18,609 responses lacking a length header.
Initial root enumeration alone was 23.215 s, 41 GETs and 5,067,147 observed bytes.

## Acquisition metadata: schema and actual stage loss

[DD 3.41](https://imas-data-dictionary.readthedocs.io/en/3.41.0-doc/generated/ids/dataset_description.html)
defines `dataset_description.pulse_time_begin` at the IDS root as a UTC ISO
8601 string, not under `data_entry`. Exact local factories also verified DD
4.0; [DD 4.1](https://imas-data-dictionary.readthedocs.io/en/4.1.1/generated/ids/summary.html)
moves this field to `summary.pulse_time_begin`. Current inspected `main`
products carry DD 3.41. The existing VEST mapper targets the correct 3.41 root;
some summary/provenance descriptions incorrectly named the `data_entry` path.
Those descriptions are corrected. This change does not implement a DD 4.1
schema migration.

Read-only comparison against existing local FileDB products distinguished two
causes. For 39915, the inspected raw manifest had a null timestamp and the
diagnostics/EFIT products and HSDS lacked the field. For **41524**, the raw
manifest and diagnostics product both carried `2023-10-28T00:26:21`, while the
EFIT product and HSDS lacked it: this is an actual stage-handoff defect, not an
IMAS missing-string display difference. 43017 retained `2024-07-15T09:40:26`
through raw/diagnostics/HSDS, demonstrating the independent timezone defect.
No direct raw SQL query was needed for this audit; raw manifest absence alone
is not proof that every archived raw file lacks metadata.

New mappings interpret naive VEST raw clocks using the declared KST convention
and store UTC (09:40:26 KST → 00:40:26Z; midnight may change the UTC date).
Explicit offsets win. Missing metadata remains missing. Constraints → EFIT →
CHEASE and available downstream profile/kinetic/NEO inputs inherit the same
instant. Pipeline replication preserves an existing acquisition instant under
the shot lock, refuses conflicting instants before publication, and checks the
UTC field on readback when supplied by the local product. Invalid clocks fail
rather than being silently relabeled. This is metadata retention, not a claim
that every independent diagnostic/exporter has a recoverable timestamp.

A local IMAS HDF5 roundtrip with DD 3.41 returned exactly
`2023-10-27T15:26:21Z` from the confirmed KST input. Unit tests exercise stage
inheritance, conflicts, missing metadata, pre-publication locks, exception
restoration and roundtrip metadata loss. **No live HSDS writes or backfill were
performed**, so deployment and production write qualification remain pending.

## Representative summaries and transport

The refreshed six-entry snapshot selects 58, 39915, 41524, 43017, 45968 and
111961. It contains 6 canonical overview rows, 25 equilibrium slices, zero
profile slices, 1,723 per-field provenance rows and 10 explicit missing-IDS
skips. Original overview values match the preceding extract. Missing TF data
no longer discards independently valid current/timing/classification fields.
Finite equilibrium values do not establish scientific QA. No valid-state
representative is selected without independent `state_valid` evidence.
An observed TF/equilibrium vacuum-field inconsistency for 41524 remains
visible in extraction warnings; this work does not resolve that physics issue.

The baseline used identical requested root IDS and canonical extractors for
lazy, explicit prefetch and eager transport on 39915, 43017 and 45968, repeated
three times with one client and one prefetch worker. Extraction imports were
prewarmed before timing. There were **180 runs: 120 successful and 60 expected
missing-IDS outcomes**, not 60 solver failures. Canonical overview values and
provenance were equal across access modes. The matrix pins source code hash
`910d0b12a4b7346e2303f377b17c6a2c082a00c2db9cfdce05874500314ea815`;
subsequent timestamp-retention changes were separately unit-tested and the
six-entry snapshot was recollected with hash
`15c09b34f11370e4ff87f348f8f882eac2c41c5ad68bb437542a781f2d4d1eef`.
Do not interpret these as timing measurements of every final pipeline change.
A final one-repeat parity smoke matrix on the refreshed code completed 33
client runs without transport errors. OMAS acquisition/overview digests
matched across modes. Three native metadata cases reported the known missing
`pulse_time_begin` versus empty-string difference for 39915; no other digest
mismatches were observed.

| Shot / overview mode | p50 s | p95 s | Max RSS MiB |
| --- | ---: | ---: | ---: |
| 39915 lazy | 0.513 | 0.859 | 221 |
| 39915 prefetch | 1.349 | 3.220 | 262 |
| 39915 eager, cold local cache | 3.131 | 3.888 | 352 |
| 43017 lazy | 0.508 | 0.534 | 219 |
| 43017 prefetch | 1.520 | 3.445 | 272 |
| 43017 eager, cold local cache | 3.410 | 3.435 | 362 |
| 45968 lazy | 0.507 | 0.612 | 219 |
| 45968 prefetch | 4.093 | 6.092 | 745 |
| 45968 eager, cold local cache | 18.027 | 18.058 | 870 |

The JSON includes warm eager results, throughput, observed requests/bytes and
cache growth. Eager subprocess HTTP traffic is not fully observable through
in-process instrumentation: the bytes column must **not** be treated as total
wire bytes or used to claim fewer network bytes. Retry counts are unknown
where the transport does not expose them. Three repeats are descriptive,
with no CI timing gate or inference about other server loads. This establishes
a workload baseline; no before/after speedup over unmodified develop is claimed.
The complete inventory scan did not record process RSS or lifetime totals;
those resource observations apply to the benchmark cases, not the whole scan.

Native equilibrium qualification added nine runs for 39915 and compared 206
probes (time, scalars across states, 2D psi, shape/dtype/NaN/string digests and
unit metadata). All matched: lazy p50 0.676 s, eager cold 1.914 s, eager warm
0.478 s. This does not cover every DD attribute or absent positive profile
paths. Native missing `STR_0D` materializes as an empty string, whereas an
unrecorded OMAS leaf remains absent/None; the observed missing acquisition
field is a representation difference, not evidence of a failed calculation.

`data_entry.run` remains an open defect (#1383): the stored value is 1 and
explicit metadata reads agree, but eager `paths=['equilibrium']` constructs
metadata with run 0. Including `dataset_description` avoids that incomplete
selection in this history workflow; it does not fix the underlying loader.

## Access guidance and remaining limits

Use snapshot reuse for notebooks, metadata inventory for coverage, and lazy
OMAS with explicit root IDS for narrow canonical summaries. Whole-root
prefetch can materialize unneeded large arrays and was slower in this sample;
use it only after measuring a workload that will reuse the prefetched nodes.
Eager transport suits consumers needing whole IDS and local reuse; include
`dataset_description` when acquisition/run metadata matters. Native lazy is
appropriate for measured sparse access at its stored DD version.

`paths=` selects **root IDS**, not arbitrary leaf projections. Lazy HSDS read paths
currently support occurrence 0 only; this matrix does not qualify nonzero
occurrences through eager loading. Native lazy objects cannot convert DD
versions: load eagerly for an explicitly supported conversion. The current
VEST metadata mapper targets the existing 3.41/4.0 IDS layout.

Production used one client. A process guard checked local hsload/Snakemake at
checkpoints and between cases; this is best-effort, not a distributed lock.
Existing production workers were neither changed nor stopped. Mocks cover
pagination, source isolation, auth/connection errors, partial summary, close
on exceptions and no-write behavior; long-running resource growth is not
fully qualified. Full-inventory waveform extraction, positive `main` profile
parity, a production timestamp write/readback and the run-selection defect
remain open. Consequently, complete qualification is **not** declared.

Artifacts are versioned outside Git under
`/home/user1/work/issue2354-qualification-20261126/`:
`full-inventory-v1`, `representative-v6`, `baseline-v3`,
`native-equilibrium-v1`, `final-parity-v6`, and frozen `src-v*` code manifests. The local audit
adds `live/full-inventory-v2-kst-audit` under
`/Users/yun/.cache/vaft/operational-history-2354/`. The small six-entry fixture
alone is in the repository, excluded from wheel/sdist by the existing data
allowlist. Larger snapshots use the existing artifact/data-root distribution
policy (#2304); no new publishing endpoint was added.


## Implementation map and validation

- `vaft/database/history.py` and `database/__init__.py`: inventory, source-safe
  joins, applicability-aware coverage, records, gaps, state selection, clock
  audit and immutable verified snapshots.
- `database/_summary.py`, `_summary_specs.py`, `utils.py`, `lazy_common.py`,
  `lazy_ods.py`, `lazy_imas.py`: field failure isolation, correct acquisition
  path, strict discovery and exception-safe resource release.
- `machine_mapping/dataset_description.py`, `machine_history.py`, `vest.yaml`:
  UTC clock mapping/inheritance, the declared raw timezone and YAML events.
- `database/raw.py`, `ods.py`, `replication.py`, `omas/vest_upstream.py` and the
  routine workflow's Snakefile/raw/constraints/EFIT/CHEASE entrypoints:
  acquisition metadata propagation, preservation and roundtrip checks.
- `plot/campaign_history.py`, `parameter_history.py`, presentation/catalog and
  namespace hooks: shared campaign views, explicit unknown coverage, event
  lanes and observed-only secondary coordinates.
- `notebooks/vest_operational_history.ipynb`, the small
  `data/samples/vest_hsds_history/v1` fixture, Tutorial 06 and related guides,
  notebook/resource/API catalogs: offline-first shared analyses with outputs.
- Operational-history/benchmark runners, their guides, qualification JSON,
  operational-history/timestamp tests and core-selection registration complete
  the reproducible collection and regression workflow. The JSON file lists
  all changed files for review.

Automated validation includes the offline notebook's nine analysis sections
(five rendered figures, outbound HTTP proxy blocked), snapshot integrity and
source isolation tests, timestamp/conflict/roundtrip tests, pipeline regression
and documentation/catalog/output checks. Live validation is limited to the
read-only observations and matrices above. Build, `twine check`, distribution
allowlist/size verification and an installed-wheel API/clock smoke test passed.
The full core result and final focused results are recorded in the JSON;
failed checks are not treated as successful qualification.


The frozen v6 core gate (`core and not perf`) passed: **17,706 passed,
2,778 skipped**, 902.30 s. Small final follow-ups cover Python 3.10 `Z` parsing,
UTC label/date agreement, metadata clock attributes, offline source validation
and strict boolean scientific-state flags; affected modules were retested
separately on the final code. Its SHA-256 is
`ae54afe3a6f26eced10c56fa820bd1b9682d60ab7d455196ff82c56c67cb6ba4`.
The final code also passed offline snapshot/clock smoke on the actual worker's
Python 3.10.12, without HSDS requests. Earlier runs intermittently failed an
unchanged Slurm fake-job cleanup with `os.killpg` EPERM; the frozen full gate
and standalone rechecks in both the task worktree and unmodified checkout
passed. This intermittent observation remains in the JSON rather than being
counted as an acquisition-data defect.


Final follow-up validation passed **418 tests** in 156.10 s across history,
timestamps, state flags, plots, stage propagation, replication, core selection,
documentation/catalogs and notebook output policy. The offline notebook was
executed again after these changes, all five figures were retained and visually
checked, and the final wheel/sdist were rebuilt, verified and smoke-tested.
No production timestamp write or historical data repair is included.
