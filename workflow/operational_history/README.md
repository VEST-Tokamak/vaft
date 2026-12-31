# HSDS operational history (#2354)

The population is the selected HSDS source's numeric entries, including empty
and incomplete entries. It is not a census of all VEST experiments. Collection
is read-only; the explicitly invoked acquisition repair tools below are a
separate write workflow. Collection does not query raw SQL or execute backfill.

See [the live qualification report](qualification_2354_live.md) for the actual
main repair/census and isolated pipeline-2 verification evidence and limits.

## Reuse a verified snapshot (offline default)

```sh
python workflow/operational_history/run_history.py --snapshot /path/to/version
```

`notebooks/vest_operational_history.ipynb` defaults to the small, explicitly
filtered `samples/vest_hsds_history/v1` snapshot. Set `VAFT_HISTORY_SNAPSHOT`
to another completed version. The notebook and exporter share
`vaft.database.analyze_history_tables` after collection through
`build_history_tables`; notebook cells contain no scientific
extractors or custom drawing logic.

## Read-only refresh

```sh
python workflow/operational_history/run_history.py --live --source main \
  --snapshot /path/to/new-version --refresh full
# Incremental: discover the source again, retry incomplete inventory/failed
# summaries, and reuse successful previous results with their provenance.
# Changed code/YAML fingerprints or preset versions force re-extraction.
python workflow/operational_history/run_history.py --live --source main \
  --snapshot /path/to/next-version --previous /path/to/new-version
```

Omitting `--shots` means all numeric entries. `--shots 39915,43017,45968`
selects only entries actually discovered; it never synthesizes shot gaps.
`--inventory-only` performs namespace/IDS/date inspection without diagnostic
waveforms or scientific summaries. Checkpoints are saved every 100 inventory
rows; rerunning the same incomplete destination resumes completed inventory
rows. Interrupted summary extraction is retried; use completed snapshots for
incremental summary reuse.

On the HSDS production host, pass `--guard-local-writers` to stop at checkpoints
when hsload or Snakemake is detected. This is a best-effort process check, not a
server-side writer lock: arrange a quiescent run window under the existing
production policy. Do not change or stop production jobs for this analysis.
Use one client initially and `VAFT_HSDS_PREFETCH_WORKERS=1`; the production
benchmark policy permits at most four clients. Staging owns larger matrices.

Snapshots are immutable version directories. Tables are CSV, written through
`export_summary`; `manifest.json` is published atomically with checksums,
source, schema, filters, row counts, code identity and the YAML hash. A directory
without a manifest is incomplete. Readback verifies checksums and identity.
Large snapshots belong outside Git under the existing artifact/data-root and
versioned distribution policies (#2304); no new remote publishing service is
introduced. The historical PPCF collection is unchanged.

## Interpretation

- Acquisition dates come only from `dataset_description.pulse_time_begin`.
  Raw text and explicit offsets are retained. The VEST maintainer confirmed
  the raw clock as `Asia/Seoul` (#2354, 2026-11-26), declared in `vest.yaml`.
  `acquisition_time_audit` adds a UTC coordinate and distinguishes resolved
  legacy clocks from DD-compliant UTC strings; it never modifies HSDS.
  New pipeline products convert KST to UTC, including calendar-day changes.
  Missing upstream timestamps stay missing; stage handoff and replication
  preserve known instants and reject conflicting ones.
- `has_*`, `extracted_*`, `finite_*`, and `valid_*` are separate evidence levels.
  Equilibrium/profile scientific validity remains unknown without independent
  QA. Applicability is nullable and never inferred from HSDS absence.
- Slice flags reduce by any true value; unknown evidence stays unknown if no
  true value establishes presence. Every denominator starts with inventory,
  not successful summary rows or all integers in a shot range.
- Original slices are preserved. Representative-state selection requires
  independently established `state_valid`, a qualified Ip peak, the same
  source/lineage, the plasma window and an explicit matching tolerance (the
  assembled history uses 5 ms). Ambiguous states stay unselected.
- `history_gaps` labels absent integers as unrepresented shot-number intervals.
  Backfill candidates distinguish a retry with present HSDS input from unknown
  recoverability; they do not assert raw-data presence or replication causes.
- YAML boundary-shot acquisition dates are observed configuration dates, not
  maintenance dates. Processing and fallback revisions are not interventions.
- Incremental refresh does **not** detect all changes to existing remote
  products. Use a new full-refresh version when this guarantee is required.

## Evidence-backed acquisition metadata repair

`audit_filedb.py` reads the existing raw manifest and bounded diagnostics/EFIT
metadata in FileDB, comparing every available acquisition instant. It does not
query raw SQL. JSON/gzip alternatives are inspected separately; conflicting
instants, unreadable metadata or missing evidence are not repair candidates.

`repair_acquisition_times.py` defaults to dry-run. `--apply` calls
`database.patch_acquisition_time` to add **only missing** UTC scalars in an
existing main dataset-description domain, under the per-shot writer lock.
Existing nonempty dates are never normalized or overwritten by this operation.
The write-ahead JSONL journal retains the raw evidence, hashes and previous
value before every mutation. The batch then flushes every modified domain and
verifies both scalar readback and changed domain revision statistics; HSDS can
expose the new scalar before its revision statistics settle. Pending flush or
revision checks are never counted as verified. No waveform or physics IDS is
republished. Run this on the HSDS host and keep the journal outside Git.

Use a separate, dedicated main acquisition journal for each batch. `--limit`
only limits candidate selection. Both `--apply` and `--verify-only` replay
every distinct prepared operation in the whole journal, including interrupted
writes outside the selected rows, so pending flushes are completed. Replay
uses the evidence stored in the journal without reopening the original files.
The tool validates all prepared records before applying or verifying and
checks the journal again after appending. Conflicting operation IDs stop replay.

### Raw dump acquisition-time remediation (separate task)

The 2026-11-26 streaming audit of the remaining 3,684 undated main entries
recovered nine authoritative dates, which were repaired and verified. Of the
remaining 3,675 entries, 3,644 have a canonical raw dump without
`pulse_datetime`, and 31 have no canonical dump. These are different recovery
workloads; absence of the standard field does not establish that an acquisition
record can be recovered elsewhere.

At the maintainer's request, dump remediation runs in the separate Codex chat
`01a2176c-d61a-7272-b72d-0a77b2760c42`. The initial handoff is
`~/.cache/vaft/operational-history-2354/phase2/raw-dump-remediation/`:
`targets.csv`, the original `raw-dump-evidence.jsonl`, and a checksum manifest.
Large per-shot evidence stays outside Git. Independent work products belong in
`~/.cache/vaft/operational-history-2354/raw-dump-remediation-task/`.

That task checks authoritative acquisition records, stages versioned dump
corrections with original data and evidence preserved, and separately assesses
re-export of missing dumps. File modification times and shot-number order do
not establish acquisition dates. Unresolved dates stay unresolved. It must not
modify this worktree or the frozen census source. HSDS application is deferred
while the current main census is running, so its population remains explicit.

## Full scientific census with restart checkpoints

`collect_campaign.py --live --source main --output /path/to/new-job
--guard-local-writers` first refreshes all numeric entries, then extracts the
canonical overview/equilibrium/profile presets with **one client**. A completed
inventory and each 100-shot summary shard are immutable, checksum-protected
snapshots. Re-running an interrupted job reuses only complete compatible shards
and retries the interrupted batch; source/code/population mismatches are refused.
A disk-space guard and writer guard stop collection rather than interfere with
production. Each shard records observed I/O, per-shot wall times and RSS.

The full offline result appears at `<job>/snapshot` only after all shards are
combined and the shared global history/coverage/records analysis completes.
`progress.json` distinguishes a running collection from a completed snapshot.
Without `--live`, the command only reads that completed snapshot. Metadata
inventory alone must not be reported as the full scientific census.

## EFIT scalar materialization (#2355)

The routine EFIT writer uses the diagnostic TF reference and the canonical
extractor to publish selected DD scalars in `equilibrium` and their compatible
time series in `summary`. The canonical reader reuses marked, finite scalars on
matching slice times. Beta and internal inductance also require the recorded
reference radius and the stored poloidal length. Legacy inputs use the normal
updaters. The full equilibrium preset still computes its other quantities.

`repair_equilibrium_scalars.py` defaults to reporting a missing-only patch
against a completed main scientific snapshot. It compares the candidate with a
fresh canonical extraction and checks the product revision before and after the
extraction and under the writer lock. It journals the slice, proposed value and
populated conflicts. Existing populated cells remain authoritative for this
maintenance action. Qualify a small canary before using `--apply` on a batch.
