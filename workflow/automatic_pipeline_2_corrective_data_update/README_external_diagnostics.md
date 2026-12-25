# Consolidating external soft X-ray and camera data

Soft X-ray and FAST-camera data are the two VEST diagnostics that never reached
the routine pipeline. Their raw files are not in the SQL DAQ; they arrive as
per-shot digitizer CSVs and directories of exported BMP frames, and they
accumulated across acquisition dumps, per-request copies, and working copies
inside analysis repositories. Three scripts here turn that into one archive the
machine mappings can read, and then into IDSs.

```
inventory_external_diagnostics.py   read-only scan -> inventory.json
consolidate_external_diagnostics.py inventory.json -> moves + move_manifest.jsonl
ingest_external_diagnostics.py      archive        -> one IDS product per shot
```

## Layout

```
{root}/legacy/                            replicated to the server
  soft_x_rays/{shot}/digitizer_{daq}_{shot}.csv
  soft_x_rays/_geometry/                  line-of-sight tables and grids
  camera_visible/{shot}/{shot}_{frame:08d}.bmp + {shot}_bmp.txt
  camera_visible_fluctuation/{shot}/      >= 50 kfps, reserved for the fluctuation analysis
  camera_visible_fluctuation/index.json   what is reserved and why
  hard_x_rays/{shot}/digitizer_hxr_{variant}_{daq}_{shot}.csv + provenance.json
  hard_x_rays/_reference/                 placed by hand: unfolding model, acquisition scripts, paper
  shotlog/input/{YYYY}/ShotLog_*.xlsx     each month's ShotLog record, byte-identical
  shotlog/input/supplementary/            real logs outside the monthly naming (ERC, KSTAR_Conference, ...)
  shotlog/input/other/                    copies, autosaves, forms, in-progress copies: kept, not read
  shotlog/output/                         session documents + batch manifest
  shotlog/{shot}/metadata/shotlog.json    per-shot record the pulse_schedule mapping reads

{root}/unmapped/                          local only; no mapping reads these
  camera_visible_arranged/{shot}/         bmp_arranger output, derived
  camera_visible_mcf/{shot}.mcf           vendor container, no reader exists
  camera_ccd_2013/{shot}/                 2013-era CCD, jpg/avi

{root}/omas/{tree}/{shot}/output/         generated IDS products
{root}/omas/{tree}/{shot}/metadata/       their manifests
```

`legacy/` is the canonical FileDB domain that
`vaft.database.filedb.FileDB.legacy(diagnostic, shot)` resolves, and both
mappings find their files there from a data root alone:

```python
camera_visible(ods, 27134, data_root=root / "legacy" / "camera_visible")
soft_x_rays(ods, 39107, data_root=root / "legacy" / "soft_x_rays")
```

`unmapped/` is deliberately *not* a `FileDBDomain` value. Everything in it is
real data worth keeping, but handing any of it to a mapping as a data root
would either fail or, worse, quietly ingest derived frames as if they were raw.
Keeping it outside the grammar makes that impossible rather than merely
discouraged.

Products live in the canonical `omas/` domain. Each tree is a real `OMASStage`
with a `STAGE_REPLICATION` entry, so these diagnostics publish on the same
contract as every other stage, and `FileDB.omas_product` is what names a
product — the same call `replicate_stage` uses to find one. Soft X-ray and
routine camera publish into `main`; they own IDS no other stage claims, so they
need no namespace of their own. The high-frame-rate camera set owns the *same*
`camera_visible` IDS as routine camera, so it has its own source: two stages
cannot own one IDS in one source without the second replacing the first, and an
occurrence split is closed off because lazy HSDS access reads occurrence 0 only.

## LHFW antenna power and scope captures

The corrective ingest accepts a reviewed antenna-feed power package at
`legacy/lh_antennas/{shot}/qualified_power.json`. Keep source recordings and
the review evidence in the LHFW archive. The package contains `schema_version: 1`,
the `write_lh_antenna_power` arguments (`antenna_name`, `antenna_identifier`,
`frequency_hz`, `time_s`, `forward_w`, `reflected_w`), and a `provenance` object
with the `LHFWPowerProvenance` fields. The arrays must already be calibrated in
watts at the antenna feed and aligned to a common VEST trigger-relative grid in
seconds. Record a traceable input and its source hash, channel identities,
calibration and trigger evidence.

```bash
python workflow/automatic_pipeline_2_corrective_data_update/ingest_external_diagnostics.py \
    --root "$VAFT_FILEDB_DIR" --diagnostic lh_antennas --shot 18610
```

This stage requires explicit selection. A successful ingest writes a standalone
`omas/lh_antennas/{shot}/output/lh_antennas.json.gz` and records the input
fingerprint in its manifest. Repeating the same successful ingest skips the
write when the product and manifest are present. Replication through the existing
`replicate_to_hsds.py --stage lh_antennas` contract owns only `lh_antennas` in
`main`. The routine diagnostics product and its `magnetics` IDS have their own
paths and replication ownership.

For a scope capture without a verified feed calibration, keep the original
CSV export files and `monitor_scope.json` together under
`legacy/lhfw_500mhz/monitor_scope/{shot}/`. The JSON contains `schema_version: 1`,
`antenna_name`, `antenna_identifier`, and `provenance`. Provenance records the shot,
frequency, VEST time offset in seconds, forward and reflected scope channels,
their FileDB-relative CSV paths and SHA-256 values, and the reasons feed power is
unavailable. Tektronix exports with a `TIME` header can store the two channels
in separate CSVs, as in shot 18610, or in the same CSV. For older one-channel
exports with five columns, set the channel's `scope_csv_layout` to
`tektronix_five_column` and retain the original channel suffix in the filename.

The same explicit corrective command checks the source hashes, the declared
units, and the common time grid. It writes the aligned grid with missing power
(`NaN`) and keeps per-channel `invalid` status in the IDS comment and processing
manifest. The original voltages remain in the CSVs. A qualified power input takes
precedence when available, and a scope-only input cannot replace a calibrated
product. This ingest command writes FileDB products; HSDS replication is a
separate action.

## The ShotLog

The operators' monthly ShotLog workbooks are not a diagnostic export, so they
do not go through the inventory and consolidation scripts. `python -m vaft.cli
shotlog` archives and reads them instead:

```bash
python -m vaft.cli shotlog archive --source "/path/to/1. ShotLog" --filedb "$VAFT_FILEDB_DIR" \
    --extra "/path/to/a stray ShotLog_YYYY_MM.xlsx"
python -m vaft.cli shotlog extract --filedb "$VAFT_FILEDB_DIR"
./ingest_external_diagnostics.py --root "$VAFT_FILEDB_DIR" --diagnostic shotlog
```

The ShotLog is kept because it is the one record meant to cover every
discharge, so `archive` keeps *every* file in the folder, byte for byte and
sha256-verified, under the path its role gives it; only Excel lock files and
AppleDouble sidecars are left out, and `input/manifest.json` lists them. It
copies, never moves, and keeps the earlier bytes of a file that changed under
`input/superseded/`. `extract` reads the monthly records and the
supplementary logs, gives every logged shot a record (a sheet no template
matches keeps its raw cells, marked `unclassified`), and writes
`output/coverage.json`: the first logged shot and every gap after it, with the
records on either side of each gap. `extract` writes one record per shot; `ingest` maps the
records into `pulse_schedule` products. Shots before the 2023 card template
have a record but no structured trigger, and are recorded as `unavailable`
rather than failed.

## The in-situ Penning gauge (barometry.gauge.1)

The VEST in-house Penning ion gauge (PIG) is recorded on an oscilloscope
(Tektronix MDO3014, CH1 = voltage across the 500 ohm shunt) only on the shots
it is wanted for, so it is not in the DAQ dump and reaches VAFT here (#894).
It is not a diagnostic of its own: it is `barometry.gauge.1`, beside the
routine main-chamber gauge `barometry.gauge.0`, inside the `barometry` IDS the
`diagnostics` stage owns.

```bash
python -m vaft.cli barometry-pig archive /path/to/PIG --filedb "$VAFT_FILEDB_DIR" \
    [--summary /path/to/pig_summary.csv]
python -m vaft.cli barometry-pig update --filedb "$VAFT_FILEDB_DIR" [--shot N ...] [--dry-run] [--replicate]
```

`archive` copies each `{shot}.csv` scope export (or a share package's
`pig_raw_{shot}.csv`) byte for byte into `legacy/barometry_pig/{shot}/`, with
its sha256, format and origin in `provenance.json`; changed bytes replace the
archived file and the earlier ones are kept under `superseded/`. The CH1
full-scale level comes from the scope header, or from the share package's
`pig_summary.csv`: without it, saturation is reported as not assessed.

`update` applies the archive to the shot's **existing** diagnostics product:
gauge.0 and every other IDS must come out bitwise unchanged or nothing is
written. The manifest gains `channel_status.barometry.pig` (calibration,
smoothing window, `clipped_intervals_s` where the scope was at full scale and
the pressure is a lower bound) and a `revisions` entry naming the file it
replaced with `changed_ids: ["barometry"]`, which is what lets the eddy product
computed from the earlier file still compose. `--replicate` then rewrites only
`main/{shot}/barometry.h5` on HSDS; its replication record names the subset
(`requested_ids`), so a later whole-stage replication still publishes every
IDS. A shot with no diagnostics product, or one excluded in `vest.yaml`
`barometry_pig.excluded_shots`, is reported `unavailable` (a gauge.1 mapped
before a shot was excluded is reported, not removed).

A routine rebuild keeps the PIG: pipeline 1 hands
`{base_dir}/legacy/barometry_pig` (or `diagnostics.barometry_pig_root`) to the
diagnostics stage through `VAFT_BAROMETRY_PIG_ROOT` -- an environment variable,
not a rule param, so the setting never reruns existing products -- and the
stage maps gauge.1 wherever an archive exists. Updating a product in place changes its
modification time, so a later pipeline-1 run over the same shot may re-run the
stages downstream of diagnostics; their inputs (magnetics, PF currents) are
unchanged, so they reproduce the same results.

## Registered external archives (one API)

The PIG archive and the soft X-ray pack are not bespoke code. Each is a
registration in `vaft.machine_mapping.external_archives` on the generic
`vaft.database.external_archive` API (#2593). The API covers four operations,
for any `legacy/{tree}/{shot}/` tree:

- archiving a file with its sha256 provenance;
- looking up which shots are archived and what each holds;
- lossless conversion under a lock, with a log;
- the per-shot product update with per-IDS replication.

`barometry-pig` and `sxr-pack` keep their arguments. The same operations are
available for every registered archive:

```bash
python -m vaft.cli external-archive list
python -m vaft.cli external-archive status  barometry_pig --shot 49277
python -m vaft.cli external-archive archive barometry_pig /path/to/PIG
python -m vaft.cli external-archive update  barometry_pig --dry-run
python -m vaft.cli external-archive convert soft_x_rays --dry-run
```

A new externally recorded diagnostic needs one `ExternalArchive` registration:
its tree, filename patterns, and optionally a converter and a product updater.
It does not need a new command.

## Classification

Every decision comes from names and header text, so it is reproducible and
testable (`test/domains/workflow/automatic_pipeline_2_corrective_data_update/test_external_diagnostic_inventory.py`) without touching the
archive:

| Signal | Meaning |
|---|---|
| `{stem}_{frame:08d}.bmp` | raw frames, original indices intact — mapper input |
| `{stem}_{time}_ms.bmp` | `bmp_arranger` output — derived, not fixture input |
| `Frame_Rate: >= 50000` in `{stem}_bmp.txt` | fluctuation-grade, reserved |
| `digitizer_{daq}_{shot}.csv` | soft X-ray |
| `digitizer_hxr_{variant}_{daq}_{shot}.csv` | hard X-ray, a different diagnostic |

Export directories carry an acquisition suffix on the directory *and* on every
file inside (`27134_50kHz/27134_50kHz_00000000.bmp`, `36976-N001/...`). The
suffix is stripped on the way in, because `camera_visible` looks for
`{shot}/{shot}_{frame:08d}.bmp`; it is preserved in each shot's
`provenance.json`.

Anything that does not classify cleanly is reported as needing review and left
where it is. Nothing is guessed at.

## Reversibility

Every operation is appended to `{root}/move_manifest.jsonl` and flushed before
the next one starts.

```bash
./consolidate_external_diagnostics.py --revert {root}/move_manifest.jsonl            # dry run
./consolidate_external_diagnostics.py --revert {root}/move_manifest.jsonl --execute
```

Two things a revert does not restore, both intentional: export residue
(`Thumbs.db`, AppleDouble `._*` sidecars), which carries no information; and the
originals of files copied out of a git checkout, which were never moved.

Moves within one filesystem are renames, so consolidating 216 GiB costs no disk
space and takes seconds. Sources on another volume are copied and hash-verified
before the original is released. Sources inside a git working tree are always
copied, never moved — a tracked file leaving its repository shows up as a
deletion in a repository this tooling has no business editing.

## Usage

```bash
./inventory_external_diagnostics.py --output inventory.json --report -
./consolidate_external_diagnostics.py --inventory inventory.json --root "$VAFT_FILEDB_DIR"
./consolidate_external_diagnostics.py --inventory inventory.json --root "$VAFT_FILEDB_DIR" --execute
./ingest_external_diagnostics.py --root "$VAFT_FILEDB_DIR" --diagnostic soft_x_rays
```

`--only` restricts consolidation to named diagnostics; `--shot`, `--limit` and
`--format` restrict and shape ingest. Routine ingest never reads
`camera_visible_fluctuation`; `--include-fluctuation` is the deliberate override.

## Packing soft X-ray records

A digitizer CSV spends ~20 bytes of text on each float64 sample, and the samples
are already-processed floats, so the int32 narrowing that shrinks camera
products has nothing to reclaim here. `python -m vaft.cli sxr-pack` writes a
lossless HDF5 container `digitizer_{daq}_{shot}.h5` beside each CSV instead
(`vaft.database.digitizer_hdf5`): float64, one chunk per channel, shuffle +
gzip, 27--30 % of the CSV and 20--40x faster to load.

```bash
python -m vaft.cli sxr-pack --root "$VAFT_FILEDB_DIR/legacy/soft_x_rays" --dry-run
python -m vaft.cli sxr-pack --root "$VAFT_FILEDB_DIR/legacy/soft_x_rays" --jobs 4 --delete-csv
```

The container regenerates the CSV byte for byte (`restore_csv`), and a
container is renamed into place only after that regeneration matches the
source's sha256, so `--delete-csv` never removes a CSV that is not recoverable.
A CSV that does not follow `sample_v3.py`'s exact text (`repr` floats, `,`,
`\r\n`), or does not parse, is logged and kept. Each shot's `provenance.json`
records the source CSV's size and sha256 under `containers`, written before the
CSV is removed. The run is restartable; outcomes go to
`{root}/_sxr_pack_log.jsonl`.

The `soft_x_rays` mapping prefers the container at every location it searches
and falls back to the CSV, and reads the CSV with pandas' round-trip parser, so
both give bit-identical arrays. Deploy a VAFT that reads containers to every
consumer of an archive *before* running `--delete-csv` on it.

The layout -- one `/data` dataset in the CSV's own `(channels, samples)`
orientation, source record in root attributes -- is meant to be publishable
unchanged to an HSDS raw domain, where a reader could fetch one channel's
chunks instead of a whole record.

## Replication

Only `legacy/` goes to the server:

```bash
rsync -a --partial --exclude='._*' --exclude='Thumbs.db' \
  "$VAFT_FILEDB_DIR"/legacy/{soft_x_rays,camera_visible,camera_visible_fluctuation,shotlog,barometry_pig} \
  vestuser1:/srv/vest.filedb/legacy/
```

From a Mac, add `--iconv=utf-8-mac,utf-8`. macOS hands back Korean file
names decomposed (NFD) -- on the exFAT archive too -- and Linux treats NFD and
NFC as different names, so without it `legacy/shotlog/input/other/복사본 …` and
the session documents of sheets named `…밤-HI` land under names the manifest
does not use, and the next sync re-sends them as new files. Needs rsync 3
(Homebrew); the system `openrsync` has no `--iconv`. The ShotLog products are
built locally and synced as `omas/shotlog/` too, since the server's
production checkout does not yet carry the mapping.

## What the archive holds, and what it costs

Measured after the first full pass:

| | shots | ingested | products |
|---|---|---|---|
| `soft_x_rays` | 200 | 188 | 34 GB |
| `camera_visible` | 483 | 398 | 231 GB |
| `camera_visible_fluctuation` | 52 | reserved | — |

Failures are recorded per shot in `omas/{tree}/ingested_shots.json` with a
reason. They are data properties, not tooling faults:

- **12 soft X-ray shots** (39217, 39260, and the run 39606–39615) have ragged
  digitizer CSVs — a row part-way through the file has a different column
  count from the header row. The mapping rejects them, correctly.
- **85 camera shots** have no non-dark frames at all: the camera was armed but
  recorded nothing visible.

Camera frame selection compares each frame with the shot's own dark level, not
with a fixed 35 DN. The convention is in the data access guide
(`docs/_guide/Machine_mapping.md`, "camera_visible"). Re-exported frames sit
about 20 DN brighter, and the fixed level kept whole recordings. Products built
under the fixed level read `fixed-v1` in their comment.
`audit_camera_visible_frames.py` lists which products disagree with the
current rule. It also lists the cross-checks: HSDS, replication and the plasma
current window.

Coverage is thinner than the raw frame counts suggest, in both diagnostics.
Dark-frame rejection keeps a median of 41 frames per camera shot, and 179 of
the 200 soft X-ray shots were recorded on one digitizer rather than two, so
they yield 40 channels instead of 128. Both numbers are in each shot's
manifest; judge the archive by those, not by directory size.

## Known limits

- Camera IDS products are eight times larger than they need to be on disk:
  `vfit_camera_visible_dynamic` stores 8-bit frames as int64. 231 GB where
  ~29 GB would do. This is a *storage* cost only — the raw frame list stays
  uint8 during the build, and peak memory for the largest shot (38769, 2167
  frames at 1024×1280) measures 2.75 GB.
- Publishing needs the shot folder to exist on the server first, and `hstouch`
  returns 403 for a normal account, so provisioning is an admin action.
- Shots 26576, 26757 and 29770, which the fluctuation-analysis acceptance
  list (#161) names as required, are not
  present in any local source. 27134 and 32308 are, at 50 kfps.
- Seven camera directories have a `_bmp.txt` that is a filesystem index record
  rather than text; their frames cannot be dated and they are held for review.
- Header parsing in `camera_visible` is positional — `Frames` is pinned to line
  16, `Top Frame` to line 75 — so a header that deviates in layout fails rather
  than degrading. The inventory scanner reads the same file by field name; that
  disagreement is how the seven corrupt headers were found.
