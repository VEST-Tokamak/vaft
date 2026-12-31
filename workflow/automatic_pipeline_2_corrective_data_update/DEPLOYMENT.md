# Deploying pipeline 2 and its worker

Pipeline 2 ingests diagnostic uploads and builds the Thomson lineage for shots that were processed earlier. This
document is about running it unattended: what must be in place, how the worker
decides what to run, and how to operate it. The pipeline itself is described in
[`README.md`](README.md) and `docs/_guide/Pipelines.md`; the routine pipeline's
[`DEPLOYMENT.md`](../automatic_pipeline_1_routine_data_processing/DEPLOYMENT.md)
still applies for everything they share (HSDS credentials, `hsload`/`hsget` on the
`PATH`, the FileDB layout, section 7's rule that one shot is replicated before
replication is enabled for all).

## 1. What must exist first

- **Pipeline 1's products for the shots.** The magnetic EFIT (`omas/efit/magnetic`)
  gives the equilibrium that maps Thomson, the geometry for the resistive estimate
  and the pressure for the inferred `T_i`; the diagnostics product gives the plasma
  onset for the transient charge states. A shot without them records the dependent
  stages as `unavailable`.
- **The uploads** in `external.data_root`: `Shot{n}_v{v}.mat` and the other Thomson
  names (`vaft.machine_mapping.thomson_scattering.thomson_file_shot` is the
  authority), and `CES_{n}.mat` or `IDS_{n}.mat` for the ions.
- **Interferometer LID** uploads use `{shot}_056789_LID.mat` (94 GHz) or
  `{shot}_ALL_LID.mat` (282 GHz). The worker watches `external.data_root` and its
  `legacy` and `interferometry` subdirectories. A run can also use the shot's
  archived inputs in FileDB. Each validated upload is archived by SHA-256 and
  a shot's product retains the native time axis of each available system.
- **EFIT** for the kinetic lineages: `$EFIT` or `$EFITHOME`, or `kinetic.executable`.
- **OPEN-ADAS ADF11 files** for the charge states of carbon and oxygen. They are
  fetched on first use, so a server without network access needs the cache warmed
  and `composition.adf11_cache_dir` pointing at it.

## 2. Configure the pipeline

The deployed pipeline configuration is merged over `config.yaml`, which supplies
every key it omits. State what you intend rather than inheriting:

```yaml
base_dir: ${VAFT_FILEDB_DIR}
layout: filedb
external:
  data_root: /srv/vest.diagnostic
  ces_options: ids
hsds:
  replicate: false          # turn on after the check in section 3
```

The worker refuses to start without `external.data_root` and with any layout but
`filedb`.

## 3. Check replication once before enabling it

`core_profiles` in `main` is owned by four stages that replicate one after the
other (`core_profiles`, `composition`, `ti_inferred`, `resistive_zeff`), each
replacing the IDS the previous one wrote; the Snakefile makes each wait for the
earlier stage's replication record. Before turning replication on for many shots,
replicate **one** shot to a scratch source, read it back, and confirm that it
carries `ion[]`, `zeff`, `t_i_average` (where inferred) and
`global_quantities.z_eff_resistive`, and that the measured `core_profiles` of a
shot whose composition was skipped is still intact. This is the same discipline as
section 7 of the routine deployment, and it is the one check no offline test makes.

## 4. The worker

```bash
cp corrective.example.yaml /srv/vaft/corrective.yaml    # outside the repository
$EDITOR /srv/vaft/corrective.yaml                       # first_shot, cores, paths, hold_file
vaft corrective-worker run --config /srv/vaft/corrective.yaml --once    # one cycle, then read it
vaft corrective-worker run --config /srv/vaft/corrective.yaml           # the service
```

**What a cycle does.**

1. *Recover* what a killed worker left running (its shots go back to pending,
   forced) and `--unlock` the workflow directory only if no Snakemake works in it.
2. *Scan* the upload directory. Each shot has a signature: its files' names, sizes
   and modification times. A shot not seen before, or whose signature changed, is
   pending. A scan that cannot read the directory is reported and the queue still
   runs.
3. *Run* the pending shots whose newest file is at least `quiet_seconds` old, up to
   `max_shots_per_run`, in one Snakemake call.
4. *Harvest*: read each stage's manifest, and with `hsds.replicate` its replication
   record, for the stages in scope. A nonzero Snakemake exit or timeout can
   trigger retries for the whole batch because manifests may be stale.

**A shot's state.**

| State | Meaning |
|---|---|
| `pending` | an upload is new or changed, or a retry is due |
| `running` | in the current run |
| `completed` | at least one stage produced a product |
| `unavailable` | every stage said so (`unavailable`/`no_output`); nothing to retry |
| `failed` → `pending` | a stage `failed`, or a manifest or replication record is missing or unreadable; retried, forced |
| `gave_up` | `max_attempts` runs still failed; a changed upload signature makes it pending again (fresh budget, forced), otherwise it waits for `retry` |
| `excluded` | an operator said never; survives a changed upload, and only an explicit `retry` of that shot clears it |

**Why a finished shot is forced.** A changed upload or a failed stage forces
the diagnostic generation rules and reruns their downstream dependencies.
A busy workflow lock or a requested stop releases the shots without counting an attempt.

**What it does not notice.** A change in *pipeline 1's* products. If the magnetic
EFIT of a shot is regenerated, its pipeline 2 products still describe the old one;
run `vaft corrective-worker retry --config corrective.yaml --shot N` only for each
affected, eligible shot to force it. Check `status` first: `retry` clears an
exclusion, so do not retry an `excluded` shot unless the operator intends to lift it.

## 5. One writer per shot

The routine worker and any regeneration of EFIT or the diagnostics write products
of the same shots. `master.h5` writes are serialised per `(source, shot)` by a lock,
so they cannot corrupt each other, but two jobs deciding what a shot's
products should be is still one too many. While a regeneration owns a shot range:

```bash
touch ${VAFT_FILEDB_DIR}/pipeline/corrective/HOLD    # the file named by hold_file
```

The worker keeps scanning and recording uploads and starts no run; remove the file
and everything pending runs. `first_shot` and `last_shot` bound the range the
worker owns at all.

## 6. Operate

```bash
vaft corrective-worker status --config corrective.yaml                 # counts, and what needs attention
vaft corrective-worker status --config corrective.yaml --shot 48226 --json   # state, stages, events
vaft corrective-worker retry   --config corrective.yaml --shot 48226   # fresh budget, forced
vaft corrective-worker exclude --config corrective.yaml --shot 48226 --reason "wrong file"
```

`--config` may be replaced by `$VAFT_CORRECTIVE_WORKER_CONFIG`. Without `--json`,
`status --shot` prints the state and stages only, not the events. `retry` acts on a
known, non-running shot: it resets attempts, clears an exclusion and forces the next
run; it refuses unknown or running shots. Retry shots one at a time for a stated
reason, never as a blanket sweep. A retried shot still waits while `hold_file`
exists; do not retry a shot another writer owns (section 5).

**Interrupted LID/HXR updates.** When publishing a new successful result, the
generator replaces the ODS product first and the stage manifest (metadata) second.
Each replacement is atomic on its own. An interruption can leave the pair
mismatched. LID may first archive new uploads by SHA-256. Reusing a verified LID
product skips both replacements. Trust a product
only when its stage manifest says success and its `output` name and SHA-256 and its
provenance match the file on disk. A `failed` or `unavailable` stage may leave older
files in place; never judge them by modification time. Rerun LID only after verifying
which inputs are missing or supplying explicit replacement MAT files; if coverage
cannot be established and no manifest binds a success, provide both the 94 and 282 GHz
files. The corrective HXR product stays in FileDB; its June 2020 histogram is
uncalibrated counts, not physical radiance. A recorded `retained_input` describes a
retained product, not a new success. `retry` reruns from current inputs; it does not
restore uploads.

`status` reads the state file read-only, so it is safe while the service runs. Each
run keeps its exact Snakemake configuration and log under `log_dir/runs/<run_id>/`.
As a service, run it under the account that owns the FileDB and has the HSDS
credentials, with `Restart=on-failure`; the worker holds a lock on its state file
and a second one refuses to start.

## 7. Limits worth knowing

- **No disk guard.** Unlike the routine worker it does not pause on low free space.
  Its products are small (JSON ODS), but the kinetic lineages leave EFIT work
  directories while they run.
- **Optional figures.** With `plots.enabled`, the corrective interferometer plot
  manifest records a skipped overview if a valid channel 0 trace has only one
  sample or materially nonuniform spacing. Its spectrogram needs uniform sampling.
  Native times are preserved. Rendering errors still fail the Snakemake rule.
- **A shot with no composition gets no inferred `T_i`.** The ion density is half of
  the formula, so it is not guessed with `n_i = n_e`. That includes shots whose
  transient composition could not be timed (no diagnostics product).
- **The resistive `Z_eff` is one number per discharge window**, written at every
  usable kinetic slice, and only when the fit is not on a bound.
