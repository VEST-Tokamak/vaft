# VAFT data storage policy

Status: **proposed** under #2307, for approval on #2304. Evidence: [`inventory.yaml`](inventory.yaml) and [`measurements/2026-11-25.json`](measurements/2026-11-25.json).

> Version scientific references, regenerate reproducible artifacts, cache reusable data, and keep Git focused on source code and lightweight metadata. (#2304)

## 1. Principles

1. **One authoritative location per asset, plus at most one disposable cache.** The authority is where the asset's identity is defined and from which it can be recovered. A cache can be deleted at any time without losing information.
2. **Identity is the manifest, not the shot number.** A reference is named by its `reference_id`, which carries source kind, lineage and version, together with the SHA-256 of every stored file. Two products of the same shot with different lineage are different references (#1712).
3. **A manifest identifies an artifact; it does not prove scientific equivalence.** Regenerating an artifact from the same inputs does not replace the published one until a stated comparison has passed (§5.3).
4. **History is a store too.** For superseded samples and earlier table generations, Git history is today the only copy. Nothing leaves history unless it is archived first, or unless it is retired by a decision recorded on #207 (§4).
5. **Size alone never justifies deletion.** An asset whose role is unclear stays where it is, in the decision backlog (§8), until it has been classified.
6. **Git keeps what has meaningful revision history.** Source code, configuration, manifests and small fixtures belong in Git. Large compressed files do not, because Git can neither diff nor delta them. Each new version costs about its full size: the sample source products pack at 97 % of their raw size.

## 2. Categories and placement

| Category | Authority | Cache | Groups (inventory id) |
| --- | --- | --- | --- |
| Canonical source/configuration | Git | – | `samples.shot.manifests`, `efit.inputs`, `efit.table_records`, `data.geometry_config` |
| Lightweight offline fixture | Git (and the wheel where listed) | – | `samples.wheel_projection`, `samples.shot.pinned_parts`, `samples.tables`, `efit.gfile_fixtures`, `data.small_fixtures`, `notebooks.data`, `test.fixtures` |
| Versioned scientific reference | GitHub Release asset, pinned by manifest + lockfile | `VAFT_CACHE_DIR/references/samples/`, `…/references/efit-baseline/` | `samples.shot.representations`, `samples.shot.sources`, `efit.green_tables_lfs`, `efit.generated_tables_plain` |
| Independent historical validation reference | Archived Release asset (or Git while it stays small) | `VAFT_CACHE_DIR/references/` | `samples.kinetic_efit`, `history.retired_layouts`, superseded sample versions, earlier EFIT table generations (§4) |
| Regenerable calculation artifact | The generator inputs in Git; the outputs are not stored | `VAFT_CACHE_DIR/generated/efund/` | EFUND tables for any identity other than the baseline |
| Persistent experimental/computational data | FileDB / HSDS | HSDS local cache (#964, #2317) | complete pipeline products (not in the repository) |
| External public dataset | Upstream source, pinned in `vaft/data/public` | `VAFT_PUBLIC_DATA_DIR` or `VAFT_CACHE_DIR/public` | registry only in the repository |
| Documentation media | #2117 (docs-media release, gh-pages) | – | `docs.media`, `history.gh_pages_current`, `history.gh_pages_backups` |
| Repository legacy directory | Git for registered runtime text resources; the rest follows its role (§10) | – | `legacy.raw_fixtures`, classified per file in [`legacy_registry.json`](legacy_registry.json) |
| Decision backlog | unchanged until decided | – | `samples.shot.stage_products`, `notebooks.outputs`, `workflow.results` |

Cache paths are the names #2317 proposes. The resolver itself is #2317's job.

The EFIT baseline is a **reference**, not a cache entry, even though EFUND could regenerate it. #695 showed that two table generations reconstruct differently.

### Size rule for new files

A new file of **5 MB or more**, or a set of files adding 5 MB or more to one directory, needs a category before it is committed. If it is a reference or a regenerable artifact, it goes to its Release or cache route rather than into Git. #207 adds the preventive check, a pre-commit and CI size guard with an explicit allow-list, together with the history rewrite.

The threshold is a starting point. Most fixture files are well under it. The exceptions are already in Git: `wheel_samples/39915` (`imas.nc` 10.7 MB, `omas.json.gz` 10.1 MB), `constraint_points.csv` (6.1 MB) and the 48224 kinetic files (6.9 MB in total). The allow-list names them.

## 3. Reference samples

### 3.1. What exists (develop f878d31ae)

`inventory.yaml` → `samples` checks every SHA-256 each manifest pins: representations, sources, configuration, the 45531 digitizer CSVs and the 48224 k-/g-files and equilibria. All 49 pins that resolve to a file in the tree match. Five pins name something outside the repository: `$EFITHOME/bin/efit`, or a FileDB raw dump.

The other pinning manifests are checked too (`inventory.yaml` → `pinned_manifests`). `39915/mhd_stability/manifest.yaml` (14 pins), `test/data/consolidation/case_manifest.yaml` (33) and the Tier A snapshot (2) match. `vaft/data/unified/vest_diagnostics/manifest.yaml` records SHA-256 values for 11 *source code* files (`vaft/machine_mapping/*.py`, `vest.yaml`) that have changed since the fixture was built. That is provenance drift, not data corruption, and it is #2331's to decide whether the fixture or the record is refreshed.

| Shot | `reference_id` | Source kind | Representations | Directory | Pins matched |
| --- | --- | --- | --- | ---: | ---: |
| 39915 | vest-39915-until-efit-v5 | not recorded | omas (wheel variant swapped in), imas | 77.5 MB | 7 (+1 external) |
| 40600 | vest-40600-camera-fluctuation-v2 | camera-fluctuation-sample | omas | 21.3 MB | 1 (+1 external) |
| 41524 | vest-41524-pipeline-full-imas-v6 | pipeline-until-efit | omas, imas | 105.3 MB | 8 (+1 external) |
| 41672 | vest-41672-pipeline-full-imas-v6 | pipeline-until-efit | omas, imas | 114.9 MB | 8 (+1 external) |
| 42962 | vest-42962-pipeline-full-imas-v1 | pipeline-until-efit | omas, imas | 124.7 MB | 9 |
| 45531 | vest-45531-fluctuation-v2 | fluctuation-diagnostics-sample | omas | 45.9 MB | 3 (+1 external) |
| 48224 | vest-48224-kinetic-300ms-v2 | kinetic-profile-sample | omas | 1.5 MB | 13 |

All use IMAS DD 3.41.0. 39915's manifest has no `source.kind`. The inventory records each manifest's `source.git_commit`, authority (`source.filedb_root`), `required_ids` where present, and consumers per shot. It does not record IDS occurrence coverage or validation state, because the manifests do not carry them in a common field. #1712 owns adding them.

### 3.2. Rules

- **Placement (decided in #2328).** The representations (`omas.json.gz`, `imas.nc`) and every `source/` file of at least 1 MiB (the pre-EFIT source products and DAQ dumps) move to assets of the `samples-v1` Release. Smaller `source/` provenance records (`pipeline-config.yaml`, the diagnostics and EFIT artifact manifests) and `manifest.yaml` stay in Git. The manifest is what `available_samples()` lists and what the resolver (#2329) verifies against.
- **The release lock.** `vaft/data/samples/release_lock.yaml` records every released file by `reference_id`, with its size, SHA-256 and asset name (`<reference_id>__<path with / as __>`, limited to `[A-Za-z0-9._-]` because GitHub renames other characters). It is generated (`python -m vaft.data.sample_release --write`), never hand-edited, and keyed by `reference_id`, not by shot or path. Entries are never removed: a superseded reference stays as `published` (still downloadable) or `withdrawn` (never uploaded; id reserved).
- **Sources are kept, not dropped.** `generation.canonical_source` is the input from which the representations are regenerated. A Release keeps them together. Being able to regenerate a representation does not make the published one disposable.
- **Immutability, enforced.** A published asset never changes. Changed bytes require a new `reference_id`. History shows that this was not followed: ten `reference_id`s, four of them current, name more than one version of a representation. So #2328 adds checks on the develop gate (`core-test`), against the target branch's lock:
  - **Across history.** A manifest change that alters a SHA-256 must also change `reference_id`.
  - **Across the tree.** No two manifests in the tree may give one `reference_id` different bytes.

  Each current reference is published under its current bytes.
- **The wheel projection has its own identity (done in #2328).** `wheel_samples/39915` is now `vest-39915-until-efit-v5-wheel`, with `projection_of: vest-39915-until-efit-v5`. Its files are recorded under `projections` in the lock and held to the same rules, and the generator (`generate_paired_sample.py`) derives the id. #2329 must resolve by `reference_id`: an installed wheel reports the `-wheel` id for shot 39915.
- **Packaged projection.** `setup.py` copies `wheel_samples/39915/{manifest.yaml, omas.json.gz}` over `samples/39915` in the wheel. `wheel_samples/39915/imas.nc` is repository-only. All three files stay in Git. `test/verify_dist.py` caps the wheel at 26 MiB (0.9.0 wheel: 18.1 MB).
- **Pinned parts move with their sample.** The 48224 manifest pins `efit_magnetic_server/*` and `equilibria/*` (`samples.shot.pinned_parts`). They move only if and when that sample moves.
- **Portfolio ownership.** This policy decides *where* bytes live. *Which* references exist, and which lineage they have, stays with #1712/#1718. Moving a sample to a Release must not change its content.
- **Per-shot stage products** (`39915/mhd_stability/*`, 12.5 MB in 15 files) stay in Git for now (#2328): they are not representations of the reference, they have their own manifest, and only four exceed 1 MiB. The §2 size rule applies to new ones; revisit if they grow.

## 4. Historical references

### 4.1. What history holds

| Kind | Content | Size (packed) |
| --- | --- | ---: |
| Superseded sample versions | 17 superseded `reference_id`s, plus earlier bytes of reused ids. All 120 representation versions recorded in manifests are still in history, some only under retired paths. | ~1.46 GB (1,876 MB of representations and sources in history, less 412 MB in the current tree) |
| Earlier EFIT table generations | 2026-07 packaged table (be3be688b, pre-#695) and the #695 regeneration (4d22d4484). 7 LFS objects, 317.4 MB, are not in today's tree; `ep129129.ddd` is unchanged since #695 and is part of the baseline. | LFS, outside the pack |
| Retired layouts | `vaft/data/omas/{39915,41524,41672}.json`, an IMAS HDF5 set under `vaft/data/imas/`, `vaft/data/{39915,39916,39917}.json`, `44740_imas_equilibrium.h5`, `packaging/wheel_samples/39915` | 261 MB |
| OMFIT-era kinetic reference | `vaft/data/kineticEfit` (48224), kept by #1718 as a historical validation reference | in the tree, 6.9 MB |

The measurement lists every item: `history.historical_sample_references`, `history.lfs_history` and `history.retired_paths`.

### 4.2. Rules

- **Archive first.** Before #207 removes an item from history, or before anyone deletes an LFS object, the item is either:
  - published as an *archived* Release asset, with a manifest recording its `reference_id` or table identity, its first commit and its SHA-256; or
  - retired by a decision recorded on #207, naming the item and the reason.

  Retirement is the exception. The default is to archive.
- **Not superseded until shown.** A retired layout counts as superseded only when its content is shown to be contained in a registered sample. 39916, 39917 (a confinement reference shot) and 44740 have no registered sample, so their files are historical references, not duplicates. `packaging/wheel_samples/39915` holds bytes that `vest-39915-until-efit-v1` recorded, so it is archived with that reference.
- **EFIT generations.** The pre-#695 table is the subject of #695's finding. Its identity record and comparison are kept in Git (`efit.table_records`: `workflow/efit_tables/reference/legacy-39915-129129.manifest.json`, `compare_bundled_vs_legacy-39915-129129.json`). Both earlier generations are archived with #2330, alongside the baseline but under a distinct archive tag, so nobody can mistake them for the baseline.
- **LFS server state is unverified.** All 11 historical LFS objects are in this machine's LFS store. Whether the LFS server still has the earlier ones was not checked. #2330 verifies this, and if needed uploads from a local store, before any LFS cleanup.

## 5. EFIT Green tables (EFUND)

### 5.1. Baseline identity and applicability

The baseline is the table set recorded in `vaft/data/efit/efund_table_manifest.json`, generated 2026-09-14 by `workflow/efit_tables/regenerate_legacy_table.py`:

| Field | Value |
| --- | --- |
| `label` | `vest-pre-43017-pf1906-129129-all-circuits` |
| `table.identity` | `e28142c72453c49c161839ea1d9be7f9e08f0aab8f8ece1d6da70c2fd4f80772` |
| Applicability | `machine.era` = `vest-pre-43017-pf1906`, `reference_shot` 43016, PF geometry 1906. The table describes all 10 PF circuits in 26 groups (#708), so any subset energised within the era needs no new table. |
| Machine inputs (`machine.static_inputs`, sha256) | coupling `1c391442762f…`, magnetics calibration `1f3566749fa2…`, magnetics geometry `e9e016cba28a…`, PF geometry `5d4d9e45a9fe…`, static geometry `2d3495f7cc39…` |
| Counts | nfcoil 530, nfsum 26, nvesel 950, magpri 64, nsilop 11 |
| `efund.config_sha256` | `b98479ce0d52…` (grid 129×129, R 0.05–1.2 m, Z ±1.5 m, `ifcoil=1 ivesel=1 igrid=1`, Gauss 8/10) |
| `efund.input` (`mhdin.dat` as run) | `af703884aa06…` |
| Executable (provenance, not identity) | `efund` build `4d10ed5-dirty`, sha256 `2d9ff9d7ed5b…` |
| Files (`table.files`) | `rv129129.ddd` 134.5 MB, `ec129129.ddd` 20.6 MB, `ep129129.ddd` 10.0 MB, `rfcoil.ddd` 15.6 kB (LFS); `brzgfc.dat` 6.9 MB, `mhdout.dat` 69 kB (plain Git) |

**The baseline is valid only for its era.** A shot outside `vest-pre-43017-pf1906`, for example one using the 2507 PF geometry, has a different identity. It never resolves to the baseline; it needs a generated table (§5.2, step 2).

Two recorded input hashes no longer match the files as shipped:

- `mhdin.dat` (#649): its `&incheck` block was replaced, and EFUND never reads `&incheck`.
- `VEST_static_geometry.json.gz` (#965): it now hashes `5a55c173fd60…`, not the recorded `2d3495f7cc39…`, because the limiter moved. This changed only the wall, which EFUND does not read.

The other four machine inputs still match. Both changes are recorded in the manifest. A whole-file identity would therefore never match the baseline again, even though the tables are unaffected. #2330's identity function must hash the *content EFUND reads* from each input (namelist groups other than `&incheck`; coil, vessel and diagnostic geometry, not the wall), and it must reproduce `e28142c7…` from today's files before anything relies on it.

### 5.2. Distribution

- The baseline set (all six files) is published **once** as a Release asset, with a lockfile entry (#2330). No other configuration is published. Earlier generations are archived separately (§4.2).
- Resolution order:
  - **Baseline identity** (`e28142c7…`): the published bytes win.
    1. A local copy whose SHA-256 matches `table.files`.
    2. Otherwise, download the baseline.
    3. A locally generated table substitutes only under §5.3.
  - **Any other identity:**
    1. A local table with exactly that identity.
    2. Otherwise, generate it with EFUND into `generated/efund/<identity>/`.
  - Otherwise, fail explicitly.

  This refines #2304 §3.3, which lists generation before download for every identity. Applied to the baseline, that order would let a regenerated table silently replace the published one.
- Generating a table requires a built `efund` (VAFT's install lives under `EFITHOME`) and a large stack (`ulimit -s` hard; it segfaults otherwise). It takes about 3 minutes (184.6 s for the baseline).

### 5.3. Substitution contract

There are two contracts, and they must not be merged:

- **Preservation.** The published bytes equal the current LFS objects. The SHA-256 values are in `table.files`.
- **Regeneration validation.** A locally generated table with the baseline identity may stand in for the baseline in a regression test only after a numerical comparison with a stated tolerance has passed and been reported. #695 showed that two table generations change EFIT reconstruction yield. Its follow-up showed that unrelated settings (`&incheck`) change acceptance counts, so the comparison must hold everything else fixed.

## 6. Local storage lifecycle

| Store | Lifecycle | Who may delete | Policy owner |
| --- | --- | --- | --- |
| FileDB (`VAFT_FILEDB_DIR`) | Persistent, authoritative pipeline products | Only through FileDB maintenance with provenance | FileDB |
| HSDS local cache (`VAFT_CACHE_DIR/hsds`) | Disposable, LRU-bounded (1 GiB default) | `vaft cache prune/clear` | #964, #2317 |
| Release references (`references/samples`, `references/efit-baseline`) | Disposable copies of immutable assets, verified by SHA-256 | Cache commands | #2317, #2329, #2330 |
| Generated EFUND tables (`generated/efund`) | Disposable, keyed by identity | Cache commands | #2317, #2330 |
| Public datasets (`VAFT_PUBLIC_DATA_DIR`) | Disposable copies of upstream data | Cache commands | #2317 |
| MCP artifact root (`VAFT_ARTIFACT_DIR`) | **Not storage.** An access boundary over user-owned files | Never deleted by VAFT | #2332 |

A cache may share a filesystem with FileDB. It is never derived from `VAFT_FILEDB_DIR`, and FileDB indexing, backup and replication must exclude it (#2317).

## 7. Manifest minimums

Every reference, historical reference or baseline asset that leaves Git records:

- logical ID and version (`reference_id` or table identity);
- source kind and lineage, with the generating commit;
- for an archived item, the commit it was first and last stored in;
- the generation command and its canonical input, with that input's SHA-256;
- IMAS DD version, where applicable;
- size and SHA-256 of every stored file;
- the Release tag and asset name, in the lockfile (#2328);
- retrieval and regeneration routes.

Server paths (`source.filedb_root`) are provenance for maintainers. #2328 decides whether the public catalog shows them.

## 8. Unresolved decisions

None of these may be treated as disposable before it is decided.

| Item | Size | Question | Proposed owner |
| --- | --- | --- | --- |
| `legacy.raw_fixtures` | 193.5 MB tree, 120 MB history | Classified by #2598 (§10); every owner question in [`legacy_registry.json`](legacy_registry.json) is decided (2026-12-06). The ten references are cleared for public Release (Q2), and every leaving file has a copy on the vestserver FileDB, named in its `filedb_copy` (Q3). `41514.h5` is retired without an archive (Q1); the four small MAT products become Release references (Q4); the superseded two-rate raw blobs are retired without an archive (Q5); the 45531 digitizer records are distributed as containers only (Q6). | #2598 |
| `notebooks.outputs` | 53.5 MB tree, 279 MB history | Notebooks keep normalized outputs on purpose. Each re-run stores a full new version (`conference_operational_space_atlas.ipynb`: 10 MB per version). Neither #2117 nor #2304 owns this. | new issue, or #2117 |
| `workflow.results` | 20.4 MB | Dated study outputs (`.xlsx`, `.csv`) next to workflows: results to publish, or fixtures? Some are provenance records. | unowned (new issue) |
| Release asset format | – | Decided for now in #2328: assets are published byte for byte as committed (gzip / netCDF), so their SHA-256 equals the manifest's. #1718's benchmark (xz OMAS JSON 2.2–2.9× smaller for 39915/45531, 1.5× for 41672) would need a loader change (`vaft/database/_local.py` reads only `.json.gz`) and new `reference_id`s. Revisit with #2329. | #2329 |
| Historical references (§4) | ~1.7 GB packed (1.46 GB superseded sample bytes + 0.26 GB retired layouts) + 317 MB LFS | For each item: archive, or retire with a recorded reason. | #2328 (samples), #2330 (tables), #207 (retired layouts) |
| gh-pages backups | 245 MB | `backup/gh-pages-20261021` and tag `archive/gh-pages-develop` hold the old site history. Keep, archive elsewhere, or delete? | #2117 |

## 9. Reconciled conflicts

- **#1718: "compact canonical bundles in Git LFS".** Superseded for *placement* by this policy. Git LFS stores every version whole, like Git, and adds a bandwidth quota. The organization exhausted it within four days in 2026-09, which is why `package-ci.yml` now restores LFS objects from an Actions cache. So no new LFS content is added, and #1718 step 5's "LFS layout" becomes the Release layout of #2328. #1718 keeps the portfolio and lineage decisions, including keeping 48224 as a historical validation reference. Its format benchmark carries over to §8.
- **#2117: documentation media.** `docs/assets`, the `docs-media` release and the gh-pages refs belong to #2117. This audit only measures them. The current `origin/gh-pages` is already one commit, with 5 MB not shared with code branches. The 245 MB is on a backup branch and an archive tag, so recovering it is a retention decision (§8), not a site-build change. Reference-sample Releases use their own tag namespace, separate from `docs-media`. If #2133 merges, they reuse its download and checksum code.
- **#964: HSDS cache lifecycle.** Unchanged. #2317 adds the shared root without changing the HSDS default path.
- **Retention vs #207.** #207 may purge only what this policy has placed outside Git, after #2331 has migrated the consumers and after §4.2's archive step. Items in §8 are excluded until decided.

## 10. Repository legacy directory

Added by #2598, whose decision the #2304 supervisor approved on 2026-12-05. That approval covers this section only; the rest of this document keeps its status above. The per-file record is [`legacy_registry.json`](legacy_registry.json), written by `workflow/data_asset_audit/legacy_registry.py` and checked by `test/domains/workflow/data_asset_audit/test_legacy_registry.py` (develop gate).

### 10.1. Roles

A file's role decides where it lives. Its format and size do not: a full raw record stays out of Git even when it is text, and a small binary product is still a product.

| Role | Meaning | Placement |
| --- | --- | --- |
| `raw_acquisition` | An experimental record as acquired: a DAQ dump or digitizer record, complete or a field subset | Authority: FileDB / the VEST archive. Distribution: a Release reference, if authorized |
| `processed_product` | Output of a processing or mapping step for one shot: fitted profiles, a mapped IDS, frame exports | A Release reference, or archived/retired if nothing reads it |
| `scientific_reference` | A processed product whose exact bytes another record pins by SHA-256 as an input: a reference set, a study, or a shipped fixture's manifest | A Release reference, with its pins unchanged |
| `runtime_resource` | A lightweight text table the library reads at run time: lookup, calibration or configuration | Stays in `vaft/data/legacy/` and ships in the wheel and sdist |
| `minimal_fixture` | A small, justified extract or synthetic file used only by tests | `test/data/`, with provenance and a size limit; not `vaft/data/legacy/` |
| `unknown` | The role is not yet established | Stays where it is; nothing moves until it is classified |

### 10.2. Rules

- **What may stay.** `vaft/data/legacy/` keeps only entries whose registry `retention` is `keep_in_git`. Each must be a `runtime_resource`, text (no NUL byte), and at most 5 MiB. A `minimal_fixture` belongs in `test/data/`, not here. Today that is four files, 0.83 MB: `sql_table.txt`, `diagnostic-trigger-settings.yaml`, `langmuir_probe_positions.csv` and `sxr_te_ratio_be_al.csv`.
- **Every file is registered.** A file in the directory that has no registry entry fails the develop gate. #207's guard reads the same registry to reject new binary payloads and full datasets in this directory, whatever their extension. That guard applies to the repository directory only, never to FileDB's operational `legacy/<diagnostic>/` archive tree.
- **Pinned bytes never change in place.** Payload entries carry `sha256_policy: pinned`, and the develop gate re-hashes them. Regenerated text resources carry `recorded`. The registry is refreshed together with the file, and the gate does not compare their bytes, because a Windows checkout may convert their line endings.
- **Destination by role.** Raw, processed and reference payloads go to Release references on `samples-v1`. They have no sample manifest, so their lock is the sibling `vaft/data/samples/legacy_release_lock.yaml`, generated from the registry by `python -m vaft.data.legacy_release --write`. It has the #2328 schema, asset names and status rules, and the develop gate checks it the same way. `vaft.data.legacy_release.resolve(name)` resolves a file through the #2329 checkout → cache → download order and cache namespace; #2331 moves consumers to it. There is no second cache or download path.
- **Exact bytes.** A partial raw archive is not equivalent to the complete FileDB dump or to a fresh SQL dump. `shot_45531.json.gz` is a 117-field subset of a 191-field dump. It is published under its own `reference_id`, never replaced by a re-dump.
- **Container instead of CSV, losslessly.** For the 45531 SXR digitizer records, the #1186 container (`vaft.database.digitizer_hdf5`) is the only distributed form (owner decision, 2026-12-06), at 29.6 MB instead of 102.6 MB. The manifest keeps the original CSV SHA-256 (`sxr_sources`). `verify_container(asset, expected_sha256=<CSV sha256>)` is the byte-exact restoration check, verified for both records on 2026-12-05. The container's own SHA-256 depends on when it was packed, so the lock pins it separately. No new format or converter is introduced.
- **Gates before removal.** A payload leaves Git only after all of these:
  1. its owner questions are answered: publication rights, an independent archive copy, and archive or retirement;
  2. its reference is published and verified (`publish_release.py`);
  3. #2331 has moved its consumers to the resolver. A required regression must fail, not skip, when the reference is missing;
  4. #207 removes it.

  A retired entry skips steps 2 and 3. `41514.h5` is the only one (Q1, decided 2026-12-06): #207 records the reason in the registry and removes it, with no archive and no publication.

  No history rewrite happens under #2598.

### 10.3. Classification (2026-12-05)

| Role | Files | Size | Examples |
| --- | ---: | ---: | --- |
| `raw_acquisition` | 4 | 125.0 MB | `digitizer_{17592,22577}_45531.csv`, `shot_44740.json.gz`, `shot_45531.json.gz` |
| `processed_product` | 68 | 60.9 MB | `41514.h5`, 66 camera frames and `39915_bmp.txt` |
| `scientific_reference` | 7 | 6.8 MB | `NeTe_Shot39915_v9_rev.mat`, `46051_NeTe.mat`, `CES_47514.mat`, `IDS_47518.mat` (EFIT reference set / consolidation case manifest), `47230_*_LID_1_100.mat`, `langmuir_probes_42699.json.gz` (source pins of the shipped unified diagnostics fixture) |
| `runtime_resource` | 4 | 0.83 MB | the four retained files above |

History holds 90 blobs (120.4 MB packed locally) for this directory: the 83 current files plus 7 earlier versions. Two of those are superseded raw archives with a defective fast timebase (21.6 MB), which the owner decided on 2026-12-06 to retire without an archive (Q5). The other five are small text generations of the trigger table and the SQL lookup.
