# #207 history rewrite rehearsal, 2026-12-06

**Rehearsal only.** A disposable `git clone --mirror` of `VEST-Tokamak/vaft` was rewritten locally and then deleted. The numbers below are from the final run on develop `180999ce9`. Nothing was pushed, no remote ref, tag, LFS object or Release was touched, and GitHub Support was not contacted. The procedure is in [`../history_rewrite_runbook.md`](../history_rewrite_runbook.md).

## Result

> **Owner decision 2026-12-08** ([#207 comment](https://github.com/VEST-Tokamak/vaft/issues/207#issuecomment-7508774314)): one rewrite, at **scenario B**. The 44 `needs_archive` blobs are archived on `history-archive-v1` ([`archive_lock.yaml`](archive_lock.yaml), uploaded and verified 2026-12-08; all 255 candidates are now scenario A). The two earlier plain-Git `brzgfc.dat` generations are retired. The gh-pages backups are deleted in the rewrite. The B blob set below is unchanged by this decision. Only the statuses move: `archived` once the archive is published, `retired` for `brzgfc.dat`.

Scenario A was re-measured on `develop` `106e56f24` (third mirror, 2026-12-06), after the owner decisions of 2026-12-06, #2636 (EFIT lock `published`) and #2637 (the ten `vaft/data/legacy` references published on `samples-v1`). The scenario B blob set did not change: the same 255 blobs, because the decisions and the new locks only move blobs from B to A. So B was not rerun. Its figures are from the first mirror at `180999ce9`, whose cloned pack was 3,146,834 KiB.

| | Before (cloned pack) | Scenario A | A without the sample decision | Scenario B |
| --- | ---: | ---: | ---: | ---: |
| What is removed (measured 2026-12-06, before the 2026-12-08 decision) | – | 209 blobs: 102 published (19 `samples-v1` sample assets, 78 `samples-v1` legacy assets, 5 `efit-baseline-v1`) + 107 retired by decision (97 superseded sample bytes, 7 earlier EFIT LFS pointers, 3 legacy) | 112 blobs: A minus the 97 of decision `samples-superseded-reference-ids` | 255 blobs: A + every `needs_archive` and `efit_baseline` item; `backup/gh-pages-20261021` and tag `archive/gh-pages-develop` deleted |
| Packed, all refs incl. `refs/pull/*` (`size-pack`) | **3.00 GiB** (3,142,052 KiB) | **797 MiB** (816,471 KiB), −74.0 % | 2.20 GiB (2,305,174 KiB), −26.6 % | **382 MiB** (391,061 KiB), −87.6 % |
| Fresh `git clone --no-local` (branches + tags only) | ≈ 3.0 GiB | **778 MiB** (797,146 KiB) | 2.18 GiB (2,285,948 KiB) | **363 MiB** (371,752 KiB) |
| Commits rewritten | – | 6,642 of 6,642 | 6,642 of 6,642 | 6,237 of 6,237 (gh-pages backup history dropped) |
| Refs changed | – | 32/32 branches, 12/12 tags, 1,347/1,347 pull refs (1,322 PRs) | same | 34 branches + 1 deleted, 11 tags + 1 deleted, 1,349 pull refs (1,320 PRs; first mirror) |
| Stripped ids still present after gc | – | 0 | 0 | 0 |
| `develop` / `main` tree change | – | 103 / 103 deletions (19 sample files, 5 EFIT tables, 79 legacy files); 0 modified, 0 added | same 103 | 103 / 103 deletions; 0 modified, 0 added |
| `filter-repo` / `gc --aggressive` time | – | 22 s / 198 s | 30 s / 272 s | 7 s / 53 s |

**The sample decision on its own** (`samples-superseded-reference-ids`, [#207 comment](https://github.com/VEST-Tokamak/vaft/issues/207#issuecomment-7448340355)): 97 blobs, 2.44 GB raw, 75 representation and 22 source blobs. Measured as the difference of the two A runs, it is **1,488,703 KiB (1.42 GiB) packed**. Their size in the cloned pack is 1,481,369 KiB, close to policy §4.1's ≈ 1.46 GB estimate. None of them is at a tip, so the decision deletes nothing from a current tree. The EFIT decision ([#207 comment](https://github.com/VEST-Tokamak/vaft/issues/207#issuecomment-7450145331)) removes only 7 pointer blobs from Git, under 1 KiB in all. Its ~317 MB are LFS objects, which leave GitHub only through Support (runbook §8).

**A and B now delete the same files from `develop` and `main`.** Everything B adds beyond A is history-only: retired layouts, superseded wheel projections, one unattributed source blob, two earlier plain-Git `brzgfc.dat` generations, and the gh-pages backups. That comes to 391 MiB of candidate bytes plus 245 MB of gh-pages backups.

**How much of this is the repack?** The aggressive repack also shrinks unchanged history. No unfiltered control repack was run, because it needs about 6 GB of scratch space and the shared disk was too full. Instead, subtract the candidates' packed size in the cloned pack: 3,142,052 − 2,000,307 (A) = 1,141,745 KiB would be expected before repacking, against 816,471 KiB measured. About 320 MiB of A's gain, as in the first rehearsal, and about 113 MiB of B's would therefore come from repacking alone. GitHub repacks on its own schedule, so the lasting effect of the purge is the candidate size: 1.91 GiB for A, and 2.29 GiB packed plus the 245 MB gh-pages backups for B.

**Pull refs.** All scenario packs above still contain the rewritten `refs/pull/*`, because the mirror copy rewrites them. On GitHub they are read-only and keep the **old** objects until GitHub Support garbage-collects the repository (runbook §7). The fresh-clone row is what a collaborator downloads once the branches and tags are pushed.

## Method

- Mirror: `git clone --mirror https://github.com/VEST-Tokamak/vaft.git`, updated to develop `180999ce9` (after #2635 recorded the Q1 decision), main `548d12d2e`. Refs: 35 branches, 12 tags, 1,349 pull refs. The final A runs used a fresh mirror at develop `106e56f24`: 32 branches, 12 tags, 1,347 pull refs. `git filter-repo` 2.47.0 (`a40bce548d2c`) in a scratch venv, git 2.55.0.
- Candidates: [`purge_candidates.json`](purge_candidates.json), generated by `workflow/data_asset_audit/purge_candidates.py` from `release_lock.yaml`, `baseline_lock.yaml`, `legacy_release_lock.yaml`, `legacy_registry.json`, [`retirement_decisions.yaml`](retirement_decisions.yaml), every historical sample manifest, and the audit's asset groups. Scenario A = statuses `published` + `retired` + `archived`; B = A + `needs_archive` + `blocked_owner` + `efit_baseline`. Since 2026-12-08 the two plain-Git `brzgfc.dat` are `retired` (A: 211 blobs, B remainder: the 44 archive blobs).
- Rewrite: `workflow/data_asset_audit/rehearse_history_rewrite.py` copies the mirror (APFS clone), deletes every path whose new content is a candidate blob (`--commit-callback`), runs `reflog expire --expire=now --all` and `gc --prune=now --aggressive` (`pack.windowMemory=256m`, `pack.threads=4`), measures, then clones the result with `--no-local --no-checkout`. Raw results: [`rehearsal_A.json`](rehearsal_A.json), [`rehearsal_B.json`](rehearsal_B.json), and [`rehearsal_A_without_samples_decision.json`](rehearsal_A_without_samples_decision.json) (`--exclude-decision samples-superseded-reference-ids`, to measure that decision alone). The new SHAs in them are rehearsal-only: history keeps moving, so the real rewrite produces different ones.

## Findings that change the plan

1. **`--strip-blobs-with-ids` silently restores old versions.** The first pass used it. On the rewritten `develop`, `vaft/data/samples/39915/imas.nc` was still there: a *different, earlier* blob, of the same size, that does not match the manifest. `filter-repo` drops the change that writes a stripped blob, so the path keeps whatever its parent had. Both scenarios were rerun with a callback that turns such a change into a deletion. A tree comparison of `develop` and `main` before and after now guards against this: deletions of candidate paths only, nothing modified or added. The runbook forbids `--strip-blobs-with-ids`.
2. **Every commit SHA changes**, not only those after the first purged blob. `filter-repo` drops commit signatures (GitHub signs its web merges, and nearly all history descends from one). It also rewrites hashes quoted in commit messages; the gh-pages commits quote `develop`/`main` SHAs. Signed commits lose GitHub's "Verified" mark. The commit-map is therefore the only link from any old SHA to its new one (§Provenance).
3. **`main` blocks scenario A as it stands.** `main` (0.9.0, `548d12d2e`) holds at its tip the same 19 published sample files, 5 EFIT tables and 79 legacy files as `develop`, but has no resolver and no `vaft data fetch`. A rewrite removes them from `main`'s tree too. Either `main` first gets a release carrying #2329/#2331, #2637 and #2639, or the rewrite waits. Protecting `main`'s tip would protect those 102 blobs, because blob ids are global. Scenario A would then still remove the 107 retired blobs (1.44 GiB in the cloned pack), none of which is at a tip.
4. **EFIT and legacy consumers.** A deletes `vaft/data/efit/{brzgfc.dat,*.ddd}` and 79 files of `vaft/data/legacy/` from `develop` and `main`. Two of the legacy blobs, the 45531 SXR CSVs, count as published only through the containers that restore them. Both restore byte-exact: verified 2026-12-06 on containers whose SHA-256 equals the published assets' (runbook P5). The EFIT consumers moved in #2639, which merged into `develop` as `1a358681b` after this run (the tables and LFS rules are out of `develop`'s tree). `main` still needs a forward-port of #2639 or exclusion from tree deletion (runbook P6). #2637 published the legacy references and added their resolver. The 83 core failures below (legacy consumers) were measured before #2637 and were not re-run on its tree. The two earlier plain-Git `brzgfc.dat` generations (4.0 MB packed) are not named by the EFIT decision and stay `efit_baseline` (B).
5. **A is now nearly all of the gain.** A removes 1.91 GiB of the 2.29 GiB B removes, and the same 103 files from the current trees. Its fresh clone (778 MiB) fits under GitHub's 2 GiB single-push limit. A later B rewrite would remove only 391 MiB more, plus the gh-pages backups, at the cost of a second re-clone and a second SHA change. Running one rewrite at A is now the practical choice. B's remainder can wait for a decision on the retired layouts and wheel projections (runbook §1).
6. **Remaining after B** (largest blobs): notebook outputs (decision backlog, 276 MB of history), the kept wheel projection (`wheel_samples/39915`, 19 MiB), `docs/assets` media, `workflow/**/*.xlsx` results. There is also one unassigned retired file: `vaft/data/omas_sample-checkpoint.json` (28 MB raw, 4.6 MB packed, 2025-02), which no asset group or registry covers. It is not a candidate until it is classified.

## Verification on the rewritten `develop` (scenario B)

Run on a worktree of the rewritten `develop` from the first B run (develop `1c1fdc006`; the final run at `180999ce9` deletes the same 103 paths). `PYTHONPATH` was set to the worktree, so the main checkout's editable install was not imported:

| Check | Result |
| --- | --- |
| `python -m vaft.data.sample_release --check` | pass (lock matches every manifest without the bytes) |
| `footprint_guard.py --base <old develop> --head <old develop + new tree>` | pass: 103 changed paths, all deletions |
| `vaft data fetch` into an empty `VAFT_CACHE_DIR` | 19 available, 0 unavailable; 456 MB downloaded from `samples-v1` and hash-verified (68 s) |
| `VAFT_OFFLINE=1 pytest -m "core and not perf" -n 2` | 18,574 passed, 2,838 skipped, **83 failed** (37 min). All 83 are legacy payloads that B deletes before their consumers move: `test_legacy_registry.py` (79 × recorded identity + 1 × every file registered) and `contracts/test_models_uncertainty.py` (3, reads `shot_44740.json.gz` by a cwd-relative path). No sample or EFIT test fails. |
| `python -m build` + `python test/verify_dist.py` | wheel 18.7 MB, verified; **sdist fails**: `missing required files: vaft/data/samples/39915/omas.json.gz` |

Both were blockers when measured, and both now concern scenario A too:

- **Legacy consumers** (now A and B): when measured, these tests read the payloads from the tree. #2637 (merged after this run) publishes the references and resolves them; re-run the core selection on the day to confirm the 83 are gone.
- **sdist requirement** (A and B): `test/verify_dist.py` lists `samples/39915/omas.json.gz` in `REQUIRED_FILES`, which the sdist must contain. The wheel gets it from `setup.py`'s `wheel_samples/39915` swap, but the sdist takes it from the checkout. CI passes today only because `core-test`/`tdst_gate.sh` restore the bytes before `python -m build`. After the rewrite, `package`, `release-pypi.yml` and the merge gate fail unless the sdist requirement changes (ship `wheel_samples/39915` only, which the build hook reads anyway) or the build restores the file first. This belongs to #2331, before any rewrite.

Scenario A now deletes the same 103 files from `develop` as scenario B, so the B verification above covers A's tree, with one caveat: it was run before #2637 and #2639, which move the legacy and EFIT consumers. Re-run it on the day (runbook §4). A's sdist fails the same way as B's.

## Provenance

[`provenance_B.json`](provenance_B.json) (`workflow/data_asset_audit/rewrite_provenance.py`) scans the text files of today's `develop` for commit SHAs: every 40-hex token, and 7–12-hex tokens next to a commit/sha/rev key. It resolves them against the pre-rewrite mirror and maps them through scenario B's commit-map:

| Where the SHA is cited | Commits | Rewritten | Not in commit-map |
| --- | ---: | ---: | ---: |
| sample manifests (`source.git_commit`, `vaft_commit`) | 8 | 8 | 0 |
| docs | 33 | 33 | 0 |
| test | 7 | 7 | 0 |
| vaft, workflow, notebooks, README | 6 | 6 | 0 |
| **distinct** | **49** | **49** | **0** |

Another 119 SHA-like tokens name no commit of this repository: blob ids in manifests, commits of other repositories (external codes), ambiguous prefixes. They are not affected by the rewrite.

All 12 tags (`v0.5.0`–`v0.9.0`, `samples-v1`, `efit-baseline-v1`, `docs-media`, `archive/gh-pages-develop`) point at rewritten commits. Records outside the repository also cite old SHAs: HSDS/FileDB products (`code.commit`, `_summary_provenance` revisions), PyPI sdists, and issue and PR text. They resolve through the published commit-map, and through the pre-rewrite bundle for the objects themselves (runbook §5). Abbreviated SHAs in prose that sit next to no key are not scanned. They resolve the same way, by prefix lookup in the commit-map.
