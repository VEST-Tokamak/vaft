# Repository footprint guard (#207 prevention)

The [storage policy](storage_policy.md) (#2304, approved 2026-11-25) says what belongs in Git and where everything else goes. Its §2 size rule is enforced by [`workflow/data_asset_audit/footprint_guard.py`](https://github.com/VEST-Tokamak/vaft/blob/develop/workflow/data_asset_audit/footprint_guard.py), which runs as the `footprint` job of `Package CI` and is one of the jobs behind the `merge-gate` status that `develop` requires. This page is the guard's contract for people and for coding agents. The purge of existing history is the other half of #207 and is not done here.

## What it judges

The guard judges **one diff**, never the tree. A file already in the repository, however large, does not fail a pull request that does not touch it. Deleting a file never fails.

| Rule | A pull request fails when it | Exception |
| --- | --- | --- |
| `large-blob` | adds or modifies a file of **5 MB** (5,000,000 bytes) or more | an allow-list entry for that exact path with `max_bytes` at least the new size; `notebooks/**/*.ipynb` are judged by the #2597 notebook output budget instead, once `notebooks/_clean_outputs.py` defines it |
| `lfs-pointer` | adds or modifies a Git LFS pointer | none: no new LFS content |
| `lfs-rule` | adds a `filter=lfs` line to any `.gitattributes` (or moves one to another directory) | none |
| `directory-growth` | grows one directory, counted with its subdirectories, by 5 MB or more net (added minus removed bytes) | an allow-listed directory budget (`max_growth_bytes`) |
| `legacy` | adds or modifies a file under `vaft/data/legacy/` that is not a registered lightweight text resource, is over its registered size, or is binary | registration in the legacy registry, reviewed in the same PR |

Details that decide edge cases:

- **Regeneration counts.** Modifying a tracked large file stores a full new blob in history (compressed samples barely delta), so it is judged like an addition, even at the same size.
- **Pure renames are free.** A rename that keeps the blob adds no bytes and passes the size rules. A rename with an edit is judged as new content. A rename *into* `vaft/data/legacy/` is judged by the legacy rule.
- **Directory growth is net.** Replacing files in a directory with files of the same total size passes. A file that already failed `large-blob` is not counted again in its directories, and only the deepest offending directory is reported.
- **Known limit: churn under the threshold.** Regenerating many tracked files of just under 5 MB each adds their full size to history while the net directory growth stays near zero, so the guard passes it. Reviewers catch that case; a history-growth rule would be a separate policy decision.
- **Mode-only changes and submodules.** A `chmod` stores no new blob and passes. A submodule stores no blob here and passes the size rules, but is rejected under `vaft/data/legacy/`.
- **Base.** In CI the checkout is GitHub's merge commit and the guard compares it with its first parent, the base tip: exactly what merging would add. Locally, `--base X --head Y` uses the merge base of `X` and `Y`, so progress on the base branch is never blamed on the PR; when a shallow clone has no merge base the guard exits 2 rather than guess.
- **The registries are read from the head side.** A PR that needs an exception adds its entry in the same diff; the guard prints a note whenever either registry changes, so the reviewer sees it.

## Where a large asset goes instead

| What it is | Where it goes | Route |
| --- | --- | --- |
| Reference sample, reference table, approved experimental reference dataset | Versioned GitHub Release, pinned by the sample release lock | #2328 (lock), #2329 (resolver/cache) |
| Persistent experimental or computed data | FileDB / HSDS | existing pipeline stores |
| Anything that can be regenerated | the local cache (`VAFT_CACHE_DIR`) | regenerate or fetch on demand |
| Documentation media | the `docs-media` release / gh-pages | #2117 |
| A small fixture that a test really needs | `test/data/`, with provenance, under 5 MB | ordinary review |

A reference sample keeps its `reference_id` immutability contract (checked by `test_sample_release.py`, #2466): new bytes mean a new id, wherever they are stored.

## Requesting an allow-list entry

Add the entry to [`workflow/data_asset_audit/footprint_allowlist.json`](https://github.com/VEST-Tokamak/vaft/blob/develop/workflow/data_asset_audit/footprint_allowlist.json) in the PR that needs it:

```json
{"path": "vaft/data/samples/vest_tier_a/equilibrium_quality/constraint_points.csv",
 "max_bytes": 6091113,
 "reason": "Tier A snapshot constraint points, sha256-pinned by snapshot_manifest.json",
 "issue": "#2304"}
```

- `path` is exact (no globs). A directory entry uses `max_growth_bytes` instead and bounds the net growth of its subtree in one PR.
- `max_bytes` is the largest size the reviewer accepts, normally the current size, so the next growth is reviewed again.
- `reason` says why the file cannot live in a Release, FileDB/HSDS or the cache. `issue` names where that was decided.
- The PR description states the entry and its justification. Reviewers judge the entry against the storage policy, not against convenience.

The list was seeded on 2026-12-05 with the exceptions §2 of the storage policy names: the 39915 wheel sample (`imas.nc`, `omas.json.gz`), the Tier A `constraint_points.csv` and the 48224 kinetic files (`vaft/data/kineticEfit/`, as a directory budget).

## The legacy fixture directory (#2598)

`vaft/data/legacy/` in the repository may hold only lightweight textual resources: lookup tables, configuration and similar runtime or test inputs. It is **not** the operational FileDB legacy layout, which this rule never touches.

[`legacy_registry.json`](legacy_registry.json) is the one registry for this directory. It is the #2598 classification, generated by `workflow/data_asset_audit/legacy_registry.py` and checked by `test/domains/workflow/data_asset_audit/test_legacy_registry.py`. It gives every file a scientific role and a retention, and the guard reads it directly. The directory itself is fixed in the guard, so a PR cannot point the rule elsewhere.

- **Resources.** An entry with `retention: keep_in_git` and a role in `limits.retained_roles` (today only `runtime_resource`) may be added or modified. It must stay within its `max_bytes` and be text: no NUL byte in the first 8,000 bytes, and no compressed, image, HDF5 or archive signature. Today four files qualify: `sql_table.txt`, `diagnostic-trigger-settings.yaml`, `langmuir_probe_positions.csv` and `sxr_te_ratio_be_al.csv`.
- **Datasets.** Every other entry is one: raw acquisition, processed product, scientific reference, or a file with an open question. The guard rejects any edit to one, whatever its size or encoding. A raw or reference dataset does not become a fixture because it is text. #2598 moves them out through Release references, and deleting them always passes.

The role, not the extension, decides. To add a resource, add its classification to `legacy_registry.py`, regenerate the registry, and justify the role in the same PR. A test fixture belongs in `test/data/`, not here.

## Running it locally

```bash
# what a PR against develop adds
python workflow/data_asset_audit/footprint_guard.py --base origin/develop --head HEAD
# what is staged (also the pre-commit hook: `pre-commit install`)
python workflow/data_asset_audit/footprint_guard.py --staged
# machine-readable
python workflow/data_asset_audit/footprint_guard.py --base origin/develop --head HEAD --json
```

Exit status 0 means pass, 1 a violation, 2 a usage or Git error. The script uses only the standard library and Git plumbing, does not import `vaft` and never writes.

## For coding agents

- Before committing a generated or downloaded file, check its size. At 5 MB or more, or for any LFS pointer, stop and choose a route from the table above; do not add an allow-list entry on your own initiative, propose it to the maintainer with the reason.
- Do not regenerate a tracked sample, table or notebook with large outputs as a side effect of another task. If a regeneration is the task, say in the PR that it adds history and by how much (`--json` output).
- Never add files under `vaft/data/legacy/` except registered text resources; never reclassify an entry in `legacy_registry.py` to make a check pass.
- Repository-owned agent policies and skills are being established under #2357 (no `AGENTS.md` or skill directory exists yet). When they land, this page is the storage rule they point to.

## Coordination

- **Notebook outputs (#2597).** Research notebooks (`notebooks/**/*.ipynb`) are sized by one authority, the #2597 output budget in `notebooks/_clean_outputs.py` (`NOTEBOOK_BUDGET_BYTES`, below 5 MB, plus reviewed `BUDGET_EXCEPTIONS` such as the 10.75 MB conference atlas). Where the head tree defines that budget, this guard skips its large-blob rule for those notebooks and prints a note, so the two limits cannot disagree; their bytes still count for directory growth. Without the budget module (before #2597 lands, or if it is removed) the 5 MB rule applies to them as to any file. Notebooks outside `notebooks/` are not the budget's and stay under the 5 MB rule. Owner decision, 2026-12-06.
- **Policy text** lives in [`storage_policy.md`](storage_policy.md); this page documents enforcement only.

Back-test, 2026-12-05: over the last 300 first-parent merges into `develop`, the guard would have failed 11, each a case the policy covers (new 30–45 MB sample representations, a 10 MB notebook re-run, a 6.9 MB workbook, a 12 MB directory of derived data).
