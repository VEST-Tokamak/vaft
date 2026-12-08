# Notebook output inventory — 2026-12-05 (#2597)

Scope: the 61 research notebooks under `notebooks/` (recursive) at `develop`
`fce00edee`. `tutorial/` is not in scope (no-output policy, #2319). Nothing was
executed or fetched. The full per-notebook record is
[`2026-12-05-notebook-outputs.json`](2026-12-05-notebook-outputs.json).

Reproduce:

```bash
python notebooks/_clean_outputs.py --report --assess-png --json report.json
```

Pillow 12.3.0, zlib 1.3.2 (macOS). Serialized sizes use nbformat's layout
(`indent=1`, sorted keys, UTF-8), so the source / output / metadata split
does not add up to the file size exactly; the remainder is cell structure.

## What the bytes are

| | bytes | share of 52.94 MB |
| --- | ---: | ---: |
| serialized notebooks | 52,937,469 | 100 % |
| outputs (serialized) | 51,010,705 | 96.4 % |
| — `image/png` payload, base64 as stored | 50,264,524 | 95.0 % |
| — `image/png` decoded (the PNG files) | 37,697,878 | |
| — `text/plain` | 192,505 | 0.4 % |
| — `text/html` | 36,481 | 0.1 % |
| — `text/markdown` | 25,657 | < 0.1 % |
| cell sources | 1,386,795 | 2.6 % |
| notebook + cell metadata | 34,792 | 0.1 % |
| markdown attachments | 0 | |

511 PNG figures, all RGBA without a `tRNS` chunk, from Matplotlib. Pixels per
figure: median 0.33 Mpx, P90 0.80 Mpx, P99 1.80 Mpx, max 3.88 Mpx
(1940×2001). Encoded bytes per figure: median 80 kB, P90 174 kB, P99 415 kB,
max 594 kB. The largest non-image output is 22 kB.

**The size driver is the number of figures, not their resolution or a few
outliers.** Base64 adds the expected 4/3 on top of the PNG bytes. Three
notebooks hold 36 % of the bytes:

| notebook | bytes | figures |
| --- | ---: | ---: |
| `conference_operational_space_atlas` | 10,210,237 | 113 |
| `multi_machine_operation_space_database` | 4,918,564 | 74 |
| `plotting_sample_using_vaft_plot_module` | 3,961,371 | 51 |
| next largest (`soft_x_ray_signal_analysis`) | 2,257,346 | 11 |

### Repeated figures

12 figures (1,458,672 encoded bytes, 2.8 % of all notebook bytes) are
byte-identical to the output just before them in the same cell — a figure
displayed twice (typically an explicit display plus the cell's returned
figure): 9 in `fluctuation_diagnostics_analysis`, 3 in
`soft_x_ray_signal_analysis`. `--report`/`--check` now flag them. They are not
removed automatically: the fix belongs in the cell source and needs a
re-execution, which this issue does not do.

### Normalization debt

`conference_operational_space_atlas` and `equilibrium_kinetic_consistency_and_inference`
were committed without the pre-commit cleaner (execution counts, per-cell
`execution` timing metadata, 24 `text/html` table outputs). `--check` reports
them as legacy; it fails only when such a notebook is changed again.

## Lossless PNG recompression

Each PNG was re-encoded with Pillow (`optimize=True`, zlib level 9) and
accepted only if smaller and identical after decoding in format, size, mode,
palette, pixel bytes and PNG metadata (`dpi`, text chunks, transparency,
colour profile/gamma).

| outcome | figures |
| --- | ---: |
| re-encoding is not smaller (kept) | 492 |
| recompressed, verified identical | 19 |
| encoded bytes saved | 107,148 (0.21 %) |

Matplotlib already writes near-optimal PNGs; no figure was rejected for a
pixel or metadata mismatch.

### Before/after in a disposable clone

`git clone --no-local --single-branch --branch develop` of `fce00edee`,
reflog expired and `git gc --aggressive --prune=now` before and after one
commit that applies only the verified recompression (10 notebooks, 19
figures, one line each; nothing else re-serialized):

| | before | after | change |
| --- | ---: | ---: | ---: |
| notebook tree bytes (61 files) | 52,937,469 | 52,830,321 | −107,148 (−0.20 %) |
| packed repository (`size-pack`) | 2,596,683 KiB | 2,599,988 KiB | **+3,305 KiB** |

The rewrite saves 0.1 MB in the tree and costs 3.3 MB of history, because
the new base64 payloads cannot delta against the old ones. **The
optimization is therefore not applied to the committed research
notebooks.** `--optimize-png` stays opt-in for notebooks that are being
re-executed anyway, where every figure is a new blob regardless; even
there the expected saving is ~0.2 %. The lever that matters is the number
of stored figures (the repeated figures above, and the re-render frequency
counted under history below), not their encoding.

## Redundant MIME representations

| bundle | outputs | decision |
| --- | ---: | --- |
| `image/png` + `text/plain` | 511 | keep: `text/plain` is the `<Figure size …>` fallback (17 kB in total) that text-only viewers and nbformat require |
| `text/html` + `text/plain` | 24 | not equivalent (HTML table vs. repr); `text/html` is already outside the cleaner's allowlist and goes when the two un-normalized notebooks are next cleaned |
| `text/markdown` + `text/plain` | 6 | keep: different representations of scientific text |

No representation qualifies for removal: none is an equivalent duplicate,
and the only candidate by size (the figure fallback) is the renderer fallback.

## Thresholds and budget

Chosen from the distribution above (`notebooks/_clean_outputs.py`):

| threshold | value | basis |
| --- | ---: | --- |
| image warning, pixels | 2,000,000 | above P99 (1.80 Mpx) |
| image warning, encoded bytes | 400,000 | ≈ P99 (415 kB) |
| non-image output warning | 100,000 | 4.5× the largest (22 kB) |
| notebook budget | 3,000,000 | 58/61 notebooks below; next largest 2.26 MB; below the repository-wide 5 MB review (#2304/#207) |

Warnings: 8 figures exceed an image threshold; nothing is resized. The three
notebooks above the budget have explicit ceilings in `BUDGET_EXCEPTIONS`
(≈ 5 % above today's size; `multi_machine_operation_space_database` held at
5.0 MB) so an ordinary re-run does not fail but the notebook cannot keep
growing.

## Historical output retention — candidates for #207 (list only)

History (every `origin/*` branch and tag): 858 notebook blobs, 68 paths,
1,025 MB raw, **275.7 MB packed**. No history is rewritten here; every item
needs owner review under #207.

Disposable repeated renders — the current version is regenerable from the
same source, older blobs are superseded renders:

| path | versions | packed MB | largest historical / current MB |
| --- | ---: | ---: | ---: |
| `conference_operational_space_atlas` | 48 | 66.7 | 10.2 / 10.2 |
| `plotting_sample_using_vaft_plot_module` | 110 | 21.9 | 4.0 / 4.0 |
| `multi_machine_operation_space_database` | 23 | 18.9 | 5.7 / 4.9 |
| `confinement_time_scaling` | 40 | 13.4 | 5.3 / 0.38 |
| `profile_fitting_using_equilibrium_and_kinetic_diagnostics` | 39 | 12.9 | 4.6 / 0.49 |
| `database_initialization_and_load` | 37 | 14.0 | 23.8 / 0.04 |
| `fast_camera_video_analysis` | 14 | 36.2 | 38.6 / 1.17 |

`database_initialization_and_load` (23.8 MB → 38 kB) and
`fast_camera_video_analysis` (38.6 MB → 1.2 MB) once carried outputs that are
no longer part of the page; they are the clearest purge candidates by
bytes per scientific value.

Retain until reviewed — published or possibly non-regenerable evidence:

| path | packed MB | reason |
| --- | ---: | --- |
| `publication_figures` | 15.9 | figures of a publication; a historical version may be the only record of a submitted figure (largest blob 18.7 MB vs. 1.4 MB today) |
| `conference_operational_space_atlas` (the version used for the 2026-10 talk) | — | conference evidence; keep the presented version, purge intermediate renders |
| deleted `self_consistent_kinetic_inference_vest_39915` / `_40326` | 2.8 / 2.5 | shot-specific inference results; the notebooks no longer exist, so their outputs cannot be regenerated from the current tree |
| deleted `multi_machine_database_comparison`, `self_consistent_equilibrium_kinetic_iteration`, `plotting_vest_sample_data`, `fluctuation_diagnostics_analysis_executed`, `check_routinely_available_data_processing` | 4.2 together | removed pages; check whether a successor notebook reproduces them before purging |

Archival requirement before any purge: record the blob id, path, commit and
date of every retained version (for example in the #207 inventory), and
export the figures of retained versions outside Git.

## Limitations

- Sizes are serialized notebook bytes; GitHub's rendering and Git's delta
  compression are not modelled per notebook.
- Pillow/zlib versions change recompression output; the smaller-only rule
  makes a rerun with the same or a different zlib leave already-optimized
  payloads unchanged unless it finds a strictly smaller verified encoding.
- History numbers are local `objectsize:disk` in this clone's packing.
