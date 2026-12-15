---
title: "API: vaft.database"
author: VEST team
date: 2026-09-29 10:01
category: guide
layout: post
permalink: /reference/api/database/
exclude_from_search: true
guide:
  architecture: Generated reference of the objects vaft.database publishes, read from each module's __all__ and docstrings (issue 162).
  prerequisites: None.
  expected: The signature, summary, deprecation status and source of every published object.
related:
  api: []
---

{% include reference/api-package.html slug="database" %}

## HSDS operational history and coverage

The standalone [VEST operational-history notebook](https://github.com/VEST-Tokamak/vaft/blob/develop/notebooks/vest_operational_history.ipynb)
uses a versioned HSDS-derived snapshot by default; Tutorial 06 remains separate.
The [export workflow](https://github.com/VEST-Tokamak/vaft/blob/develop/workflow/operational_history/README.md) provides
explicit read-only live refresh, checkpoints and incremental reuse. The legacy
PPCF operational-history snapshot retains its original definitions and bytes.

<!-- docs-snippet: skip needs-database (read-only HSDS inventory and canonical summaries) -->
```python
inventory = vaft.database.shot_inventory(source="main")
tables = vaft.database.build_history_tables(inventory)
coverage = vaft.database.summary_coverage(
    tables["availability"], inventory=inventory,
    flags=["has_equilibrium", "has_core_profiles"], by="shot", bin_width=500)
figure, axes = vaft.plot.campaign_history(
    tables["overview"], y=["max_ip_kA", "pulse_duration_s"], coverage=coverage)
```

Numeric HSDS entries, including empty/incomplete/undated entries, define the
population. Folder presence is not IDS presence, extraction success, or
scientific validity. Coverage reports inventoried-shot presence, known
applicability, unknown eligibility and valid/known-applicable fractions.
`inventory_join` preserves the left population and refuses ambiguous
slice joins or source/lineage/date conflicts. `summary(shots=[...])` extracts an
explicit inventory subset without scanning integer gaps; `shot_range` retains
its existing inclusive-range meaning. `shot_overview` retains current/timing
metrics when TF is missing and records per-column status with
`provenance=True`.

`machine_history.machine_events(inventory=inventory)` extracts YAML-derived
configuration, calibration, wiring, timing, fault and processing-policy events.
Its observed boundary-shot dates are not inferred maintenance dates.
`history_records` requires explicit qualification and describes only the
available population. `history_gaps` and `backfill_candidates` do not infer that
raw data exists or that missing shot integers represent lost experiments.

### Choosing an access mode

| Workload | Starting choice | Contract and limitations |
| --- | --- | --- |
| Namespace/IDS availability | `shot_inventory` | Folder/domain discovery; no waveform payload. Date inspection reads metadata leaves. |
| Acquisition scalar or a few diagnostic leaves | `open(..., paths=[...])` | `paths` selects **root IDS**, not a leaf-only read plan. Metadata indexing can traverse an IDS; payloads load on demand. |
| Repeated access to most leaves of an IDS | `open` + explicit `prefetch` | Materializes the requested subtree; measure transfer amplification before using it for scalar work. |
| Full-shot inspection or eager parity | `load(..., transport="canonical")` | Explicit materialization; canonical loading is a comparison path, not an unquestioned correctness oracle. |
| Repeated historical analysis | Verified inventory/summary snapshot | No full HSDS scan on each notebook run; preserve source, lineage, definitions and generation metadata. |

Use lazy handles in a context manager or explicitly `close()` them. Remote
access is read-only; canonical extractors may calculate derived values in the
local ODS. Occurrence 0 is the only lazy occurrence supported. Native IMAS
lazy access accepts top-level IDS names and refuses requested DD conversion;
use explicit eager conversion when required. Missing paths, invalid values,
transport failures and authorization failures have different meanings and
must not be converted into empty populations. Unavailable native or transport
support is reported, never replaced with another representation or source.

See the [#2354 qualification report](https://github.com/VEST-Tokamak/vaft/blob/develop/workflow/hsds_benchmark/qualification_2354.md)
for measured workload results, scientific parity limits and open defects.
