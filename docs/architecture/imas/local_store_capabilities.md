# Local IMAS store capabilities

**Evidence for #1132, for use in #1135 and #2557.** Both native backends
preserved sparse occurrences when adding a third one. Only HDF5 replaced an
existing occurrence and appended a time slice. **Neither backend qualified
for deletion.** HDF5 returned normally but left an unreadable occurrence in
the index. NetCDF refused the operation and preserved the original data.

These observations cover synthetic local `imas.DBEntry` inputs on Python
3.12.14, IMAS-Python 2.3.0, imas_core 5.7.2 and netCDF4 1.7.4. The writer
and reader both used DD 3.41.0. DD migration, production data, HSDS and
concurrent access are outside this probe.

## Reproduce offline

From the repository root, with the `vaft` environment active, run

```sh
python -B workflow/architecture_audit/imas_store_capabilities.py
```

The [probe](../../../workflow/architecture_audit/imas_store_capabilities.py)
accepts no arguments. It prints versions and readbacks and removes its
temporary entries on exit. Each mutation starts from a freshly written,
closed and reopened entry. The probe closes and reopens again to compare
the occurrence list, names, time vectors and signed currents for the target
and all siblings. A rejected write must leave those observations unchanged.

On this stack **expect exit code 1** after both backends run. `INCONSISTENT`
means a postcondition failed. `UNSUPPORTED` records an explicit refusal.
`VERIFIED` means the observed values matched the requested operation.
Exit code 0 allows explicit refusals but requires consistent readbacks.
Unexpected errors propagate with a traceback.

## Observed native behavior

Each `equilibrium` uses homogeneous times `[0, 1, 2]` s. The values of
`time_slice[i].global_quantities.ip` in amperes are `[101, -102, 103]` for
unnamed occurrence 0 and `[-201, 202, -203]` for occurrence 2 named
`second`. Occurrence 1 is absent. All time queries target occurrence 2.

| Operation | HDF5 | NetCDF |
| --- | --- | --- |
| `list_all_occurrences` with and without `ids_properties/name` | `[0, 2]`, names `["", "second"]` | Same |
| Eager `get` inspected after close | Full trace retained | Same |
| Lazy `get` inspected while open | Full trace readable | Same |
| `get_slice` at 0.8 s, `CLOSEST_INTERP` | 1 s, 202 A | Unsupported |
| `get_sample` over 0.5–2.5 s, no interpolation | 1 and 2 s, 202 and −203 A | Unsupported |
| `put` new occurrence 3 | `[0, 2, 3]`, `third` has `[301, -302, 303]` A | Same |
| `put` over occurrence 2 | `revised` has `[401, -402, 403]` A | Overwrite refused, unchanged |
| `put_slice` on 2 | Appended 204 A at 3 s, prior samples intact | Unsupported, unchanged |
| `delete_data` on 2 | Inconsistent, still listed and unreadable | Unsupported, unchanged |

Deletion requires both a list of `[0]` and a direct lookup reporting 2
absent, with 0 intact. HDF5 still listed `[0, 2]` and `get("equilibrium", 2)`
raised `ImasCoreBackendException` opening `equilibrium_2` (status −3).
Occurrence 0 remained readable with its original values. NetCDF raised
`RuntimeError` for overwrite and `NotImplementedError` for both time queries,
`put_slice` and deletion.

## VAFT boundary and proposed contract

On `develop` at `6f1f4807f`, [`vaft.imas.load`](../../../vaft/imas/__init__.py)
returns an [`IMASHandle`](../../../vaft/database/_local.py) that owns its
entry and any temporary conversion store. Use it as a context manager.
`get("equilibrium", 2)` selects the sibling explicitly. The default
`to_omas()` projection selects occurrence 0 and omits 2, so saving that
ODS cannot make a full copy. The handle exposes no in-place mutation API.
PR #1195 (`12314a6dd`) and PR #1245 (`dc794d000`) merged into
`develop-dd` only.

For #1135 and #2557, the following are proposals pending review.
Keep caller-supplied entries borrowed, close owned entries, and scope lazy
reads to a live owner. Pin a source revision explicitly when repeatable reads
are required. An open handle and a DD version alone provide no such evidence.
Check support per operation before writing and reject unsupported writes
explicitly. Keep deletion disabled on this stack. Rewriting an entry from
the occurrence-zero projection would discard siblings.
