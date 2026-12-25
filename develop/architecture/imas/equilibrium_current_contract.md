# Selected equilibrium plasma current

Draft handoff from #2557 and #1131 to #1181, #1135 and #2687. Keep the numeric
occurrence with the selection, even when handing a bare IDS to the model.
DD and DDView appear here only as design proposals and pilot evidence.
The proposal awaits review and leaves #1135 defaults unchanged. The agreed
#2449 reference cross-check is still pending.

## Offline check on develop

Run `python -m pytest -q test/packages/imas/test_imas_equilibrium_current_contract.py` with
IMAS-Python, its HDF5 backend and OMAS. The fixture writes three sparse
occurrences to a temporary DBEntry (dictionary 3.41.0) and reopens it.
The test specifies the numeric occurrence at `db.get("equilibrium", occurrence)`
and checks the selection against the distinct current values or missing path
below. It also checks `equilibrium.ids_properties.occurrence` on independent
legacy ODS inputs built from the same literals.

Both adapters receive the caller label `fit`. For times `[0.1, 0.2, 0.3]` s,
the test checks the `equilibrium_time_plasma_current` model before rendering,
with explicit `xunit="s"`, `yunit="kA"` and `orientation="canonical"`.

| Occurrence | Test IDS name | Stored ip (A) | Expected model (kA) |
| --- | --- | --- | --- |
| 2 | efit | [12000, -3000, 500] | [12, -3, 0.5] |
| 0 | unnamed | [-12000, 3000, -500] | [-12, 3, -0.5] |
| 5 | unnamed | absent at all slices | missing required path |

At 5 both adapters must report `equilibrium.time_slice.{i}.global_quantities.ip`.
The test checks the native content hash and ODS leaves before and after
normalization and extraction. It exercises neither DD views nor conversion.

## Draft compatibility table

| Boundary | Observed evidence | Proposed contract |
| --- | --- | --- |
| Full DD | The pilot selected one equilibrium at a time. Direct full-DD plotting was untested. | Require an explicit selection for ambiguous occurrences. Never silently choose zero. |
| DDView | The pilot rejected direct normalization. Explicit `view.equilibrium` worked. Two views of the same selection returned the same native object. | Resolve the selected IDS with its address and treat shared native data as borrowed input. |
| Address | The test selects by number at `db.get`. A bare native toplevel alone cannot establish its numeric address. | A name can resolve to an occurrence. Carry the IDS type and resolved occurrence number together. Keep optional `ids_properties.name` and caller labels separate from the address. |
| ODS and loss | Legacy ODS worked directly. In the pilot, projection without a selector stamped 0 even for 2. | Project one occurrence per IDS. Preserve its address and disclose omitted occurrences and lost DD context. |
| Missing data and sign | Both checks found the same missing path at 5 and preserved opposite signs at 2 and 0 with `orientation="canonical"`. The three-sample fixture cannot exercise an intuitive display flip. | Report the missing path without substitution. For `orientation="canonical"`, preserve signs when scaling units. The default `orientation="intuitive"` can flip a predominantly negative trace for display without changing the input or COCOS. |
| Ownership and persistence | Editing projected ip in the pilot left native and legacy values unchanged. Persistence was untested. | Return a detached ODS. Require an explicit write with a destination and address to persist edits. |

## Separate DDView pilot and reproduction outline

These results come from an isolated historical combination. The develop test
does not require those revisions or establish a shipped DD API.

1. In isolation, combine the historical #1195 and #1245 core from `develop-dd`
   at `dc794d000` with develop `6f1f4807f`. Use the merged IMAS initializer
   and `database/_local` with historical `_dd` via isolated imports. Check direct
   view normalization, selected IDS identity and the selector-free projection.
2. Add only the #2728 converter at `a67267d38`. For each HDF5 and NetCDF
   selection, pass `occurrence=view.occurrences()['equilibrium']` explicitly
   to `ods_from_toplevels` for the selected equilibrium. This preserved the
   numeric address on both backends. A single scalar selector cannot express
   different occurrences for different IDSs.
3. Check the selected native IDS, projected ODS and independent legacy ODS
   against the label, units, signed values and missing path above. All 18
   checks passed (3 inputs × 3 occurrences × 2 backends). Edit projected ip
   and verify that the other two inputs retain their original values.
