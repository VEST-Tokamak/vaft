# Local review replays

#2357 Phase C, paired procedure pilot #2687. Each candidate has the same
parent. Use temporary exports only. No merge, checkout switch or second
worktree is needed. Run the blocks in order from the repository root in a
dedicated Bash session with networking disabled, all three revisions and
VAFT test dependencies available locally. Leave `errexit` off for expected
test failures. Check each pytest result. Collection alone does not show
that a test passed.

```bash
set +e
set -o pipefail
base=6f1f4807f0d056c7169d5ded7759b0180285b3c7
ods=a67267d38f91d3dee9fa093440d77f9cb8d0a4f7
vfit=740745b4d4017eb78cbd7904e5db658111fb2702
scratch=$(mktemp -d) || exit 1
readonly scratch
trap 'rm -rf -- "${scratch:?}"' EXIT
export MPLBACKEND=Agg MPLCONFIGDIR="$scratch/matplotlib"
for rev in "$base" "$ods" "$vfit"; do
  mkdir "$scratch/$rev" || exit 1
  # git archive rejects unmatched patterns. Include optional formats when present.
  files=$(git ls-tree -r --name-only "$rev" -- vaft) || exit 1
  paths=('vaft/*.py' 'vaft/*.json' 'vaft/*.yaml')
  if grep -q '\.yml$' <<< "$files"; then paths+=('vaft/*.yml'); fi
  if grep -q '\.toml$' <<< "$files"; then paths+=('vaft/*.toml'); fi
  git archive "$rev" "${paths[@]}" pyproject.toml test/conftest.py test/core_selection.py \
    test/test_imas_fast_conversion.py test/test_vfit_data.py |
    tar -x -C "$scratch/$rev" || exit 1
done
```

## #2728 — IMAS occurrence in ODS projections

Use the candidate tests against both implementations. Replace only the
test module in the disposable base copy.

```bash
file=test/test_imas_fast_conversion.py
git show "${ods}:$file" > "$scratch/$base/$file" || exit 1
for rev in "$base" "$ods"; do
  (cd "$scratch/$rev" && python -m pytest -q "$file" -k 'projection or preloaded')
done
```

Expect two failures on base (handle and lazy/full DBEntry) and four passes
on the candidate. Both retrieve occurrence 2. Base `vaft/imas/omas_imas.py:1021`
labels it 0, so checking payload alone misses the defect. Candidate
`vaft/imas/access.py:179-180` forwards the selector and
`vaft/imas/omas_imas.py:1026` records 2. Default retrieval and preloaded
inputs stay at 0. Demanding 2 for a preloaded mapping would be a false
positive. Absent IDS properties stay absent.

## #2729 — VFIT profile time selection

This candidate changes tests only. Run its old smoke test and new two-slice
test together in a fresh Python process for each mode.

```bash
(
  cd "$scratch/$vfit" || exit 1
  for mode in unchanged default1 ignore; do
    python - "$mode" <<'PY'
import sys, pytest
from vaft.data.vfit import VFITResult

original = VFITResult.plot_profiles
if sys.argv[1] == "default1":
    VFITResult.plot_profiles.__defaults__ = (1,)
elif sys.argv[1] == "ignore":
    def first(self, time_index=0, *, axes=None):
        return original(self, 0, axes=axes)
    VFITResult.plot_profiles = first
raise SystemExit(pytest.main(["-q", "test/test_vfit_data.py", "-k",
                              "plot_helpers or gse_plot_profiles"]))
PY
  done
)
```

| Mode | One slice (line 297) | Two slices (line 318) |
| --- | --- | --- |
| Unchanged | Pass | Pass |
| Default 1 | `IndexError` | Omitted index gives q [4, 5], expected [1, 2] |
| Ignore explicit index | Pass | Index 1 gives q [1, 2], expected [4, 5] |

The smoke test catches an invalid default but misses an ignored argument.
Only q varies among the plotted profiles. Pressure values and the Pa label
are checked, but pressure time selection remains untested. Reporting the injected
failures as candidate defects would be a false positive.

Exit the dedicated Bash session after both replays. The exit trap removes
only the disposable scratch directory created by `mktemp`.
