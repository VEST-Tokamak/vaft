# Offline source and published docs replays

Run from the repository root. Keep the local `origin/main` and
`origin/develop` pins below fixed if refs move. Source lines refer to `dev`
unless otherwise specified.

## Does the equilibrium API exist on both tracks? (#2686)

```sh
main=548d12d2ea15524c3eaf19b7b9348480f830bb31
dev=6f1f4807f0d056c7169d5ded7759b0180285b3c7
for rev in "$main" "$dev"; do
  git grep -n -e '_MOMENT_EXPORTS' -e '_FILAMENT_EXPORTS' \
    -e 'discrete_current_moments' "$rev" -- docs/_includes/diagrams vaft/process/equilibrium.py
done
git show "${dev}:vaft/process/_equilibrium_filaments.py"
git show "${dev}:test/test_equilibrium_filaments.py"
git show "${dev}:CONTRIBUTING.md"
```

Both trees have `_MOMENT_EXPORTS`. Only develop documents
`discrete_current_moments` in `docs/_includes/diagrams/225_current_filament_methods.md:11`
and exports it via `vaft/process/equilibrium.py:122,193`. A caller on the
main pin cannot rely on that develop API.

Follow `vaft.process.equilibrium.discrete_current_moments` to
`vaft/process/_equilibrium_filaments.py:149`. The default `max_order=4`
is a numerical convenience. The centroid divides by total current.
`test/test_equilibrium_filaments.py::test_discrete_moments_refuse_a_zero_total_and_a_low_order`
expects `ValueError` for cancelling currents and invalid orders. Near
cancellation remains ill-conditioned. Compare Defaults and Applicability
with the processing docstring policy in `CONTRIBUTING.md:291`.

## Why is the function missing from the stable reference?

Check both rendered pages in a historical local `gh-pages` snapshot before
interpreting a missing match. This does not establish live site status.

```sh
pages=7df4d3d1933b6b9b9f569cfc7a831cf47d66f6ae
git show 7df4d3d1933b6b9b9f569cfc7a831cf47d66f6ae:provenance.yml
html=reference/process/equilibrium/index.html
git cat-file -e "${pages}:$html" &&
  git cat-file -e "${pages}:develop/$html" &&
  git grep -nF 'discrete_current_moments' "$pages" -- "$html" "develop/$html"
```

| Build source | Commit | Rendered `discrete_current_moments` |
| --- | --- | --- |
| `tracks.stable.commit` | `548d12d2ea15524c3eaf19b7b9348480f830bb31` | Stable page exists, no match |
| `tracks.development.commit` | `688479ae68b9cfdaac38ea89ea992d69ce797a5c` | `develop/` entry at HTML line 2887, source link at 2891 |

Stable was built from the `main` pin, which lacks this export. The development
page links to `vaft/process/_equilibrium_filaments.py:149` at `688479a`.
The separate `dev` pin (`6f1f480`) also defines and exports the function.

## Five questions at the develop pin

Use `git show "${dev}:path"` with each path below. Read the named test's
fixture and assertions alongside the definition.

1. **Did EFIT converge?** Follow `convergence_metrics` in
   `vaft/omas/efit_quality.py:767` into `verify_convergence` in
   `vaft/validation/equilibrium.py:445`. In `test/test_equilibrium_validation.py`,
   `test_convergence_is_kept_apart_from_fit_and_from_validity` expects a warning
   for final error 0.008 inside acceptance but outside exit tolerance, failure
   for a negative output flag and `not_available` without solver evidence.
   Assess diagnostic fit separately. For saved iteration histories, inspect
   the `read_iteration_history` calls in `notebooks/convergence_study_of_efit.ipynb`.
2. **Where does the q asymptote apply?** In `vaft/formula/equilibrium.py:7041`,
   `separatrix_q_asymptotic` gives dimensionless `|q| ≈ A ln(1/δ) + B`,
   `δ = 1 − ψ_N`. Inputs require `0 < δ < 1` and `A > 0`. The approximation
   requires δ near zero inside a diverted separatrix with a non-degenerate
   X-point. Check the expression in `test/domains/formula/test_formula_separatrix.py`,
   `test_the_log_asymptote_and_its_gradient`. Limited plasmas are outside scope.
3. **Where does VEST Thomson density come from?** Trace
   `docs/_guide/VEST_diagnostics.md` to `vaft/machine_mapping/vest.yaml:3778`
   and `thomson_scattering` in `vaft/machine_mapping/thomson_scattering.py:636`.
   Follow the MAT reader to `thomson_scattering.channel.{channel}.n_e.data`.
   `test/domains/machine_mapping/test_diagnostic_registry.py::test_implemented_registry_entries_resolve_to_real_mapping_entrypoints`
   checks callability. Availability is `If-requested` and coverage for a
   specific shot needs separate evidence.
4. **Can one equilibrium slice pass continuity?** Follow
   `verification.continuity` in `vaft/validation/registry.py:85` to
   `verify_continuity` in `vaft/validation/equilibrium.py:363`.
   `test/test_equilibrium_validation.py::test_continuity_needs_two_slices_and_flags_the_current_collapse`
   expects `not_available` for one slice of sample 39915 and failure for
   duplicate times. This check alone cannot establish physical validity.
5. **What does the q95 plot read?** Match `equilibrium_time_q95` in
   `vaft/plot/renderers/lines.py:916` to `vaft/plot/backend/recipes.py:1825`.
   The default uses `equilibrium.time` and stored
   `equilibrium.time_slice.{i}.global_quantities.q_95`.
   `test/test_line_abscissa.py::test_a_sibling_quantity_is_read_on_the_ordinates_own_grid`
   checks that switching to plasma current in kA preserves y. For scaling
   estimates look up the separate `summary_time_estimated_q95` plot.

Inspected local source, test assertions, build provenance and rendered HTML.
No live docs or deployment check, MCP or database call,
test execution, rendering or solver run. Scientific accuracy remains unverified.
