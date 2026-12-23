# HSDS-derived operational-history smoke snapshot

`v1/manifest.json` identifies the source, explicit six-entry selection,
generation time, code/YAML fingerprints, row counts and checksums. These are
actual read-only HSDS `main` extracts, not synthetic physics and not the PPCF
legacy spreadsheet. This is a small repository-only notebook/test fixture;
it is deliberately excluded by the existing wheel/sdist data allowlist.

The selection includes undated plasma shots, dated non-plasma shots and unusual
numeric entries. It is not the full HSDS inventory and cannot establish device
records or diagnostic applicability. Equilibrium slices retain their original
time/state identity; scientific QA remains unknown without independent evidence.
The empty core_profiles table records absence in this source/selection, not a
failed profile calculation. Run `read_history_snapshot` to verify all bytes.

Regenerate into a **new** version directory with
`workflow/operational_history/run_history.py --live --source main --shots <the
manifest's explicit selection> --snapshot <new-version>`. Full-population
snapshots belong outside Git under the existing distribution policy.
