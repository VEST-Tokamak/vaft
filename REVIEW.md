# Reviewing a VAFT change

A checklist for reviewers, human or agent. Each item names the rule, how to
check it, and whether a test already enforces it. The rules themselves are in
[`AGENTS.md`](AGENTS.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md); this file
only says how to look for a breach of them. Add an item when a review finds a
failure that the gate let through.

Start with what the gate runs, on the PR head:

```bash
python -m pytest -q -m "core and not perf"
python .github/scripts/audit_issue_refs.py --new
python workflow/data_asset_audit/footprint_guard.py --base origin/develop --head HEAD
```

A guard that passes only checks what it scans. The items marked
**manual** have no test, or a test that covers only part of the rule.

## Checklist

| # | Look for | How to check |
| --- | --- | --- |
| 1 | A new public module without `__all__` | `python -m pytest -q test/test_docs_api.py`. The fix is `__all__` in the module, not an `undeclared` entry in `docs/api_inventory.yml`. |
| 2 | A newly registered plot with no thumbnail manifest entry | `python -m pytest -q test/test_docs_thumbnails.py`, then `python -m vaft.plot.docs_thumbnails --only <name>` and commit `docs/assets/plots/manifest.json` (a plot no packaged sample can draw is recorded as `no_sample`). |
| 3 | A `@renderer` docstring without `Interpretation`, or without `Limitations` where its view kind requires one | `python -m pytest -q test/test_plot_docstrings.py`. A new plot must not be added to `PENDING`. |
| 4 | `matplotlib.pyplot` imported outside `vaft.plot`, including in studies and adapters | `python -m pytest -q test/test_no_pyplot_outside_plot.py`; its `ALLOWLIST` only shrinks. Use `matplotlib.figure.Figure` or a `vaft.plot` renderer. |
| 5 | Machine facts (ports, R/Z, angles, frequencies, shot eras) tabulated in a new YAML or Python table instead of `vaft/machine_mapping/vest.yaml` | `test_no_second_sensor_inventory_in_yaml` in `test/test_architecture_guards.py` catches only r/z records with an identity key. **Manual** for the rest: for each new `*.yaml` under `vaft/` or `workflow/`, and each module-level dict of numbers, ask whether the value describes the machine; if so it belongs in `vest.yaml`, read through `vaft.machine_mapping`. |
| 6 | A code adapter (`vaft.code.*`) writing an IDS that `vaft.machine_mapping` builds, such as a machine's launcher, antenna or sensor geometry | **Manual.** `git diff origin/develop -- vaft/code` and look for assignments into machine IDS paths (`ods["ec_launchers.…"] = …`, `ods[...]["beam"]`, `pf_active`, `magnetics`). The adapter calls the machine-mapping function and reads the result. |
| 7 | A rationale that is only an issue or PR number (`(#NNNN)`, "see #NNNN", "since #NNNN") | `python .github/scripts/audit_issue_refs.py --new` reports references the baseline does not know. **Manual** for meaning: the sentence must state what and why on its own; a kept reference is an open limitation, a migration note or a provenance record, labelled as such. Scientific claims cite the primary record (paper, drawing, logbook, run record), not the discussion. |
| 8 | Study hypotheses, scenario tables or scripts shipped as library package data | Study material lives in `vaft/validation/studies/<name>/` (see [Issue studies](CONTRIBUTING.md#issue-studies)). Build and check the distribution: `python -m build` then `python test/verify_dist.py dist`. **Manual**: a new data file under `vaft/machine_mapping/`, `vaft/data/` or `vaft/code/` that holds a hypothesis or a candidate scenario rather than a fact or a validated input belongs in the study. |
| 9 | Hidden truncation of results, for example an MCP tool returning a list longer than the `Bounded` converter's default `max_items=200` | `python -m pytest -q test/test_mcp_tools.py`. **Manual**: when a change grows a registry or catalog, check that paged tools still return every row up to their `limit` and that `truncated.count` is 0 for a complete answer. Any cap a caller cannot see is a defect: it is reported in the result or raised. |

## Also check

- **Layer contract**: `python -m pytest -q test/test_architecture_guards.py`
  (grimp from the `dev` extra). A new allowlist entry needs a reason and is
  debt, not design.
- **Docs and snippets**: `python -m pytest -q test/test_docs_snippets.py
  test/test_readme_consistency.py` when pages or READMEs change.
- **Units and conventions**: COCOS, signs, normalization and coordinates are
  stated where a quantity is defined, and preserved when code moves.
- **Evidence in the PR body**: commands that were run and their results;
  untested platforms and skipped external-resource tests are named, not
  implied to pass.
- **Scope**: structural moves and physics changes are separate commits or PRs;
  no unrelated files staged.
