---
name: vaft-docs
description: Use for VAFT contributor questions that need revision-specific evidence from documentation, scientific definitions, implementation and tests.
---

# Trace a VAFT answer to source

From the repository root, explicitly ask Codex or Claude Code to follow
this file. Neither client needs installation of the skill or automatic discovery.

> Read and follow `contrib/skills/vaft-docs/SKILL.md`. Does the develop q95 plot
> use a stored value or calculate one? Compare with my HEAD and cite tests.

This is read-only guidance. It grants no authority to run tests, notebooks,
solvers or workflows, access services, change files or publish anything.

## Pin the question

Record the requested docs page and track, checkout SHA (`git rev-parse HEAD`)
and relevant local edits separately. [docs/README.md](../../../docs/README.md)
maps stable `/vaft/` to main and `/vaft/develop/` to develop. Resolve local
refs with `git rev-parse origin/main origin/develop`. Local refs can lag
upstream. For a published build, check `tracks.stable.commit` and
`tracks.development.commit` in its `provenance.yml`. Without that
evidence label the comparison as local source only. Report missing revisions
and show disagreements side by side.

## Choose evidence

At each SHA use `git grep -n -F 'symbol' REV -- docs CONTRIBUTING.md vaft test`
to include `docs/_includes`, then `git show REV:path` for context. Follow
generated pages through `docs/generators.yml` to their inputs. This works with Git alone.
If an authorized VAFT MCP server is available, start with `get_capabilities`.
Use the read tools registered in `vaft/mcp/_tools.py` as leads and check
their results against the pinned tree, especially if the server revision is unknown.

| Question | Source to inspect | Optional MCP lookup |
| --- | --- | --- |
| Public API | `docs/_guide/API_reference.md` → `docs/api_inventory.yml` → module `__all__`, re-export and signature | `get_capability` for the relevant topic |
| Science | `vaft/formula/` docstring, units, conventions, validity and cited derivation | `search_formulas`, `describe_formula` |
| Implementation | `vaft/process/` defaults and algorithm → caller or adapter in `vaft/omas/`, `vaft/imas/` or `vaft/code/` | `search_processes`, `describe_process` |
| Data | `vaft/machine_mapping/vest.yaml` → mapper and IDS path. Check shot and source in `vaft/data/samples/` manifests | `list_samples`, `describe_sample`, `inspect_data_path` for authorized data |
| Verification / validation | `vaft/validation/registry.py` → provider, thresholds, missing evidence and fixture | `list_validation_checks`, `describe_validation_check` |
| Plotting | `vaft/plot/backend/recipes.py` → input paths, coordinates and `vaft/plot/renderers/` | `list_plots`, `describe_plot`, `get_plot_requirements` |

## Answer with limits

Cite SHA, `path:line`, symbol and exact test. Separate the **definition**
from **verified behavior** (observed result, command or CI record at that
SHA) and **validated scope** (data, regime, comparator and tolerance).
Verification asks whether the calculation ran as intended. Independent
validation checks agreement with measurements withheld from the fit.
Reading an assertion establishes expected behavior only. Identify unrun
checks, skips and unknowns. See the [offline replays](references/replay.md).
