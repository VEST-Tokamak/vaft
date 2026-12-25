# VAFT agent guide

Rules every change to this repository follows, for human contributors and
coding agents alike. Each rule is stated once, here, and points to the document
or test that owns the detail. The canonical text is in
[`CONTRIBUTING.md`](CONTRIBUTING.md) and in the tests; when this file and one of
them disagree, the test and `CONTRIBUTING.md` win, and this file is the one to
fix. Reviewers use [`REVIEW.md`](REVIEW.md).

## Branch and gate

- Work targets `develop`; `main` carries releases
  ([Branches](CONTRIBUTING.md#branches)).
- Before pushing, run what gates `develop`:
  `python -m pytest -q -m "core and not perf"`
  ([Running the tests](CONTRIBUTING.md#running-the-tests)).
- Tests that need HSDS, a mounted share or an external code skip themselves;
  everything else passes in an environment built from `pyproject.toml` alone.

## Layer ownership

- `vaft.process` takes machine facts as arguments and does not import
  `vaft.machine_mapping` or `workflow`; `vaft.formula` imports nothing machine-
  or representation-specific. The layer contract is
  `test/test_architecture_guards.py`; its allowlists only shrink.
- Machine facts (ports, positions, frequencies, channel tables, shot eras) live
  in the canonical registry `vaft/machine_mapping/vest.yaml`. Read them through
  `vaft.machine_mapping`; do not add a second YAML table of them.
- `vaft.machine_mapping` builds the machine's IDS. A code adapter under
  `vaft.code` reads and writes its own code's inputs and outputs and goes
  through the machine-mapping API for machine IDS.
- Only `vaft.plot` imports `matplotlib.pyplot`
  (`test/test_no_pyplot_outside_plot.py`). Other layers build view models or
  draw on a `matplotlib.figure.Figure`.
- Scientific computation is not duplicated in plot, diagram, GUI or MCP layers.

## Public API

- A public module declares `__all__`; the catalog is
  [`docs/api_inventory.yml`](docs/api_inventory.yml), checked by
  `test/test_docs_api.py`.
- Formula, processing and plot docstrings follow their contracts
  ([Formula](CONTRIBUTING.md#formula-docstrings),
  [Processing](CONTRIBUTING.md#processing-docstrings),
  [Plot](CONTRIBUTING.md#plot-docstrings)). A new `@renderer` carries
  `Interpretation` (and `Limitations` for the view kinds that require it) from
  the start, and gets a thumbnail manifest entry
  (`python -m vaft.plot.docs_thumbnails --only <name>`).

## Writing

- Explain behaviour, units, conventions and validity limits in the text itself;
  an issue number is not a rationale
  ([References and provenance](CONTRIBUTING.md#references-and-provenance)).
- Put each piece of documentation on its own surface
  ([Documentation surfaces](CONTRIBUTING.md#documentation-surfaces)); keep
  `README.md` and `README.ko.md` in step.
- Repository files are written in English.

## Studies, data and size

- Per-issue scripts and notes go under `vaft/validation/studies/<name>/` and do
  not ship in the wheel unless packaging, `MANIFEST.in` and
  `test/verify_dist.py` all say so ([Issue studies](CONTRIBUTING.md#issue-studies)).
  Study hypotheses are not library data.
- Large files follow the footprint guard
  ([Large files](CONTRIBUTING.md#large-files-and-repository-footprint));
  notebooks follow the output budget ([Notebooks](CONTRIBUTING.md#notebooks)).
- No credentials, personal paths or private hosts in tracked files. A script
  that needs a local file takes its path as an argument.

## Reporting

- Say what was run and what it showed. Distinguish tested, inferred and
  unverified claims; do not report a test that was not run.
- Keep structural changes apart from changes in physics or numerical
  behaviour, and preserve provenance when moving code.
