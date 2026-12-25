# Contributing to VAFT

## Branches

Feature and fix work targets `develop`. `main` carries releases.

## What CI asks on each branch

The two branches answer different questions, and they are gated accordingly.

`develop` asks:

> Is this change safe to integrate with ongoing development?

`main` asks:

> Is this integrated state scientifically validated and supported across
> VAFT's declared platforms?

| | `develop` | `main` |
| --- | --- | --- |
| Required checks | `merge-gate` (= `package` + `core-test` + `footprint`, on Actions or on the lab cluster) | `package`, `test`, `tutorial` |
| Test selection | `pytest -m "core and not perf"` on Linux | the whole suite on Linux **and** Windows, `slow` tests included |
| Answers | development confidence | release confidence and supported-platform qualification |
| Measured wall clock | ~4 min | ~35 min |

Full cross-platform validation is essential for VAFT — Windows is a first-class
supported platform, and the Windows leg has caught defects that were invisible
elsewhere. The split between the gates decides *when* the full platform claim is
proven, not whether it is. It is release qualification, not a toll on every intermediate
feature PR, which is what a ~34-minute gate on every merge into `develop` had
become. Measured on the run that introduced the split: `test (Linux)` 27.8 min
and `test (Windows)` 34.1 min, against `core-test` at 3m46s and `package` at
44s.

The full matrix still runs on the **push** to `develop`, after a PR lands. That
costs no merge latency and is what keeps the trade honest: a platform regression
surfaces within one merge, on the branch that caused it, rather than waiting for
`develop -> main` qualification. It is deliberately not a required check there.

`slow` tests — notebook execution and the tutorial session — run only on the
`main` gate. Nothing is skipped anywhere; those tests move gates, they do not
stop running.

### Two ways to satisfy the develop gate

The develop ruleset requires a single commit status, `merge-gate`, on the PR
head. Two routes post it, and whichever passes first unblocks the merge:

1. **GitHub Actions.** The `post merge-gate` job in `Package CI` runs after
   `package`, `core-test` and `footprint` and posts `merge-gate: success` only
   when all three passed.
2. **The lab Slurm cluster (tdst).** When the Actions queue is backed up,
   `.github/scripts/tdst_gate.sh <PR>` runs the same steps — footprint guard, ruff F821,
   `pytest -m "core and not perf"`, build + `twine check` + `verify_dist.py` +
   wheel smoke — on GitHub's own merge ref `refs/pull/<PR>/merge`, inside one
   Slurm allocation, and on a pass posts `merge-gate: success`. Its verdict
   (pass or fail) is also posted as the informational `tdst-ci` status. Run it
   from a workstation with `gh` authenticated and ssh access to the cluster;
   the host and Slurm account come from `~/.config/vaft/tdst-gate.env`
   (`VAFT_TDST_SSH`, `VAFT_TDST_SBATCH`), never from the repository.
   `VAFT_TDST_NO_STATUS=1` makes it a dry run that only prints the verdict;
   `VAFT_TDST_ROOT` and `VAFT_TDST_PYTHON` override the remote work root and
   interpreter.

Neither route ever posts a failure to `merge-gate`, so a red run on one route
cannot overwrite a green verdict from the other; a PR with no green route stays
blocked with the status "expected". The status is accepted from any source
(no `integration_id`), which is what lets the cluster post it — so it is a
convention among people with write access, like the admin bypass below, and
it is auditable in each commit's status history. A new push changes the head
SHA and therefore needs a new verdict. A status sticks to its SHA: a later red
re-run does not withdraw a green `merge-gate`, so to revoke one, post
`merge-gate: failure` on that SHA by hand.

The cluster route runs the PR's code as the operator's cluster account, so the
script refuses PRs from forks unless `--allow-fork` is given after reading the
diff. The Actions route skips fork PRs too (their token cannot post statuses);
a fork PR therefore merges only through a deliberate cluster run or the admin
bypass.

The cluster route is the same *selection* on the same *tree*, not an identical
environment: Python 3.14 from conda-forge and `uv pip install --no-sources`
instead of `actions/setup-python` and pip. A failure that appears on only one
route is worth reporting.

## Branch protection is configured as code

Both branches' protection lives in
[`.github/rulesets/develop.json`](.github/rulesets/develop.json) and
[`.github/rulesets/main.json`](.github/rulesets/main.json), not only in the
repository's web settings. Edit the file, get it reviewed like any other change,
then re-apply it — that way the configuration is reviewable and recoverable
rather than being whatever someone last clicked.

What `develop.json` enforces:

| Rule | Effect |
| --- | --- |
| `required_status_checks` | The `merge-gate` commit status must be `success` before anything merges into `develop`; it means `core-test`, `package` and the footprint guard passed, on Actions or on the lab cluster (see "Two ways to satisfy the develop gate"). |
| `deletion` | `develop` cannot be deleted. |
| `non_fast_forward` | `develop` cannot be force-pushed. |
| `bypass_actors` | The Admin repository role may bypass the above, for repository recovery only — see below. |

`main.json` is the same shape with no bypass actors and a third required check,
`tutorial`: a release must not ship decks that no longer build.

Three decisions worth knowing about, recorded here rather than buried in the API
payload:

- **`package` is required alongside the test gate on both branches.** It
  builds the distributions, checks the data policy and wheel size, and
  smoke-imports the installed wheel.
  It is cheap and already green, and it catches packaging breakage that the
  test suite does not.
- **Repository admins can bypass, for repository recovery only.**
  `bypass_actors` carries the Admin repository role (`RepositoryRole` id 5) in
  `always` mode, so a `develop` that CI itself cannot unblock — a broken
  workflow file, a wedged runner, a bad merge that makes the suite unrunnable —
  can still be repaired directly. **That is the entire intended use.** Normal
  work goes through a pull request with the required checks green, the same as
  for anyone else; the bypass existing does not make it an ordinary route
  around a red build. GitHub cannot enforce "emergencies only" — it is a
  capability, and this paragraph is the policy. Bypass use is visible in the
  repository's rule-insights log, so it is auditable after the fact.
- **"Require branches to be up to date before merging" is off**
  (`strict_required_status_checks_policy: false`). Turning it on forces a
  rebase and a full re-run on nearly every merge; at this repository's merge
  rate the cost outweighs the narrow class of semantic conflict it catches.

`tutorial` is deliberately **not** required on `develop`. It installs TeX Live
and rebuilds every slide deck, so making it blocking there would gate ordinary
feature work on a slow, toolchain-sensitive job. It is required on `main`,
where a deck that no longer builds is a release defect.

### Applying it

Needs repository admin rights:

```bash
gh api -X POST repos/VEST-Tokamak/vaft/rulesets --input .github/rulesets/develop.json
```

To update an existing ruleset in place, find its id and `PUT` instead:

```bash
gh api repos/VEST-Tokamak/vaft/rulesets --jq '.[] | "\(.id) \(.name) \(.enforcement)"'
```

```bash
gh api -X PUT repos/VEST-Tokamak/vaft/rulesets/<id> --input .github/rulesets/develop.json
```

### Verifying it

```bash
gh api repos/VEST-Tokamak/vaft/rulesets --jq '.[] | "\(.id) \(.name) \(.target) \(.enforcement)"'
```

`develop` and `main` should both appear as `branch active`. Nothing verifies
that the applied rulesets still match these files — if they drift, re-apply the
file. To see the rules a branch actually resolves to:

```bash
gh api repos/VEST-Tokamak/vaft/rules/branches/develop
```

### The `main` ruleset

`main` is protected by ruleset id `2009677`, checked in as
[`.github/rulesets/main.json`](.github/rulesets/main.json). It is active,
targets `refs/heads/main`, and requires `package`, `test` and `tutorial`. It
carries **no** bypass actors: unlike `develop`, an admin cannot push a release
past a red build.

It also requires a **pull request**, with zero approving reviews. The rule is
there to close direct pushes, not to add a review gate: required status checks
do not apply to a push, so without it the three checks above gated only the
route nobody was forced to take. Requiring an *approval* on top would be a
different thing — GitHub will not let an author approve their own pull request,
and releases here are routinely solo-authored, so every release would need a
bypass that `main` deliberately does not have. The gate that binds is a green
build.

It predates the develop ruleset and was for a long time described here as
disabled and targeting `~ALL` refs. That has not been true since it was
retargeted; the file is now the record, and it is applied and verified exactly
like `develop.json` above, substituting its own id.

## Formula docstrings

Every public function in `vaft/formula` documents itself in one layout, and
`test/packages/formula/test_formula_docstrings.py` enforces it: a one-sentence summary, the
definition (math in `$..$`), numpydoc `Parameters` / `Returns` whose description
paragraph closes with a unit tag such as `[Wb/rad]` or `[-]`, and any of the
sections `Convention`, `Physical interpretation`, `Assumptions`, `Validity`,
`Limitations`, `Numerical notes`, `References` (`.. [1] Author, Journal vol
(year) page, Eq. (n).`).  Empirical fits open `Validity` with the sentence
`Empirical fit.`; convention-sensitive functions carry a `Convention` section;
a known defect goes under `Limitations` as `Tracked in #NNN` rather than into
the kernel.  The policy lists that decide which functions are definitional,
convention-sensitive or empirical live in the test file.

The docstring is the only source of truth: `vaft.formula.describe(name)`,
`vaft.formula.search(text)` and `vaft.formula.list_formulas(category=...)` parse
it on demand (the catalog is never imported by `import vaft.formula` or by a
physics submodule -- `test/packages/formula/test_formula_catalog.py` pins that), and the site's
reference pages under `/reference/formula/` are generated from the same text by
`python -m vaft.formula.catalog`, which `docs/build.py` runs for you.

Some diagrams are generated from the catalog as well, and they are hash-pinned.
`docs/assets/diagrams/reduced_representation_hierarchy.svg` renders the number
of catalogued formulas whose `Reduction` section lands in each cell, and the
build record on the SVG's second line holds the SHA-256 of the TikZ it was
rendered from. A formula change that adds or removes a `Reduction` section,
changes its `input`, `output`, `role` or `kind`, or moves the first return
unit to or from `[-]` therefore changes that diagram without touching
`vaft.diagram` (the `reduction_graph_*.svg` likewise follow the `kind` of
every formula they name). Such a PR runs `python -m vaft.diagram.build`
(needs `latex` and `dvisvgm`) and commits the regenerated SVG;
`python -m vaft.diagram.build --check`, which CI runs on every pull request,
fails until it does. The Diagrams guide's "Regenerating and checking" section
has the details.

### Adding a diagram

A new diagram touches its own family module, its own test file, its own
SVGs and its own guide section -- no shared list:

1. **Builder and exports.** Write the builder in its family module
   (`vaft/diagram/_<family>.py`, a new one for a new family) and add its name
   to that module's literal `EXPORTS` tuple.
2. **Reference assets.** Add each committed SVG to the module's
   `CANONICAL_ASSETS` dict, `"<asset>.svg": ("<builder>", {keyword arguments})`.
   `vaft.diagram.build.CANONICAL` collects them; a builder may only draw assets
   declared by the module that exports it.
3. **Index.** Run `python -m vaft.diagram.build --index`. It rewrites the
   generated `vaft/diagram/_index.py` (names sorted, so parallel branches
   rarely touch the same lines). If a merge does leave conflict markers in it,
   run `python vaft/diagram/build.py --index` -- as a file, since
   `vaft.diagram` cannot import a broken index -- and commit the result.
   `vaft.diagram.__all__` keeps the frozen legacy order and appends new names
   sorted. `--check` fails while the index is stale.
4. **Test.** Add `test/packages/diagram/test_diagram_<family>.py`. For the
   develop gate, `CORE_GLOBS` in `test/core_selection.py` selects every
   `test_diagram_*.py` in `test/packages/diagram/` unless
   listed in `CORE_EXCLUDED`. If a module is too slow for the gate, list it
   there with a reason. A `slow` marker alone is insufficient because the
   gate rejects modules marked `slow` instead of skipping them.
5. **SVGs.** Run `python -m vaft.diagram.build` (needs `latex` and `dvisvgm`)
   and commit the rendered SVGs; `python -m vaft.diagram.build --check` must
   report no problems.
6. **Guide.** Explain the diagram in the Diagrams guide. Its sections are
   separate files, `docs/_includes/diagrams/NNN_<section>.md`, included in
   numeric-prefix order by the shell `docs/_guide/Diagrams.md`; extend the
   family's section, or add a new file with an unused prefix between its
   neighbours -- the shell and the catalog's `guide_sections` list pick it up
   with no other edit. A section file has no front matter.
7. **Styles.** A style only one diagram uses is written inline on its items
   (`Polyline.style` and friends). Never add it to
   `vaft/diagram/templates/standalone.tex`: any change there re-hashes every
   committed SVG and conflicts with every open diagram PR. Shared styles go in
   one dedicated PR.

A function whose place among the scientific quantities nothing else states
may add a `Semantics` section, the same in formulas and processes:

```text
Semantics
---------
consumes: plasma_current, minor_radius
produces: q95
```

Each term must be a quantity of `vaft.plot.taxonomy` (a canonical quantity, a
quantity subject or a registered alias); the generated ontology at
`/reference/ontology/` fails on any other term, so add a missing quantity to the
taxonomy on purpose rather than spelling one into a docstring. Leave it off
generic helpers, and off functions a `Reduction` relation or a diagnostic
mapping already connects.

A formula whose uncertainty propagation is worth stating may add an
`Uncertainty propagation` section: the input order, the analytic Jacobian or
differential relation, what is held fixed, and where first order fails.
Attach a domain-owned Jacobian with
`vaft.formula._propagation.jacobian(derivative, wrt=(...), domain=...)`, which
returns the same function object; `derivative` and `domain` receive every
argument of the call by name, so give them `**_`. Such a formula must have the section; the catalog flags
it otherwise. `vaft.formula.sensitivity.propagate_formula_uncertainty` is the
opt-in way to use either.

## Processing docstrings

`vaft/process` uses the same parser (`vaft/_docstring.py`) and the same unit-tag
rule, and a different vocabulary, because a processing routine answers a
different question: how is this input turned into this output?  Its sections
are `Processing steps`, `Input semantics`, `Output semantics`, `Defaults`,
`Convention`, `Assumptions`, `Applicability`, `Limitations`, `Semantics`, `Provenance`.
`Input semantics` and `Output semantics` are prose about the data (measured,
reconstructed, synthetic); `Semantics` is the structured list of vocabulary
quantities described under formula docstrings above.
`Applicability` opens with `Machine-independent.` or `VEST-specific.`;
`Defaults` classifies each default that matters (legacy compatibility value,
validated-workflow default, numerical convenience, ...); `Provenance` takes
the same `.. [1] text` form as `References` but cites a MATLAB file, a
`vest.yaml` key or an issue as readily as a paper.
`test/packages/process/test_process_docstrings.py` enforces it for every category in
`vaft.process.catalog.CATEGORIES`: each must collect at least one function and
every function in it must conform, so a new or edited module that breaks the
contract fails the suite. The catalog's own `conforming` flag is what
the site reads to decide which categories get a reference page.

Machine policy does not live in `vaft/process`. A number that is true of VEST
and not of the algorithm -- a statistical coefficient, an assumed impurity
fraction, which radial coordinate profiles are fitted in -- belongs in
`vaft/machine_mapping/vest.yaml` with a `status` (`assumed`, `measured`,
`inferred`) and its provenance, is resolved per shot by a function in
`vaft/machine_mapping` (for kinetic profiles,
`vest_core_profiles_policy(shot)`), and is handed to the generic routine by
the pipeline that calls it. `test/packages/machine_mapping/test_vest_core_profiles_policy.py` pins
that `vaft.process.profile` and `vaft.process.atomic` hold no such number
and never import the machine layer.

`vaft.process.describe(name)`, `vaft.process.search(text)` and
`vaft.process.list_processes(category=...)` read the docstrings on demand and
are never imported by `import vaft.process`; `/reference/process/` is generated
by `python -m vaft.process.catalog`, which `docs/build.py` runs for you.

## Plot docstrings

`vaft/plot` uses the same parser for a third question: what does this figure
show, how is it read, and what can it not tell you?  The docstring of a
canonical renderer -- the `@renderer`-registered function `vaft.plot.<name>` --
carries a one-sentence summary and any of the sections `Interpretation`,
`Options`, `Convention`, `Applicability`, `Limitations`, `References`, `Notes`,
`See Also`, `Examples`, `Warnings`, plus numpydoc `Parameters` / `Returns` /
`Raises` without unit tags (a renderer takes a view model, not a physical
quantity).  `vaft/plot/_docstring.py` declares the vocabulary.

- `Interpretation` is required: what the figure exposes, which scientific
  questions it is used for, which features a reader inspects, and how the
  drawn representation relates to the physical quantity.  Concise guidance,
  not a textbook chapter.
- `Options` explains the options that change the scientific representation
  (radial coordinate, normalization, uncertainty and validity display,
  reference lines, contour style, overlays) by what they *mean*.  The option
  values are defined structurally (`vaft.plot.controls`, the plot's
  capability), so never re-enumerate a vocabulary; the test refuses an
  `Options` that spells out every member of one.  Generic styling keywords
  are not listed.
- `Limitations` states what must not be concluded from the plot alone; it is
  required for profile, spatial, field, spectrum, spectrogram, overview and
  table views and for every `equilibrium` plot.  A known defect is written
  `Tracked in #NNN`.
- `See Also` names related registered plots, one per line as `name : why`.
- If `Parameters` is present it documents every named signature parameter,
  in order.

The docstring is the only source of human-facing scientific guidance:
`vaft.plot.documentation(name)` parses it into a `PlotDocumentation` (summary,
sections, and the `interpretation` / `options` / `limitations` shortcuts,
`as_dict()` for JSON) that both `/reference/plot/` (through
`python -m vaft.plot.docs_catalog`) and GUI help surfaces read.  Do not add
scientific prose to `PlotSpec` or keep a second description table anywhere;
the registry answers structural questions (model, DD paths, options), the
docstring scientific ones.  `test/packages/plot/test_plot_docstrings.py` enforces the
contract, and its `PENDING` set names the plots not yet migrated: a plot
leaves it the moment it conforms, and a newly registered plot must conform
from the start (`PENDING_CEILING` only goes down).

## Documentation

The site published at <https://vest-tokamak.github.io/vaft/> is built from
`docs/` on the code branches: the root from `main`, `/develop/` from `develop`.
Both are composed and published as one commit on `gh-pages`, which holds
generated output only and must never be edited by hand.

```bash
cd docs && bundle install
python build.py                 # dry run: both tracks, composed and validated
npm run docs:serve              # local preview of this branch's pages
npm run test:docs               # build and validate the stable track
```

A push to `main` or `develop` rebuilds both tracks and republishes the whole
site through `.github/workflows/docs.yml`. A page belongs to the branch whose
library it documents, so a fix wanted on both tracks travels from `develop` to
`main` like any other change. `docs/README.md` has the details.

## Documentation surfaces

The section above covers how the site is built.
This one covers what belongs where. Each surface has one job, and adding
material to the wrong one is how the README became a manual, a history, and an
architecture document at once.

| Surface | Job | Not this |
| --- | --- | --- |
| `README.md` / `README.ko.md` | Landing page: what VAFT is, what you can do with it, how to start, where to go next | Reference material, extended history, API detail |
| `tutorials/` | Taught course, offline-first, one session at a time | Research procedures, narrow techniques |
| `notebooks/` + `notebooks/README.md` | Research workflows — to be indexed by scientific question (grouped by pipeline stage until then) | Teaching scaffolding |
| `docs/` -> [the site](https://vest-tokamak.github.io/vaft/) | Long-form workflows, API reference, machine and research archive | Anything that must ship with the source |
| `THIRD_PARTY_NOTICES.md` | Licence reproduction — a distribution obligation, so it ships with the source | Prose about dependencies |

Three rules:

1. **Keep the two READMEs semantically synchronized.** `README.ko.md` is not
   optional and not a lagging translation. `test/docs/test_readme_consistency.py`
   pins the core message, the identity narrative, the four framework concepts
   and their order, and every relative link. `test/docs/test_docs_snippets.py` holds
   the site to the same standard for code: every `vaft.*` name a python fence
   mentions must resolve, every call must bind to the current signature, and
   none may be a superseded plot name. `test/docs/test_docs_snippets_run.py` then
   **executes** every python fence of the rendered pages and both READMEs,
   offline, against the packaged sample (`vaft`, `np`, `plt`,
   `ods = vaft.omas.sample_ods()` and `shot` are predefined; the fences of one
   page share a namespace). A fence that cannot run like that carries a marker
   on the line above it, with a class and a reason:
   `<!-- docs-snippet: skip needs-database (loads shot 39915 from HSDS) -->`.
   The classes are `needs-database`, `needs-raw-source`, `needs-external-code`,
   `needs-file`, `needs-data`, `fragment` and `signature`. Write output to
   relative paths so an executed sample stays inside the scratch directory.
2. **Do not present planned capability as shipped.** Semantic knowledge graphs,
   machine-actionable provenance, digital-twin integration and autonomous
   research agents are long-term direction. Label them, or the test fails.
3. **Use the shared vocabulary**: *scientific framework*
   rather than only "Python library" — the word the READMEs, the site and the
   repository's About text all use; *VEST reference implementation* without implying
   VAFT is VEST-only; *validated / analysis-ready data*; *traceable and
   reproducible*; *machine-agnostic tokamak research*. VAFT **interoperates
   with** community physics codes — it does not own or embed them.

## References and provenance

Code, docstrings, comments, guides and notebook prose explain **what** the
code does, **why**, and **under which assumptions** in their own words. A
reader should not have to open a GitHub issue or pull request to understand
the current behaviour, a unit, a sign convention or a validity limit.

- **No ticket-only rationale.** `"""Reject the slice (#NNNN)."""` tells a
  reader nothing; say what is rejected and why. A scientific claim cites the
  physics or the primary literature, not the discussion where it was settled.
- **Current behaviour and history are kept apart.** "Used to …", "since
  #NNNN" and "fixed in #NNNN" belong in commit messages, PR descriptions and
  release notes, not next to the code that is true today.
- **Some references stay, labelled for what they are:**
  - an *open limitation* the code works around — `Open: #NNNN (…what is missing…)`;
  - *compatibility and migration* — a deprecation message naming the version and
    the ticket that removes the old name;
  - *provenance and reproducibility* — the validation record, run record or study
    a number was taken from;
  - release notes and changelogs, which are history by definition.
- Identifiers that carry a number — file names, fixture names, study folders —
  are not prose and are not renamed to lose it.

`.github/scripts/audit_issue_refs.py` lists every reference in tracked text,
excludes what is not one (shot numbers, flux loops `#1`–`#15`, colours, data
files, generated assets), and compares the rest with
`.github/issue-refs-baseline.json`. A reference the baseline does not know is
reported by the non-blocking `issue-refs` job of Package CI. When one is
deliberate, record it with its reason:

```bash
python .github/scripts/audit_issue_refs.py --new
python .github/scripts/audit_issue_refs.py --paths vaft/plot --format csv -o refs.csv
python .github/scripts/audit_issue_refs.py --paths vaft/plot --write-baseline \
    --retain "vaft/plot/display.py:NNNN:open-limitation:no surface resolver yet"
```

Bare counts in the baseline are references that predate this convention and
are still to be reviewed; an entry with a reason is kept on purpose.

## Notebooks

Notebook outputs are normalized by the repository's pre-commit hook. Install it
with `pre-commit install`; the hook retains only static text and image results.
To normalize notebooks manually, run:

```bash
python notebooks/_clean_outputs.py notebooks/
```

Directories are searched recursively. Two read-only modes measure and police
the stored outputs (#2597):

```bash
python notebooks/_clean_outputs.py --report --assess-png --json report.json
```

```bash
python notebooks/_clean_outputs.py --check --base-ref origin/develop
```

`--report` breaks every notebook down by cell, output and MIME type (encoded
and decoded image bytes, dimensions, largest outputs, repeated figures).
`--check` runs in the pre-commit hook and in `core-test`: a notebook above
`NOTEBOOK_BUDGET_BYTES` (3 MB, below the repository-wide 5 MB review) fails
only when it is new or grew; legacy notebooks above it are reported. A
notebook that must stay larger gets an entry in `BUDGET_EXCEPTIONS` with its
own ceiling and the reason. Oversized images are reported, never resized.
`--optimize-png` re-encodes PNG outputs losslessly (Pillow, already a
Matplotlib dependency) and keeps a result only when it is smaller and decodes
to identical pixels, mode, size and metadata; it is opt-in, because rewriting
an unchanged notebook adds a blob to history for a ~0.2 % saving.
`tutorials/` notebooks keep their no-output policy and are not in scope.

## Issue studies

A per-issue study -- the scripts that were run and the notes that were written
while an issue was investigated -- goes under `vaft/validation/studies/<name>/`,
as a regular package with an `__init__.py`, so its scripts run from an
installed tree as `python -m vaft.validation.studies.<name>.<script>` rather
than as a `PYTHONPATH=.` path run (which imports whichever `vaft` is first on
the path). `vaft.validation` never imports the studies, and the API catalog
skips them (`scripts` in `docs/api_inventory.yml`). A new folder does not ship
in the wheel unless it is added to `[tool.setuptools.packages.find]`,
`MANIFEST.in` and `test/verify_dist.py` together; notes, run records and
inputs that are not in the repository never do, and a script that needs such
a file takes its path as a command-line argument.

## Large files and repository footprint

The storage policy (`docs/architecture/data_assets/storage_policy.md`, #2304)
keeps the repository for code, small fixtures and pinned metadata. The
`footprint` job of `Package CI` (part of `merge-gate`) enforces its size rule
on every pull request, judging only what the change adds, so files already in
the tree never fail an unrelated PR:

| Rule | Fails when the diff |
| --- | --- |
| `large-blob` | adds or modifies a file of 5 MB (5,000,000 bytes) or more whose path is not in the allow-list, or exceeds the entry's `max_bytes`; regenerating a tracked large file counts. Research notebooks (`notebooks/**/*.ipynb`) follow the notebook output budget (#2597) instead |
| `lfs-pointer`, `lfs-rule` | adds or modifies a Git LFS pointer, or adds a `filter=lfs` rule to any `.gitattributes` |
| `directory-growth` | grows one directory (with its subdirectories) by 5 MB or more net, outside an allow-listed directory budget |
| `legacy` | adds or modifies anything under `vaft/data/legacy/` that is not a registered lightweight text resource (#2598) |

Where a large asset goes instead: a reference sample or reference table to a
versioned GitHub Release through the sample release lock (#2328); experimental
or computed data to FileDB/HSDS; anything regenerable to the local cache. When
a file genuinely belongs in Git, add an entry (path, max bytes, reason, issue)
to `workflow/data_asset_audit/footprint_allowlist.json` in the same PR, where
the reviewer sees it. The guard runs locally the same way:

```bash
python workflow/data_asset_audit/footprint_guard.py --base origin/develop --head HEAD
```

`pre-commit install` also runs it on what is staged. The rules, the legacy
registry and the request procedure are in
`docs/architecture/data_assets/footprint_guard.md`.

## Running the tests

```bash
python -m pip install -e ".[dev]"
```

Before pushing a pull request into `develop`, run what gates it:

```bash
python -m pytest -q -m "core and not perf"
```

The whole suite is release qualification rather than a pre-push step — it is what
the `main` gate runs, on Linux and on Windows, and what runs on the push to
`develop` after a PR lands. Run it when you want that answer:

```bash
python -m pytest -q
```

Tests that need external resources — a CHEASE build, the VEST HSDS server, a
mounted diagnostic share — skip themselves with a reason. Everything else must
pass in an environment built from `pyproject.toml` alone.

### Markers

Four markers are registered in `pyproject.toml`, and they are how CI slices the
suite.

| Marker | Meaning | Where it runs |
| --- | --- | --- |
| `core` | the development-confidence selection | the required `develop` gate |
| `slow` | release-confidence checks — notebook and tutorial execution | the `main` gate only |
| `perf` | performance budgets, calibrated against the Linux runner class | the full Linux suite only — deselected on Windows and in the `develop` gate |
| `integration` | opt-in read-only HSDS or IMAS access | wherever the resource is reachable; self-skips otherwise |

The develop gate is `-m "core and not perf"`, the command at the top of this
section. `perf` is deselected there for the same reason the Windows leg drops it:
a wall-clock ratio is the last thing to trust in a job built to be quick.

`core` is not written into test modules by hand. It is one declared list in
[`test/core_selection.py`](test/core_selection.py), applied during collection by
`test/conftest.py`, so the whole develop gate is reviewable in a single diff.
`test/architecture/ci/test_core_selection.py` holds the list to what it declares — every entry
must exist, no `slow` module may be in it, the workflow must still run the
expression above, and the marker must be applied early enough that `-m core`
selects anything at all.

Adding a test to the core selection means adding a line to that list, with a
reason. The bar is a contract that fails loudly and cheaply: import and
namespace shape, public API surface, layer boundaries, registries and
taxonomies, serialization round-trips, packaging policy. Scientific regression
and validation coverage belongs in the full suite, which the `main` gate and the
post-merge `develop` run both execute in full.

When adding a test, decide on scope, intent and cost separately:

- **Scope** — what it touches: a pure schema round-trip needs nothing external;
  a test reading the VEST HSDS server is `integration`, runs when the server is
  reachable, and self-skips with a reason only when it is not.
- **Intent** — what a failure means: a broken public import is a contract
  (a `core` candidate); a drifted equilibrium value is a scientific regression
  that belongs in the full suite.
- **Cost** — what it takes to run: executing a tutorial notebook is `slow`; a
  wall-clock budget is `perf`; a cheap regression check still stays out of
  `core`, because intent, not cost, decides that.

### Where a test goes

No test module sits directly under `test/`. Choose the folder by what the test
checks:

| It checks | Put it in |
| --- | --- |
| one package `vaft/<name>/` | `test/packages/<name>/` |
| one workflow `workflow/<name>/` | `test/workflow/<name>/` |
| files in `docs/`, `notebooks/`, `tutorials/` or `install/` | the folder of that name under `test/` |
| a result that several packages produce together | `test/integration/` |
| a rule for the whole repository: API boundaries, CI, packaging | `test/architecture/` |
| the data-model contracts | `test/contracts/` |

File names must be unique across all of `test/`. Data stays in `test/data/`, and
helpers that several folders share stay directly under `test/`.
`test/architecture/ci/test_test_layout.py` enforces the folders.

### Writing a focused test

Choose the folder with the table above. Group related
behaviours in a cohesive file. Decide intent, required resources and cost
separately using the markers above.

Name the behaviour and its observable result. Arrange the smallest useful
input, exercise the behaviour and assert the result. Keep fixtures local when
only one module needs them. Classes can group examples that share a subject.
Section labels are optional.

- In `test/packages/process/signal_processing/test_resample_anti_alias.py`, plain interpolation of a 40 kHz tone
  onto a 25 kHz grid produces a 10 kHz alias. If that positive control fails,
  check the input and measurement before interpreting the filter result.
  In `test_resample_to_time_rejects_the_same_tone`, the amplitude at 10 kHz
  and the absolute peak belong together because both check rejection on the
  same output.
- In `test_short_source_is_not_decimated_into_an_alias`, a record too short
  to filter once fell back to interpolation and let the alias through.
  Check that the default warns and returns NaNs. The explicit
  `unfiltered="keep"` option warns and preserves interpolation on that input.
- In `test/packages/code/efit/test_efit_config.py`,
  `test_invalid_scientific_configuration_fails_before_execution` checks
  `ValueError` and the matching diagnostic together. A later solver failure
  would leave configuration validation untested.

Split unrelated failures when one assertion would hide the other. During
review, look for mixed responsibilities in files over 500 lines, hidden setup
in test definitions over 40 lines or local fixture chains deeper than three
levels, and unexpected work in unit test calls over 100 ms excluding setup
and teardown. These prompts are advisory. See the
[measurements and their limitations](https://github.com/VEST-Tokamak/vaft/issues/2769#issuecomment-7863792246).

### Inventorying a selection

[`.github/scripts/test_inventory.py`](.github/scripts/test_inventory.py) is an
opt-in, selection-neutral observer: it runs pytest with the arguments you pass,
writes one JSON report of what that call collected, selected and deselected
(module sizes, marker mix, parametrisation), and exits with pytest's own
status. It filters, marks or fails nothing itself, and no workflow runs it.
From the repository root, record a report, then compare a later run with it:

```bash
python .github/scripts/test_inventory.py --output inventory.json -- --collect-only -q -m "core and not perf"
python .github/scripts/test_inventory.py --base inventory.json --output inventory-new.json -- --collect-only -q -m "core and not perf"
```

Compare only reports produced on the same environment and with the same pytest
arguments, on revisions that contain the script; anything else mixes setup
noise into the numbers. `--collect-only` covers collection only. Runtime skips,
xfails and most warnings appear only when the tests execute; removing
`--collect-only` executes the selected tests, so do that only when you need
them. Run the inventory serially, without pytest-xdist (`-n`): under xdist the
controller process may see no items and the report comes out empty. The
`delta` is informational, not a threshold: items removed without a deselection
hook (such as the helper dropped by `test/conftest.py`) do not appear, and an
unreadable `--base` yields `delta.error` instead of a comparison.
