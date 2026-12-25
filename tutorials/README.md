# VAFT Introductory Tutorial Course

A six-session introductory course that teaches VAFT through the scientific
lifecycle it exists to support:

```text
VEST machine and experiment -> validated, analysis-ready data
  -> visualization and interpretation -> physics analysis and modeling
  -> reproducible scientific result
```

The sessions are executable research examples, not an API catalogue. Each one
answers a question a VEST researcher actually has, and the framework is
introduced as it becomes needed rather than up front.

This directory holds the course contract, the session notebooks, and their slide
decks. Detailed teaching material is completed one session at a time.

## Audience and prerequisites

The course is for students and researchers who are new to VAFT and may also be
new to fusion-plasma data analysis. Learners should be comfortable reading
basic Python and running Jupyter notebooks. The course itself introduces the
VAFT, OMAS/IMAS, VEST-database, and tokamak-physics concepts needed by each
exercise; it does not assume prior experience with VAFT or external fusion
codes.

Use a source checkout with the development dependencies installed. If you are
setting up a machine for the first time, follow [`install/README.md`](../install/README.md)
and verify the result before the session starts:

```bash
bash install/linux.sh          # or macos.sh / windows_wsl.sh / windows_native.ps1
python install/check_vaft_environment.py
python -m pip install -e ".[dev]"
python tutorials/_strip_outputs.py --install
```

The last line keeps your run results out of git: it registers a clean filter
in this clone, so `git diff` shows no change for an executed and saved tutorial
notebook and `git add` stores it without outputs, while your working copy keeps
them. (`git status` may still list the file until the next `git add`.) It applies to `tutorials/` notebooks only, and
`python tutorials/_strip_outputs.py --uninstall` removes it.

Environment setup is not a learning objective of this course. Budget 15-20
minutes for it beforehand.

The optional lab path also requires configured VEST HSDS credentials and the
relevant external-code roots, such as `CHEASEHOME`, `EFITHOME`, and `GPECHOME`.

## Course progression

| Session | Topic | Workflow role | Status |
| --- | --- | --- | --- |
| 01 | Getting Started with VAFT | diagnostic data and public plotting APIs | complete |
| 02 | Startup Scenario and Vacuum Fields | breakdown timing, actuators, vessel circuit, vacuum-field startup proxies, reduced models of burn-through, shielding, current penetration, ramp and flux closure, multi-shot comparison | complete |
| 03 | Equilibrium and Kinetic Profiles | one chain: shape, force-balanced analytic equilibrium with kappa / delta / nu scans, EFIT reconstruction and its validation (constraints, uncertainties, weights), flux-coordinate mapping and profile-fit statistics, magnetic against kinetic EFIT, derived plasma state, Grad-Shafranov residual and CHEASE perturbations, multi-time and multi-shot comparison | complete |
| 04 | Fluctuation Diagnostics for Plasma Perturbations and Transient Events | lab vs plasma frame, VEST fluctuation-diagnostic coverage, Mirnov / SXR / fast-camera perturbations, cross-spectral coherence and phase, toroidal mode number with its alias step, rational surfaces, transients as sequences, multi-time and multi-shot comparison | complete |
| 05 | MHD Stability and Perturbed Equilibria | rational surfaces, CHEASE refinement and GS residual, ideal stability (DCON, $\delta W$, stable vs synthetic unstable), tearing (RDCON, $\Delta'$ at three resolutions), VEST 3-D coils and sector harmonics, vacuum field and relative phase by linearity, driven response (GPEC, total vs vacuum); offline from validated IMAS samples, solvers live in lab mode | complete |
| 06 | Operational Space and Data-Driven Analysis | archived operational history, `shot_overview` / `equilibrium_global` / `core_profiles` summary contracts, lazy vs eager database access, Tier A equilibrium population, operating-space planes with reference boundaries and applicability, stability-atlas join, ideal / resistive / local classification with QA | complete |

Each session assumes the one before it. Session 02 starts from a discharge you
can load and plot; session 03 from a discharge you can place in time; session 04
from an equilibrium you can interrogate; session 05 from a measured perturbation
and the rational surfaces it could sit on. Sessions 04 and 05 say so in their own
text.

One promise is session-scoped and worth knowing about: session 01 tells you that
you need no NumPy and no VAFT submodule imported by hand. That holds for session
01 alone. Session 02 imports NumPy; sessions 03 and 04 also reach into VAFT
submodules directly.

The intended learning path is:

```text
diagnostic data -> discharge operation -> equilibrium/profiles
-> fluctuations/transients -> MHD stability/3D response
-> database-scale operational-space analysis
```

## Execution contract

Tutorial development uses two explicit modes:

- **Offline mode** is the default. It uses existing VAFT package/repository
  samples, geometry, equilibrium files, or inputs generated in the notebook.
  It must not require credentials, network access, or external executables.
- **Lab mode** enables read-only public HSDS access and installed external
  fusion codes. A notebook must preflight each optional capability and show a
  concise learner-facing skip message when it is unavailable.

Future executable notebooks will use `VAFT_TUTORIAL_MODE=offline` (the default)
or `VAFT_TUTORIAL_MODE=lab`. Generated files belong under the directory named
by `VAFT_TUTORIAL_OUTPUT_DIR`; when unset, use `tutorials/outputs/<session>/`.
That directory is ignored by Git. Lab mode must remain read-only with respect
to shared databases.

An offline run must execute every cell without failing. For sessions whose full
scientific result requires CHEASE, DCON, RDCON, GPEC, or live campaign data,
offline mode covers data/input preparation and the interpretation contract;
the unavailable solver or database step is skipped explicitly. Tutorial code
must call VAFT public APIs and must not reproduce internal implementation logic.

Where a precomputed, validated sample of the solver step exists, offline mode
loads it instead of skipping, and lab mode falls back to it when the step cannot
run. Session 05 does this for CHEASE, DCON, RDCON and GPEC: its samples are
IMAS-compatible OMAS products in `vaft/data/samples/39915/mhd_stability/`
(repository-only), with a manifest recording lineage, solver revisions,
conventions and per-product validation, and are regenerated by
`workflow/tutorial_05_mhd_samples/build_mhd_stability_sample.py`. Live and
sample results meet in the same IDS, so the plotting code is one path. Each
stage reports four facts separately (`vaft.code.stage_status`): execution
(`not attempted`, `computed`, `failed`, `unavailable`, `incomplete`), data
source (`live`, `precomputed sample`), validation (`passed`, `failed`,
`not evaluated`) and the fallback reason — a sample never reads as a run.

## Notebook authoring contract

Each numbered notebook uses the following top-level sections in this order:

1. Session Overview
2. Physical Context
3. Load / Prepare Data
4. Guided Analysis
5. Interpretation Checkpoints
6. Integrated Analysis
7. Independent Exercise
8. Takeaways and Next Steps

Each notebook stores `metadata.vaft_tutorial` with its session number,
`status`, and supported modes. Change `status` from `scaffold` to `complete`
only after the session has its detailed outline, teaching text, executable
guided analysis, independent exercise, and verification evidence.

Committed notebooks are source artifacts, not result archives. Every code cell
must have `execution_count: null` and `outputs: []`. With the clean filter
installed (see above) git stores that form for you; without it, run
`python tutorials/_strip_outputs.py tutorials/NN_*.ipynb` to clear a notebook in
place before review. Do not add precomputed tables, model results, or tutorial-only datasets.

Existing notebooks under `notebooks/` remain specialized references. Reuse
their public VAFT workflows where mature, but keep detailed theory and narrow
research procedures there rather than copying them into this introductory
course.

## Analysis tasks

Exercises state their scientific intent in words before any code, as an **Analysis task**.
A task is a compact specification, not a conversational prompt, and it makes clear:

| element | example |
| --- | --- |
| input | the loaded discharge |
| selection | the inboard flux loops |
| reference and operation | plasma onset detected from H-alpha |
| transformation | relative time, $t' = t - t_{\mathrm{onset}}$ |
| window | $-5$ ms to $+30$ ms |
| representation | one time-series plot on a common relative axis |

and ends with **acceptance** criteria: the scientific facts any correct implementation must satisfy,
for example "only inboard loops are drawn", "$t = 0$ is the H-alpha onset", "the window is the one
asked for". Implementations are judged by those semantics, not by matching code or pixels.

The convention introduces no LLM or agent dependency; it is a human-readable specification. The same
corpus of tasks is the empirical input for a later agent/MCP interface, which must reach the
same public VAFT APIs a student uses. A task that is simple to state but needs substantial
notebook-local code to implement is evidence of a missing VAFT API, not a reason to add
tutorial-only logic.

Session 01 uses one-call tasks; session 02 gives the first multi-step task a worked implementation
and a printed acceptance check.

## Session 01 is different on purpose

Session 01 is a beginner's walkthrough of the everyday VAFT workflow:

```text
load an ODS -> inspect its IDS roots -> look at the geometry
            -> plot diagnostics -> look at the equilibrium
```

It therefore does **not** use the eight-heading analysis structure below, which
is designed for the analysis sessions. Its headings are pinned separately in
`test/verify_tutorial.py`, and its own contract is different in three ways:

- **Two imports only**, `vaft` and `matplotlib.pyplot`, explained in prose
  rather than presented as boilerplate.
- **One pattern, repeated.** Every diagnostic plot is
  `vaft.omas.plot_<subject>_<view>(ods)` followed by `plt.show()`. No `savefig`,
  no dynamic `getattr` dispatch, and no notebook-local helper functions --
  tutorial code demonstrates VAFT rather than reimplementing it.
- **External links live in an appendix.** Session 01 ends with an *Additional
  Resources* section collecting IMAS/OMAS tutorials, per-language API docs and
  Data Dictionary references. They are deliberately kept out of the
  introduction, where they would weigh down a beginner's first pass, and a test
  enforces that separation. The appendix also records which Data Dictionary
  version VAFT reads through OMAS, checked against the package rather than
  restated in prose.
- **The plotting concepts are taught, not assumed.** Session 01 explains the
  `{subject}_{view}[_{quantity}]` naming grammar and the scientific
  display policy -- why an axis reads `kA` when the ODS stores
  amperes, and what `yunit=` does. One cell exists purely to demonstrate those
  concepts and is exempt from the one-pattern rule.
- **No tutorial machinery.** No exercise framework, no mode switching, no output
  directories, no repository discovery. Exercises are ordinary comment blocks a
  student edits, and nothing the notebook does depends on hidden validation.

`test/tutorials/test_tutorial_session_01.py` enforces all of this, including that no cell
echoes a data object: one `repr(ods)` is about half a megabyte of array text.

If Session 01 needs a view that VAFT does not provide, add the view to VAFT as a
public `vaft.omas.plot_*` API and call it from the notebook. Do not compensate
with plotting code in the notebook.

## The solution repository

Completed and executed copies of the notebooks live in the private
`vaft-tutorial-solution` repository. They are a review and teaching oracle, never
a runtime dependency: the public test suite passes without any access to them,
and nothing in public CI may reference them.

## Slides: one source, two backends

Every session's slides are a single Quarto `.qmd` source in
[`presentations/`](presentations/README.md), rendered to Reveal.js HTML for live
teaching and Beamer PDF for archiving, plus a third build that shows the speaker
notes as facing pages.

```text
.qmd (canonical source)
   |-- HTML -> Reveal.js   live teaching, presenter view, speaker notes
   `-- PDF  -> Beamer      archival and printable
```

That is the design. It was piloted on session 01 and adopted for the rest of the course
once the pilot had been reviewed: both backends render from one source, the
shared theme in `presentations/_extensions/vaft/vaftslides/` gives every deck the
same identity, and speaker notes authored once in `::: {.notes}` reach the
Reveal presenter view *and* the Beamer presenter PDF.

Author one source per deck. Do not write a deck in two formats.

Build from the repository root:

```bash
make -C tutorials presentations            # every deck, all three outputs
make -C tutorials presentations-html       # Reveal.js only
make -C tutorials presentations-pdf        # archival Beamer PDFs only
make -C tutorials presentations-presenter  # Beamer PDFs with notes shown
```

Requires [Quarto](https://quarto.org), a LaTeX installation for the PDF targets,
and `rsvg-convert` (from `librsvg`) so Beamer can embed SVG figures.

### Nothing rendered is committed

The `.html`, `.pdf`, `_files/` and Quarto's caches are all git-ignored. The
Reveal.js output is a directory of JS, CSS and fonts regenerated on every render,
and committing it would put exactly the kind of generated weight into git that
the tutorial tree's rules exist to prevent. CI renders every deck on every pull
request and uploads them as the `tutorial-presentations` artifact, which is how a
reviewer sees them.

### Figures

Decks search `figures/common/` and their own numbered directory, and a deck may
reference only its own session's directory. Use vector PDF or SVG when practical;
PNG and JPEG are acceptable for raster data such as camera images. Add only
source and teaching figures, record attribution in `figures/README.md`, and never
use the figure tree to store generated notebook results.

Sessions 02-06 currently carry no figures. Authoring them is open work, not an
oversight to paper over.

## Validation and contribution sequence

Run the repository contract before committing tutorial changes:

```bash
python test/verify_tutorial.py
make -B -C tutorials presentations
```

The render is the check: nothing about a deck is committed, so a source that no
longer builds is the only failure mode there is.

Develop sessions in numerical order. For each session:

1. Write and review its detailed learning objectives and outline.
2. Add the minimum physical context required by the guided work.
3. Implement the offline path, then gated lab extensions.
4. Add interpretation checkpoints and the independent exercise.
5. Execute from a clean environment and inspect all generated results.
6. clear the committed notebook, render its deck, run validation, and update
   the status table above.

Session 01 is the first completed content milestone. It stays on the packaged
shot 39915 throughout: IDS roots, the composed machine geometry, the magnetic,
PF-coil, TF, spectrometer and barometry diagnostics, and the equilibrium flux
map and profiles -- all through public `vaft.omas.plot_*` APIs. It also teaches
how those plots are named and how their axes are scaled, so a reader can find a
plot they have not been shown. It needs no credentials and no repository-only
data.

When the plotting API changes, this session's explanations are part of the
change: the canonical reference for plotting policy is
[the plotting sample notebook](../notebooks/plotting_sample_using_vaft_plot_module.ipynb),
and Session 01 must not contradict it. The existing
[plotting sample notebook](../notebooks/plotting_sample_using_vaft_plot_module.ipynb)
remains a specialized reference with broader research-oriented examples.

Session 05 runs the full CHEASE -> DCON/RDCON -> GPEC chain on validated IMAS
samples (#2278); lab mode reproduces the samples with the solvers installed.
