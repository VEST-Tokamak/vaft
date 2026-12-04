"""VAFT's scientific assessment layer.

``vaft.validation`` evaluates the credibility of data and computational results;
it does not generate them.  The calculations stay with their domain providers --
:mod:`vaft.omas.efit_quality` for EFIT residuals and chi-square,
:mod:`vaft.omas.vacuum_magnetics` for synthetic vacuum response,
:mod:`vaft.process.equilibrium` for equilibrium physics kernels,
:mod:`vaft.formula.statistics` for the statistics themselves -- and this package
composes and interprets what they produce.

Verification lives here as a *category* of validation rather than as a separate
top-level namespace: "was the calculation performed as intended?" and "is the
result credible for its intended use?" are two questions about one object.  See
:data:`vaft.validation.model.CATEGORIES`.

Layout::

    model.py          the status vocabulary and taxonomy
    registry.py       stable per-check metadata: category, unit, provider, tolerance
    imas.py           native IMAS/OMAS validity and status fields
    equilibrium.py    the unified equilibrium report, the reference implementation
    cocos.py          COCOS sign-relation consistency, Sauter Eq. 23 (formerly in vaft.process)
    magnetics.py      magnetics signal quality
    impa.py           IMPA shot grading as source validity
    vacuum_benchmark.py  vacuum-model benchmark against measured magnetics
    vacuum_mapping.py per-shot channel mapping check: gain/sign/swap against the vacuum model
    wall_reduction.py the reduced-wall order study: full vs reduced, both vs data
    stage_evidence.py per-stage preconditions and metrics, composed from domain providers
    kinetic_state.py  Thomson against EFIT pressure per slice, the atlas state key
    kinetic_population.py  the atlas population: input contract, pressure/virial evidence, summaries
    credibility.py    the six credibility axes (E/T/I/A/N/V) evidence is placed on
    applicability.py  ordering assumptions: continuous margins and contract status
    orderings.py      the ordering contracts of the reduced models and their quantities
    sensitivity.py    Jacobian provenance, derivative and linear-vs-sampled UQ comparisons
    pipeline_comparison.py  archived legacy vs current pipeline: time pairing and paired statistics
    formalism_consistency.py  plasma-formalism records across backends: schema/semantic/backend, keys, queries

The dependency direction runs one way: :mod:`vaft.database.production_qa`
consumes ``stage_evidence`` to decide which figures a stage owes and how to
persist them, and the validation core knows nothing about FileDB paths,
Snakemake outputs, figure persistence or artifact hashing.  Every submodule is
reached lazily, so ``import vaft.validation`` costs nothing but the vocabulary,
and no plotting backend or database layer is imported until asked for.
"""

from __future__ import annotations

from pathlib import Path as _Path

from .model import CATEGORIES, ValidationStatus

#: The package's own submodules, discovered rather than listed, so a new domain
#: module is reachable as ``vaft.validation.<name>`` the moment it exists and
#: cannot be shadowed by a stale hand-maintained tuple.
_SUBMODULES = frozenset(
    path.stem for path in _Path(__file__).parent.glob("*.py") if path.stem != "__init__"
)

#: Per-stage evidence -- preconditions and metrics -- which still lives in this
#: package (``stage_evidence``) and is re-exported here as it always was.
_EVIDENCE_EXPORTS = (
    "STAGE_METRICS",
    "STAGE_PRECONDITIONS",
)

#: The stage-QA *artifact* contract -- which figures a stage owes, their names,
#: the renderer, the manifest.  That is a database-layer question and lives in
#: :mod:`vaft.database.production_qa`.  Reaching it through this
#: package still works, and warns, so the workflow and any external caller are
#: told where it went rather than broken.
_ARTIFACT_EXPORTS = (
    "STAGE_VALIDATION_PLOTS",
    "ValidationPlot",
    "mhd_linear_run_coverage_model",
    "raw_acquisition_qa_model",
    "render_stage_plots",
    "stage_plot_filenames",
    "stages",
    "validation_plots",
)

#: The top-level entry point: the equilibrium report, reachable as
#: ``vaft.validation.validate_equilibrium``.  Lazy, like everything else here.
_EQUILIBRIUM_EXPORTS = ("validate_equilibrium",)

#: The regime classifier: which cohort a reconstructed slice belongs to.
#: Its own module, because it answers a different question from
#: ``validate_equilibrium`` -- not "is this reconstruction sound" but "what was
#: the plasma doing", which is what makes a soundness result interpretable.
_REGIME_EXPORTS = (
    "PHASES",
    "RegimeLabels",
    "classify_equilibrium_regime",
    "classify_equilibrium_regimes",
)

#: The join: a regime label beside how EFIT ended that slice. Separate
#: from the classifier because it needs an EFIT run's log, which the
#: classifier deliberately does not.
_COHORT_EXPORTS = (
    "FAILURE_MODES",
    "CohortJoin",
    "SliceOutcome",
    "join_regime_and_termination",
    "summarize_by_cohort",
)

#: Equilibrium-quality cohorts: why a slice is good, admissible or
#: unreconstructible, composed from the study criteria, the EFIT evidence and
#: the generic report -- a review surface, not another status model.
_QUALITY_EXPORTS = (
    "efit_evidence_columns",
    "equilibrium_quality_crosswalk",
    "equilibrium_quality_failure_census",
    "equilibrium_quality_summary",
    "equilibrium_quality_table",
)

__all__ = [
    "CATEGORIES",
    "ValidationStatus",
    *_EQUILIBRIUM_EXPORTS,
    *_REGIME_EXPORTS,
    *_COHORT_EXPORTS,
    *_QUALITY_EXPORTS,
    *_EVIDENCE_EXPORTS,
    *_ARTIFACT_EXPORTS,
]


def __getattr__(name: str):
    """Resolve submodules, stage evidence, and the moved artifact names on first use.

    Evidence names -- and any private helper ``stage_evidence`` defines, such as
    the ``_efit_metrics`` one test reaches for by name -- resolve silently:
    they still live in this package.  Artifact names resolve too, but through a
    :class:`DeprecationWarning`, because they now live in
    :mod:`vaft.database.production_qa`; that import is deliberately lazy so a
    plain ``import vaft.validation`` never pulls the database layer in.
    """
    if name in _SUBMODULES:
        from importlib import import_module

        module = import_module(f".{name}", __name__)
        globals()[name] = module
        return module

    if name in _EQUILIBRIUM_EXPORTS:
        from . import equilibrium

        value = getattr(equilibrium, name)
        globals()[name] = value
        return value

    if name in _REGIME_EXPORTS:
        from . import equilibrium_regime

        value = getattr(equilibrium_regime, name)
        globals()[name] = value
        return value

    if name in _COHORT_EXPORTS:
        from . import equilibrium_cohorts

        value = getattr(equilibrium_cohorts, name)
        globals()[name] = value
        return value

    if name in _QUALITY_EXPORTS:
        from . import equilibrium_quality

        value = getattr(equilibrium_quality, name)
        globals()[name] = value
        return value

    if name in _ARTIFACT_EXPORTS:
        import warnings

        warnings.warn(
            f"vaft.validation.{name} moved to vaft.database.production_qa (issue "
            "#338): it is stage-QA artifact policy, not scientific validation. "
            f"Import it from there.",
            DeprecationWarning,
            stacklevel=2,
        )
        from vaft.database import production_qa

        value = getattr(production_qa, name)
        globals()[name] = value
        return value

    from . import stage_evidence

    try:
        value = getattr(stage_evidence, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
