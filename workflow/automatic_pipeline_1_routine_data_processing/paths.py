"""Product paths for pipeline 1, in either the legacy or the canonical layout.

Two layouts are supported through the ``layout`` config key:

``shot_first`` (default)
    The legacy server hierarchy, ``{base_dir}/{shot}/{area}/...``, which matches
    the reference output at ``/srv/vest.filedb/public`` path for path and keeps
    this pipeline directly diffable against it.

``filedb``
    The canonical OMAS-first grammar, resolved through
    :class:`vaft.database.filedb.FileDB` so no path is reconstructed by hand.

Only the Snakefile imports this module; the stage scripts receive explicit
``--output`` paths and stay layout-agnostic.
"""

from __future__ import annotations

import os
import re
from pathlib import PurePosixPath
from typing import NamedTuple

from vaft.compat import IS_WINDOWS
from vaft.database.filedb import (
    LEGACY_FAMILY,
    LEGACY_REFINEMENT,
    EquilibriumFamily,
    FileDB,
    Refinement,
    StabilityProduct,
    stage_lineage,
)


_ENV_REFERENCE = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?\}"
    r"|(?P<bare>[A-Za-z_][A-Za-z0-9_]*))"
)


def expand_config_environment(value):
    """Expand ``$VAR`` / ``${VAR}`` / ``${VAR:-default}`` in config values.

    Walks dicts and lists; strings are expanded, every other value is returned
    as is.  The forms mean what they mean in the shell: ``${VAR}`` / ``$VAR``
    is the variable's value, the empty string included when it is set but
    empty (``EFIT="" snakemake ...`` keeps ``executable: ""``); only an
    *unset* variable without a default is an error naming the variable, so a
    run never falls back to a path it was not given.  ``${VAR:-default}`` is
    the variable when it is set and non-empty, the default otherwise.  This
    is what lets a shipped config name the production root as a default while
    a host that sets ``VAFT_FILEDB_DIR`` is honoured -- both pipelines read
    their config through this one function.
    """
    if isinstance(value, dict):
        return {key: expand_config_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_config_environment(item) for item in value]
    if not isinstance(value, str):
        return value

    missing: list[str] = []

    def substitute(match: re.Match) -> str:
        name = match.group("braced") or match.group("bare")
        found = os.environ.get(name)
        default = match.group("default")
        if default is not None:
            return found if found else default
        if found is not None:
            return found
        missing.append(name)
        return match.group(0)

    expanded = _ENV_REFERENCE.sub(substitute, value)
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise ValueError(
            f"Unset environment variable(s) in config.yaml: {names} "
            "(a variable set to the empty string expands to \"\"; give it a "
            "${VAR:-default} to fall back instead)"
        )
    return expanded


SHOT_FIRST = "shot_first"
FILEDB = "filedb"
LAYOUTS = (SHOT_FIRST, FILEDB)

# A solver *module* is which executable runs; a stability *product* is what its
# output is filed as. They are not the same axis, and conflating them is what
# made DCON's two edge treatments collide.
#
# Two translations happen here, at the workflow-script boundary, rather than by
# renaming either side:
#
#   "gpec"  -> "ideal-gpec"   `vaft.code.gpec`'s module key for ideal-GPEC is
#                             the literal executable name, which FileDB spells
#                             unambiguously next to "gpec" the whole suite.
#   "dcon"  -> "dcon-peeling" DCON's product depends on its *configuration*:
#                             with `psiedge >= psilim` it integrates once and
#                             keeps the full-edge solution; below it, it
#                             truncates at the dW peak and re-integrates
#                             (`dcon/dcon.F:262-279`). VAFT ships `psiedge=1.0`
#                             (`vaft/data/gpec/dcon.in`), so a shipped run is
#                             full-edge. `DCON_EDGE_PRODUCTS` is the map, and
#                             `stability_product` applies it.
#
# The second translation is why a single pipeline run currently produces one
# DCON product rather than both: the Snakemake `{code}` wildcard carries the
# module name and this map is injective for one configuration. Running both
# edge branches in one pipeline needs that wildcard to carry the *product*
# instead -- a deliberate follow-up, not an accident of this mapping.
DCON_EDGE_PRODUCTS = {
    "full_edge": StabilityProduct.DCON_PEELING,
    "peak_dw_truncated": StabilityProduct.DCON_KINK,
}

_MODULE_PRODUCTS = {
    "gpec": StabilityProduct.IDEAL_GPEC,
    "ideal-gpec": StabilityProduct.IDEAL_GPEC,
    "rdcon": StabilityProduct.RDCON,
    "stride": StabilityProduct.STRIDE,
}


#: The edge treatment VAFT's shipped namelist produces. `psiedge=1.0` is never
#: below `psilim`, so DCON integrates once and keeps the full-edge solution
#: (`vaft/data/gpec/dcon.in`, `dcon/dcon.F:262-279`).
SHIPPED_DCON_EDGE_TREATMENT = "full_edge"

_DCON_NAMES = frozenset(
    {"dcon", StabilityProduct.DCON_PEELING.value, StabilityProduct.DCON_KINK.value}
)


def stability_product(module: str, *, edge_treatment: str | None = None) -> str:
    """The product a solver `module` files its output as.

    Idempotent: passing a product returns it unchanged, so a caller that already
    holds one (the Snakemake wildcard, for instance) need not know which it has.

    `edge_treatment` applies to DCON alone and, when given, **decides** the
    product -- including when `module` is already a DCON product. That is what
    makes a finished cell checkable against the product it was filed under::

        stability_product(cell_product, edge_treatment=output.edge_treatment)

    A cell filed as `dcon-peeling` whose artifact says `peak_dw_truncated`
    resolves to `dcon-kink` here, so the comparison fails as it should. Omit it
    and a bare "dcon" takes :data:`SHIPPED_DCON_EDGE_TREATMENT`.
    """
    if module in _DCON_NAMES:
        if edge_treatment is None:
            if module != "dcon":
                return module
            edge_treatment = SHIPPED_DCON_EDGE_TREATMENT
        try:
            return DCON_EDGE_PRODUCTS[edge_treatment].value
        except KeyError:
            raise ValueError(
                f"Unknown DCON edge treatment {edge_treatment!r}; expected one of: "
                + ", ".join(sorted(DCON_EDGE_PRODUCTS))
            ) from None
    resolved = _MODULE_PRODUCTS.get(module)
    return resolved.value if resolved is not None else module


#: Reverse of the module-to-product translation: which executable produced a
#: product. The two DCON products are one executable run two ways, so this is
#: many-to-one and cannot be inverted by string manipulation.
_PRODUCT_MODULES = {
    StabilityProduct.IDEAL_GPEC.value: "gpec",
    StabilityProduct.DCON_PEELING.value: "dcon",
    StabilityProduct.DCON_KINK.value: "dcon",
}


#: The per-shot stages ``rule all`` can request, and the one each needs first.
#: ``raw`` is the root: every shot is dumped and preflighted whatever the scope.
SHOT_STAGES = ("raw", "diagnostics", "eddy", "efit", "chease", "mhd_linear", "gpec_ideal")
_STAGE_UPSTREAM = {
    "diagnostics": "raw",
    "eddy": "diagnostics",
    # The constraint and k-file steps belong to `efit`: they exist only to feed it.
    "efit": "eddy",
    "chease": "efit",
    "mhd_linear": "chease",
    "gpec_ideal": "chease",
}


def stage_scope(value) -> frozenset[str] | None:
    """The stages a run requests, from the configuration's ``stages`` key.

    ``None`` (the key absent) is the whole routine pipeline. A list narrows
    ``rule all`` -- and the new-shot worker's verdict -- to those stages: a stage
    outside it is never scheduled and never judged, so a vacuum shot run with
    ``[raw, diagnostics, eddy]`` does not fail at a constraint stage it was
    never asked for. This is scope, decided before a run; a stage that runs and
    declines a shot records that in its own manifest instead.

    ``raw`` is always included. A stage whose upstream is left out is refused
    rather than silently pulling that upstream in unjudged.
    """
    if value is None:
        return None
    names = [value] if isinstance(value, str) else list(value)
    unknown = sorted({str(name) for name in names} - set(SHOT_STAGES))
    if unknown:
        raise ValueError(
            f"Unknown stage(s) in stages: {', '.join(unknown)}; expected some of {', '.join(SHOT_STAGES)}"
        )
    scope = {str(name) for name in names} | {"raw"}
    for stage in SHOT_STAGES:
        upstream = _STAGE_UPSTREAM.get(stage)
        if stage in scope and upstream is not None and upstream not in scope:
            raise ValueError(f"stages includes {stage!r} but not {upstream!r}, which it needs")
    return frozenset(scope)


_RULE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def resource_profile_args(config) -> list[str]:
    """Snakemake options for the config's ``resource_profile`` (rule -> mem_mb / threads).

    The Snakefile declares no memory, so a run that shares a node -- a Slurm
    allocation, a worker on a server -- books each rule from this profile:
    ``--set-resources rule:mem_mb=N`` and ``--set-threads rule=N``. Snakemake then
    keeps the running jobs' sum under the run's ``--resources mem_mb``. The
    solvers differ by an order of magnitude (EFIT ~1 GB, CHEASE ~1.4 GB, DCON /
    RDCON ``match`` up to ~16 GB), which is why one cap per run does not do.
    """
    profile = config.get("resource_profile") or {}
    if not isinstance(profile, dict):
        raise ValueError("resource_profile must map rule names to {mem_mb, threads}")
    resources: list[str] = []
    threads: list[str] = []
    for rule, entry in sorted(profile.items()):
        # Each name becomes its own argv element: one that is not a rule name
        # (``--config=...``) would be parsed by Snakemake as an option.
        if not isinstance(rule, str) or not _RULE_NAME.match(rule):
            raise ValueError(f"resource_profile keys must be rule names, got {rule!r}")
        if not isinstance(entry, dict) or set(entry) - {"mem_mb", "threads"}:
            raise ValueError(f"resource_profile.{rule} takes only mem_mb and threads, got {entry!r}")
        for key in ("mem_mb", "threads"):
            value = entry.get(key)
            if key in entry and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
                raise ValueError(f"resource_profile.{rule}.{key} must be a positive integer, got {value!r}")
        if "mem_mb" in entry:
            resources.append(f"{rule}:mem_mb={entry['mem_mb']}")
        if "threads" in entry:
            threads.append(f"{rule}={entry['threads']}")
    args: list[str] = []
    if resources:
        args += ["--set-resources", *resources]
    if threads:
        args += ["--set-threads", *threads]
    return args


# -- What a campaign needs to know about this workflow ---------------------
# vaft.database.campaign runs any workflow over many shots in lanes of chunks;
# it knows nothing of this pipeline's rules or products but what is stated here.

#: Rules that produce what every shot of a run needs: their failure fails the whole run.
CAMPAIGN_RUN_SCOPED_RULES = frozenset(
    {"generate_static_ods", "generate_efit_table", "preflight_raw_dumps", "select_impa_shots", "plot_static"}
)
#: Run-scoped outputs (PipelinePaths methods without a shot). They are rewritten
#: for every chunk, so a lane clears them before a chunk and keeps a copy after.
CAMPAIGN_RUN_SCOPED_OUTPUTS = ("preflight_eligible", "preflight_excluded", "impa_selection")
#: Of those, the ones a finished run must have written.
CAMPAIGN_REQUIRED_OUTPUTS = ("preflight_eligible",)
#: Checkpoint rules every shot waits for (their wall time is reported apart).
CAMPAIGN_CHECKPOINT_RULES = ("preflight_raw_dumps", "select_impa_shots")
#: Rules that only draw figures start with this (their cost is reported apart).
CAMPAIGN_PLOT_RULE_PREFIX = "plot_"
#: Per-shot inputs (PipelinePaths methods) a shot must have before a lane runs it.
CAMPAIGN_SHOT_INPUTS = ("raw_dump", "raw_manifest")
#: Per-shot products two runs are compared on, leaf by leaf (PipelinePaths methods).
CAMPAIGN_COMPARED_PRODUCTS = (
    "diagnostics_ods", "eddy_ods", "efit_ods", "diagnostics_manifest", "eddy_manifest", "efit_manifest",
)
#: Per-shot directories compared file by file: name -> (PipelinePaths method, levels up from its path).
CAMPAIGN_COMPARED_DIRECTORIES = {"efit_files": ("efit_status", 2)}
#: Solver executables a lane's runaway-memory guard watches (process names;
#: ``name*`` for a prefix). EFIT may run through its own glibc loader, whose
#: process is named after the loader (ld-linux-x86-64), not efit.bin.
CAMPAIGN_SOLVER_PROCESSES = (
    "dcon", "rdcon", "match", "rmatch", "stride", "gpec", "chease", "efit.bin", "efund.bin", "ld-linux*",
)


def validation_plots_enabled(config, layout) -> bool:
    """Whether a run builds the per-stage validation plots (issue #139).

    Plots exist only under the ``filedb`` layout. ``validation_plots: false`` in
    the run config leaves them out of ``rule all`` -- and out of the new-shot
    worker's verdict -- so a bulk regeneration can build the stage products
    first and render the PNGs in a later run of the same workflow with the key
    left at its default. Every stage product, manifest and status file is built
    either way; a validation plot carries no verdict (`vaft.database.worker.status`
    judges it by presence only).
    """
    value = config.get("validation_plots", True)
    if not isinstance(value, bool):
        raise ValueError(f"validation_plots must be true or false, not {value!r}")
    return layout == FILEDB and value


class ScientificReference(NamedTuple):
    """A product a rule consults without Snakemake scheduling it.

    Pipeline 2 passes pipeline 1's EFIT products as ``params``, not ``input``,
    so that a shot pipeline 1 never reconstructed is *recorded* by the stage
    rather than raised by Snakemake. That is still lineage -- the stage reads
    the product when it exists -- but no DAG can show it. This record states
    it, and the rule's param is built from it (:func:`scientific_reference`),
    so the declaration and the workflow cannot drift apart.

    ``product`` is the :class:`PipelinePaths` method (taking a shot) that
    resolves the consulted path; ``pipeline`` names the one that produces it,
    ``consumer`` the one whose ``rule`` consults it.

    A NamedTuple rather than a dataclass: tests and the Snakefiles load this
    file by path, and a dataclass needs its module registered while defining.
    """

    rule: str
    param: str
    product: str
    pipeline: str
    note: str
    consumer: str = "corrective"


#: Every non-scheduling reference the production pipelines make. Only real
#: params that name an upstream scientific product belong here; configuration
#: values and output directories are not lineage.
SCIENTIFIC_REFERENCES = (
    ScientificReference(
        "generate_core_profiles_ods", "efit", "efit_ods", "routine",
        "maps Thomson and CES onto the magnetic equilibrium's flux coordinate",
    ),
    ScientificReference(
        "generate_composition_ods", "efit", "efit_ods", "routine",
        "weights the composition by the equilibrium's volume and records the lineage it was matched to",
    ),
    ScientificReference(
        "generate_composition_ods", "diagnostics", "diagnostics_ods", "routine",
        "supplies the plasma onset, hence the age that sets the transient charge states",
    ),
    ScientificReference(
        "generate_ti_inferred_ods", "efit", "efit_ods", "routine",
        "its pressure, partitioned into electron and ion parts, is where the inferred T_i comes from",
    ),
    ScientificReference(
        "generate_resistive_zeff_ods", "efit", "efit_ods", "routine",
        "its boundary flux, I_p and l_i give the observed resistance, and its geometry the model's",
    ),
    *(
        reference
        for stage in ("electron_efit", "kinetic_efit")
        for reference in (
            ScientificReference(
                f"generate_{stage}_ods", "constraints", "constraints_ods", "routine",
                "starts the kinetic reconstruction from the magnetic constraints",
            ),
            ScientificReference(
                f"generate_{stage}_ods", "efit", "efit_ods", "routine",
                "seeds the kinetic reconstruction with the magnetic equilibrium",
            ),
        )
    ),
)


def scientific_reference(paths: "PipelinePaths", rule: str, param: str):
    """The Snakemake param callable for a declared :data:`SCIENTIFIC_REFERENCES` entry.

    A callable rather than a ``{shot}``-bearing pattern string: Snakemake does
    expand braces inside a plain param, but silently, and a path carrying a
    brace that is not a wildcard would be mangled rather than rejected.
    Raises ``KeyError`` for an undeclared (rule, param), so a workflow cannot
    consult an upstream product without declaring it.
    """
    matches = [ref for ref in SCIENTIFIC_REFERENCES if ref.rule == rule and ref.param == param]
    if not matches:
        raise KeyError(f"{rule}.{param} is not a declared scientific reference (paths.SCIENTIFIC_REFERENCES)")
    method = getattr(paths, matches[0].product)
    return lambda wildcards: method(wildcards.shot)


#: Keys a run must state itself when it passes its own config file.
RUN_CONFIG_REQUIRED_KEYS = ("base_dir", "shots")


def _configfile_keys(paths) -> set:
    """The top-level keys a run's config files set (YAML, which also reads JSON)."""
    import yaml

    keys: set = set()
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            content = yaml.safe_load(handle) or {}
        if isinstance(content, dict):
            keys |= set(content)
    return keys


def require_run_config_keys(workflow, keys=RUN_CONFIG_REQUIRED_KEYS) -> None:
    """Refuse a run config file that leaves *where* and *which shots* to the defaults.

    The Snakefile loads its own ``config.yaml`` and merges any command-line
    ``--configfile`` over it. That makes a run config that omits
    ``base_dir`` fall back to the workflow's -- the production FileDB on a host
    exporting ``VAFT_FILEDB_DIR`` -- and one that omits ``shots`` process the
    example shot. Both used to fail; they must not turn into silent writes.
    Checked only when a config *file* is passed: ``--config shots=[...]`` from
    the workflow directory keeps the workflow's ``base_dir`` on purpose.
    """
    configfiles = getattr(workflow, "overwrite_configfiles", None)
    if not configfiles:
        return
    # Snakemake 7 merges --configfile contents into overwrite_config; Snakemake 9
    # leaves it holding --config only, so the files themselves are read too --
    # otherwise every run config would be refused, however complete.
    given = set(getattr(workflow, "overwrite_config", None) or {}) | _configfile_keys(configfiles)
    missing = [key for key in keys if key not in given]
    if missing:
        raise ValueError(
            "The run config ("
            + ", ".join(str(path) for path in workflow.overwrite_configfiles)
            + f") does not set {', '.join(missing)}; a run config must say where it "
            "writes and which shots it processes rather than take the workflow "
            "config.yaml's defaults (#1530)."
        )


def solver_module(product: str) -> str:
    """The executable key that produces `product`.

    Idempotent, so a module passed in comes back out: call sites receive
    whichever of the two the caller happened to have.
    """
    return _PRODUCT_MODULES.get(product, product)


class _SnakemakeFileDB(FileDB):
    """Resolve FileDB paths in Snakemake's portable slash grammar."""

    def __init__(self, root: str) -> None:
        super().__init__(root)
        # FileDB intentionally returns native Paths.  Pipeline rule strings are
        # a different boundary: Snakemake persists and compares them as
        # slash-delimited identifiers on every host, including Windows.
        self.root = PurePosixPath(self.root.as_posix())


# Substituted back into Snakemake wildcards after a concrete path is resolved.
# FileDB validates shot numbers and version components, so a wildcard token can
# not be passed through the resolver directly.
_SHOT_SENTINEL = 987654321
_VERSION_SENTINEL = "VESTMACHINEVERSIONSENTINEL"
_MODE_SENTINEL = 123456789
# Two real, valid `StabilityProduct` values -- unlike shot/version/mode,
# `FileDB.gpec()` validates this argument against its enum, so an arbitrary
# sentinel string is rejected.
#
# Two of them, because the code segment is located by *resolving twice and
# diffing*, not by matching a string. A layout is free to transform the argument
# on its way into the path -- shot_first maps a product back to its module -- so
# the segment that ends up there need not be the sentinel that went in. The one
# segment that changes when only this argument changes is the one to replace,
# whatever either layout did to it, and a base directory that happens to contain
# a solver name is identical in both resolutions and so is never touched.
#
# There is deliberately no family or refinement sentinel. Those are per-*run*
# configuration, not per-cell, so they stay literal segments in the resolved
# pattern rather than becoming Snakemake wildcards -- one pipeline invocation
# produces exactly one lineage.
_CODE_SENTINEL = StabilityProduct.DCON_PEELING.value
_ALT_CODE_SENTINEL = StabilityProduct.RDCON.value


# Which FileDB domain owns each stage's log.
_LOG_OWNER = {
    "generate_raw_db_dump": ("raw", None),
    "generate_static_ods": ("omas", "static"),
    "generate_diagnostics_ods": ("omas", "diagnostics"),
    "generate_impa_ods": ("omas", "impa"),
    "generate_eddy_ods": ("omas", "eddy"),
    "generate_constraints_ods": ("omas", "efit"),
    "generate_kfile": ("efit", None),
    "run_efit": ("efit", None),
    "generate_efit_ods": ("omas", "efit"),
    "plot_raw": ("raw", None),
    "plot_diagnostics": ("omas", "diagnostics"),
    "plot_eddy": ("omas", "eddy"),
    "plot_mhd_linear": ("omas", "mhd_linear"),
    "plot_efit": ("efit", None),
    "run_chease": ("chease", None),
    "generate_chease_ods": ("omas", "chease"),
    "plot_chease": ("omas", "chease"),
    "run_gpec_suite": ("omas", "mhd_linear"),
    "build_mhd_linear": ("omas", "mhd_linear"),
    "build_gpec_ideal": ("omas", "gpec_ideal"),
    # Ingested by pipeline 2 rather than produced here, but they own OMAS
    # stages, so a log written for one has to resolve like any other.
    "ingest_soft_x_rays": ("omas", "soft_x_rays"),
    "ingest_camera_visible": ("omas", "camera_visible"),
    "ingest_camera_visible_fluctuation": ("omas", "camera_visible_fluctuation"),
    # Same arrangement for the Thomson lineage: built by the corrective
    # pipeline, but their logs belong to the stage that owns the product.
    "generate_thomson_ods": ("omas", "thomson"),
    "generate_ces_ods": ("omas", "ces"),
    "generate_interferometer_ods": ("omas", "interferometer"),
    "generate_hard_x_rays_ods": ("omas", "hard_x_rays"),
    "generate_core_profiles_ods": ("omas", "core_profiles"),
    "generate_composition_ods": ("omas", "composition"),
    "generate_ti_inferred_ods": ("omas", "ti_inferred"),
    "generate_resistive_zeff_ods": ("omas", "resistive_zeff"),
    # The corrective stages' validation figures: one rule per stage.
    **{
        f"plot_{stage}": ("omas", stage)
        for stage in (
            "thomson", "ces", "interferometer", "core_profiles", "composition", "ti_inferred",
            "resistive_zeff", "electron_efit", "kinetic_efit",
        )
    },
    "generate_electron_efit_ods": ("omas", "electron_efit"),
    "generate_kinetic_efit_ods": ("omas", "kinetic_efit"),
    **{
        f"replicate_{stage}_to_hsds": ("omas", stage)
        for stage in (
            "diagnostics",
            "impa",
            "thomson",
            "ces",
            "interferometer",
            "eddy",
            "efit",
            "core_profiles",
            "composition",
            "ti_inferred",
            "resistive_zeff",
            "electron_efit",
            "kinetic_efit",
            "chease",
            "mhd_linear",
            "soft_x_rays",
            "camera_visible",
            "camera_visible_fluctuation",
        )
    },
}


def select_efit_table(
    shot_era: str,
    *,
    base_table_dir: str,
    base_era: str | None,
    suffix: str | None,
    paths: "PipelinePaths",
    era_tables: bool = True,
) -> tuple[str, list[str]]:
    """Which EFIT table directory a shot uses, and what must be built first.

    Returns ``(table_dir, inputs)``.  A shot of the base table's own era gets
    the configured ``table_dir`` back *verbatim* and no extra input: Snakemake
    7.32 reruns a rule whose params or inputs change, so anything else would
    rebuild every constraint product -- and all of EFIT after it -- for shots
    that were already right.  A shot of another era gets that era's generated
    table and the table's manifest as an input, so the table is built first.

    With ``era_tables`` off, or a base table that states no era or no grid,
    every shot gets the base table and the constraint stage's era check
    refuses the mismatches.
    """
    # Falsy, not just None: the Snakefile defines the table rule only for a
    # base table that names an era and a suffix, and asking for a table no
    # rule can build would fail the whole DAG.
    if not era_tables or not base_era or not suffix or shot_era == base_era:
        return base_table_dir, []
    directory = paths.efit_table_dir(shot_era, suffix)
    return directory + "/", [paths.efit_table_manifest(shot_era, suffix)]


class PipelinePaths:
    """Resolve every pipeline 1 product for the configured layout."""

    def __init__(
        self,
        base_dir: str,
        layout: str = SHOT_FIRST,
        family: str = LEGACY_FAMILY,
        refinement: str = LEGACY_REFINEMENT,
    ) -> None:
        """`family`/`refinement` name the lineage this pipeline run produces.

        They default to the only route pipeline 1 runs today -- magnetic EFIT,
        CHEASE-refined -- and are configuration rather than literals so an
        electron-EFIT or kinetic-EFIT run files its products under its own
        identity by changing the config, not the resolver. `FileDB` itself
        requires them with no default; the default lives here, where a pipeline
        can legitimately declare what it runs.
        """
        if layout not in LAYOUTS:
            raise ValueError(
                f"Unknown layout {layout!r}; expected one of: {', '.join(LAYOUTS)}"
            )
        self.family = EquilibriumFamily(family).value
        self.refinement = Refinement(refinement).value
        # Fold separators only on Windows: a backslash is a legal filename
        # character on POSIX, and this pipeline runs on a Linux data server,
        # so an unconditional rewrite would silently retarget a root whose
        # name happens to contain one.
        root = str(base_dir)
        if IS_WINDOWS:
            root = root.replace("\\", "/")
        self.base_dir = root.rstrip("/")
        self.layout = layout
        self._filedb = _SnakemakeFileDB(self.base_dir) if layout == FILEDB else None

    @classmethod
    def from_config(cls, config) -> "PipelinePaths":
        return cls(
            config["base_dir"],
            config.get("layout", SHOT_FIRST),
            config.get("equilibrium_family", LEGACY_FAMILY),
            config.get("refinement", LEGACY_REFINEMENT),
        )

    # -- internal ---------------------------------------------------------
    def _shot_dir(self, shot, area: str) -> PurePosixPath:
        return PurePosixPath(self.base_dir) / str(shot) / area

    def _lineage(self, stage: str, product: str | None = None) -> dict:
        """This run's lineage arguments for `stage`, and only those.

        `product` applies to the stage products that are one solve's result --
        `mhd_linear` and `gpec_ideal` -- and is refused for every other stage by
        `stage_lineage`, so passing it where it does not belong is an error
        rather than something silently dropped.

        `turbulent_transport` is the exception: its product is a TGLF
        configuration (`tglf-sat<n>-<field>`), not a stability product,
        and it takes no refinement, so it is passed through for the FileDB
        grammar to validate rather than through `stability_product`.
        """
        if stage == "turbulent_transport":
            return stage_lineage(stage, family=self.family, product=product)
        return stage_lineage(
            stage,
            family=self.family,
            refinement=self.refinement if product is not None else None,
            product=stability_product(product) if product is not None else None,
        )

    def _omas(
        self, stage: str, shot, artifact: str, product: str | None = None
    ) -> PurePosixPath:
        return self._filedb.omas(
            stage, shot=shot, artifact=artifact, **self._lineage(stage, product)
        )

    # -- raw --------------------------------------------------------------
    def raw_dump(self, shot) -> str:
        """The canonical raw DAQ dump.

        The shot number stays in the file name in both layouts so the preflight
        can keep cross-checking it against the payload.
        """
        name = f"vest_{shot}_daq_raw.json.gz"
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "diagnostics") / name)
        return str(self._filedb.raw(shot) / name)

    def raw_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "metadata") / "raw_manifest.json")
        return str(self._filedb.raw(shot) / f"vest_{shot}_daq_manifest.json")

    # -- static machine era ------------------------------------------------
    def static_ods(self, machine_version) -> str:
        if self.layout == SHOT_FIRST:
            # Mirrors the legacy `static_file_dir`, one directory per era.
            return str(
                PurePosixPath(self.base_dir) / "static" / str(machine_version) / "static.json"
            )
        return str(
            self._filedb.omas_product("static", machine_version=str(machine_version))
        )

    def static_manifest(self, machine_version) -> str:
        if self.layout == SHOT_FIRST:
            return str(
                PurePosixPath(self.base_dir) / "static" / str(machine_version) / "manifest.json"
            )
        return str(
            self._filedb.omas_manifest("static", machine_version=str(machine_version))
        )

    # -- per-era EFIT Green tables ------------------------------------------
    def efit_table_dir(self, machine_version, suffix: str) -> str:
        """Where the pipeline builds the EFIT table for one machine era.

        Batch-scoped, like the static product: one table serves every shot of
        its era.  Kept short on purpose -- EFIT reads it back from a
        100-character field (``vaft.code.efit.efund.TABLE_DIR_MAX_CHARS``).
        """
        name = f"{machine_version}-{suffix}"
        if self.layout == SHOT_FIRST:
            return str(PurePosixPath(self.base_dir) / "efit_tables" / name)
        return str(PurePosixPath(self._filedb.pipeline("efit_tables")) / name)

    def efit_table_manifest(self, machine_version, suffix: str) -> str:
        return str(PurePosixPath(self.efit_table_dir(machine_version, suffix)) / "efund_table_manifest.json")

    # -- OMAS stage products ----------------------------------------------
    def diagnostics_ods(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "omas") / f"{shot}_diagnostics.json")
        return str(self._filedb.omas_product("diagnostics", shot=shot, **self._lineage("diagnostics")))

    def diagnostics_ec_power(self, shot) -> str:
        name = f"{shot}_ec_power.json.gz" if self.layout == SHOT_FIRST else "ec_power.json.gz"
        return str(PurePosixPath(self.diagnostics_ods(shot)).with_name(name))

    def diagnostics_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "metadata") / "diagnostics_manifest.json")
        return str(self._filedb.omas_manifest("diagnostics", shot=shot, **self._lineage("diagnostics")))

    def impa_ods(self, shot) -> str:
        """The optional IMPA product.

        A stage of the FileDB grammar like any other; its name matching the
        HSDS source it is published into is a coincidence, not a mapping -- no
        FileDB directory is named after a publication lineage.
        """
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "omas") / f"{shot}_impa.json")
        return str(self._filedb.omas_product("impa", shot=shot, **self._lineage("impa")))

    def impa_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "metadata") / "impa_manifest.json")
        return str(self._filedb.omas_manifest("impa", shot=shot, **self._lineage("impa")))

    def eddy_ods(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "omas") / f"{shot}_eddy.json")
        return str(self._filedb.omas_product("eddy", shot=shot, **self._lineage("eddy")))

    def eddy_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "metadata") / "eddy_manifest.json")
        return str(self._filedb.omas_manifest("eddy", shot=shot, **self._lineage("eddy")))

    def constraints_ods(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "omas") / f"{shot}_constraints.json")
        # EFIT constraints live under `omas/efit/{shot}/work`.
        return str(self._omas("efit", shot, "work") / "constraints.json")

    def efit_ods(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "omas") / f"{shot}_efit.json")
        return str(self._filedb.omas_product("efit", shot=shot, **self._lineage("efit")))

    def efit_manifest(self, shot) -> str:
        """The EFIT stage manifest: what the collection produced, and whether."""
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "metadata") / "efit_manifest.json")
        return str(self._filedb.omas_manifest("efit", shot=shot, **self._lineage("efit")))

    # ----------------------------------------------------------------- #
    # Externally uploaded profile diagnostics and the kinetic lineage.
    #
    # These stages are canonical-layout only. The shot-first tree is a
    # read-only record of what the legacy pipeline produced, and it never
    # produced any of them, so there is no legacy path to return -- inventing
    # one would name a file that has never existed.
    # ----------------------------------------------------------------- #
    def _canonical_only(self, stage: str) -> None:
        if self.layout == SHOT_FIRST:
            raise ValueError(
                f"The {stage!r} stage requires layout: filedb. The shot-first "
                "tree is a read-only legacy reference and never carried it."
            )

    def interferometer_ods(self, shot) -> str:
        self._canonical_only("interferometer")
        return str(self._filedb.omas_product("interferometer", shot=shot))

    def interferometer_manifest(self, shot) -> str:
        self._canonical_only("interferometer")
        return str(self._filedb.omas_manifest("interferometer", shot=shot))

    def thomson_ods(self, shot) -> str:
        self._canonical_only("thomson")
        return str(self._filedb.omas_product("thomson", shot=shot))

    def thomson_manifest(self, shot) -> str:
        self._canonical_only("thomson")
        return str(self._filedb.omas_manifest("thomson", shot=shot))

    def ces_ods(self, shot) -> str:
        self._canonical_only("ces")
        return str(self._filedb.omas_product("ces", shot=shot))

    def ces_manifest(self, shot) -> str:
        self._canonical_only("ces")
        return str(self._filedb.omas_manifest("ces", shot=shot))

    def hard_x_rays_ods(self, shot) -> str:
        self._canonical_only("hard_x_rays")
        return str(self._filedb.omas_product("hard_x_rays", shot=shot))

    def hard_x_rays_manifest(self, shot) -> str:
        self._canonical_only("hard_x_rays")
        return str(self._filedb.omas_manifest("hard_x_rays", shot=shot))

    def core_profiles_ods(self, shot) -> str:
        self._canonical_only("core_profiles")
        return str(self._filedb.omas_product("core_profiles", shot=shot))

    def core_profiles_manifest(self, shot) -> str:
        self._canonical_only("core_profiles")
        return str(self._filedb.omas_manifest("core_profiles", shot=shot))

    def composition_ods(self, shot) -> str:
        self._canonical_only("composition")
        return str(self._filedb.omas_product("composition", shot=shot))

    def composition_manifest(self, shot) -> str:
        self._canonical_only("composition")
        return str(self._filedb.omas_manifest("composition", shot=shot))

    def ti_inferred_ods(self, shot) -> str:
        self._canonical_only("ti_inferred")
        return str(self._filedb.omas_product("ti_inferred", shot=shot))

    def ti_inferred_manifest(self, shot) -> str:
        self._canonical_only("ti_inferred")
        return str(self._filedb.omas_manifest("ti_inferred", shot=shot))

    def resistive_zeff_ods(self, shot) -> str:
        self._canonical_only("resistive_zeff")
        return str(self._filedb.omas_product("resistive_zeff", shot=shot))

    def resistive_zeff_manifest(self, shot) -> str:
        self._canonical_only("resistive_zeff")
        return str(self._filedb.omas_manifest("resistive_zeff", shot=shot))

    def electron_efit_ods(self, shot) -> str:
        self._canonical_only("electron_efit")
        return str(self._filedb.omas_product("electron_efit", shot=shot))

    def electron_efit_manifest(self, shot) -> str:
        self._canonical_only("electron_efit")
        return str(self._filedb.omas_manifest("electron_efit", shot=shot))

    def kinetic_efit_ods(self, shot) -> str:
        self._canonical_only("kinetic_efit")
        return str(self._filedb.omas_product("kinetic_efit", shot=shot))

    def kinetic_efit_manifest(self, shot) -> str:
        self._canonical_only("kinetic_efit")
        return str(self._filedb.omas_manifest("kinetic_efit", shot=shot))

    def chease_manifest(self, shot) -> str:
        """The CHEASE stage manifest, distinguishing a refinement from a stub."""
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "metadata") / "chease_manifest.json")
        return str(self._filedb.omas_manifest("chease", shot=shot, **self._lineage("chease")))

    def chease_ods(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "omas") / f"{shot}_chease.json")
        return str(self._filedb.omas_product("chease", shot=shot, **self._lineage("chease")))

    # -- external code artifacts -------------------------------------------
    def kfile_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "efit") / "kfile" / "kfiles_generated.txt")
        return str(self._filedb.efit(shot, family=self.family, artifact="input") / "kfiles_generated.txt")

    def gfile_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "efit") / "gfile" / "gfiles_generated.txt")
        return str(self._filedb.efit(shot, family=self.family, artifact="output") / "gfiles_generated.txt")

    def efit_status(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "efit") / "efit_status.txt")
        return str(self._filedb.efit(shot, family=self.family, artifact="metadata") / "efit_status.txt")

    def efit_artifact_manifest(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "efit") / "artifact_manifest.json")
        return str(
            self._filedb.efit(shot, family=self.family, artifact="metadata") / "artifact_manifest.json"
        )

    def chease_refined(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "chease") / "refined_gfiles_generated.txt")
        return str(
            self._filedb.chease(shot, family=self.family, artifact="output")
            / "refined_gfiles_generated.txt"
        )

    def chease_status(self, shot) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "chease") / "chease_status.txt")
        return str(self._filedb.chease(shot, family=self.family, artifact="metadata") / "chease_status.txt")

    def chease_runs(self, shot) -> str:
        # Written by run_chease_refinement.py next to `chease_refined`, i.e.
        # `output.parent / "chease_runs.json"` -- same directory both layouts
        # resolve for chease_refined above.
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "chease") / "chease_runs.json")
        return str(self._filedb.chease(shot, family=self.family, artifact="output") / "chease_runs.json")

    # -- linear stability ---------------------------------------------------
    def _legacy_cell_dir(self, shot, code: str) -> PurePosixPath:
        """The shot-first directory for one stability cell.

        Named by the solver *module*, because that is what the legacy server
        wrote and this layout exists to stay diffable against it path for path.
        Callers pass whichever of module or product they hold -- the Snakefile
        carries products, since its wildcard has to tell `dcon-peeling` from
        `dcon-kink` -- so it is translated back here rather than at each site.

        Both DCON products therefore collapse onto one directory here. That is
        the legacy layout's limitation, not a defect: it has no place to record
        an edge treatment, which is why the canonical grammar exists. A run that
        needs both branches needs `layout: filedb`.
        """
        return self._shot_dir(shot, "linear_stability") / solver_module(code)

    # One status/manifest pair per (shot, code, mode): `run_gpec_module`
    # writes one, retriable independently of every other cell, matching
    # FileDB's own GPEC grammar (`gpec/{code}/{shot}/n={n}/`) directly.
    def gpec_module_status(self, shot, code: str, mode: int) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._legacy_cell_dir(shot, code) / f"n={mode}" / "status.txt")
        return str(
            self._filedb.gpec(
                stability_product(code),
                shot,
                mode,
                family=self.family,
                refinement=self.refinement,
                artifact="metadata")
            / "status.txt"
        )

    def gpec_module_manifest(self, shot, code: str, mode: int) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._legacy_cell_dir(shot, code) / f"n={mode}" / "run.json")
        return str(
            self._filedb.gpec(
                stability_product(code),
                shot,
                mode,
                family=self.family,
                refinement=self.refinement,
                artifact="output")
            / "run.json"
        )

    def gpec_workdir(self, shot, code: str | None = None, mode: int | None = None) -> str:
        """Working directory for one independently rerunnable GPEC cell."""
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "linear_stability"))
        if code is None or mode is None:
            raise ValueError(
                "a stability product (or the solver module that produces one) and a "
                "toroidal mode are both required for a canonical GPEC work directory"
            )
        return str(
            self._filedb.gpec(
                stability_product(code),
                shot,
                mode,
                family=self.family,
                refinement=self.refinement,
                artifact="work")
        )

    def _legacy_mhd_linear_dir(self, shot, product: str | None) -> PurePosixPath:
        """Where shot-first keeps an ``mhd_linear`` stage product.

        Without a product this is the literal the legacy server wrote. With one
        it is that product's cell directory, because one product owns one
        ``mhd_linear``: the rule that builds it is keyed on a ``{product}``
        wildcard, and a path the product does not appear in cannot carry one --
        every product would also collide on the single legacy file.
        """
        if product is None:
            return self._shot_dir(shot, "linear_stability")
        return self._legacy_cell_dir(shot, product)

    def mhd_linear_ods(self, shot, product: str | None = None) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._legacy_mhd_linear_dir(shot, product) / "mhd_linear.json")
        return str(
            self._filedb.omas_product("mhd_linear", shot=shot, **self._lineage("mhd_linear", product))
        )

    def mhd_linear_manifest(self, shot, product: str | None = None) -> str:
        if self.layout == SHOT_FIRST:
            return str(
                self._legacy_mhd_linear_dir(shot, product) / "mhd_linear_manifest.json"
            )
        return str(
            self._filedb.omas_manifest("mhd_linear", shot=shot, **self._lineage("mhd_linear", product))
        )

    def gpec_ideal_ods(self, shot, product: str | None = None) -> str:
        if self.layout == SHOT_FIRST:
            return str(self._shot_dir(shot, "linear_stability") / "gpec_ideal.json")
        return str(
            self._filedb.omas_product("gpec_ideal", shot=shot, **self._lineage("gpec_ideal", product))
        )

    def gpec_ideal_manifest(self, shot, product: str | None = None) -> str:
        if self.layout == SHOT_FIRST:
            return str(
                self._shot_dir(shot, "linear_stability") / "gpec_ideal_manifest.json"
            )
        return str(
            self._filedb.omas_manifest("gpec_ideal", shot=shot, **self._lineage("gpec_ideal", product))
        )

    # -- validation plots ---------------------------------------------------
    # Validation plots are a canonical FileDB artifact class and
    # have no legacy shot-first equivalent, so they are only resolvable under
    # the `filedb` layout -- as with `gpec_workdir`, asking for one in the
    # legacy layout is a configuration error rather than a silent fallback.
    def _require_filedb(self, product: str) -> None:
        if self.layout != FILEDB:
            raise ValueError(
                f"{product} is a canonical FileDB artifact and has no "
                f"{SHOT_FIRST!r} equivalent; set layout: {FILEDB} in config.yaml"
            )

    def stage_plot(
        self, shot, stage: str, filename: str, product: str | None = None
    ) -> str:
        """One validation plot, beside the stage output it validates.

        `product` is required for a stage that is one solve's result: its
        figures describe that product's `mhd_linear`, so they belong beside it
        rather than in a shot-wide directory several products would share.
        """
        self._require_filedb("stage_plot")
        return str(self._omas(stage, shot, "plot", product) / filename)

    def stage_plot_manifest(self, shot, stage: str, product: str | None = None) -> str:
        self._require_filedb("stage_plot_manifest")
        return str(
            self._omas(stage, shot, "metadata", product) / "plot_manifest.json"
        )

    def static_plot(self, machine_version, filename: str) -> str:
        """One validation plot for a machine era's static ODS."""
        self._require_filedb("static_plot")
        directory = self._filedb.omas(
            "static", machine_version=str(machine_version), artifact="plot"
        )
        return str(directory / filename)

    def static_plot_manifest(self, machine_version) -> str:
        self._require_filedb("static_plot_manifest")
        directory = self._filedb.omas(
            "static", machine_version=str(machine_version), artifact="metadata"
        )
        return str(directory / "plot_manifest.json")

    def raw_plot(self, shot, filename: str) -> str:
        """One raw-acquisition QA plot.

        Unlike the flat `raw/{shot}` archive itself, QA figures are a derived
        artifact and use the canonical `plot` class.
        """
        self._require_filedb("raw_plot")
        return str(self._filedb.resolve("raw", shot=shot) / "plot" / filename)

    def raw_plot_manifest(self, shot) -> str:
        self._require_filedb("raw_plot_manifest")
        return str(self._filedb.resolve("raw", shot=shot) / "plot" / "plot_manifest.json")

    def code_plot(self, shot, domain: str, filename: str) -> str:
        """One validation plot under ``efit/{shot}/plot`` or ``chease/{shot}/plot``."""
        self._require_filedb("code_plot")
        return str(self._filedb.resolve(domain, shot=shot, artifact="plot") / filename)

    def code_plot_dir(self, shot, domain: str) -> str:
        self._require_filedb("code_plot_dir")
        # `efit` and `chease` are reconstruction domains, so they carry the
        # family; `_lineage` is keyed on stage names, which are the same strings.
        return str(
            self._filedb.resolve(
                domain, shot=shot, artifact="plot", **self._lineage(domain)
            )
        )

    def chease_plot_manifest(self, shot) -> str:
        """Manifest of the per-time-slice CHEASE comparison figures."""
        self._require_filedb("chease_plot_manifest")
        return str(
            self._filedb.chease(shot, family=self.family, artifact="plot")
            / "plot_refined_gfiles_generated.txt"
        )

    # -- batch-level and per-shot ancillary ---------------------------------
    def log(self, shot, name: str, product: str | None = None) -> str:
        """Per-shot stage log.

        Under ``filedb`` the log lands in the ``log`` artifact of the domain that
        owns the stage, so a rule's log sits beside its own products -- which for
        a stage that is one solve's result means beside *that product's*, so
        `product` is required there.
        """
        if self.layout == SHOT_FIRST:
            directory = self._shot_dir(shot, "logs")
            if product is not None and _LOG_OWNER.get(name) == ("omas", "mhd_linear"):
                # One log per product's run, as one stage product per product:
                # the per-product rules key their log on `{product}` too, and
                # Snakemake requires every wildcard of a rule in its log path.
                directory = directory / solver_module(product)
            return str(directory / f"{name}.log")
        owner = _LOG_OWNER.get(name)
        if owner is None:
            raise ValueError(f"No canonical FileDB log owner registered for stage {name!r}")
        domain, stage = owner
        if domain == "raw":
            directory = self._filedb.raw(shot)
        elif domain == "omas":
            directory = self._omas(stage, shot, "log", product)
        else:
            # `efit` and `chease` are reconstruction domains and carry the
            # family; `_lineage` is keyed on stage names, which are the same
            # strings.
            directory = self._filedb.resolve(
                domain, shot=shot, artifact="log", **self._lineage(domain)
            )
        return str(directory / f"{name}.log")

    def static_log(self, machine_version, name: str) -> str:
        if self.layout == SHOT_FIRST:
            return str(
                PurePosixPath(self.base_dir) / "static" / str(machine_version) / f"{name}.log"
            )
        directory = self._filedb.omas(
            "static", machine_version=str(machine_version), artifact="log"
        )
        return str(directory / f"{name}.log")

    def preflight_eligible(self) -> str:
        if self.layout == SHOT_FIRST:
            return str(PurePosixPath(self.base_dir) / "preflight" / "eligible_shots.json")
        return str(self._filedb.pipeline("preflight", artifact="metadata") / "eligible_shots.json")

    def impa_selection(self) -> str:
        """Which eligible shots the optional IMPA branch attempts."""
        if self.layout == SHOT_FIRST:
            return str(PurePosixPath(self.base_dir) / "preflight" / "impa_shots.json")
        return str(self._filedb.pipeline("preflight", artifact="metadata") / "impa_shots.json")

    def preflight_excluded(self) -> str:
        if self.layout == SHOT_FIRST:
            return str(PurePosixPath(self.base_dir) / "preflight" / "excluded_shots.json")
        return str(self._filedb.pipeline("preflight", artifact="metadata") / "excluded_shots.json")

    # -- Snakemake wildcard patterns ----------------------------------------
    def replication_record(self, shot, stage: str, product: str | None = None) -> str:
        """Where a stage records whether its product reached HSDS.

        Only the canonical layout has a home for it: the record describes a
        canonical product, and a shot-first tree is not one.
        """
        if self.layout == SHOT_FIRST:
            raise ValueError(
                "HSDS replication requires layout: filedb. The shot-first tree is a "
                "read-only legacy reference and is not replicated."
            )
        return str(
            self._filedb.omas_replication_record(
                stage, shot=shot, **self._lineage(stage, product)
            )
        )

    def shot_pattern(self, product: str, *args) -> str:
        """Return ``product`` with the shot replaced by a ``{shot}`` wildcard."""
        resolved = getattr(self, product)(_SHOT_SENTINEL, *args)
        return resolved.replace(str(_SHOT_SENTINEL), "{shot}")

    def version_pattern(self, product: str, *args) -> str:
        """Return ``product`` with a ``{machine_version}`` wildcard."""
        resolved = getattr(self, product)(_VERSION_SENTINEL, *args)
        return resolved.replace(_VERSION_SENTINEL, "{machine_version}")

    @staticmethod
    def _substitute_differing_segment(
        resolved: str, alternate: str, token: str, what: str
    ) -> str:
        """Replace the one path segment that moved between two resolutions.

        Located by diffing rather than by matching a sentinel back, because a
        layout may transform the argument on the way in -- ``shot_first`` files a
        stability product under its solver module -- and a sentinel that no
        longer appears in the path would silently yield a pattern with no
        wildcard in it at all, which Snakemake would read as one concrete path.

        A base directory that happens to contain a solver or family name is
        identical in both resolutions and so is never touched.
        """
        parts = PurePosixPath(resolved).parts
        other = PurePosixPath(alternate).parts
        differing = [i for i, (a, b) in enumerate(zip(parts, other)) if a != b]
        if len(parts) != len(other) or len(differing) != 1:
            raise AssertionError(
                f"{what} must occupy exactly one path segment; resolving it "
                f"twice differed in {len(differing)} segments "
                f"({resolved!r} vs {alternate!r})"
            )
        segments = list(parts)
        segments[differing[0]] = token
        return str(PurePosixPath(*segments))

    def gpec_module_pattern(self, name: str) -> str:
        """Return a ``gpec_module_*`` path with ``{shot}``/``{product}``/``{mode}`` wildcards.

        The wildcard is the *product*, not the solver module. They are not the
        same axis: `dcon` produces `dcon-peeling` or `dcon-kink` depending on
        its edge configuration, and a wildcard keyed on the module could never
        tell one cell from the other.
        """
        resolve = getattr(self, name)
        pattern = self._substitute_differing_segment(
            resolve(_SHOT_SENTINEL, _CODE_SENTINEL, _MODE_SENTINEL),
            resolve(_SHOT_SENTINEL, _ALT_CODE_SENTINEL, _MODE_SENTINEL),
            "{product}",
            f"the stability product in {name}",
        )
        pattern = pattern.replace(str(_SHOT_SENTINEL), "{shot}")
        return pattern.replace(str(_MODE_SENTINEL), "{mode}")

    def product_pattern(self, name: str, *args) -> str:
        """Return a per-product stage product with ``{shot}``/``{product}`` wildcards.

        `mhd_linear` and `gpec_ideal` are one solve's result each, so their stage
        products fan out per product rather than one per shot -- and a rule that
        covers all of them needs the product as a wildcard, not baked in.

        ``args`` are whatever the method takes between the shot and the product
        (a stage name, say). The product is always the **last** argument, which
        is what lets one helper serve every per-product path rather than each
        needing a two-argument shim of its own.
        """
        resolve = getattr(self, name)
        pattern = self._substitute_differing_segment(
            resolve(_SHOT_SENTINEL, *args, _CODE_SENTINEL),
            resolve(_SHOT_SENTINEL, *args, _ALT_CODE_SENTINEL),
            "{product}",
            f"the stability product in {name}",
        )
        return pattern.replace(str(_SHOT_SENTINEL), "{shot}")


__all__ = [
    "DCON_EDGE_PRODUCTS",
    "FILEDB",
    "LAYOUTS",
    "SHIPPED_DCON_EDGE_TREATMENT",
    "RUN_CONFIG_REQUIRED_KEYS",
    "SHOT_FIRST",
    "SCIENTIFIC_REFERENCES",
    "SHOT_STAGES",
    "PipelinePaths",
    "ScientificReference",
    "require_run_config_keys",
    "solver_module",
    "scientific_reference",
    "stability_product",
    "stage_scope",
]
