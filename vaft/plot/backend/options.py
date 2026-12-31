"""The option vocabulary of ``build_model``/``render_entries``.

Every keyword an adapter accepts is either an *extraction* option -- it
shapes the view model -- or a renderer *style* keyword.  The split is a
validated schema rather than a bare set of names, so a misspelt ``selecton=``
is refused by name instead of leaking into Matplotlib and failing somewhere
else.  The schema below names every extraction option with its kind and,
where one exists, the vocabulary it draws from; the style
set is read off the renderers' own signatures, so a new renderer keyword is
known here the day it is added.  The discovery-driven control layer
(:mod:`vaft.plot.controls`) reads the same schema to offer controls.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "EXTRACTION_OPTIONS",
    "OPTION_SCHEMA",
    "OptionSpec",
    "STYLE_OPTIONS",
    "choices_for",
    "split_options",
    "validate_options",
]

#: Option kinds: ``choice`` (one of a vocabulary), ``multi`` (several of a
#: vocabulary), ``int``, ``float``, ``bool``, ``str``, ``range`` (a pair),
#: ``any`` (checked by the recipe that consumes it).
OPTION_KINDS = ("choice", "multi", "int", "float", "bool", "str", "range", "any")


@dataclass(frozen=True)
class OptionSpec:
    """One extraction option: its kind and, for a vocabulary, where it lives.

    ``vocabulary`` names a constant of :mod:`vaft.plot.backend.recipes`,
    :mod:`vaft.plot.selection`, :mod:`vaft.plot.display` or
    :mod:`vaft.plot.style` (``"recipes.LAYOUTS"``), resolved lazily so this
    module can be imported before the recipes are.
    """

    name: str
    kind: str = "any"
    vocabulary: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in OPTION_KINDS:
            raise ValueError(f"kind must be one of {', '.join(OPTION_KINDS)}; got {self.kind!r}")


def _specs() -> tuple[OptionSpec, ...]:
    return (
        OptionSpec("selection", "any", "selection.PRESETS", "channel preset, index list or identifier list"),
        OptionSpec("channel", "any", description="one channel index or identifier"),
        OptionSpec("channels", "any", description="explicit channel indices or identifiers"),
        OptionSpec("layout", "choice", "recipes.LAYOUTS", "how channels are arranged"),
        OptionSpec("synthetic", "choice", "recipes.SYNTHETIC_MODES", "overlay the reconstruction's prediction"),
        OptionSpec("orientation", "choice", "recipes.ORIENTATIONS", "sign shown as stored or intuitive"),
        OptionSpec("style", "choice", "display.PSI_STYLES", "how a psi map is drawn"),
        OptionSpec("units", "str", description="display unit of a 2-D map"),
        OptionSpec("yunit", "str", description="display unit of the y axis"),
        OptionSpec("xunit", "str", description="display unit of the x axis"),
        OptionSpec("time_slice", "int", description="stored equilibrium slice index"),
        OptionSpec("wave_index", "int", description="stored coherent wave index"),
        OptionSpec("tracing_index", "int", description="stored ray tracing index"),
        OptionSpec("global_index", "int", description="stored wave global quantities index"),
        OptionSpec("component", "choice", description="wave-vector or refractive-index component"),
        OptionSpec("comparison_intent", "str", description="matched_baseline, controlled_sensitivity or exploratory_overlay"),
        OptionSpec("controlled_differences", "any", description="explicit axis.key scientific variations"),
        OptionSpec("time_tolerance", "float", description="maximum radial transport experimental-time mismatch [s]"),
        OptionSpec("time", "float", description="a time in seconds, snapped to a stored slice"),
        OptionSpec("time_range", "range",
                   description="(start, stop) in seconds: the window of a time history, honoured "
                               "on a time axis or refused -- never accepted and ignored"),
        OptionSpec("conductivity_model", "choice", "recipes.ZEFF_CONDUCTIVITY_MODELS",
                   "parallel conductivity model of the resistive Z_eff view (#1214)"),
        # Impurity composition views.
        OptionSpec("normalizations", "multi", "recipes.IMPURITY_NORMALIZATIONS",
                   "how the elemental densities are scaled; the first drives the moment panels"),
        OptionSpec("ionization", "choice", "recipes.IMPURITY_IONIZATIONS",
                   "charge-state model: coronal, or transient at the plasma age"),
        OptionSpec("plasma_age_s", "float",
                   description="time since the plasma onset in seconds; default from plasma_timing"),
        OptionSpec("impurity_model", description="'vest' (the vest.yaml preset) or {element: relative density}"),
        OptionSpec("target_zeff", "float", description="Z_eff the normalization rule closes at"),
        OptionSpec("adf11_tables", description="{element: (acd, scd)} ADF11 tables overriding OPEN-ADAS"),
        OptionSpec("adf11_cache_dir", "str", description="directory OPEN-ADAS ADF11 files are cached in"),
        # Romero's balance: the resistance is the caller's estimate,
        # never assumed; the non-inductive current defaults to 0 (Ohmic).
        OptionSpec("plasma_resistance", description="plasma resistance in ohm, one value or one per slice"),
        OptionSpec("non_inductive_current", "float",
                   description="non-inductively driven current in A, signed like I_p (default 0: Ohmic)"),
        OptionSpec("smooth", "float", description="rolling-median window in seconds applied to line traces"),
        # A dense time base is indexed, not chosen from a list: the vacuum map
        # runs over the PF samples, thousands of them, where time_slice= names
        # one of a handful of stored equilibria.
        OptionSpec("time_index", "int", description="position on a dense time base"),
        # Startup views.
        OptionSpec("p_Pa", "float", description="fill pressure in pascal for a Lloyd threshold"),
        OptionSpec("ec_frequency_Hz", "float",
                   description="EC source frequency in Hz whose resonance is marked; None draws none"),
        OptionSpec("rz", "range", description="(R, Z) observation point in metres"),
        OptionSpec("markers", "bool", description="mark each entry's breakdown onset"),
        OptionSpec("seeds", description="(R, Z) seeds of traced vacuum field lines, in metres"),
        OptionSpec("max_turns", "float", description="toroidal turns a traced vacuum field line is cut to"),
        OptionSpec("resolution", "int", description="points per axis of a computed 2-D grid"),
        OptionSpec("centre", "range", description="(r0, z0) in metres the poloidal angle is measured about"),
        OptionSpec("angle", "choice", "recipes.ANGLE_SOURCES", "where a sensor's poloidal angle comes from"),
        OptionSpec("overlay", "multi", "recipes.CAMERA_OVERLAYS", "what is drawn over a map"),
        OptionSpec("geometry_data", "any", description="separate geometry input for a calibrated camera overlay"),
        OptionSpec("geometry_manifest", "any", description="cross-shot provenance for projected geometry"),
        OptionSpec("geometry_families", "any", description="machine geometry families included in every view"),
        OptionSpec("section_phi", "float", description="IMAS toroidal angle [rad] of an equilibrium R-Z section; default 6MR"),
        OptionSpec("axis_length", "float", description="display extent of a directed axis in metres"),
        OptionSpec("filedb_root", description="FileDB root holding verified NBI scope or DAQ inputs"),
        OptionSpec("time_reference", "choice", description="clock used for NBI scope traces"),
        OptionSpec("projection", "any", description="camera projection method"),
        OptionSpec("theta_deg_range", "range",
                   description="toroidal sweep of a camera overlay, in degrees"),
        # Spectroscopy: emission= names the species or line, line_index= the
        # position in the stored processed_line array beneath it.  The
        # vocabulary is the input's own labels, not a module constant, so it
        # cannot be a "choice" here.
        OptionSpec("emission", "any", description="spectral line, ion or element to draw"),
        OptionSpec("line_index", "int", description="position in the stored processed_line array"),
        OptionSpec("coordinate", "choice", "display.PROFILE_COORDINATES", "radial coordinate of a 1-D profile"),
        OptionSpec("x", "choice", "recipes.ABSCISSA_NAMES", "quantity on the abscissa of a line plot"),
        OptionSpec("method", "choice", "recipes.SPECTROGRAM_METHODS", "how a time-frequency map is computed"),
        # One spec, scoped per plot: the schema's vocabulary is the 2-D
        # equilibrium map's, and a recipe that takes a different field=
        # (the island separatrix figure's total|vacuum resonant pair, the
        # vacuum maps, the profile fits) declares its own, which
        # _plot_scoped_choices resolves ahead of this one.  Naming "field"
        # twice here left the last entry winning the schema and the other
        # plot validating only by fallback (cold review 0.8.0 delta-squash F3).
        OptionSpec("field", "choice", "recipes.EQUILIBRIUM_FIELD_NAMES",
                   "quantity a 2-D equilibrium map draws; a plot that takes another "
                   "field= vocabulary (an island separatrix's total|vacuum resonant "
                   "pair, a vacuum map, a profile fit) declares its own"),
        # A composite's panels, by member name.  The vocabulary
        # is the composite's own member list, so it is scoped per plot.
        OptionSpec("members", "multi", description="which panels of an overview to draw"),
        OptionSpec("frequency_range", "range", description="(f0, f1) in Hz: the analysed band"),
        # The wrapped-n fit: which bands to fit, how many to find,
        # which n to test, and whether the fitted line is drawn beside the points.
        OptionSpec("frequencies", description="bands to fit, in Hz; None finds the strongest"),
        OptionSpec("num_modes", "int", description="how many bands to fit when none are named"),
        OptionSpec("candidate_n", description="toroidal mode numbers the fit may choose from"),
        OptionSpec("show_fit", "bool", description="draw the fitted line beside the measured points"),
        OptionSpec("preprocess", "bool", description="filter the raw probe voltages before analysis"),
        OptionSpec("n_frequencies", "int", description="wavelet scales across the band (method='cwt')"),
        OptionSpec("target_df", "float", description="frequency resolution a window is sized for"),
        OptionSpec("highpass_cutoff", "float", description="trend filter cut-off in Hz"),
        # camera fluctuation views: the background and transform
        # windows in frames, the pixel box summed, and the filtered band.
        OptionSpec("background_frames", "int", description="local temporal mean width, in frames"),
        OptionSpec("window_frames", "int", description="short-time transform window, in frames"),
        OptionSpec("normalisation_frames", "int", description="local emission average width, in frames"),
        OptionSpec("region", "range", description="(row_start, row_stop, column_start, column_stop) pixel box"),
        OptionSpec("centre_frequency", "float", description="MHD band centre in Hz; the magnetics' dominant mode"),
        OptionSpec("half_width", "float", description="half the filtered bandwidth in Hz"),
        # Fluctuation diagnostics: the two channels a coherence
        # compares, and the spectral ridge a spectrogram overlays.
        OptionSpec("x_signal", description="reference channel of a coherence: index, 'diagnostic:index|name', IDS path or name"),
        OptionSpec("y_signal", description="channel compared against x_signal, in the same forms"),
        OptionSpec("track", description="overlay the tracked spectral ridge: True, or (f0, f1) search band in Hz"),
        OptionSpec("max_jump", "float", description="largest ridge frequency step between windows, in Hz"),
        OptionSpec("overlap", "float", description="fractional overlap between short-time windows"),
        # Read by a builder, so offered by the schema: before they were listed
        # validate_options refused them and no adapter could pass them on
        # (cold review plot G7).
        OptionSpec("min_wall_authority", "float",
                   description="wall-current authority below which a vacuum residual is not drawn"),
        OptionSpec("show_uncertainty", "bool", description="draw the stored uncertainty of a verification"),
        OptionSpec("source", "int",
                   description="position in core_sources.source of an NBI profile (vaft.omas / vaft.imas; "
                               "the vaft.database adapters take source= as the database source)"),
        OptionSpec("contour_levels"), OptionSpec("detector"),
        OptionSpec("detrend"), OptionSpec("direction"), OptionSpec("dphi_deg"),
        OptionSpec("field_line_start"), OptionSpec("fit_ranges"), OptionSpec("flux_surface_levels"),
        OptionSpec("frame_index", "int"), OptionSpec("frame_indices"), OptionSpec("intrinsics_path"),
        OptionSpec("log_y", "bool"), OptionSpec("marker_frequencies"), OptionSpec("max_frequency", "float"),
        OptionSpec("max_harmonics", "int"), OptionSpec("max_length_m", "float"), OptionSpec("n_tor", "int"),
        # Which resistive stability record (RDCON or STRIDE) a Delta-prime view draws.
        OptionSpec("solver", "str", description="resistive stability solver whose record is drawn: 'rdcon' or 'stride'"),
        OptionSpec("ncols", "int"), OptionSpec("noverlap", "int"), OptionSpec("nperseg", "int"),
        # A channel count per family: the eddy-stage vacuum figures read it as
        # int(per_family) (default 2), the vacuum benchmark views as a positive
        # count or None for every usable channel.
        OptionSpec("per_family", "int",
                   description="magnetic channels kept per family (vacuum views and benchmark)"),
        # The plasma-free vacuum benchmark: the one
        # global wall-resistance factor its resistance study varies, and the
        # wall time constants of solver history the validation window waits for.
        # Only recipes.VACUUM_BENCHMARK_PLOTS take them (DECLARED_ONLY_OPTIONS).
        OptionSpec("resistance_scale", "float",
                   description="vacuum benchmark: global scale factor on every passive-loop resistance"),
        OptionSpec("n_tau", "float",
                   description="vacuum benchmark: slowest wall time constants of solver history "
                               "before the validation window opens"),
        # wall eigenmode views
        OptionSpec("basis"), OptionSpec("segment"), OptionSpec("mode"), OptionSpec("max_modes", "int"),
        OptionSpec("whole_wall", "bool"), OptionSpec("remap_em_coupling", "bool"), OptionSpec("rows"),
        OptionSpec("rules"), OptionSpec("orders"), OptionSpec("drive"), OptionSpec("metrics"),
        # Neoclassical bootstrap comparison: the effective charge and the radial
        # band are physics choices the provider refuses to make for the caller.
        OptionSpec("z_eff", "float"), OptionSpec("impurity", "str"),
        OptionSpec("rho_range", "range"),
        OptionSpec("ion_index", "int"), OptionSpec("include_stored", "bool"),
        OptionSpec("models"), OptionSpec("order"),
        # Kinetic profile fits: the equilibrium the channels are
        # mapped through (an ODS, a GEQDSK, a path, or {name: equilibrium} to
        # compare mappings) and the model fitted through them.
        OptionSpec("equilibrium", description="equilibrium (or {name: equilibrium}) the channels are mapped through"),
        OptionSpec("fitting_function", "str", description="profile model: polynomial, exponential, gp, linear, ..."),
        OptionSpec("which"), OptionSpec("rule"), OptionSpec("M"), OptionSpec("grid_shape"),
        # How a field map spaces its value axis. A connection
        # length runs over decades and is drawn logarithmically by default;
        # "linear" is there for a caller comparing against one.
        OptionSpec("scale", "choice", "recipes.VALUE_SCALES",
                   description="value-axis spacing of a field map: log or linear"),
        OptionSpec("phi0", "float"), OptionSpec("pose_path"), OptionSpec("quantity"), OptionSpec("r0", "float"),
        OptionSpec("reference_slopes"), OptionSpec("sample_rate", "float"), OptionSpec("series_label", "str"),
        OptionSpec("shot", "int"), OptionSpec("show_lcfs", "bool"), OptionSpec("show_magnetic_axis", "bool"),
        OptionSpec("show_wall", "bool"), OptionSpec("sigma", "float"), OptionSpec("time_resolution", "float"),
        OptionSpec("title", "str"), OptionSpec("use_wall_boundary", "bool"), OptionSpec("window"),
        OptionSpec("window_size", "float"), OptionSpec("x_limits", "range"), OptionSpec("z0", "float"),
        # Camera images' colour range; the default is a percentile clip (#2533).
        OptionSpec("vmin", "float", description="lower colour limit of a camera image; overrides the percentile default"),
        OptionSpec("vmax", "float", description="upper colour limit of a camera image; overrides the percentile default"),
        # Island and coil-spectrum views.
        OptionSpec("unit", "str", description="display unit of a coil current or perturbed field; 'auto' picks one"),
        OptionSpec("modes", description="toroidal mode numbers of a coil-current spectrum; None draws all"),
        OptionSpec("psi_n", "float", description="normalized poloidal flux of the surface a poloidal spectrum is cut at"),
        OptionSpec("pedestal", description="fitted pedestal whose top is marked on a psi_N abscissa"),
        OptionSpec("phi_deg", "float", description="toroidal angle in degrees of an island cross-section"),
        # Profile gradient views: what the derivative is taken
        # against, the length that multiplies it, and a code preset resolving
        # both.  The vocabularies are vaft.process.profile_gradients' own.
        OptionSpec("gradient_coordinate", "choice", "recipes.GRADIENT_COORDINATES",
                   "radial coordinate a profile gradient is taken with respect to"),
        OptionSpec("reference_length", "choice", "recipes.GRADIENT_REFERENCE_LENGTHS",
                   "length that multiplies a profile gradient; 'none' for the dimensional one "
                   "(an explicit None is refused: in profile_gradient it means 'none')"),
        OptionSpec("convention", "choice", "recipes.GRADIENT_CONVENTIONS",
                   "code preset resolving gradient_coordinate and reference_length"),
        # Rational-surface overlays: flux-surface contours on an
        # equilibrium map, vertical markers on a flux-coordinate profile.
        OptionSpec("rational_q", description="safety-factor values whose surfaces are drawn, e.g. [1, 1.5, 2]"),
        OptionSpec("resonances",
                   description="(m, n) harmonics whose q = m/n surfaces are drawn; (2, 1) and (4, 2) share one"),
        # Predicted mode-frequency tracks over a spectrogram.
        OptionSpec("mode_overlay",
                   description="(m, n) modes whose predicted n * f_phi(q = m/n) tracks are drawn "
                               "(toroidal_rotation model); (2, 1) and (4, 2) give f_phi and 2 f_phi"),
        # Edge-q estimates: where shape and current come from, the
        # stand-in shape, and the q95 scaling; the defaults are vest.yaml's.
        # Only the summary_time_* edge-q views take them (DECLARED_ONLY_OPTIONS).
        OptionSpec("estimate_from", "choice", "recipes.EDGE_Q_SOURCES",
                   "edge-q estimate: auto (the full-shot magnetics trace when present), equilibrium or magnetics"),
        OptionSpec("estimate_shape", description="edge-q estimate: {minor_radius, major_radius, elongation, "
                                                 "triangularity} replacing the equilibrium's or the default shape"),
        OptionSpec("q95_scaling", "choice", "recipes.Q95_SCALINGS",
                   "edge-q estimate: START (Akers 2000) or ITER (Post 1991)"),
        OptionSpec("start_configuration", "choice", "recipes.START_CONFIGURATIONS",
                   "edge-q estimate: START scaling C, limiter (1.0) or double_null (0.77)"),
        # One matched kinetic state: the equilibrium occurrence the
        # caller says the input's equilibrium is, refused when it contradicts
        # the occurrence the kinetic state was built on.  Only
        # kinetic_overview_state takes it (DECLARED_ONLY_OPTIONS).
        OptionSpec("equilibrium_occurrence", "int",
                   description="kinetic state: the equilibrium occurrence the Thomson channels are mapped "
                               "through; must match the one the state records"),
        # Inference stages: stage= cuts the kinetic state at one stage
        # of its chain (and is what animation=True walks); stages= names the
        # columns of its layout="stages" small multiples.
        OptionSpec("stage", "int",
                   description="kinetic state: draw the inference chain up to this stage (1-8) on the full "
                               "figure's axis limits; default the full figure"),
        OptionSpec("stages", "any",
                   description="kinetic state: the stages layout='stages' draws as columns, increasing"),
        # Linear gyrokinetic spectra: an initial-value eigenmode that
        # reached no growth-rate tolerance is left out unless asked for.  Only
        # the plots in recipes.UNCONVERGED_MODE_PLOTS take it (DECLARED_ONLY_OPTIONS).
        OptionSpec("dn_tolerance", "any",
                   description="separatrix balance: an explicitly requested double-null band about "
                               "dRsep = 0, a half-width in metres or 'declared' for each slice's "
                               "eps_DN; none is drawn by default"),
        OptionSpec("native_overlay", "bool",
                   description="separatrix balance: overlay the source code's own value (EFIT DRSEP, "
                               "aligned to metres and the VAFT sign) beside the derived dRsep"),
        OptionSpec("include_unconverged", "bool",
                   description="gyrokinetic linear spectra: also draw initial-value eigenmodes "
                               "that reached no growth_rate_tolerance (a last-step value, not an eigenvalue)"),
    )


#: Option name -> :class:`OptionSpec`.
OPTION_SCHEMA: Mapping[str, OptionSpec] = {spec.name: spec for spec in _specs()}

#: The extraction option names, the split every adapter applies.
EXTRACTION_OPTIONS: frozenset[str] = frozenset(OPTION_SCHEMA)

#: Options only a computed view that declares them takes.  Any
#: other plot refuses them by name, exactly as it refuses an unknown option.
DECLARED_ONLY_OPTIONS: frozenset[str] = frozenset({
    "wave_index", "tracing_index", "global_index", "component",
    "gradient_coordinate", "reference_length", "convention", "rational_q", "resonances",
    # The edge-q views' choices.
    "estimate_from", "q95_scaling", "start_configuration",
    # The Mirnov spectrogram's predicted mode tracks.
    "mode_overlay",
    # The linear gyrokinetic spectra's unconverged-mode switch.
    "include_unconverged", "time_tolerance", "comparison_intent", "controlled_differences",
    # The vacuum benchmark's knobs.
    "resistance_scale", "n_tau",
    # The kinetic state's equilibrium occurrence.
    "equilibrium_occurrence",
    # The kinetic state's inference stages.
    "stage", "stages",
    "dn_tolerance", "native_overlay",
    # The camera images' colour limits.
    "vmin", "vmax",
    "filedb_root", "time_reference",
})

#: Options an adapter passes on internally (besides leading-underscore keys);
#: never offered, never refused.
INTERNAL_OPTIONS: frozenset[str] = frozenset()


def choices_for(spec: OptionSpec) -> tuple[Any, ...] | None:
    """The vocabulary of a ``choice``/``multi`` option, resolved lazily."""
    if spec.vocabulary is None:
        return None
    module_name, constant = spec.vocabulary.split(".")
    if module_name == "recipes":
        from . import recipes as module
    elif module_name == "selection":
        from vaft.plot import selection as module
    elif module_name == "display":
        from vaft.plot import display as module
    elif module_name == "style":
        from vaft.plot import style as module
    else:  # pragma: no cover - a typo in this module
        raise ValueError(f"unknown vocabulary module {module_name!r}")
    return tuple(getattr(module, constant))


def _style_options() -> frozenset[str]:
    """Renderer keywords, read off the base Matplotlib renderers' signatures.

    A registered ``spec.renderer`` takes ``**style`` and forwards it to the
    base renderer of its model kind, so the base renderers are the source.
    """
    from vaft.plot import renderers

    functions = [getattr(renderers, name) for name in dir(renderers) if name.startswith("render_")]
    try:
        from vaft.plot.renderers.text import render_text_panel

        functions.append(render_text_panel)
    except ImportError:  # pragma: no cover - the text panel is drawn by panels
        pass
    names: set[str] = set()
    for function in functions:
        try:
            parameters = inspect.signature(function).parameters
        except (TypeError, ValueError):
            continue
        for parameter in parameters.values():
            if parameter.kind in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL):
                continue
            if parameter.name in ("model", "ax", "show"):
                continue
            names.add(parameter.name)
    # The Plotly renderers take **style and forward what they understand;
    # the composite renderer threads per-member styles through too.
    names.update({"colorbar_ax", "figure_options"})
    return frozenset(names)


STYLE_OPTIONS: frozenset[str] = _style_options()


def validate_options(name: str, options: Mapping[str, Any]) -> None:
    """Refuse an option no builder and no renderer would read.

    Leading-underscore keys are internal plumbing (``_panel_member``).  A
    ``choice`` option whose value is a string outside its vocabulary is
    refused here too, naming the vocabulary; other kinds are checked by the
    recipe that consumes them.
    """
    for key, value in options.items():
        if key.startswith("_") or key in INTERNAL_OPTIONS or key in STYLE_OPTIONS:
            continue
        spec = OPTION_SCHEMA.get(key)
        if spec is not None and key in DECLARED_ONLY_OPTIONS:
            from . import recipes

            if not recipes.declares_option(name, key):
                spec = None
        if spec is None:
            raise ValueError(
                f"{name!r} does not take an option named {key!r}; extraction options: "
                f"{', '.join(sorted(EXTRACTION_OPTIONS))}; renderer style options: "
                f"{', '.join(sorted(STYLE_OPTIONS))}"
            )
        if key == "time" and value is not None:
            # Accepted-then-ignored is the defect (cold review plot G1): a plot
            # with no instant to choose says so before anything is built.
            from . import recipes

            if name in recipes.RECIPES and not recipes.time_axis_of(name):
                raise ValueError(recipes.no_time_option_message(name))
        if key == "time_range" and value is not None:
            # The same rule for a window (cold review 0.8.0 delta-absorb-2
            # F2): a profile, a map or a drawing has no time history to limit.
            from . import recipes

            if name in recipes.RECIPES and not recipes.takes_time_range(name):
                raise ValueError(recipes.no_time_range_option_message(name))
        if key == "estimate_shape":
            # Not a choice, so it cannot be declared through a recipe's choices:
            # only the edge-q views read it.
            from . import recipes

            if name not in recipes.EDGE_Q_VIEWS:
                raise ValueError(f"{name!r} takes no estimate_shape=; only the edge-q summary_time_* views do")
        if key == "members" and _plot_scoped_choices(name, key) is None:
            raise ValueError(
                f"{name!r} is not a panel composite and takes no members=; "
                "members= picks the panels of one such as diagnostics_overview"
            )
        if spec.kind == "choice" and isinstance(value, str):
            choices = _plot_scoped_choices(name, key) or choices_for(spec)
            if choices is not None and value not in choices:
                raise ValueError(
                    f"{key} must be one of {', '.join(map(str, choices))}; got {value!r}"
                )


def _plot_scoped_choices(name: str, key: str) -> tuple[Any, ...] | None:
    """A vocabulary the plot itself narrows or widens.

    ``coordinate``, ``x``, ``field`` and ``overlay`` are declared per recipe,
    so the schema's static list is only the union: what a given plot accepts
    is asked of the plot.
    """
    from . import recipes

    declared = recipes.choice_options_for(name, key)
    if declared is not None:
        return declared
    if key not in ("coordinate", "x", "field", "overlay", "members"):
        return None

    resolve = {
        "coordinate": recipes.coordinate_options_for,
        "x": recipes.abscissa_options_for,
        "field": recipes.field_options_for,
        "overlay": recipes.overlay_options_for,
        "members": recipes.member_options_for,
    }[key]
    try:
        return resolve(name)
    except Exception:  # pragma: no cover - an unknown name is refused later by get_spec
        return None


def split_options(options: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """``(extraction, style)``: the two halves every adapter routes apart."""
    extraction = {k: v for k, v in options.items() if k in EXTRACTION_OPTIONS or k in INTERNAL_OPTIONS or k.startswith("_")}
    style = {k: v for k, v in options.items() if k not in extraction}
    return extraction, style
