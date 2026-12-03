"""Typed scientific configuration for VEST EFIT inputs.

The defaults in this module preserve the routine VEST k-file semantics.  The
objects are independent of an EFIT installation, so configurations can be
validated, serialized, hashed, and scanned without running the binary.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
import hashlib
from itertools import product
import json
import math
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Mapping, Sequence


DIAGNOSTIC_GROUPS = frozenset(
    {
        "pf_current",
        "plasma_current",
        "diamagnetic_flux",
        "bpol_probe",
        "flux_loop",
    }
)


def _unit_objective_scales() -> dict[str, float]:
    """Return an explicit unit scale for every EFIT constraint family."""
    return {name: 1.0 for name in sorted(DIAGNOSTIC_GROUPS)}


def _unit_uncertainty_scales() -> dict[str, float]:
    """Return an explicit unit uncertainty scale for every constraint family."""
    return {name: 1.0 for name in sorted(DIAGNOSTIC_GROUPS)}


#: The default sigma scales: the working setting of the EFIT weight study
#: (#891), calibrated self-consistently on the reference shots (probe x3.62,
#: loop x2.15 over the stored sigma), the diamagnetic flux fitted at x16
#: and Ip sigma 20 % (x4 of 5 %).  ``uncertainty_scales`` divides sigma, so
#: a multiplier m is 1/m.
WORKING_UNCERTAINTY_SCALES = MappingProxyType({
    "bpol_probe": 1.0 / 3.62,
    "flux_loop": 1.0 / 2.15,
    "plasma_current": 1.0 / 4.0,
    "diamagnetic_flux": 1.0 / 16.0,
    "pf_current": 1.0,
})


def _working_uncertainty_scales() -> dict[str, float]:
    return dict(WORKING_UNCERTAINTY_SCALES)


def _require_finite(name: str, value: float, *, positive: bool = False) -> None:
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    if positive and float(value) <= 0:
        raise ValueError(f"{name} must be greater than zero")



@dataclass(frozen=True)
class EFITProfileConfig:
    """Pressure and FF-prime representation written to the EFIT namelist."""

    kppcur: int = 2
    #: One FF' coefficient: the working basis (2,1).  (2,2) is the
    #: legacy routine basis; see :func:`routine_scientific_config`.
    kffcur: int = 1
    kppfnc: int = 0
    kfffnc: int = 0
    pcurbd: int = 1
    fcurbd: int = 1
    #: Enable EFIT's proportional-shape constraint between the fitted
    #: pressure and FF-prime coefficients.  The executable canonicalizes any
    #: non-zero input to one, so this is deliberately a binary switch rather
    #: than a continuous weight.
    fwtbp: int = 0
    #: GA-EFIT's attached (scrape-off-layer) current model, ``ICUTFP`` in
    #: ``&IN1``; Open: #672 (not yet qualified for VEST).  ``0`` -- EFIT's
    #: own default and VAFT's -- confines the reconstructed current to the
    #: closed-flux region.  ``2`` lets the FF' (force-free) part extend
    #: outside the LCFS up to a flux bound EFIT derives each iteration from
    #: the limiter (``LIMVS = 1``, its default) or the vessel
    #: (``LIMVS = 0``); the p' part stays inside (``update_parameters.F90``
    #: ``SOL_curr``, ``current.f90``).  ``1`` is refused: EFIT scales psi by
    #: ``XPSIMIN`` for any non-zero value but computes ``XPSIMIN`` only for
    #: ``2``, so ``1`` runs on an unset bound.
    #: ``2`` is refused with ``ICINIT`` -3/-4 (``set_init.f90`` stops).  A
    #: restart (``EFITConfig.restart_from``, which writes ``ICINIT = -2``)
    #: builds its first current distribution before EFIT has set ``XPSIMIN``
    #: (``current.f90``), so a restarted SOL-current run starts from an
    #: uninitialised bound; compare it with a cold start before trusting it.
    icutfp: int = 0
    #: ``ALPHAFP`` in ``&IN1``: where between the closed-flux boundary and
    #: the limiter/vessel flux the SOL-current bound sits (``>= 0``:
    #: ``xvsmin + ALPHAFP*(xvsmax - xvsmin)``; ``< 0``: ``|ALPHAFP|*xvsmax``).
    #: ``None`` writes nothing and leaves EFIT's default, 0.  Only read
    #: with ``icutfp = 2``; setting it otherwise is refused as a no-op.
    alphafp: float | None = None

    def __post_init__(self) -> None:
        # KPPCUR = 0 fits no pressure term at all (p' = 0): the ramp-up
        # basis of the ``rampup_force_free`` preset.  FF' must keep at least one
        # coefficient, or there is no plasma current to fit.
        for name, least in (("kppcur", 0), ("kffcur", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < least:
                raise ValueError(
                    f"{name} must be a non-negative integer" if least == 0
                    else f"{name} must be a positive integer"
                )
            object.__setattr__(self, name, int(value))
        for name in ("kppfnc", "kfffnc"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            object.__setattr__(self, name, int(value))
        for name in ("pcurbd", "fcurbd", "fwtbp"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value not in (0, 1)
            ):
                raise ValueError(f"{name} must be 0 or 1")
            object.__setattr__(self, name, int(value))
        # response_matrix.F90 builds one proportionality row for each FF'
        # coefficient from 2..KFFCUR and indexes the matching P' coefficient.
        # A shorter P' basis would therefore address a different parameter,
        # while KFFCUR=1 would add no row at all.
        if self.kppcur == 0 and self.pcurbd:
            raise ValueError("pcurbd = 1 constrains a p' coefficient; with kppcur = 0 there is none")
        if self.fwtbp and self.kffcur < 2:
            raise ValueError("fwtbp requires kffcur >= 2")
        if self.fwtbp and self.kppcur < self.kffcur:
            raise ValueError("fwtbp requires kppcur >= kffcur")
        if (
            isinstance(self.icutfp, bool)
            or not isinstance(self.icutfp, Integral)
            or self.icutfp not in (0, 2)
        ):
            raise ValueError(
                "icutfp must be 0 (closed-flux current) or 2 (attached SOL current); "
                "EFIT derives the SOL flux bound XPSIMIN only for 2"
            )
        object.__setattr__(self, "icutfp", int(self.icutfp))
        if self.alphafp is not None:
            if isinstance(self.alphafp, bool) or not isinstance(self.alphafp, Real):
                raise ValueError("alphafp must be a finite number or None")
            if not math.isfinite(float(self.alphafp)):
                raise ValueError("alphafp must be a finite number or None")
            if self.icutfp != 2:
                raise ValueError("alphafp is read by EFIT only with icutfp = 2")
            object.__setattr__(self, "alphafp", float(self.alphafp))


@dataclass(frozen=True)
class EFITInitializationConfig:
    """Ellipse and low-current initialization controls.

    ``rzero`` is **not only** the seed ellipse's centre.  The writer sends it
    to three namelist quantities: ``RELIP`` (where the initial ellipse sits),
    ``RZERO`` (EFIT's reference major radius) and ``RCENTR``, which also sets
    ``BTOR = (B_t R)_measured / RCENTR``.  Moving it therefore moves the seed,
    the normalisation and the vacuum toroidal field together, and no study can
    attribute a change to the seed alone (a seed-sensitivity study needs
    exactly that attribution).

    ``ellipse_rzero`` separates them: it drives ``RELIP`` alone and leaves
    ``RZERO``, ``RCENTR`` and ``BTOR`` at ``rzero``.  Setting it to ``None``
    restores the old coupling, meaning "follow ``rzero``".

    It defaults to 0.32 m rather than to the 0.4 m reference radius.  0.4 m is
    where the *vessel* is centred; 0.32 m is roughly where the plasma is, and
    the reconstructions say so themselves -- over the seed-sensitivity
    study's reference set (#588) their current centroid has a median of
    31.8 cm and their boundary centre 33.5 cm.  Seeding an ellipse at the
    vessel centre asks the solver to walk the axis inboard on every slice
    before it can begin converging.

    The sweep supports the region, not the digits.  Over 77 plasma slices from
    three discharges, seeds at 0.30-0.36 m all produce more equilibria than
    0.4 m; 0.32 m produces the most (39 against 31) and loses the fewest that
    0.4 m reconstructs (2).  But the run is deterministic and the response is
    not smooth -- 0.34 m falls back to 33 while 0.36 m recovers to 34 -- and
    below 0.30 m the gain disappears entirely.  So what is established is a
    band roughly 0.30-0.36 m wide with its best measured point at 0.32 m,
    where the physical argument independently points.  Read no more precision
    into the second digit than 77 slices can carry.
    """

    rzero: float = 0.4
    zzero: float = 0.0
    minor_radius: float = 0.3
    elongation: float = 1.6
    #: ``CUTIP``. Below this plasma current EFIT stops trying to reconstruct
    #: and returns the vacuum solution instead (``data_input.F90:2454`` sets
    #: ``ivacum = 1``, ``ierchk = 0``, ``iconvr = 3``). It is therefore a
    #: statement about when there is a plasma worth fitting, not a numerical
    #: tolerance.
    #:
    #: 15 kA. Over the reference set the twelve
    #: lowest-current slices run 0.3 to 14.9 kA and the next one up is
    #: 17.5 kA, so the cut has 2.6 kA of margin either side; three discharges
    #: cannot fix the digit more tightly than that. What it buys over 5 kA is the
    #: leading slice of each discharge's collapse block -- 7.1, 12.3 and
    #: 9.9 kA -- which EFIT was being asked to reconstruct and failed on,
    #: reported as vacuum instead of as a collapse.
    current_threshold: float = 15_000.0
    #: EFIT initialization policy. ``None`` preserves the executable default
    #: (2); studies set it explicitly so independent-slice and continuation
    #: experiments cannot be confused.
    icinit: int | None = None
    #: ``RELIP`` alone, in metres. ``None`` restores the coupling to
    #: :attr:`rzero`. See the class docstring for where 0.32 comes from.
    ellipse_rzero: float | None = 0.32

    @property
    def seed_rzero(self) -> float:
        """Where the initial ellipse is centred, whatever drives the rest."""
        return float(self.rzero if self.ellipse_rzero is None else self.ellipse_rzero)

    def __post_init__(self) -> None:
        if self.ellipse_rzero is not None:
            _require_finite("ellipse_rzero", self.ellipse_rzero, positive=True)
            object.__setattr__(self, "ellipse_rzero", float(self.ellipse_rzero))
        _require_finite("rzero", self.rzero, positive=True)
        _require_finite("zzero", self.zzero)
        _require_finite("minor_radius", self.minor_radius, positive=True)
        _require_finite("elongation", self.elongation, positive=True)
        _require_finite("current_threshold", self.current_threshold)
        if self.current_threshold < 0:
            raise ValueError("current_threshold must be non-negative")
        if self.icinit is not None:
            if (
                isinstance(self.icinit, bool)
                or not isinstance(self.icinit, Integral)
                or self.icinit not in {1, 2, -2, -3, -4, -12}
            ):
                raise ValueError("icinit must be one of 1, 2, -2, -3, -4, -12, or None")
            object.__setattr__(self, "icinit", int(self.icinit))


@dataclass(frozen=True)
class EFITNumericsConfig:
    """Convergence, relaxation, and iteration controls.

    The four settings VEST actually stops on -- ``ERRMIN``, ``SAICON``,
    ``ICONVR`` and ``NXITER`` -- can be set here.  Left to EFIT's own defaults,
    a VEST fit terminates on the chi-square criterion after eleven
    iterations while the ``ERROR`` written beside it asks for 1e-5 and is
    never reached.

    The defaults are the working setting (preset ``statistical_891``,
    default since 2026-10-01): the fit stops on
    psi convergence alone -- ERRMIN 1e-4, SAICON out of reach, one inner
    iteration, MXITER 514 = (515 - 1) // NXITER -- and chi-square is judged
    afterwards, not by the exit.  ``None`` writes no key, so EFIT's own
    default applies; :func:`routine_scientific_config` is the legacy routine
    configuration that leaves them all to EFIT.
    """

    relaxation: float = 1.0
    error_tolerance: float = 1.0e-5
    measurement_error_floor: float = 5.0e-4
    max_iterations: int = 514
    #: ``ERRMIN``: the relative-error floor the fit must reach. EFIT's default
    #: is 1e-2, two orders looser than the ``ERROR`` VEST writes.
    error_minimum: float | None = 1.0e-4
    #: ``SAICON``: the chi-square the fit is allowed to stop at. EFIT's
    #: default is 80, which VEST's flat-top passes on the way down; 1e10 is
    #: out of reach, so the exit is ERRMIN plus a chi-square stall.
    chi_squared_target: float | None = 1.0e10
    #: ``ICONVR``: which criterion terminates the outer loop. VEST runs 2
    #: (chi-square) by not writing the key at all.
    convergence_mode: int | None = None
    #: ``NXITER``: the inner equilibrium iteration count per outer step.
    inner_iterations: int | None = 1

    def __post_init__(self) -> None:
        _require_finite("relaxation", self.relaxation, positive=True)
        _require_finite("error_tolerance", self.error_tolerance, positive=True)
        _require_finite(
            "measurement_error_floor", self.measurement_error_floor, positive=True
        )
        if (
            isinstance(self.max_iterations, bool)
            or not isinstance(self.max_iterations, Integral)
            or self.max_iterations <= 0
        ):
            raise ValueError("max_iterations must be a positive integer")
        object.__setattr__(self, "max_iterations", int(self.max_iterations))
        for name in ("error_minimum", "chi_squared_target"):
            value = getattr(self, name)
            if value is not None:
                _require_finite(name, value, positive=True)
                object.__setattr__(self, name, float(value))
        for name in ("convergence_mode", "inner_iterations"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer or None")
            object.__setattr__(self, name, int(value))

    def termination_keys(self) -> dict[str, Any]:
        """The ``&IN1`` keys this configuration adds, in namelist spelling.

        Empty when every optional setting is ``None``, which is the routine
        case and the reason the k-file is unchanged by this addition.
        """
        keys: dict[str, Any] = {}
        if self.error_minimum is not None:
            keys["ERRMIN"] = self.error_minimum
        if self.chi_squared_target is not None:
            keys["SAICON"] = self.chi_squared_target
        if self.convergence_mode is not None:
            keys["ICONVR"] = self.convergence_mode
        if self.inner_iterations is not None:
            keys["NXITER"] = self.inner_iterations
        return keys


#: A tolerance so large the criterion it guards can never fire.  EFIT tests
#: ``value >= tolerance``, so this disables the check without disabling the
#: computation: the quantity is still evaluated and still written to the
#: a-file, and only the automatic rejection stops.
IGNORE_CRITERION = 1.0e6


@dataclass(frozen=True)
class EFITAcceptanceEnvelope:
    """The ``&incheck`` bounds EFIT accepts a reconstruction within.

    EFIT reads these from ``mhdin.dat`` in the table directory
    (``read_namelist.F90``) and ``chkerr`` tests every solution against them,
    raising the numbered failures that decide ``jflag``.  Its built-in
    defaults are DIII-D's -- ``aminor_min = 30 cm``, ``rcntr_min = 90 cm`` --
    and a machine that does not reach them has its equilibria rejected for
    being small rather than for being wrong.

    Lengths are **centimetres**, which is EFIT's convention here and not the
    metres used everywhere else in this package.  The geometric bounds are
    meant to be derived from the machine
    (:func:`vaft.machine_mapping.efund_geometry.vest_acceptance_envelope`),
    never fitted to a shot: a bound tuned until one discharge passes tests
    nothing.
    """

    #: Minor radius [cm]: at most half the limiter's radial extent, at least
    #: a few grid cells so an unresolved boundary is not accepted.
    aminor_min: float = 25.0
    aminor_max: float = 75.0
    #: Boundary centre [cm], inside the limiter by at least ``aminor_min``.
    rcntr_min: float = 30.0
    rcntr_max: float = 160.0
    zcntr_min: float = -165.0
    zcntr_max: float = 165.0
    #: Current centroid [cm], same reasoning as the boundary centre.
    rcurrt_min: float = 30.0
    rcurrt_max: float = 160.0
    zcurrt_min: float = -165.0
    zcurrt_max: float = 165.0
    #: Physical admissibility, not geometry: left at EFIT's values unless
    #: there is a physics argument to move them.
    elong_min: float = 0.8
    elong_max: float = 4.0
    li_min: float = 0.05
    li_max: float = 1.5
    betap_max: float = 6.0
    betat_max: float = 25.0
    qstar_min: float = 1.0
    qstar_max: float = 200.0
    qout_min: float = 1.0
    qout_max: float = 200.0
    sepin_check: float = -90.0
    gapin_min: float = -0.2
    gapout_min: float = -0.2
    gaptop_min: float = -0.2
    #: Measured-vs-reconstructed plasma current, left at EFIT's value.
    plasma_diff: float = 0.08
    #: The virial (Lao) consistency tolerances, failures #20 and #21.  At
    #: VEST's aspect ratio these are ill-conditioned and cannot decide the
    #: question they are asked: ``sbpp`` is a difference of two
    #: nearly equal terms, negative on some slices, and ``sbli`` divides by
    #: ``alpha - 1``.  :data:`IGNORE_CRITERION` disables the rejection while
    #: leaving every quantity computed and written to the a-file.
    dbpli_diff: float = 0.05
    delbp_diff: float = 0.08

    def __post_init__(self) -> None:
        for name in fields(self):
            _require_finite(name.name, getattr(self, name.name))
            object.__setattr__(self, name.name, float(getattr(self, name.name)))
        for low, high in (
            ("aminor_min", "aminor_max"),
            ("rcntr_min", "rcntr_max"),
            ("zcntr_min", "zcntr_max"),
            ("rcurrt_min", "rcurrt_max"),
            ("zcurrt_min", "zcurrt_max"),
            ("elong_min", "elong_max"),
            ("li_min", "li_max"),
            ("qstar_min", "qstar_max"),
            ("qout_min", "qout_max"),
        ):
            if getattr(self, low) >= getattr(self, high):
                raise ValueError(f"{low} must be below {high}")
        if self.aminor_min <= 0:
            raise ValueError("aminor_min must be positive: a plasma has a size")

    def to_namelist(self) -> dict[str, float]:
        """The ``&incheck`` keys, in the spelling EFIT reads."""
        return {name.name: float(getattr(self, name.name)) for name in fields(self)}

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, **self.to_namelist()}

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EFITConstraintConfig:
    """Diagnostic, diamagnetic-flux, coil, and passive-structure controls.

    ``group_weights`` overrides non-zero ODS channel weights for the named
    group.  ``objective_scales`` then multiplies the submitted ``FWT*`` value
    without changing the measurement or its uncertainty.  A zero channel
    weight remains zero so a rejected channel cannot be accidentally
    re-enabled by either control.

    ``uncertainty_scales`` is the other half of that pair: it *divides* the
    submitted uncertainty (``SIGDLC``, ``BITMPI``, ``PSIBIT``, ``BITIP``,
    ``BITFC``) for the named group, leaving the measurement and ``FWT*``
    alone.  The two are not interchangeable, because EFIT processes a
    statistical row as ``FWT/sigma`` (``data_input.F90:2782`` with ``nsq=1``
    at ``:109``): the row weight VEST actually submits for the diamagnetic
    flux is ``FWTDLC/sigdia = 1e-4`` under :attr:`uncertainty_mode`
    ``"legacy_weight"``, while the stored measurement error implies ``2.3e4``.
    Closing eight decades through ``objective_scales`` alone would write an
    ``FWT*`` far outside anything EFIT was exercised with and would perturb
    the branches that test ``fwtdlc`` directly (``response_matrix.F90:2840``,
    ``chkerr.f90:61``).  Scaling the sigma moves the row weight and nothing
    else, and it is the same quantity a production uncertainty decision would
    set.

    :attr:`legacy_weight_scale` cannot serve this purpose: it is shared by
    every family's legacy uncertainty, so moving it moves them all.
    """

    group_weights: Mapping[str, float] = field(default_factory=dict)
    objective_scales: Mapping[str, float] = field(
        default_factory=_unit_objective_scales
    )
    #: Per-family divisor on the submitted uncertainty.  1.0 everywhere is
    #: today's behaviour; a value above one narrows that family's sigma and so
    #: raises its processed row weight.  Applies in both
    #: :attr:`uncertainty_mode` settings, so a weight ladder stays continuous
    #: across the mode boundary.
    uncertainty_scales: Mapping[str, float] = field(
        default_factory=_working_uncertainty_scales
    )
    #: ``"standard_deviation"`` in the default working setting: the submitted
    #: sigma is the measurement's.  ``"legacy_weight"`` is the routine
    #: configuration's (see :func:`routine_scientific_config`).
    uncertainty_mode: str = "standard_deviation"
    #: Relative sigma floor: before the k-file is written, each fitted
    #: channel of these families has its sigma raised to at least this
    #: fraction of its family's median |measured|, per slice.  0 changes
    #: nothing.  The default sigma scales were calibrated assuming 2 % on
    #: probes and loops.
    sigma_floor: float = 0.02
    sigma_floor_families: tuple[str, ...] = ("bpol_probe", "flux_loop")
    legacy_vbit: float = 10.0
    legacy_weight_scale: float = 10_000.0
    use_diamagnetic_flux: bool = True
    #: How the measured diamagnetic flux is written to DFLUX.  ``"imas"`` (the
    #: default) writes the stored, signed value, which is what
    #: EFIT expects: it fits DFLUX against ``cdflux = integral (B_t - B_tv) dA``
    #: signed with B_t, so a paramagnetic plasma in a positive field is
    #: positive, as the stored measurement is.
    #: ``"absolute"`` and ``"negative"`` force a sign and exist for controlled
    #: comparisons only; ``"absolute"`` was the historical default, inherited
    #: from a donor fitter that compared magnitudes.
    diamagnetic_flux_sign: str = "imas"
    diamagnetic_flux_input_units: str = "Wb"
    wall_current_mode: str = "measured"
    passive_structure_mode: str = "fixed_currents"
    #: Whether the ``&INWANT`` equalities are submitted at all. A study that
    #: wants to know what they contribute turns them off; the routine path
    #: leaves them on.
    use_coil_relation_constraints: bool = True
    #: The ``&INWANT`` coil-constraint matrix, one row per current group and
    #: one column per equality. ``None`` means "derive it from the coilset the
    #: writer is given": splitting a circuit into groups does not split its
    #: current, and circuits wired in series carry one, so the equalities
    #: follow from the machine description rather than from a table written
    #: out by index. It was such a table -- sixteen rows by twelve columns,
    #: its last two lines the PF9/PF10 tie with no explanation attached.
    coil_constraint_matrix: tuple[tuple[float, ...], ...] | None = None
    #: One target per column; ``None`` derives zeros, since every constraint
    #: the coilset produces is an equality.
    coil_constraint_targets: tuple[float, ...] | None = None
    nccoil: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.use_diamagnetic_flux, bool):
            raise ValueError("use_diamagnetic_flux must be boolean")
        if not isinstance(self.use_coil_relation_constraints, bool):
            raise ValueError("use_coil_relation_constraints must be boolean")
        for field_name, values in (
            ("group_weights", self.group_weights),
            ("objective_scales", self.objective_scales),
            ("uncertainty_scales", self.uncertainty_scales),
        ):
            unknown = set(values) - DIAGNOSTIC_GROUPS
            if unknown:
                names = ", ".join(sorted(unknown))
                raise ValueError(f"unknown EFIT diagnostic group(s): {names}")
            for name, value in values.items():
                # An uncertainty scale divides, so zero is not "disabled" here
                # the way it is for a weight -- it is a division by zero.
                positive = field_name == "uncertainty_scales"
                _require_finite(f"{field_name}[{name!r}]", value, positive=positive)
                if not positive and value < 0:
                    raise ValueError(f"{field_name}[{name!r}] must be non-negative")
        _require_finite("sigma_floor", self.sigma_floor)
        if self.sigma_floor < 0:
            raise ValueError("sigma_floor must be non-negative")
        families = tuple(str(name) for name in self.sigma_floor_families)
        unknown_floor = set(families) - DIAGNOSTIC_GROUPS
        if unknown_floor:
            raise ValueError(f"unknown sigma_floor_families: {', '.join(sorted(unknown_floor))}")
        object.__setattr__(self, "sigma_floor", float(self.sigma_floor))
        object.__setattr__(self, "sigma_floor_families", families)
        if self.uncertainty_mode not in {"legacy_weight", "standard_deviation"}:
            raise ValueError(
                "uncertainty_mode must be 'legacy_weight' or 'standard_deviation'"
            )
        _require_finite("legacy_vbit", self.legacy_vbit, positive=True)
        _require_finite("legacy_weight_scale", self.legacy_weight_scale, positive=True)
        if self.diamagnetic_flux_sign not in {"absolute", "imas", "negative"}:
            raise ValueError(
                "diamagnetic_flux_sign must be 'absolute', 'imas', or 'negative'"
            )
        if self.diamagnetic_flux_input_units not in {"Wb", "mWb"}:
            raise ValueError("diamagnetic_flux_input_units must be 'Wb' or 'mWb'")
        if self.wall_current_mode not in {"measured", "disabled"}:
            raise ValueError("wall_current_mode must be 'measured' or 'disabled'")
        if self.passive_structure_mode not in {
            "fixed_currents",
            "fit_currents",
            "disabled",
        }:
            raise ValueError(
                "passive_structure_mode must be 'fixed_currents', "
                "'fit_currents', or 'disabled'"
            )
        if self.coil_constraint_matrix is not None:
            rows = tuple(
                tuple(float(value) for value in row) for row in self.coil_constraint_matrix
            )
            if not rows or not rows[0]:
                raise ValueError("coil_constraint_matrix must not be empty")
            columns = len(rows[0])
            if any(len(row) != columns for row in rows):
                raise ValueError("coil_constraint_matrix must be rectangular")
            if any(not math.isfinite(value) for row in rows for value in row):
                raise ValueError("coil_constraint_matrix values must be finite")
            targets = self.coil_constraint_targets
            if targets is not None:
                if len(targets) != columns:
                    raise ValueError(
                        "coil_constraint_targets length must equal the matrix column count"
                    )
                if any(not math.isfinite(float(value)) for value in targets):
                    raise ValueError("coil_constraint_targets values must be finite")
        elif self.coil_constraint_targets is not None:
            raise ValueError(
                "coil_constraint_targets needs a coil_constraint_matrix to be targets of"
            )
        if (
            isinstance(self.nccoil, bool)
            or not isinstance(self.nccoil, Integral)
            or self.nccoil < 0
        ):
            raise ValueError("nccoil must be a non-negative integer")
        object.__setattr__(self, "nccoil", int(self.nccoil))
        object.__setattr__(
            self, "group_weights", MappingProxyType(dict(self.group_weights))
        )
        resolved_scales = _unit_objective_scales()
        resolved_scales.update(self.objective_scales)
        object.__setattr__(self, "objective_scales", MappingProxyType(resolved_scales))
        resolved_sigmas = _unit_uncertainty_scales()
        resolved_sigmas.update(
            {name: float(value) for name, value in self.uncertainty_scales.items()}
        )
        object.__setattr__(
            self, "uncertainty_scales", MappingProxyType(resolved_sigmas)
        )
        if self.coil_constraint_matrix is not None:
            object.__setattr__(self, "coil_constraint_matrix", rows)
            if self.coil_constraint_targets is not None:
                object.__setattr__(
                    self,
                    "coil_constraint_targets",
                    tuple(float(value) for value in self.coil_constraint_targets),
                )


@dataclass(frozen=True)
class EFITScientificConfig:
    """Complete scientific configuration a k-file is written from.

    The defaults are the working setting (the ``statistical_891``
    preset); :func:`routine_scientific_config` is the legacy routine one.
    """

    profile: EFITProfileConfig = field(default_factory=EFITProfileConfig)
    initialization: EFITInitializationConfig = field(
        default_factory=EFITInitializationConfig
    )
    numerics: EFITNumericsConfig = field(default_factory=EFITNumericsConfig)
    constraints: EFITConstraintConfig = field(default_factory=EFITConstraintConfig)

    def __post_init__(self) -> None:
        # set_init.f90 builds the -3/-4 seed only for the closed-flux model and
        # stops EFIT otherwise ("icutfp/=0 not set up"), on every slice.
        if self.profile.icutfp and self.initialization.icinit in (-3, -4):
            raise ValueError(
                "icutfp = 2 cannot be combined with icinit -3/-4: EFIT's set_init "
                "stops with 'icutfp/=0 not set up'"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a sorted, JSON-compatible resolved representation.

        A configuration without a sigma floor omits the floor keys, so its
        payload and :attr:`sha256` are those written before the floor was part
        of the configuration (2026-10-01): the routine hash did not move.
        """
        payload = _canonical(self)
        if not self.constraints.sigma_floor:
            payload["constraints"].pop("sigma_floor", None)
            payload["constraints"].pop("sigma_floor_families", None)
        # Likewise the attached-current model: off, it is absent, so
        # every configuration recorded before it existed keeps its hash.
        if not self.profile.icutfp:
            payload["profile"].pop("icutfp", None)
        if self.profile.alphafp is None:
            payload["profile"].pop("alphafp", None)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EFITScientificConfig":
        """Rebuild a validated configuration from :meth:`to_dict` output.

        A key the payload lacks takes today's default, the same value every
        other path that names nothing resolves to: ``from_dict({})`` is
        ``EFITScientificConfig()`` and a partial payload is the default with
        those keys changed.  (Until 2026-10-02 the fill was the legacy routine
        value, so a partial ``--config`` payload silently selected the routine
        configuration; cold review 0.8.0 delta-absorb-11b F2.)

        The one exception is what :meth:`to_dict` itself leaves out: a
        ``constraints`` section that is present but names no ``sigma_floor``
        was written for a configuration without one, and that absence is part
        of the routine hash, so it reads back as a zero floor.  A payload with
        no ``constraints`` section at all takes the default floor.
        """
        default = _canonical(cls())
        payload = {section: {**default.get(section, {}), **dict(payload.get(section, {}))}
                   if section != "constraints" or section not in payload
                   else {**default["constraints"], "sigma_floor": 0.0, **dict(payload["constraints"])}
                   for section in ("profile", "initialization", "numerics", "constraints")}
        constraints = dict(payload["constraints"])
        # `None` survives the round trip: it means "derive from the coilset",
        # which is a choice worth preserving rather than materialising.
        if constraints.get("coil_constraint_matrix") is not None:
            constraints["coil_constraint_matrix"] = tuple(
                tuple(row) for row in constraints["coil_constraint_matrix"]
            )
        if constraints.get("coil_constraint_targets") is not None:
            constraints["coil_constraint_targets"] = tuple(
                constraints["coil_constraint_targets"]
            )
        if constraints.get("sigma_floor_families") is not None:
            constraints["sigma_floor_families"] = tuple(constraints["sigma_floor_families"])
        return cls(
            profile=EFITProfileConfig(**dict(payload.get("profile", {}))),
            initialization=EFITInitializationConfig(
                **dict(payload.get("initialization", {}))
            ),
            numerics=EFITNumericsConfig(**dict(payload.get("numerics", {}))),
            constraints=EFITConstraintConfig(**constraints),
        )

    @property
    def sha256(self) -> str:
        """Stable hash of the resolved scientific configuration."""
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# The legacy routine configuration
# ---------------------------------------------------------------------------
#
# Until 2026-10-01 the dataclass defaults above *were* this configuration.
# It stays reachable, exactly, for the studies and references recorded with
# it and as the ``routine`` preset: legacy weights, a (2,2) basis, EFIT's own
# termination, no sigma floor.


def routine_profile_config(**overrides: Any) -> EFITProfileConfig:
    """The routine (2,2) profile basis, with ``overrides``."""
    return EFITProfileConfig(**{"kppcur": 2, "kffcur": 2, **overrides})


def routine_numerics_config(**overrides: Any) -> EFITNumericsConfig:
    """The routine numerics -- EFIT's own termination, MXITER 100 -- with ``overrides``."""
    base = {
        "max_iterations": 100,
        "error_minimum": None,
        "chi_squared_target": None,
        "convergence_mode": None,
        "inner_iterations": None,
    }
    return EFITNumericsConfig(**{**base, **overrides})


def routine_constraint_config(**overrides: Any) -> EFITConstraintConfig:
    """The routine constraints -- legacy weights, unit scales, no floor -- with ``overrides``."""
    base = {
        "uncertainty_scales": _unit_uncertainty_scales(),
        "uncertainty_mode": "legacy_weight",
        "sigma_floor": 0.0,
    }
    return EFITConstraintConfig(**{**base, **overrides})


def routine_scientific_config(**overrides: Any) -> EFITScientificConfig:
    """The legacy routine scientific configuration (the defaults before 2026-10-01)."""
    base = {
        "profile": routine_profile_config(),
        "numerics": routine_numerics_config(),
        "constraints": routine_constraint_config(),
    }
    return EFITScientificConfig(**{**base, **overrides})


def _canonical(value: Any) -> Any:
    if is_dataclass(value):
        return {
            item.name: _canonical(getattr(value, item.name)) for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def _replace_path(value: Any, parts: Sequence[str], replacement: Any) -> Any:
    if not parts:
        return replacement
    head, *tail = parts
    if is_dataclass(value):
        if not hasattr(value, head):
            raise ValueError(f"unknown EFIT configuration path component: {head}")
        return replace(
            value,
            **{head: _replace_path(getattr(value, head), tail, replacement)},
        )
    if isinstance(value, Mapping):
        updated = dict(value)
        if not tail:
            updated[head] = replacement
        else:
            updated[head] = _replace_path(updated.get(head, {}), tail, replacement)
        return updated
    raise ValueError(f"cannot descend into EFIT configuration path component: {head}")


def efit_parameter_grid(
    base: EFITScientificConfig | None,
    axes: Mapping[str, Sequence[Any]],
) -> tuple[EFITScientificConfig, ...]:
    """Expand dotted scientific-config paths into a deterministic scan grid.

    Example paths include ``profile.kppcur``, ``numerics.relaxation``, and
    ``constraints.group_weights.bpol_probe``.
    """
    resolved_base = base or EFITScientificConfig()
    names = sorted(axes)
    if any(not values for values in axes.values()):
        raise ValueError("parameter-grid axes must not be empty")
    configurations = []
    for values in product(*(axes[name] for name in names)):
        candidate: Any = resolved_base
        for name, replacement_value in zip(names, values):
            candidate = _replace_path(candidate, name.split("."), replacement_value)
        if not isinstance(candidate, EFITScientificConfig):
            raise TypeError(
                "parameter-grid replacement did not produce EFITScientificConfig"
            )
        configurations.append(candidate)
    return tuple(configurations)


__all__ = [
    "DIAGNOSTIC_GROUPS",
    "EFITAcceptanceEnvelope",
    "IGNORE_CRITERION",
    "EFITConstraintConfig",
    "EFITInitializationConfig",
    "EFITNumericsConfig",
    "EFITProfileConfig",
    "EFITScientificConfig",
    "WORKING_UNCERTAINTY_SCALES",
    "efit_parameter_grid",
    "routine_constraint_config",
    "routine_numerics_config",
    "routine_profile_config",
    "routine_scientific_config",
]
