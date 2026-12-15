"""Named EFIT configurations a pipeline can select by name.

A preset is a named :class:`EFITScientificConfig`; the relative sigma floor it
assumes is part of that configuration (``constraints.sigma_floor``), applied by
:func:`vaft.code.efit.generate_kfile` for every caller.

``vest_standard`` -- the default since 2026-10-01 (named ``statistical_891`` until 2026-12-03)
    The working setting of the EFIT weight study (#891): statistical sigma
    calibrated self-consistently on the reference shots (probe x3.62, loop
    x2.15 over the stored sigma, a 2 % floor on both), the diamagnetic flux
    fitted at x16, Ip sigma 20 % (x4 of 5 %), profile basis KPPCUR = 2,
    KFFCUR = 1, and an exit on psi convergence alone (ERRMIN 1e-4 with SAICON
    out of reach, NXITER 1).  It is :class:`EFITScientificConfig`'s defaults,
    so selecting it is the same as selecting nothing.  The calibration rests on
    39915's flat-top; see ``workflow/efit_uncertainty_calibration``.

The current-ramp ladder (2026-12-03 ramp-up study, #1027)
    During the current rise the magnetics see a tall inboard current column
    with low internal inductance (li 0.2-0.4).  The default basis forces
    FF'(1) = 0 and cannot represent it.  It either fails, or it walks outboard
    to a small plasma with unphysical beta_p and li.

    A one-factor study over 44 rise-and-peak slices of four Tier A shots found
    that one change does the work: freeing the FF' edge value (FCURBD = 0).
    The default converges 3 of the 44.  Removing p' or adding FF' terms with
    the edge held at zero does not help (1 of 44 each).
    The policy (#1027) is to try the two presets below in order, each on the
    slices the one before did not reconstruct; ``RAMPUP_LADDER`` records the
    order, and pipeline 1 applies it with acceptance checks
    (:mod:`vaft.code.efit.rampup_ladder`, #2546).  Weights, the sigma floor and termination are
    the default's in both, so the reconstructions of one slice differ only in
    the current model and the seed.

``rampup_free_edge`` -- ladder step 1
    The default (2,1) basis with both edge values free (PCURBD = FCURBD = 0)
    and the default seed.  It converges 10 of the 44, 9 of them on the inboard
    branch.  beta_p stays +0.13...+0.20 there, within the Thomson kinetic
    range, so beta_p, W and li are published as from the default.

``rampup_force_free`` -- ladder step 2
    For slices step 1 does not converge or does not pass the ladder
    acceptance (an outboard-branch step-1 solution between the limiters is
    kept since 2026-12-04).  It has no pressure term (KPPCUR = 0), a two-coefficient FF' with
    a free edge value (KFFCUR = 2, FCURBD = 0) and a tall inboard seed (RELIP
    0.33 m, AELIP 0.18 m, EELIP 2.5, ICINIT 1).  On the fast-ramp shots a
    free p' takes the fit to the outboard branch with negative beta_p, so p'
    is removed.  It converges 15 of the 44, all inboard (rcntr 0.30-0.43 m,
    Ip within 0.80-1.03 of the Rogowski).  With step 1 the ladder recovers
    17 of the 44, and none of the first 3-8 ms after current onset.

    beta_p, W and the pressure are zero by construction and are published
    as zero; the slice's preset record says so, and a consumer that needs a
    measured beta_p filters on it.  li and beta_p + li/2 are biased low, not
    bounded: on 7 Thomson slices an electron-pressure-constrained EFIT (p'
    restored) reached the same inboard branch with li 0.00-0.20 higher,
    beta_p 0.06-0.14 and Ip closer to the Rogowski.  The current-profile shape beyond li
    is set by the basis: edge current, hollowness and FF'(1)/FF'(0).  Ip,
    boundary, rcntr, kappa and q95 do not depend on the basis.

``rampup_kinetic`` -- the kinetic base for a ``rampup_force_free`` slice
    Not a ladder step: the base k-file of a pressure-constrained (Thomson)
    reconstruction of a slice the magnetics alone could only reconstruct with
    ``rampup_force_free``.  It is that preset with p' restored (KPPCUR 2,
    PCURBD 0) -- the pressure rows need a p' basis -- and the same free-edge
    two-term FF' and inboard seed.  On 8 Thomson slices with electron pressure
    rows it converged 7 on the inboard branch, beta_p matching the Thomson
    kinetic beta_p,e (EFIT beta_p 0.06-0.14 against Thomson 0.05-0.12), li 0.00-0.20 above the p' = 0 value and Ip
    closer to the Rogowski; without pressure rows the same basis converges 1.
    A warm start from the force-free solution gave the same equilibria.
    Thomson is not always available, so it is meant for the corrective
    (kinetic) pipeline, not as a ladder step: ``KINETIC_BASE_PRESET`` maps
    to it, and pipeline 2's kinetic stage uses that mapping per slice
    (:func:`vaft.omas.vest_upstream.kinetic_base_for_slice`, #2546).

The time-monotone two-phase ladder (2026-12-04, #2582/#2583; ladder version ``two_phase_v1``)
    Replaces the STD -> FE -> FF fallback chain.  Each slice is judged with the
    profile positivity added to the acceptance (p > 0 and closed-region
    J_phi > 0 at psi_N <= 0.98), and the shot is walked in time order:

    * phase 0 = ``rampup_h0_wide`` / ``rampup_h0_thin`` (p' = 0);
    * phase 1 = ``vest_standard`` (preferred) / ``rampup_h1_wide`` /
      ``rampup_h1_thin`` (p' = beta (1 - x));

    the walk moves to phase 1 once any phase-1 candidate passes and never goes
    back.  On the four-shot detailed set this accepts 45 of 87 slices with no
    gap (the current standard re-run: 37); on the 62-shot sample 495 of 1135
    against 414 for production.  :mod:`vaft.code.efit.rampup_ladder` applies it.

    The H presets keep FF' zero at the edge with a hollow taper,
    FF' = C (1 + h x^k) (1 - x^m) with x = psi_N: ``wide`` is (k, m) = (1, 8),
    ``thin`` (2, 16).  EFIT's FF' basis is the power series x^(i-1) when the
    edge is free (FCURBD = 0), and the taper is imposed as KCGAMA equality
    constraints (CGAMA/XGAMA) on that series, weighted FWTXX = 100: EFIT's
    default FWTXX (0.2) ignores them.  Only C and h are fitted.  The H presets
    are not :class:`EFITScientificConfig` values: they are ``&IN1`` overrides
    of the ``vest_standard`` k-file (:attr:`EFITPreset.in1_overrides`), so a
    ladder candidate differs from the primary only in its current model.
    ``rampup_free_edge`` and ``rampup_force_free`` stay defined (products and
    studies name them) but are no longer ladder steps: 9 of FE's 20 passing
    solutions fail positivity.

The kinetic basis rule (2026-12-04, #2583 section 2; ``kinetic_basis_v1``)
    The pressure-constrained stage chooses its own basis per slice, not the
    magnetic slice's: ``kinetic_p3f2`` -> ``rampup_h2_wide`` ->
    ``rampup_h2_thin`` -> ``vest_standard``, then ``rampup_h1_wide`` ->
    ``rampup_h1_thin`` as a flagged fallback
    (:func:`vaft.code.efit.kinetic.run_kinetic_basis_ladder`).  Against the
    virial beta_p (independent of Thomson) over 93 Tier A slices, this order
    reaches R^2 0.980 on 58 slices; STD first reached 0.971 on the same 58.

``routine``
    The legacy production configuration, the defaults before 2026-10-01:
    legacy weights, a (2,2) basis, EFIT's own termination, no floor.  Its
    beta_p sits near zero on the reference shots (#386); kept for the studies
    recorded with it and as an explicit opt-out.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

from .config import (
    EFITInitializationConfig,
    EFITProfileConfig,
    EFITScientificConfig,
    routine_scientific_config,
)

#: The families the sigma floor applies to: the multi-channel arrays.  The
#: scalar Ip and diamagnetic-flux nodes carry their own relative sigma.
FLOOR_FAMILIES = ("bpol_probe", "flux_loop")

#: The file a k-file stage writes beside its manifest to say which preset built
#: it; the EFIT-collection stage reads it back into ``code.parameters``.
PRESET_RECORD = "efit_preset.json"

#: SAICON high enough that the chi-square never gates EFIT's exit: the fit
#: stops on ERRMIN and a chi-square stall, and chi-square is judged afterwards.
PSI_ONLY_SAICON = 1.0e10

#: (515 - 1) // NXITER with NXITER = 1: EFIT's iteration arrays hold 515.
PSI_ONLY_MAX_ITERATIONS = 514


#: The preset a run uses when it names none.
DEFAULT_PRESET = "vest_standard"

#: Names a preset was published under before it was renamed.  Products keep
#: the name they were built under; :func:`efit_preset` and
#: :func:`canonical_preset_name` resolve the old name to the same preset (the
#: scientific configuration, and so its sha, did not change).
LEGACY_PRESET_NAMES: dict[str, str] = {"statistical_891": "vest_standard"}


@dataclass(frozen=True)
class EFITPreset:
    """A named scientific configuration."""

    name: str
    description: str
    scientific: EFITScientificConfig = field(default_factory=EFITScientificConfig)
    #: ``&IN1`` assignments written over the k-file ``scientific`` builds
    #: (:func:`patch_in1`), as ``(key, value)`` pairs in order.  Empty for a
    #: preset that is its scientific configuration alone.  Used for what
    #: :class:`EFITScientificConfig` cannot express (the CGAMA taper of the
    #: H presets).
    in1_overrides: tuple[tuple[str, Any], ...] = ()

    @property
    def overrides(self) -> dict[str, Any]:
        """:attr:`in1_overrides` as an ordered mapping."""
        return dict(self.in1_overrides)

    @property
    def kppcur(self) -> int:
        """The number of p' coefficients the k-file ends up with (0: p' = 0 by construction)."""
        return int(self.overrides.get("KPPCUR", self.scientific.profile.kppcur))

    @property
    def pressure_free(self) -> bool:
        """True when p' = 0 by construction (KPPCUR = 0): its pressure is zero, not measured."""
        return self.kppcur == 0

    def kfile_text(self, base_text: str) -> str:
        """The k-file this preset runs: ``base_text`` (written from :attr:`scientific`) with the overrides."""
        return patch_in1(base_text, self.overrides) if self.in1_overrides else base_text

    @property
    def sigma_floor(self) -> float:
        """The configuration's relative sigma floor (``constraints.sigma_floor``)."""
        return self.scientific.constraints.sigma_floor

    @property
    def floor_families(self) -> tuple[str, ...]:
        return self.scientific.constraints.sigma_floor_families

    def prepare_constraints(self, ods) -> tuple[Any, list[dict[str, Any]]]:
        """A copy of ``ods`` with this preset's sigma floor applied, and what it changed.

        ``generate_kfile`` applies the same floor itself; this is for a caller
        that wants to see the floored constraints, and applying it twice
        changes nothing (the floor is set by the measurements, not the sigma).
        """
        out = copy.deepcopy(ods)
        return out, apply_sigma_floor(out, self.sigma_floor, self.floor_families)

    def record(self) -> dict[str, Any]:
        """What a stage writes to say this preset built its inputs."""
        return {
            "name": self.name,
            "sigma_floor": self.sigma_floor,
            "floor_families": list(self.floor_families),
            "scientific": self.scientific.to_dict(),
            "scientific_sha256": self.scientific.sha256,
            **({"in1_overrides": self.overrides} if self.in1_overrides else {}),
        }


def apply_sigma_floor(ods, fraction: float, families: Iterable[str] = FLOOR_FAMILIES) -> list[dict[str, Any]]:
    """Raise each fitted channel's ``measured_error_upper`` to ``fraction`` x its family's median |m|.

    Per slice and per family, over the channels with a positive weight.
    Mutates ``ods`` and returns, per slice and family, the floor and how many
    channels it raised; ``fraction == 0`` changes nothing.  The same rule as
    the weight study's calibration driver, which the ``vest_standard`` sigma assumes.
    """
    changes: list[dict[str, Any]] = []
    if not fraction:
        return changes
    for index in range(len(ods["equilibrium.time_slice"])):
        root = f"equilibrium.time_slice.{index}.constraints"
        for family in families:
            path = f"{root}.{family}"
            if path not in ods:
                continue
            channels = []
            for j in range(len(ods[path])):
                node = f"{path}.{j}"
                try:
                    weight = float(ods[f"{node}.weight"])
                    measured = float(ods[f"{node}.measured"])
                except Exception:  # noqa: BLE001 - a node without both is not fitted
                    continue
                if weight > 0.0 and np.isfinite(measured):
                    channels.append((j, measured))
            if not channels:
                continue
            floor = float(fraction) * float(np.median([abs(m) for _j, m in channels]))
            raised = 0
            for j, _m in channels:
                key = f"{path}.{j}.measured_error_upper"
                current = float(ods[key]) if key in ods else float("nan")
                if not np.isfinite(current) or abs(current) < floor:
                    ods[key] = floor
                    raised += 1
            changes.append({"slice": index, "family": family, "floor": floor, "raised": raised,
                            "fitted": len(channels)})
    return changes


def rampup_free_edge_scientific_config() -> EFITScientificConfig:
    """Ladder step 1: the default with both profile edge values free (PCURBD = FCURBD = 0)."""
    default = EFITScientificConfig()
    return EFITScientificConfig(
        profile=EFITProfileConfig(kppcur=default.profile.kppcur, kffcur=default.profile.kffcur,
                                  pcurbd=0, fcurbd=0),
        initialization=default.initialization,
        numerics=default.numerics,
        constraints=default.constraints,
    )


def rampup_force_free_scientific_config() -> EFITScientificConfig:
    """Ladder step 2: no p' term, a free-edge two-term FF' and a tall inboard seed.

    Only the profile basis and the seed (ellipse and ICINIT 1) differ from ``vest_standard``.
    """
    default = EFITScientificConfig()
    return EFITScientificConfig(
        profile=EFITProfileConfig(kppcur=0, kffcur=2, pcurbd=0, fcurbd=0),
        initialization=EFITInitializationConfig(
            rzero=default.initialization.rzero,
            zzero=0.0,
            minor_radius=0.18,
            elongation=2.5,
            current_threshold=default.initialization.current_threshold,
            icinit=1,
            ellipse_rzero=0.33,
        ),
        numerics=default.numerics,
        constraints=default.constraints,
    )


def rampup_kinetic_scientific_config() -> EFITScientificConfig:
    """The kinetic base for a ``rampup_force_free`` slice: that preset with p' restored (KPPCUR 2, PCURBD 0)."""
    force_free = rampup_force_free_scientific_config()
    return EFITScientificConfig(
        profile=EFITProfileConfig(kppcur=2, kffcur=force_free.profile.kffcur, pcurbd=0,
                                  fcurbd=force_free.profile.fcurbd),
        initialization=force_free.initialization,
        numerics=force_free.numerics,
        constraints=force_free.constraints,
    )


#: Every &IN1 assignment of a key at the start of a line: ``KEY =`` or ``KEY(i,j) =``.
_IN1_ASSIGNMENT = re.compile(r"(?i)^\s*([A-Z][A-Z0-9_]*(?:\(\s*\d+\s*(?:,\s*\d+\s*)?\))?)\s*=")


def _namelist_key(key: str) -> str:
    return re.sub(r"\s+", "", key).upper()


def _namelist_value(value: Any) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, (list, tuple)):
        return ", ".join(_namelist_value(v) for v in value)
    return repr(float(value)) if isinstance(value, float) else str(value)


def patch_in1(kfile_text: str, overrides: Mapping[str, Any]) -> str:
    """``kfile_text`` with each ``&IN1`` key of ``overrides`` set to its value.

    A line that assigns one of the keys is removed and the assignments are
    written right after the ``&IN1`` line, in the order given.  An override key
    that is assigned anywhere else in ``&IN1`` (not at the start of a line, as
    ``generate_kfile`` writes every key) is refused rather than left to
    Fortran's last-assignment rule, and so is a whole-array assignment
    (``CGAMA = ...``) when an element of it (``CGAMA(3,1)``) is overridden: the
    array line would be read after the elements and wipe them.  The
    continuation lines of a removed multi-line assignment go with it.
    """
    if not overrides:
        return kfile_text
    lines = kfile_text.split("\n")
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().upper().startswith("&IN1"))
    except StopIteration:
        raise ValueError("the k-file has no &IN1 namelist") from None
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].strip() == "/" or lines[i].strip().startswith("&")), len(lines))
    keys = {_namelist_key(k) for k in overrides}
    arrays = {key.split("(", 1)[0] for key in keys if "(" in key}
    body, dropping = [], False
    for line in lines[start + 1:end]:
        match = _IN1_ASSIGNMENT.match(line)
        if match:
            key = _namelist_key(match.group(1))
            if key in arrays:
                raise ValueError(f"&IN1 assigns the whole array {key} while an element of it is overridden: "
                                 f"{line.strip()!r}; refusing to patch it")
            dropping = key in keys
            if dropping:
                continue
        elif dropping and line.strip() and not line.strip().startswith("!"):
            if "=" in line:  # not a bare continuation: refuse rather than drop an assignment unseen
                raise ValueError(f"&IN1 line {line.strip()!r} follows an overridden assignment and is not "
                                 "a plain continuation; refusing to patch it")
            continue  # a continuation line of the assignment just removed
        body.append(line)
    for line in body:
        for key in keys:
            if re.search(rf"(?i)(?<![A-Z0-9_]){re.escape(key)}\s*=", re.sub(r"\s+", "", line)):
                raise ValueError(f"&IN1 assigns {key} inside a line: {line.strip()!r}; refusing to patch it")
    written = [f" {_namelist_key(k)} = {_namelist_value(v)}" for k, v in overrides.items()]
    return "\n".join(lines[: start + 1] + written + body + lines[end:])


def _taper_overrides(k: int, m: int) -> tuple[tuple[str, Any], ...]:
    """The edge-zero hollow FF' taper C (1 + h x^k)(1 - x^m) as KCGAMA rows on the free-edge power series.

    The coefficient of x^n is FF' coefficient n + 1 (FCURBD = 0).  The taper's
    nonzero powers are 0, k, m and k + m, with c_m = -c_0 and c_(k+m) = -c_k;
    every other power up to k + m is zero.  Kept for the test that rebuilds the
    verbatim tables below; the presets carry the tables as the study ran them.
    """
    rows = []
    for n in range(k + m + 1):
        if n in (0, k):
            continue
        if n == m:
            rows.append({m + 1: 1.0, 1: 1.0})
        elif n == k + m:
            rows.append({k + m + 1: 1.0, k + 1: 1.0})
        else:
            rows.append({n + 1: 1.0})
    out: list[tuple[str, Any]] = [("KPPCUR", 0), ("KFFCUR", k + m + 1), ("FCURBD", 0), ("FWTXX", 100.0),
                                  ("KCGAMA", len(rows))]
    for j, row in enumerate(rows, 1):
        for i, value in row.items():
            out.append((f"CGAMA({i},{j})", value))
        out.append((f"XGAMA({j})", 0.0))
    return tuple(out)


#: H0-wide: p' = 0, FF' = C (1 + h x)(1 - x^8); the table the 2026-12-04 study ran, verbatim.
H0_WIDE_IN1: tuple[tuple[str, Any], ...] = (
    ("KPPCUR", 0), ("KFFCUR", 10), ("FCURBD", 0), ("FWTXX", 100.0), ("KCGAMA", 8),
    ("CGAMA(3,1)", 1.0), ("XGAMA(1)", 0.0), ("CGAMA(4,2)", 1.0), ("XGAMA(2)", 0.0),
    ("CGAMA(5,3)", 1.0), ("XGAMA(3)", 0.0), ("CGAMA(6,4)", 1.0), ("XGAMA(4)", 0.0),
    ("CGAMA(7,5)", 1.0), ("XGAMA(5)", 0.0), ("CGAMA(8,6)", 1.0), ("XGAMA(6)", 0.0),
    ("CGAMA(9,7)", 1.0), ("CGAMA(1,7)", 1.0), ("XGAMA(7)", 0.0),
    ("CGAMA(10,8)", 1.0), ("CGAMA(2,8)", 1.0), ("XGAMA(8)", 0.0),
)

#: H0-thin: p' = 0, FF' = C (1 + h x^2)(1 - x^16); verbatim as run.
H0_THIN_IN1: tuple[tuple[str, Any], ...] = (
    ("KPPCUR", 0), ("KFFCUR", 19), ("FCURBD", 0), ("FWTXX", 100.0), ("KCGAMA", 17),
    ("CGAMA(2,1)", 1.0), ("XGAMA(1)", 0.0), ("CGAMA(4,2)", 1.0), ("XGAMA(2)", 0.0),
    ("CGAMA(5,3)", 1.0), ("XGAMA(3)", 0.0), ("CGAMA(6,4)", 1.0), ("XGAMA(4)", 0.0),
    ("CGAMA(7,5)", 1.0), ("XGAMA(5)", 0.0), ("CGAMA(8,6)", 1.0), ("XGAMA(6)", 0.0),
    ("CGAMA(9,7)", 1.0), ("XGAMA(7)", 0.0), ("CGAMA(10,8)", 1.0), ("XGAMA(8)", 0.0),
    ("CGAMA(11,9)", 1.0), ("XGAMA(9)", 0.0), ("CGAMA(12,10)", 1.0), ("XGAMA(10)", 0.0),
    ("CGAMA(13,11)", 1.0), ("XGAMA(11)", 0.0), ("CGAMA(14,12)", 1.0), ("XGAMA(12)", 0.0),
    ("CGAMA(15,13)", 1.0), ("XGAMA(13)", 0.0), ("CGAMA(16,14)", 1.0), ("XGAMA(14)", 0.0),
    ("CGAMA(17,15)", 1.0), ("CGAMA(1,15)", 1.0), ("XGAMA(15)", 0.0),
    ("CGAMA(18,16)", 1.0), ("XGAMA(16)", 0.0),
    ("CGAMA(19,17)", 1.0), ("CGAMA(3,17)", 1.0), ("XGAMA(17)", 0.0),
)


def _with_pressure(table: tuple[tuple[str, Any], ...], kppcur: int) -> tuple[tuple[str, Any], ...]:
    """``table`` with a p' basis of ``kppcur`` terms and its edge value held at zero (PCURBD = 1)."""
    return tuple(("KPPCUR", kppcur) if key == "KPPCUR" else (key, value) for key, value in table) + (("PCURBD", 1),)


#: H1: the H0 FF' block with p' = beta (1 - x) (KPPCUR = 1, PCURBD = 1).
H1_WIDE_IN1 = _with_pressure(H0_WIDE_IN1, 1)
H1_THIN_IN1 = _with_pressure(H0_THIN_IN1, 1)
#: H2: the H0 FF' block with the default's two-term edge-zero p' (KPPCUR = 2, PCURBD = 1).
#: A kinetic-stage basis (#2583 section 2): without the pressure rows it rarely passes.
H2_WIDE_IN1 = _with_pressure(H0_WIDE_IN1, 2)
H2_THIN_IN1 = _with_pressure(H0_THIN_IN1, 2)
#: (3,2): the default's edge-zero polynomial basis one order higher in p' and FF'.
#: A kinetic-stage basis only; the magnetic STD stays (2,1).
P3F2_IN1: tuple[tuple[str, Any], ...] = (("KPPCUR", 3), ("KFFCUR", 2), ("PCURBD", 1), ("FCURBD", 1))


PRESETS: dict[str, EFITPreset] = {
    "vest_standard": EFITPreset(
        name="vest_standard",
        description="VEST standard magnetic EFIT (default; the #891 working setting, formerly statistical_891): "
                    "statistical sigma, diamagnetic fitted, (2,1), psi-only exit",
        scientific=EFITScientificConfig(),
    ),
    "rampup_free_edge": EFITPreset(
        name="rampup_free_edge",
        description="current-ramp ladder step 1: vest_standard with free p'/FF' edge values (PCURBD=FCURBD=0)",
        scientific=rampup_free_edge_scientific_config(),
    ),
    "rampup_force_free": EFITPreset(
        name="rampup_force_free",
        description="current-ramp ladder step 2: p'=0, 2-term free-edge FF', tall inboard seed; beta_p = W = 0 by construction",
        scientific=rampup_force_free_scientific_config(),
    ),
    "rampup_h0_wide": EFITPreset(
        name="rampup_h0_wide",
        description="ramp-up ladder phase 0: p'=0, edge-zero hollow FF' C(1+h x)(1-x^8) as CGAMA rows (FWTXX=100) "
                    "over the vest_standard k-file",
        in1_overrides=H0_WIDE_IN1,
    ),
    "rampup_h0_thin": EFITPreset(
        name="rampup_h0_thin",
        description="ramp-up ladder phase 0: p'=0, edge-zero hollow FF' C(1+h x^2)(1-x^16) as CGAMA rows (FWTXX=100) "
                    "over the vest_standard k-file",
        in1_overrides=H0_THIN_IN1,
    ),
    "rampup_h1_wide": EFITPreset(
        name="rampup_h1_wide",
        description="ramp-up ladder phase 1 fallback: p'=beta(1-x) (KPPCUR=1, PCURBD=1) with the H0-wide FF' taper",
        in1_overrides=H1_WIDE_IN1,
    ),
    "rampup_h1_thin": EFITPreset(
        name="rampup_h1_thin",
        description="ramp-up ladder phase 1 fallback: p'=beta(1-x) (KPPCUR=1, PCURBD=1) with the H0-thin FF' taper",
        in1_overrides=H1_THIN_IN1,
    ),
    "kinetic_p3f2": EFITPreset(
        name="kinetic_p3f2",
        description="kinetic-stage basis (#2583): vest_standard with the edge-zero (3,2) polynomial basis "
                    "(KPPCUR=3, KFFCUR=2, PCURBD=FCURBD=1); first kinetic candidate",
        in1_overrides=P3F2_IN1,
    ),
    "rampup_h2_wide": EFITPreset(
        name="rampup_h2_wide",
        description="kinetic-stage basis (#2583): the default two-term edge-zero p' with the H0-wide FF' taper",
        in1_overrides=H2_WIDE_IN1,
    ),
    "rampup_h2_thin": EFITPreset(
        name="rampup_h2_thin",
        description="kinetic-stage basis (#2583): the default two-term edge-zero p' with the H0-thin FF' taper",
        in1_overrides=H2_THIN_IN1,
    ),
    "rampup_kinetic": EFITPreset(
        name="rampup_kinetic",
        description="kinetic base for a rampup_force_free slice: its basis and seed with p' restored (KPPCUR=2, PCURBD=0)",
        scientific=rampup_kinetic_scientific_config(),
    ),
    "routine": EFITPreset(
        name="routine",
        description="legacy routine configuration (before 2026-10-01): legacy weights, (2,2), EFIT termination",
        scientific=routine_scientific_config(),
    ),
}


#: The ramp-up ladder's phase-0 candidates (p' = 0); see the module docstring.
RAMPUP_PHASE0: tuple[str, ...] = ("rampup_h0_wide", "rampup_h0_thin")
#: Its phase-1 candidates, the preferred first: the default (the primary pass
#: itself), then the H1 fallbacks.
RAMPUP_PHASE1: tuple[str, ...] = (DEFAULT_PRESET, "rampup_h1_wide", "rampup_h1_thin")
#: The presets the k-file stage writes ladder k-files for: every candidate but
#: the default, whose k-file is the primary's.
RAMPUP_LADDER: tuple[str, ...] = tuple(name for name in RAMPUP_PHASE0 + RAMPUP_PHASE1 if name != DEFAULT_PRESET)
#: Recorded with every ladder run, so a backfill can select what an older rule built.
RAMPUP_LADDER_VERSION = "two_phase_v1"

#: The kinetic (pressure-constrained) stage's basis candidates, tried in order
#: on every slice independently of the magnetic slice's preset (#2583 section 2,
#: decided 2026-12-04): the first one that passes the acceptance is published.
KINETIC_BASIS_ORDER: tuple[str, ...] = ("kinetic_p3f2", "rampup_h2_wide", "rampup_h2_thin", DEFAULT_PRESET)
#: Tried after the order above passes nothing; a slice they build is flagged
#: ``fallback`` and left out of pressure-shape and beta_p statistics.
KINETIC_BASIS_FALLBACK: tuple[str, ...] = ("rampup_h1_wide", "rampup_h1_thin")
#: Recorded with every kinetic basis choice.
KINETIC_BASIS_VERSION = "kinetic_basis_v1"

#: The base-k-file preset a pressure-constrained (kinetic) reconstruction uses
#: for a slice whose magnetic reconstruction came from the key preset.  A
#: preset not listed is its own kinetic base.  ``rampup_force_free`` has no p'
#: for the pressure rows to act on (the kinetic path refuses it).  The H presets
#: of the two-phase ladder map to the default: their taper is a magnetic-stage
#: model, and H0 has no p'.
KINETIC_BASE_PRESET: dict[str, str] = {
    "rampup_force_free": "rampup_kinetic",
    "rampup_h0_wide": DEFAULT_PRESET,
    "rampup_h0_thin": DEFAULT_PRESET,
    "rampup_h1_wide": DEFAULT_PRESET,
    "rampup_h1_thin": DEFAULT_PRESET,
}


def kinetic_base_preset(magnetic_preset: str | None) -> str:
    """The preset a kinetic reconstruction's base k-file uses after ``magnetic_preset``."""
    name = magnetic_preset or DEFAULT_PRESET
    efit_preset(name)  # unknown names fail here, not in the kinetic run
    return KINETIC_BASE_PRESET.get(name, name)


def preset_of(scientific: EFITScientificConfig) -> EFITPreset | None:
    """The preset whose scientific configuration ``scientific`` is, if any.

    What a stage that resolved a configuration from a payload (``--config``)
    rather than from a name should record: a payload that resolves to a
    preset is that preset, and a product built from it must not be
    ``unrecorded``.  Matched on the configuration hash; a preset with
    ``&IN1`` overrides is never the match (a configuration alone does not
    carry them).
    """
    sha = scientific.sha256
    for preset in PRESETS.values():
        if not preset.in1_overrides and preset.scientific.sha256 == sha:
            return preset
    return None


def canonical_preset_name(name: str | None) -> str | None:
    """``name`` with a legacy name replaced by the current one (``None`` stays ``None``).

    Compare preset names read from products through this: a product built
    before a rename records the old name for the same configuration.
    """
    if name is None:
        return None
    return LEGACY_PRESET_NAMES.get(name, name)


def efit_preset(name: str) -> EFITPreset:
    """The preset called ``name`` (or a legacy name of it); a ``ValueError`` names the known ones."""
    try:
        return PRESETS[canonical_preset_name(name)]
    except KeyError:
        raise ValueError(f"unknown EFIT preset {name!r}; known: {sorted(PRESETS)}") from None


__all__ = [
    "DEFAULT_PRESET",
    "LEGACY_PRESET_NAMES",
    "EFITPreset",
    "FLOOR_FAMILIES",
    "PRESETS",
    "PRESET_RECORD",
    "PSI_ONLY_MAX_ITERATIONS",
    "PSI_ONLY_SAICON",
    "apply_sigma_floor",
    "canonical_preset_name",
    "efit_preset",
    "preset_of",
    "H0_THIN_IN1",
    "H0_WIDE_IN1",
    "H1_THIN_IN1",
    "H1_WIDE_IN1",
    "H2_THIN_IN1",
    "H2_WIDE_IN1",
    "KINETIC_BASE_PRESET",
    "KINETIC_BASIS_FALLBACK",
    "KINETIC_BASIS_ORDER",
    "KINETIC_BASIS_VERSION",
    "P3F2_IN1",
    "RAMPUP_LADDER",
    "RAMPUP_LADDER_VERSION",
    "RAMPUP_PHASE0",
    "RAMPUP_PHASE1",
    "patch_in1",
    "kinetic_base_preset",
    "rampup_kinetic_scientific_config",
    "rampup_force_free_scientific_config",
    "rampup_free_edge_scientific_config",
]
