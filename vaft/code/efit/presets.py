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

``routine``
    The legacy production configuration, the defaults before 2026-10-01:
    legacy weights, a (2,2) basis, EFIT's own termination, no floor.  Its
    beta_p sits near zero on the reference shots (#386); kept for the studies
    recorded with it and as an explicit opt-out.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable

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


#: The current-ramp fallback presets, in the order they are tried on the slices
#: the default leaves unreconstructed (see the module docstring).
RAMPUP_LADDER: tuple[str, ...] = ("rampup_free_edge", "rampup_force_free")

#: The base-k-file preset a pressure-constrained (kinetic) reconstruction uses
#: for a slice whose magnetic reconstruction came from the key preset.  A
#: preset not listed is its own kinetic base.  ``rampup_force_free`` has no p'
#: for the pressure rows to act on (the kinetic path refuses it).
KINETIC_BASE_PRESET: dict[str, str] = {"rampup_force_free": "rampup_kinetic"}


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
    ``unrecorded``.  Matched on the configuration hash.
    """
    sha = scientific.sha256
    for preset in PRESETS.values():
        if preset.scientific.sha256 == sha:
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
    "KINETIC_BASE_PRESET",
    "RAMPUP_LADDER",
    "kinetic_base_preset",
    "rampup_kinetic_scientific_config",
    "rampup_force_free_scientific_config",
    "rampup_free_edge_scientific_config",
]
