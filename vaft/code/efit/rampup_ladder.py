"""The ramp-up EFIT ladder: a time-monotone two-phase choice of the current model per slice.

Policy #2582/#2583 (2026-12-04; ladder version ``two_phase_v1``), replacing the
STD -> FE -> FF fallback chain of #2546.  The default configuration
(``vest_standard``, STD) forces the FF' edge value to zero with a peaked
FF' and cannot represent the tall, low-li current column of the current
rise.  The ladder offers it the edge-zero hollow-taper presets
(:data:`vaft.code.efit.presets.H0_WIDE_IN1` and siblings) and walks the shot's
slices in time order with phase = 0:

1. **Advance.**  When any phase-1 candidate (STD, H1-wide, H1-thin) passes,
   phase = 1, for good.
2. **Select.**  In phase 1, STD if it passes; otherwise the passing H1 with
   the lowest chi-square, flagged ``monotone_pressure_substitute``.  In phase 0,
   the passing H0 (p' = 0) with the lowest chi-square.
3. **Fallback.**  When nothing in the current phase passes, a previous-phase
   solution is taken only if its R_out is within 0.05 m of the last selected
   slice's (flagged ``previous_phase_fallback``); otherwise the slice is a gap
   (flagged ``review``).  A slice where no candidate passes is
   ``undetermined``.

A candidate passes :class:`LadderAcceptance`, which since 2026-12-04 includes
profile positivity: p > 0 (except for p' = 0 bases) and J_phi > 0 inside the
LCFS, both at psi_N <= 0.98, read from the solution's g-file
(:func:`gfile_profile_checks`).  STD is the primary pass itself; the other
candidates are run on ``ladder/<preset>/kfile/``, the primary k-files with the
preset's ``&IN1`` overrides, which the k-file stage writes.  The runs are
batched by preset and run only where the rule can use them: H1 where STD
fails, H0 before the first phase-1 pass and where phase 1 has nothing.

A selected candidate other than STD replaces the primary's k-, g-, a- and
m-file (the primary's are kept under ``ladder/primary/``).  A slice with no
selection is left empty: the primary's output, which failed the acceptance, is
withdrawn to ``ladder/primary/`` so the collection reports the slice failed.
The status names why: ``withdrawn_negative_beta_p`` (converged to beta_p < 0,
anywhere in the shot, seen on 49302), ``withdrawn_virial_inconsistent`` (a
current-rise slice, before the Ip peak, whose beta_p or li disagrees with the
virial value of its own g-file by more than 0.1), otherwise
``withdrawn_unaccepted``.  STD is judged with the virial check on every slice
when a virial reader is given, after the peak too; only the withdrawal reason
is limited to the rise.

What this module decides is pure and EFIT-free (acceptance, the phase rule,
the record); :func:`run_rampup_ladder` runs EFIT through a caller-supplied
function, so the decisions are testable without the binary.

Convergence is EFIT's own exit line, ``iconvr=2`` (:func:`parse_slices`),
not ``accepted``: ``chkerr`` refuses beta_p < 0, which a p' = 0 solution
reaches by rounding.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .presets import (
    DEFAULT_PRESET,
    RAMPUP_LADDER_VERSION,
    RAMPUP_PHASE0,
    RAMPUP_PHASE1,
    efit_preset,
)
from .slice_name import file_name_microseconds
from .termination import parse_slices

__all__ = [
    "LADDER_RECORD",
    "LadderAcceptance",
    "candidate_outcome",
    "converged_by_time",
    "gfile_profile_checks",
    "kfile_plasma_current",
    "mfile_fit_variables",
    "run_rampup_ladder",
    "select_two_phase",
    "negative_beta_p_slices",
    "virial_inconsistent_slices",
    "virial_mismatch",
    "gfile_virial",
    "slice_acceptance",
]

#: The record the run stage writes beside the k-file manifest; the collection
#: stage reads it into each slice's provenance.
LADDER_RECORD = "efit_rampup_ladder.json"
#: Marker under ``ladder/primary/`` naming a file the ladder installed.
INSTALLED_SUFFIX = ".installed"

#: The ladder's own working tree under the shot's EFIT directory.
LADDER_DIR = "ladder"

_PLASMA = re.compile(r"(?mi)(?<![A-Z0-9_])PLASMA\s*=\s*([-+0-9.EeDd]+)")


@dataclass(frozen=True)
class LadderAcceptance:
    """What a ladder step's solution must satisfy to be published (#2546 section 4).

    Each check reads the a-file, the m-file or EFIT's log.  A check whose
    input is missing fails: an unreadable solution is not accepted.
    """

    #: Wide on purpose: the measured Ip itself is uncertain in the ramp (2026-12-04).
    ip_ratio: tuple[float, float] = (0.5, 1.5)
    #: Between the VEST inboard and outboard limiter faces (vaft/data/efit/lim.dat, #965).
    #: This admits the outboard compact branch (rcntr 0.52-0.59 m); it is told
    #: apart by the recorded rcntr, not refused here.
    rcntr_range_m: tuple[float, float] = (0.105, 0.761)
    li_open: tuple[float, float] = (0.05, 1.5)
    #: About twice the first setting: on the 2026-12 Tier A and 49262-49304 runs,
    #: probe/loop chi2 were the only reason for 41 of 64 converged-but-refused steps.
    probe_reduced_chi2_max: float = 20.0
    loop_reduced_chi2_max: float = 10.0
    #: |measured - reconstructed| / sigma of the diamagnetic flux, when fitted.
    diamagnetic_z_max: float = 2.0
    #: A negative beta_p is not a solution (2026-12-04); the tolerance admits the
    #: rounding a p' = 0 (force-free) solution reaches.
    beta_p_min: float = -1.0e-3
    #: Virial consistency (2026-12-04): |beta_p - beta_p_virial| and |li - li_virial|,
    #: the virial values from the solution's own g-file (Shafranov integrals,
    #: :func:`gfile_virial`).  On the 2026-12 Tier A and week runs every ladder
    #: solution and every post-peak default solution that fits the probes agrees
    #: to about 0.01; 53 of 55 default solutions before the Ip peak miss by more
    #: than 0.1, li by up to 60.
    virial_beta_p_tol: float = 0.1
    virial_li_tol: float = 0.1
    #: Profile positivity (2026-12-04): p and the closed-region J_phi are judged
    #: at psi_N up to this value (:func:`gfile_profile_checks`).
    positivity_psi_n_max: float = 0.98
    #: A slice fails when min p / max |p| <= -tolerance, or min J_phi / max J_phi
    #: <= -tolerance, inside that range.  0 is strict (any p or J_phi <= 0
    #: fails); a tolerance of about 0.01 is an open decision (#2583).
    pressure_min_frac_tol: float = 0.0
    current_min_frac_tol: float = 0.0
    #: The R_out guard of the previous-phase fallback [m].
    rout_guard_m: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def kfile_plasma_current(path: str | Path) -> float | None:
    """The measured plasma current ``PLASMA`` [A] a k-file carries, or None."""
    found = _PLASMA.findall(Path(path).read_text(encoding="utf-8", errors="replace"))
    if not found:
        return None
    try:
        return float(found[-1].replace("D", "E").replace("d", "e"))
    except ValueError:
        return None


def _time_ms(path: str | Path) -> float | None:
    microseconds = file_name_microseconds(path)
    return None if microseconds is None else microseconds / 1000.0


def converged_by_time(log_text: str) -> dict[int, dict[str, Any]]:
    """EFIT's verdict per slice, keyed by the whole millisecond EFIT prints.

    A time EFIT printed twice (two slices within one millisecond) is dropped:
    it cannot be matched to a k-file, and an unmatched slice is treated as
    unconverged rather than given its neighbour's verdict.
    """
    out: dict[int, dict[str, Any]] = {}
    seen: set[int] = set()
    for record in parse_slices(log_text):
        time_ms = record.get("time_ms")
        if time_ms is None:
            continue
        key = int(round(float(time_ms)))
        if key in seen:
            out.pop(key, None)
            continue
        seen.add(key)
        out[key] = {
            "exit_path": record.get("exit_path"),
            "converged": record.get("exit_path") == "iconvr=2" and not record.get("collapsed"),
            "accepted": record.get("accepted"),
            "failures": [f.get("code") for f in record.get("failures", [])],
            "solver_errors": [e.get("routine") for e in record.get("solver_errors", [])],
        }
    return out


#: The m-file variables :func:`slice_acceptance` reads.
MFILE_FIT_VARIABLES = ("saimpi", "fwtmp2", "saisil", "fwtsi", "fwtdia", "diamag", "cdflux", "sigdia")


def mfile_fit_variables(meqdsk: Any, time_index_efit: int = 0) -> dict[str, Any]:
    """The fit variables of one m-file slice as plain arrays (``read_meqdsk`` wraps them in ``MVariable``)."""
    out = {}
    for name in MFILE_FIT_VARIABLES:
        value = meqdsk._at(name, time_index_efit)
        if value is not None:
            out[name] = value
    return out


def _reduced_chi2(variables: Mapping[str, Any], chi: str, weight: str) -> float | None:
    if chi not in variables or weight not in variables:
        return None
    c = np.asarray(variables[chi], dtype=float).reshape(-1)
    w = np.asarray(variables[weight], dtype=float).reshape(-1)
    n = min(c.size, w.size)
    fitted = (w[:n] > 0) & np.isfinite(c[:n])
    if not fitted.any():
        return None
    return float(np.sum(c[:n][fitted]) / np.count_nonzero(fitted))


def _first(variables: Mapping[str, Any], name: str) -> float | None:
    if name not in variables:
        return None
    values = np.asarray(variables[name], dtype=float).reshape(-1)
    return float(values[0]) if values.size and np.isfinite(values[0]) else None


def slice_acceptance(
    *,
    verdict: Mapping[str, Any] | None,
    afile_scalars: Mapping[str, Any] | None,
    mfile_variables: Mapping[str, Any] | None,
    criteria: LadderAcceptance = LadderAcceptance(),
    virial: Mapping[str, Any] | None = None,
    profile: Mapping[str, Any] | None = None,
    pressure_free: bool = False,
    pressure_floor_pa: float | None = None,
) -> dict[str, Any]:
    """Judge one ladder solution; returns ``accepted``, ``reasons`` and the metrics read.

    ``virial`` is the solution's g-file virial (``beta_p``, ``li``); when given,
    a solution that disagrees with it beyond the tolerances is refused.  An
    unavailable virial refuses nothing.

    ``profile`` is :func:`gfile_profile_checks` of the solution's g-file; when
    given, the positivity checks apply: p (skipped when ``pressure_free``,
    a p' = 0 basis) and J_phi inside the LCFS.  A profile that cannot say
    (no closed-region grid point) fails.  ``pressure_floor_pa`` replaces the
    pressure tolerance by an absolute floor: the kinetic stage admits a fitted
    pressure down to -SIGPRE of the edge anchor [Pa] (with KPRFIT the boundary
    pressure is fitted and lands a few Pa below zero).  Positivity reasons
    start with ``positivity:``.
    """
    reasons: list[str] = []
    metrics: dict[str, Any] = {}
    if not (verdict or {}).get("converged"):
        reasons.append(f"not converged ({(verdict or {}).get('exit_path')})")
    scalars = afile_scalars or {}

    def scalar(name: str) -> float | None:
        try:
            value = float(scalars[name])
        except (KeyError, TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    ipmhd, ipmeas = scalar("ipmhd"), scalar("ipmeas")
    ratio = ipmhd / ipmeas if ipmhd is not None and ipmeas not in (None, 0.0) else None
    metrics["ip_ratio"] = ratio
    if ratio is None or not criteria.ip_ratio[0] <= ratio <= criteria.ip_ratio[1]:
        reasons.append(f"Ip_EFIT/Ip_meas {ratio} outside {criteria.ip_ratio}")
    rcntr = scalar("rcntr")
    # The a-file stores rcntr in cm.
    rcntr_m = None if rcntr is None else (rcntr / 100.0 if rcntr > 5.0 else rcntr)
    metrics["rcntr_m"] = rcntr_m
    low, high = criteria.rcntr_range_m
    if rcntr_m is None or not low <= rcntr_m <= high:
        reasons.append(f"rcntr {rcntr_m} m outside the limiters {criteria.rcntr_range_m} m")
    li = scalar("li")
    metrics["li"] = li
    if li is None or not criteria.li_open[0] < li < criteria.li_open[1]:
        reasons.append(f"li {li} outside {criteria.li_open}")
    beta_p = scalar("betap")
    metrics["beta_p"] = beta_p
    if beta_p is not None and beta_p < criteria.beta_p_min:
        reasons.append(f"beta_p {beta_p} below {criteria.beta_p_min}")
    if virial:
        mismatch = virial_mismatch(scalars, virial, criteria)
        metrics.update({k: v for k, v in mismatch.items() if k != "reasons"})
        reasons.extend(mismatch["reasons"])

    variables = mfile_variables or {}
    probe = _reduced_chi2(variables, "saimpi", "fwtmp2")
    loop = _reduced_chi2(variables, "saisil", "fwtsi")
    metrics["probe_reduced_chi2"], metrics["loop_reduced_chi2"] = probe, loop
    if probe is None or probe > criteria.probe_reduced_chi2_max:
        reasons.append(f"probe chi2/N {probe} above {criteria.probe_reduced_chi2_max}")
    if loop is None or loop > criteria.loop_reduced_chi2_max:
        reasons.append(f"loop chi2/N {loop} above {criteria.loop_reduced_chi2_max}")
    weight = _first(variables, "fwtdia")
    if weight is not None and weight > 0:
        measured, fitted, sigma = (_first(variables, n) for n in ("diamag", "cdflux", "sigdia"))
        z = (measured - fitted) / sigma if None not in (measured, fitted, sigma) and sigma else None
        metrics["diamagnetic_z"] = z
        if z is None or abs(z) > criteria.diamagnetic_z_max:
            reasons.append(f"diamagnetic |z| {z} above {criteria.diamagnetic_z_max}")
    if profile is not None:
        reasons.extend(_positivity_reasons(profile, criteria, pressure_free, metrics, pressure_floor_pa))
    return {"accepted": not reasons, "reasons": reasons, "metrics": metrics}


def _positivity_reasons(profile: Mapping[str, Any], criteria: LadderAcceptance, pressure_free: bool,
                        metrics: dict[str, Any], pressure_floor_pa: float | None = None) -> list[str]:
    reasons = []
    for key in ("p_min_frac", "J_min_frac", "rout_m", "p_max_pa"):
        if key in profile:
            metrics[key] = profile[key]
    if profile.get("error"):
        return [f"positivity: profile unreadable ({profile['error']})"]
    if not pressure_free:
        p_min = profile.get("p_min_frac")
        if pressure_floor_pa is not None:
            p_max = profile.get("p_max_pa")
            p_min_pa = None if p_min is None or p_max is None else float(p_min) * float(p_max)
            metrics["p_min_pa"] = p_min_pa
            if p_min_pa is None or not np.isfinite(p_min_pa) or p_min_pa < -abs(float(pressure_floor_pa)):
                reasons.append(f"positivity: p min {p_min_pa} Pa below -{abs(float(pressure_floor_pa)):g} Pa "
                               f"at psi_N <= {criteria.positivity_psi_n_max}")
        else:
            floor = -criteria.pressure_min_frac_tol
            if p_min is None or not np.isfinite(p_min) or p_min <= floor:
                reasons.append(f"positivity: p min/max {p_min} <= {floor:g} at psi_N <= "
                               f"{criteria.positivity_psi_n_max}")
    j_min = profile.get("J_min_frac")
    floor = -criteria.current_min_frac_tol
    if j_min is None or not np.isfinite(j_min) or j_min <= floor:
        reasons.append(f"positivity: J_phi min/max {j_min} <= {floor:g} inside the LCFS at psi_N <= "
                       f"{criteria.positivity_psi_n_max}")
    return reasons


def candidate_outcome(verdict: Mapping[str, Any] | None, judged: Mapping[str, Any]) -> str:
    """``accepted``, ``positivity_failure`` (fails only the positivity), ``rejected`` or ``not_converged``."""
    if judged.get("accepted"):
        return "accepted"
    if not (verdict or {}).get("converged"):
        return "not_converged"
    reasons = judged.get("reasons") or []
    return "positivity_failure" if reasons and all(r.startswith("positivity:") for r in reasons) else "rejected"


_MU0 = 4.0e-7 * np.pi


def gfile_profile_checks(path: str | Path, psi_n_max: float = LadderAcceptance.positivity_psi_n_max) -> dict[str, Any]:
    """Profile positivity and R_out of one g-file's equilibrium.

    ``p_min_frac`` is min p / max |p| over the ``PRES`` grid at psi_N <=
    ``psi_n_max`` (None when p is zero everywhere).  ``J_min_frac`` is min J_phi /
    max J_phi over the (R, Z) grid points inside the LCFS polygon (``RBBBS``,
    ``ZBBBS``) at psi_N <= ``psi_n_max``, with J_phi = R p'(psi) + FF'(psi) /
    (mu0 R) from the g-file profiles and its sign set by the closed-region
    total (None without a closed-region point).  EFIT confines the current to
    the closed region (ICUTFP = 0), where this is its own J_phi.  ``rout_m``
    is max R of the LCFS.
    """
    from matplotlib.path import Path as PolygonPath

    from vaft.data.eqdsk import read_geqdsk

    g = read_geqdsk(path)
    nw, nh = int(g["NW"]), int(g["NH"])
    r = np.linspace(g["RLEFT"], g["RLEFT"] + g["RDIM"], nw)
    z = np.linspace(g["ZMID"] - g["ZDIM"] / 2, g["ZMID"] + g["ZDIM"] / 2, nh)
    psi = np.asarray(g["PSIRZ"], dtype=float).T  # rows z, columns R
    x = (psi - g["SIMAG"]) / (g["SIBRY"] - g["SIMAG"])
    grid = np.linspace(0.0, 1.0, nw)
    pressure = np.asarray(g["PRES"], dtype=float)
    p_max = float(np.max(np.abs(pressure))) if pressure.size else 0.0
    p_min_frac = float(pressure[grid <= psi_n_max].min() / p_max) if p_max > 0 else None
    rr, zz = np.meshgrid(r, z)
    boundary = np.c_[np.asarray(g["RBBBS"], dtype=float), np.asarray(g["ZBBBS"], dtype=float)]
    closed = PolygonPath(boundary).contains_points(np.c_[rr.ravel(), zz.ravel()]).reshape(rr.shape)
    xc = np.clip(x, 0.0, 1.0)
    current = rr * np.interp(xc, grid, np.asarray(g["PPRIME"], dtype=float)) + np.interp(
        xc, grid, np.asarray(g["FFPRIM"], dtype=float)) / (_MU0 * rr)
    inside = closed & (x <= psi_n_max)
    j_min_frac = None
    if inside.any():
        sign = np.sign(current[closed].sum()) or 1.0
        current = sign * current
        j_max = float(current[closed].max())
        j_min_frac = float(current[inside].min() / j_max) if j_max > 0 else -1.0
    return {
        "p_min_frac": p_min_frac,
        "p_max_pa": p_max,
        "J_min_frac": j_min_frac,
        "rout_m": float(boundary[:, 0].max()) if boundary.size else None,
    }


def _outputs_by_time(paths: Iterable[str | Path]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for path in paths:
        time_ms = _time_ms(path)
        if time_ms is not None:
            out[int(round(time_ms))] = Path(path)
    return out


def virial_mismatch(
    afile_scalars: Mapping[str, Any],
    virial: Mapping[str, Any],
    criteria: LadderAcceptance = LadderAcceptance(),
) -> dict[str, Any]:
    """|beta_p - beta_p_virial| and |li - li_virial| and the reasons they exceed the tolerances."""
    out: dict[str, Any] = {"reasons": []}
    for name, key, tol in (("beta_p", "betap", criteria.virial_beta_p_tol), ("li", "li", criteria.virial_li_tol)):
        try:
            efit, vir = float(afile_scalars[key]), float(virial[name])
        except (KeyError, TypeError, ValueError):
            continue
        if not (np.isfinite(efit) and np.isfinite(vir)):
            continue
        delta = abs(efit - vir)
        out[f"virial_{name}"], out[f"virial_{name}_delta"] = vir, delta
        if delta > tol:
            out["reasons"].append(f"{name} {efit:.4g} vs virial {vir:.4g}: |delta| {delta:.3g} above {tol}")
    return out


def gfile_virial(path: str | Path) -> dict[str, float]:
    """The virial beta_p and li of one g-file's equilibrium (Shafranov integrals, no measurement).

    The same quantity the review report and equilibrium monitoring compare
    against (:func:`vaft.omas.process_wrapper.compute_virial_equilibrium_quantities_ods`);
    on the 2026-12 runs it reproduces their values to the printed digit.
    """
    from omas import ODS

    from vaft.data.eqdsk import read_geqdsk, to_omas
    from vaft.omas.process_wrapper import compute_virial_equilibrium_quantities_ods

    ods = to_omas(read_geqdsk(path), ods=ODS(consistency_check=False))
    result = compute_virial_equilibrium_quantities_ods(ods)[0]
    return {"beta_p": float(result["beta_p"]), "li": float(result["li"])}


def virial_inconsistent_slices(
    efit_dir: str | Path,
    primary_kfiles: Sequence[str | Path],
    verdicts: Mapping[int, Mapping[str, Any]],
    read_afile: Callable[[Path], Mapping[str, Any]],
    read_virial: Callable[[Path], Mapping[str, Any]],
    criteria: LadderAcceptance = LadderAcceptance(),
) -> dict[int, list[str]]:
    """Converged primary slices of the current rise (before the Ip peak) whose solution fails the virial check.

    Keyed by whole millisecond, with the reasons.  Only the rise is checked
    (2026-12-04): there the default converges to unphysical solutions; after
    the peak an inconsistency has other causes and is left to the monitoring.
    A slice whose a-file, g-file or virial cannot be read is not flagged.
    """
    rows = [(Path(p), _time_ms(p), kfile_plasma_current(p)) for p in primary_kfiles]
    rows = [(p, t, abs(ip)) for p, t, ip in rows if t is not None and ip is not None]
    if not rows:
        return {}
    peak_time = max(rows, key=lambda row: row[2])[1]
    found: dict[int, list[str]] = {}
    for path, time_ms, _ip in rows:
        key = int(round(time_ms))
        if time_ms >= peak_time or not (verdicts.get(key) or {}).get("converged"):
            continue
        afile = _case_file(efit_dir, "a", path)
        gfile = _case_file(efit_dir, "g", path)
        if afile is None or gfile is None:
            continue
        try:
            mismatch = virial_mismatch(read_afile(afile), read_virial(gfile), criteria)
        except Exception:  # noqa: BLE001 - an unreadable slice is not judged here
            continue
        if mismatch["reasons"]:
            found[key] = mismatch["reasons"]
    return found


def _case_file(efit_dir: str | Path, kind: str, kfile: str | Path) -> Path | None:
    name = f"{kind}{Path(kfile).name[1:]}"
    directory = Path(efit_dir) / f"{kind}file"
    return next((c for c in (directory / name, directory / (name + ".nc")) if c.is_file()), None)


def negative_beta_p_slices(
    efit_dir: str | Path,
    primary_kfiles: Sequence[str | Path],
    verdicts: Mapping[int, Mapping[str, Any]],
    read_afile: Callable[[Path], Mapping[str, Any]],
    *,
    beta_p_min: float = LadderAcceptance.beta_p_min,
) -> set[int]:
    """Whole-ms times of converged primary slices whose a-file has beta_p below ``beta_p_min``.

    The threshold is the one a ladder step is accepted at, so a force-free
    rounding the ladder would accept is not sent to it.
    """
    found: set[int] = set()
    afile_dir = Path(efit_dir) / "afile"
    for path in primary_kfiles:
        time_ms = _time_ms(path)
        if time_ms is None:
            continue
        key = int(round(time_ms))
        if not (verdicts.get(key) or {}).get("converged"):
            continue
        name = f"a{Path(path).name[1:]}"
        candidates = [afile_dir / name, afile_dir / (name + ".nc")]
        afile = next((c for c in candidates if c.is_file()), None)
        if afile is None:
            continue
        try:
            beta_p = float(read_afile(afile).get("betap"))
        except (TypeError, ValueError, OSError, KeyError, AttributeError):
            continue
        if np.isfinite(beta_p) and beta_p < beta_p_min:
            found.add(key)
    return found


#: run(kfiles, workdir) -> (log text, a-files, m-files, g-files)
RunStep = Callable[[Sequence[Path], Path], tuple[str, Sequence[Path], Sequence[Path], Sequence[Path]]]

#: Flags :func:`select_two_phase` sets.
SUBSTITUTE_FLAG = "monotone_pressure_substitute"
FALLBACK_FLAG = "previous_phase_fallback"
REVIEW_FLAG = "review"


def select_two_phase(
    slices: Sequence[Mapping[str, Any]],
    *,
    phase0: Sequence[str] = RAMPUP_PHASE0,
    phase1: Sequence[str] = RAMPUP_PHASE1,
    preferred: str = DEFAULT_PRESET,
    rout_guard_m: float = LadderAcceptance.rout_guard_m,
) -> list[dict[str, Any]]:
    """The time-monotone two-phase choice over ``slices`` (in time order).

    Each slice is ``{"candidates": {preset: {"accepted", "chisq", "rout_m"}}}``;
    a preset not listed was not run.  Returns, per slice, ``phase`` (the phase
    after this slice), ``preset`` (the selection or None), ``status``
    (``selected``, ``gap`` or ``undetermined``) and ``flags``.  See the module
    docstring for the rule; it is the study's ``phase_rule(fallback=True)``
    with STD preferred.
    """
    phase_of = {name: 0 for name in phase0} | {name: 1 for name in phase1}
    phase, last_rout = 0, None
    out = []
    for row in slices:
        passing = {name: c for name, c in (row.get("candidates") or {}).items()
                   if name in phase_of and c and c.get("accepted")}
        if not passing:
            out.append({"phase": phase, "preset": None, "status": "undetermined", "flags": []})
            continue
        if phase == 0 and any(phase_of[name] == 1 for name in passing):
            phase = 1
        current = {name: c for name, c in passing.items() if phase_of[name] == phase}
        flags: list[str] = []
        if not current and phase > 0 and last_rout is not None:
            current = {name: c for name, c in passing.items() if phase_of[name] == phase - 1
                       and c.get("rout_m") is not None and abs(float(c["rout_m"]) - last_rout) <= rout_guard_m}
            if current:
                flags.append(FALLBACK_FLAG)
        if not current:
            out.append({"phase": phase, "preset": None, "status": "gap", "flags": [REVIEW_FLAG]})
            continue
        if preferred in current:
            choice = preferred
        else:
            choice = min(current, key=lambda name: (_chisq(current[name]), name))
            if phase == 1 and phase_of[choice] == 1:
                flags.append(SUBSTITUTE_FLAG)
        rout = current[choice].get("rout_m")
        last_rout = None if rout is None else float(rout)
        out.append({"phase": phase, "preset": choice, "status": "selected", "flags": flags})
    return out


def _chisq(candidate: Mapping[str, Any]) -> float:
    try:
        value = float(candidate.get("chisq"))
    except (TypeError, ValueError):
        return float("inf")
    return value if np.isfinite(value) else float("inf")


def _key(path: str | Path) -> int:
    return int(round(_time_ms(path)))


def run_rampup_ladder(
    *,
    efit_dir: str | Path,
    primary_kfiles: Sequence[str | Path],
    primary_log: str,
    run_step: RunStep,
    read_afile: Callable[[Path], Mapping[str, Any]],
    read_mfile: Callable[[Path], Mapping[str, Any]],
    criteria: LadderAcceptance = LadderAcceptance(),
    read_virial: Callable[[Path], Mapping[str, Any]] | None = None,
    read_profile: Callable[[Path], Mapping[str, Any]] | None = None,
    phase0: Sequence[str] = RAMPUP_PHASE0,
    phase1: Sequence[str] = RAMPUP_PHASE1,
) -> dict[str, Any]:
    """Walk the shot with the two-phase rule and install what it selects.

    Every slice of the shot is judged; the primary pass is the STD candidate.
    The other candidates' k-files were written by the k-file stage under
    ``<efit_dir>/ladder/<preset>/kfile/`` with the primary k-files' names.  A
    selected candidate's k-, g-, a- and m-files replace the primary's in
    ``<efit_dir>/{k,g,a,m}file/``; the primary's are kept under
    ``<efit_dir>/ladder/primary/``.  ``read_profile`` (normally
    :func:`gfile_profile_checks`) supplies the positivity and R_out; without it
    neither is judged and no fallback can pass the R_out guard.

    Returns the record (also written by the caller): per slice, every candidate
    judged, the phase, the selection and its flags.
    """
    efit_dir = Path(efit_dir)
    if DEFAULT_PRESET not in phase1:
        raise ValueError(f"phase 1 must hold the primary preset {DEFAULT_PRESET!r}")
    candidates = [name for name in (*phase0, *phase1) if name != DEFAULT_PRESET]
    record: dict[str, Any] = {
        "schema_version": 2,
        "policy": "#2582/#2583",
        "ladder_version": RAMPUP_LADDER_VERSION,
        "primary_preset": DEFAULT_PRESET,
        "phases": [list(phase0), list(phase1)],
        "ladder": candidates,
        "acceptance": criteria.to_dict(),
        "positivity_check": read_profile is not None,
        "virial_check": read_virial is not None,
        "eligible": 0,
        "reconstructed": 0,
        "slices": {},
    }
    grid = whole_millisecond_grid_problem(primary_kfiles)
    if grid is not None:
        # Slices are matched to EFIT's log, a-, m- and g-files by whole millisecond.
        record["skipped"] = grid
        return record
    verdicts = converged_by_time(primary_log)
    # Which unaccepted primaries are withdrawn when nothing replaces them.
    negative = negative_beta_p_slices(efit_dir, primary_kfiles, verdicts, read_afile,
                                      beta_p_min=criteria.beta_p_min)
    inconsistent = (virial_inconsistent_slices(efit_dir, primary_kfiles, verdicts, read_afile,
                                               read_virial, criteria)
                    if read_virial is not None else {})
    failed = {key: "negative_beta_p" for key in negative}
    for key in inconsistent:
        failed.setdefault(key, "virial_inconsistent")
    record["negative_beta_p"] = sorted(negative)
    record["virial_inconsistent"] = sorted(inconsistent)

    kfiles = sorted((Path(p) for p in primary_kfiles), key=_time_ms)
    record["eligible"] = len(kfiles)
    judged: dict[int, dict[str, dict[str, Any]]] = {_key(p): {} for p in kfiles}
    outputs: dict[tuple[int, str], tuple[Path | None, Path | None, Path | None]] = {}

    def judge(preset: str, key: int, verdict, afile, mfile, gfile, problems=()) -> None:
        unreadable = list(problems)
        afile_scalars = mfile_variables = virial = None
        profile: Mapping[str, Any] | None = None
        try:
            afile_scalars = read_afile(afile) if afile else None
        except Exception as error:  # noqa: BLE001 - an unreadable output rejects the slice
            unreadable.append(f"a-file unreadable: {error!r}")
        try:
            mfile_variables = read_mfile(mfile) if mfile else None
        except Exception as error:  # noqa: BLE001
            unreadable.append(f"m-file unreadable: {error!r}")
        if read_virial is not None and gfile is not None:
            try:
                virial = read_virial(gfile)
            except Exception:  # noqa: BLE001 - an unavailable virial refuses nothing
                virial = None
        if read_profile is not None and gfile is not None:
            try:
                profile = read_profile(gfile)
            except Exception as error:  # noqa: BLE001 - an unreadable profile fails positivity
                profile = {"error": repr(error)}
        result = slice_acceptance(verdict=verdict, afile_scalars=afile_scalars, mfile_variables=mfile_variables,
                                  criteria=criteria, virial=virial, profile=profile,
                                  pressure_free=efit_preset(preset).pressure_free)
        if unreadable:
            result["accepted"] = False
            result["reasons"].extend(unreadable)
        if gfile is None:
            result["accepted"] = False
            result["reasons"].append("no g-file")
        chisq = None
        try:
            chisq = float((afile_scalars or {})["chisq"])
        except (KeyError, TypeError, ValueError):
            pass
        result["metrics"]["chisq"] = chisq
        judged[key][preset] = {
            "preset": preset,
            "exit_path": (verdict or {}).get("exit_path"),
            "outcome": candidate_outcome(verdict, result),
            "chisq": chisq,
            "rout_m": result["metrics"].get("rout_m"),
            **result,
        }
        outputs[(key, preset)] = (gfile, afile, mfile)

    # STD: the primary pass's own outputs.
    for path in kfiles:
        key = _key(path)
        judge(DEFAULT_PRESET, key, verdicts.get(key), _case_file(efit_dir, "a", path),
              _case_file(efit_dir, "m", path), _case_file(efit_dir, "g", path))

    def run(preset: str, keys: Iterable[int]) -> None:
        wanted = [p for p in kfiles if _key(p) in set(keys) and preset not in judged[_key(p)]]
        if not wanted:
            return
        step_dir = efit_dir / LADDER_DIR / preset
        step_kfiles = []
        for primary in wanted:
            candidate = step_dir / "kfile" / primary.name
            if candidate.is_file():
                step_kfiles.append(candidate)
            else:
                judge(preset, _key(primary), None, None, None, None, [f"no ladder k-file {candidate}"])
        if not step_kfiles:
            return
        try:
            log, afiles, mfiles, gfiles = run_step(step_kfiles, step_dir)
        except Exception as error:  # noqa: BLE001 - a failed step rejects its slices, never the stage
            for kfile in step_kfiles:
                judge(preset, _key(kfile), None, None, None, None, [f"step failed: {error!r}"])
            return
        step_verdicts = converged_by_time(log)
        a_by, m_by, g_by = _outputs_by_time(afiles), _outputs_by_time(mfiles), _outputs_by_time(gfiles)
        for kfile in step_kfiles:
            key = _key(kfile)
            judge(preset, key, step_verdicts.get(key), a_by.get(key), m_by.get(key), g_by.get(key))

    def accepted(key: int, names: Iterable[str]) -> bool:
        return any((judged[key].get(name) or {}).get("accepted") for name in names)

    keys = [_key(p) for p in kfiles]
    others1 = [name for name in phase1 if name != DEFAULT_PRESET]
    # H1 where STD fails: it can advance the phase there, or substitute for STD.
    for name in others1:
        run(name, [k for k in keys if not accepted(k, [DEFAULT_PRESET])])
    # H0 before the first phase-1 pass, and where phase 1 has nothing (the fallback).
    first1 = next((k for k in keys if accepted(k, phase1)), None)
    need0 = [k for k in keys if (first1 is None or k < first1) or not accepted(k, phase1)]
    for name in phase0:
        run(name, need0)

    order = [*phase0, *phase1]
    selection = select_two_phase(
        [{"candidates": judged[k]} for k in keys], phase0=phase0, phase1=phase1,
        rout_guard_m=criteria.rout_guard_m)
    for path, chosen in zip(kfiles, selection):
        key = _key(path)
        entry = {
            "time_ms": _time_ms(path),
            "primary": dict(verdicts.get(key, {"exit_path": None, "converged": False}),
                            **({failed[key]: True} if key in failed else {}),
                            **({"virial_reasons": inconsistent[key]} if key in inconsistent else {})),
            "phase": chosen["phase"],
            "selected": chosen["preset"],
            "flags": chosen["flags"],
            "steps": [judged[key][name] for name in order if name in judged[key]],
            "preset": None,
            "status": chosen["status"],
            # The phase rule's verdict (selected / gap / undetermined), kept
            # when the status below records what was done to the primary.
            "selection": chosen["status"],
        }
        record["slices"][path.name] = entry
        if chosen["preset"] is None:
            # Nothing was selected, so the slice is left empty (#2583 section 1.3):
            # the primary failed the acceptance (it is a phase-1 candidate judged
            # on every slice), and leaving its output in place would publish what
            # the acceptance refused.  Withdrawn, so the collection reports the
            # slice failed; restore_primary puts it back on a re-run.
            if _withdraw(efit_dir, path) or key in failed:
                entry["status"] = f"withdrawn_{failed.get(key, 'unaccepted')}"
            continue
        if chosen["preset"] == DEFAULT_PRESET:
            entry["status"] = "primary"
            continue
        gfile, afile, mfile = outputs[(key, chosen["preset"])]
        _install(efit_dir, efit_dir / LADDER_DIR / chosen["preset"] / "kfile" / path.name, gfile, afile, mfile)
        entry["preset"], entry["status"] = chosen["preset"], "reconstructed"
    statuses = [e["status"] for e in record["slices"].values()]
    record["withdrawn"] = sorted(n for n, e in record["slices"].items() if e["status"].startswith("withdrawn_"))
    record["reconstructed"] = statuses.count("reconstructed")
    record["selected"] = sum(1 for e in record["slices"].values() if e["selected"])
    record["gaps"] = sorted(n for n, e in record["slices"].items() if REVIEW_FLAG in e["flags"])
    # How many slices each candidate was judged on (STD: the primary pass, every slice).
    record["runs"] = {name: sum(1 for k in keys if name in judged[k]) for name in order}
    return record


def whole_millisecond_grid_problem(kfiles: Iterable[str | Path]) -> str | None:
    """Why these slices cannot be keyed by whole millisecond, or None when they can.

    EFIT's log names a slice by its whole millisecond; the ladder matches every
    output by that key, so a sub-millisecond or colliding grid would pair a
    slice with its neighbour's verdict and files.
    """
    seen: set[int] = set()
    for path in kfiles:
        microseconds = file_name_microseconds(path)
        if microseconds is None:
            return f"no slice time in {Path(path).name}"
        if microseconds % 1000:
            return f"slice {Path(path).name} is not on a whole-millisecond grid"
        if microseconds // 1000 in seen:
            return f"two slices share {microseconds // 1000} ms"
        seen.add(microseconds // 1000)
    return None


def restore_primary(efit_dir: str | Path) -> int:
    """Undo an earlier run's installs: remove them and move the primary's files back from ``ladder/primary/``.

    The run stage calls this before the primary pass, so a re-run of that stage
    alone runs the default preset on the default k-files, never on a ladder
    solution installed by the previous run.  Returns the number of files
    removed or moved back.
    """
    efit_dir = Path(efit_dir)
    keep = efit_dir / LADDER_DIR / "primary"
    count = 0
    if keep.is_dir():
        markers = sorted(keep.glob(f"?file/*{INSTALLED_SUFFIX}"))
        for marker in markers:  # the installs first: a primary file may share the name
            installed = efit_dir / marker.parent.name / marker.stem
            if installed.exists():
                installed.unlink()
                count += 1
        for source in sorted(keep.glob("?file/*")):
            if source.suffix == INSTALLED_SUFFIX:
                continue
            target = efit_dir / source.parent.name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
            count += 1
        shutil.rmtree(keep)
    return count


def _install(efit_dir: Path, kfile: Path, gfile: Path | None, afile: Path | None, mfile: Path | None) -> None:
    """Put a ladder step's files where the collection reads them, keeping the primary's aside.

    An installed file keeps its source's name (the m-file may end in ``.nc``);
    the primary's file of the same case, under either name, is moved aside so
    the collection never sees two files for one case.  Every install is
    recorded by a marker so :func:`restore_primary` can remove it.
    """
    keep = efit_dir / LADDER_DIR / "primary"
    for kind, source in (("k", kfile), ("g", gfile), ("a", afile), ("m", mfile)):
        if source is None or not Path(source).is_file():
            continue
        directory = efit_dir / f"{kind}file"
        directory.mkdir(parents=True, exist_ok=True)
        (keep / f"{kind}file").mkdir(parents=True, exist_ok=True)
        base = f"{kind}{kfile.name[1:]}"
        for name in (base, base + ".nc"):
            primary = directory / name
            installed_here = (keep / f"{kind}file" / (name + INSTALLED_SUFFIX)).exists()
            kept = keep / f"{kind}file" / name
            if primary.exists() and not installed_here:
                if kept.exists():  # never let a second install overwrite the primary's copy
                    primary.unlink()
                else:
                    primary.replace(kept)
            elif primary.exists():
                primary.unlink()  # an earlier install of this case
        target = directory / Path(source).name
        shutil.copy2(source, target)
        (keep / f"{kind}file" / (target.name + INSTALLED_SUFFIX)).touch()


def _withdraw(efit_dir: Path, kfile: Path) -> bool:
    """Move the primary's g-, a- and m-file of this case aside to ``ladder/primary/``; True if any moved."""
    keep = efit_dir / LADDER_DIR / "primary"
    moved = False
    for kind in ("g", "a", "m"):
        base = f"{kind}{kfile.name[1:]}"
        for name in (base, base + ".nc"):
            primary = efit_dir / f"{kind}file" / name
            if primary.exists():
                (keep / f"{kind}file").mkdir(parents=True, exist_ok=True)
                primary.replace(keep / f"{kind}file" / name)
                moved = True
    return moved


def write_ladder_record(record: Mapping[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
