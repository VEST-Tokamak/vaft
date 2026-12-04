"""The current-ramp preset ladder: re-reconstruct the rise slices the default loses.

Policy #2546.  The default configuration (``vest_standard``) forces the FF'
edge value to zero and cannot represent the tall, low-li inboard current
column of the current rise, so it fails there.  For each slice the primary
pass did not converge, in the rise or the post-peak transition (until the
default first converges after the Ip peak; see :func:`ladder_eligible`), the ladder
tries ``RAMPUP_LADDER`` in order:

1. ``rampup_free_edge`` -- the default with free p'/FF' edge values;
2. ``rampup_force_free`` -- p' = 0, a free-edge two-term FF', an inboard seed;
   tried when step 1 does not converge or does not pass the acceptance.  Since
   2026-12-04 the acceptance admits any centre between the limiter faces, so an
   outboard-branch step-1 solution is kept (its rcntr is recorded).

A step's solution is accepted only if it passes :class:`LadderAcceptance`.
The first accepted step wins.  A slice no step reconstructs is recorded
``undetermined`` (not GS-representable with these models), not as a solver
error.

A primary slice that converged to beta_p < 0 is a failure too (2026-12-04,
seen on 49302): it is eligible wherever it lies in the shot, and if no step
replaces it, its g-, a- and m-file are withdrawn to ``ladder/primary/`` so the
collection reports the slice failed (``withdrawn_negative_beta_p``).  So is a
slice of the current rise (before the Ip peak) the default converged on whose
beta_p or li disagrees with the virial value of its own g-file by more than
0.1 (``withdrawn_virial_inconsistent``); ladder solutions are held to the same
virial check.

What this module decides is pure and EFIT-free (eligibility, acceptance, the
record); :func:`run_rampup_ladder` runs EFIT through a caller-supplied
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

from .presets import DEFAULT_PRESET, RAMPUP_LADDER
from .slice_name import file_name_microseconds
from .termination import parse_slices

__all__ = [
    "LADDER_RECORD",
    "LadderAcceptance",
    "converged_by_time",
    "kfile_plasma_current",
    "mfile_fit_variables",
    "ladder_eligible",
    "run_rampup_ladder",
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


def ladder_eligible(
    kfiles: Sequence[str | Path],
    verdicts: Mapping[int, Mapping[str, Any]],
    *,
    after_peak_ms: float = 4.0,
) -> list[Path]:
    """The primary k-files the ladder re-runs: the unconverged slices of the rise and the post-peak transition.

    That is every unconverged slice before the first slice the primary pass
    converges at or after the Ip peak (the largest |PLASMA| over the shot's
    k-files); with no such slice, up to the peak + ``after_peak_ms``.  The
    transition is shot-dependent: on 42962 the peak is at 325 ms and the
    default converges from 332 ms, and the force-free model reconstructs 330
    and 331.  Failures after the default has converged once past the peak are
    ramp-down failures and are not eligible; they have other causes.  A slice
    with no EFIT verdict (no matching log record) counts as unconverged.
    """
    rows = []
    for path in kfiles:
        time_ms = _time_ms(path)
        ip = kfile_plasma_current(path)
        if time_ms is None or ip is None:
            continue
        converged = bool(verdicts.get(int(round(time_ms)), {}).get("converged"))
        rows.append((Path(path), time_ms, abs(ip), converged))
    if not rows:
        return []
    peak_time = max(rows, key=lambda row: row[2])[1]
    after = [time_ms for _p, time_ms, _ip, converged in rows if converged and time_ms >= peak_time]
    if after:
        eligible = [p for p, time_ms, _ip, converged in rows if not converged and time_ms < min(after)]
    else:
        eligible = [p for p, time_ms, _ip, converged in rows if not converged and time_ms <= peak_time + after_peak_ms]
    return sorted(eligible, key=lambda p: _time_ms(p))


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
) -> dict[str, Any]:
    """Judge one ladder solution; returns ``accepted``, ``reasons`` and the metrics read.

    ``virial`` is the solution's g-file virial (``beta_p``, ``li``); when given,
    a solution that disagrees with it beyond the tolerances is refused.  An
    unavailable virial refuses nothing.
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
    return {"accepted": not reasons, "reasons": reasons, "metrics": metrics}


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


def run_rampup_ladder(
    *,
    efit_dir: str | Path,
    primary_kfiles: Sequence[str | Path],
    primary_log: str,
    run_step: RunStep,
    read_afile: Callable[[Path], Mapping[str, Any]],
    read_mfile: Callable[[Path], Mapping[str, Any]],
    criteria: LadderAcceptance = LadderAcceptance(),
    ladder: Sequence[str] = RAMPUP_LADDER,
    read_virial: Callable[[Path], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the ladder on the slices the primary pass lost and install what it reconstructs.

    The ladder k-files were written by the k-file stage under
    ``<efit_dir>/ladder/<preset>/kfile/`` with the primary k-files' names.  An
    accepted step's k-, g-, a- and m-files replace the primary's in
    ``<efit_dir>/{k,g,a,m}file/``; the primary's are kept under
    ``<efit_dir>/ladder/primary/``.  Returns the record (also written by the
    caller): per eligible slice, every step tried and the preset that won.
    """
    efit_dir = Path(efit_dir)
    record: dict[str, Any] = {
        "schema_version": 1,
        "policy": "#2546",
        "primary_preset": DEFAULT_PRESET,
        "ladder": list(ladder),
        "acceptance": criteria.to_dict(),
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
    # A primary slice that converged to beta_p < 0 counts as a failure
    # (2026-12-04): it is unconverged for the eligibility window and eligible
    # wherever it lies in the shot.
    # The window is drawn from EFIT's own verdicts: a negative slice that ends
    # it still ends it (the slices before it stay eligible, ramp-down failures
    # after it stay out); the negative slices are added on their own.
    eligible = ladder_eligible(primary_kfiles, verdicts)
    negative = negative_beta_p_slices(efit_dir, primary_kfiles, verdicts, read_afile,
                                      beta_p_min=criteria.beta_p_min)
    # A rise slice the default converged on that fails the virial check is
    # unphysical (2026-12-04): handled like a negative beta_p.
    inconsistent = (virial_inconsistent_slices(efit_dir, primary_kfiles, verdicts, read_afile,
                                               read_virial, criteria)
                    if read_virial is not None else {})
    failed = {key: "negative_beta_p" for key in negative}
    for key in inconsistent:
        failed.setdefault(key, "virial_inconsistent")
    for key, why in failed.items():
        extra = {"virial_reasons": inconsistent[key]} if key in inconsistent else {}
        verdicts[key] = {**verdicts[key], "converged": False, why: True, **extra}
    listed = {int(round(_time_ms(p))) for p in eligible}
    eligible = sorted(
        list(eligible) + [Path(p) for p in primary_kfiles
                          if _time_ms(p) is not None and int(round(_time_ms(p))) in failed
                          and int(round(_time_ms(p))) not in listed],
        key=lambda p: _time_ms(p),
    )
    record["negative_beta_p"] = sorted(negative)
    record["virial_inconsistent"] = sorted(inconsistent)
    record["virial_check"] = read_virial is not None
    record["eligible"] = len(eligible)
    pending = {int(round(_time_ms(p))): p for p in eligible}
    for path in eligible:
        record["slices"][path.name] = {
            "time_ms": _time_ms(path),
            "primary": dict(verdicts.get(int(round(_time_ms(path))), {"exit_path": None, "converged": False})),
            "steps": [],
            "preset": None,
            "status": "undetermined",
        }
    for preset in ladder:
        if not pending:
            break
        step_dir = efit_dir / LADDER_DIR / preset
        kfiles = []
        for key, primary in sorted(pending.items()):
            candidate = step_dir / "kfile" / primary.name
            if candidate.is_file():
                kfiles.append(candidate)
            else:
                record["slices"][primary.name]["steps"].append(
                    {"preset": preset, "accepted": False, "reasons": [f"no ladder k-file {candidate}"]})
        if not kfiles:
            continue
        try:
            log, afiles, mfiles, gfiles = run_step(kfiles, step_dir)
        except Exception as error:  # noqa: BLE001 - a failed step rejects its slices, never the stage
            for kfile in kfiles:
                record["slices"][kfile.name]["steps"].append(
                    {"preset": preset, "accepted": False, "reasons": [f"step failed: {error!r}"]})
            continue
        step_verdicts = converged_by_time(log)
        a_by, m_by, g_by = _outputs_by_time(afiles), _outputs_by_time(mfiles), _outputs_by_time(gfiles)
        for kfile in kfiles:
            key = int(round(_time_ms(kfile)))
            afile, mfile, gfile = a_by.get(key), m_by.get(key), g_by.get(key)
            unreadable = []
            afile_scalars = mfile_variables = None
            try:
                afile_scalars = read_afile(afile) if afile else None
            except Exception as error:  # noqa: BLE001 - an unreadable output rejects the slice
                unreadable.append(f"a-file unreadable: {error!r}")
            try:
                mfile_variables = read_mfile(mfile) if mfile else None
            except Exception as error:  # noqa: BLE001
                unreadable.append(f"m-file unreadable: {error!r}")
            step_virial = None
            if read_virial is not None and gfile is not None:
                try:
                    step_virial = read_virial(gfile)
                except Exception:  # noqa: BLE001 - an unavailable virial refuses nothing
                    step_virial = None
            judged = slice_acceptance(
                verdict=step_verdicts.get(key),
                afile_scalars=afile_scalars,
                mfile_variables=mfile_variables,
                criteria=criteria,
                virial=step_virial,
            )
            if unreadable:
                judged["accepted"] = False
                judged["reasons"].extend(unreadable)
            if gfile is None:
                judged["accepted"] = False
                judged["reasons"].append("no g-file")
            entry = record["slices"][kfile.name]
            entry["steps"].append({"preset": preset, "exit_path": (step_verdicts.get(key) or {}).get("exit_path"),
                                   **judged})
            if judged["accepted"]:
                _install(efit_dir, kfile, gfile, afile, mfile)
                entry["preset"], entry["status"] = preset, "reconstructed"
                pending.pop(key, None)
    for key, primary in sorted(pending.items()):
        if key in failed:
            # No step replaced a primary judged unphysical (beta_p < 0, or a rise
            # slice failing the virial check): it is withdrawn, so the collection
            # reports the slice failed (missing g-file) instead of publishing it.
            # restore_primary puts it back on a re-run.
            _withdraw(efit_dir, primary)
            record["slices"][primary.name]["status"] = f"withdrawn_{failed[key]}"
    record["withdrawn"] = sorted(n for n, e in record["slices"].items()
                                 if e["status"].startswith("withdrawn_"))
    record["reconstructed"] = sum(1 for s in record["slices"].values() if s["preset"])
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


def _withdraw(efit_dir: Path, kfile: Path) -> None:
    """Move the primary's g-, a- and m-file of this case aside to ``ladder/primary/``."""
    keep = efit_dir / LADDER_DIR / "primary"
    for kind in ("g", "a", "m"):
        base = f"{kind}{kfile.name[1:]}"
        for name in (base, base + ".nc"):
            primary = efit_dir / f"{kind}file" / name
            if primary.exists():
                (keep / f"{kind}file").mkdir(parents=True, exist_ok=True)
                primary.replace(keep / f"{kind}file" / name)


def write_ladder_record(record: Mapping[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
