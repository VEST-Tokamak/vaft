"""PF-triggered additive drift of magnetic sensors, judged on the vacuum window.

A magnetic channel can pick up an additive term that starts when the PF
supplies switch on and grows roughly linearly with time -- an integrator
input offset switched in with the PF trigger, or electrical pickup from the
PF circuits.  Before the plasma forms, the vacuum forward model of
:func:`vaft.omas.vacuum_magnetics.synthetic_vacuum_magnetics` predicts the
channel, so two observation models can be compared there by
:func:`vaft.process.signal_processing.fit_triggered_ramp`::

    M0: measured = g * vacuum + c
    M1: measured = g * vacuum + c + s * max(0, t - t_on)

**The slope alone is not a drift.**  The vacuum model is imperfect (wall
time constants, eddy paths, probe orientation), and its error projects onto
the ramp regressor.  On the ~12 ms plasma-free window of a VEST plasma shot,
channels known to be healthy routinely fit slopes of order 1 T/s, with
heavy tails (#2585 survey), so a slope is judged against the *same
channel's* slopes on a reference population of shots -- the
:class:`DriftReference` -- and only an *excess* over that reference counts.
The correction a caller may apply is the excess, never the raw slope: the
raw slope of a healthy channel is model error, and subtracting it would
corrupt a correct measurement.

**Bracket the fit where the record allows** (``post_plasma``).  A slope
fitted on the window before the plasma and extrapolated through it
overshoots the sustained rate (#2585: 0.78x on the VEST U column) and, on a
channel without drift, turns model error into a false correction.  Adding a
plasma-free interval *after* the plasma -- once its induced wall currents
have decayed -- makes the slope an interpolation across the plasma; on
plasma-free shots emulating that gap the held-out error falls from ~0.5-1.5
to ~0.02-0.1 vacuum swings.  A reference must be built in the mode it is
used in.

Statuses, in triage order:

* ``drift`` -- the excess slope is at least ``drift_score`` reference
  spreads from the reference median (the score alone decides: the fit's
  ``delta_bic`` tests slope = 0, not slope = the reference median, and is
  only reported);
* ``inconclusive`` -- between ``clear_score`` and ``drift_score``, or the
  slope is not identifiable, or the vacuum model does not explain the
  channel even with the ramp (a mapping fault is not a drift), or the
  channel has no reference;
* ``no_drift`` -- within ``clear_score`` spreads of the reference;
* ``rejected_input`` -- flat/saturated samples or a step in the window;
* ``undriven`` -- the PF drive at the channel is too small to judge it;
* ``no_data`` -- too few finite samples.

This module only *reports*.  It never writes validity or signals: the
candidate corrections of :func:`correct_magnetic_drift` are returned next to
the uncorrected data, bounded in time, with their uncertainty, so that a
reviewed policy decides whether any of them is used (#2585).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from vaft.process.signal_processing import (
    TriggeredRampFit,
    correct_triggered_ramp,
    fit_triggered_ramp,
)
from vaft.validation.vacuum_mapping import (
    DEFAULT_GAIN_TOLERANCE,
    DEFAULT_MIN_RELATIVE_DRIVE,
    MIN_KIND_RELATIVE_DRIVE,
    _swing,
)
from vaft.validation.validity import VALIDITY_INVALID, VALIDITY_VALID

#: Schema of :meth:`DriftCheck.record`.
DRIFT_CHECK_SCHEMA = 1

#: Status of a channel, in the order a reader triages them.
STATUSES = (
    "drift",
    "inconclusive",
    "no_drift",
    "rejected_input",
    "undriven",
    "no_data",
)

#: |excess slope| / reference spread at or above which a channel drifts.
DEFAULT_DRIFT_SCORE = 5.0
#: ... and below which it does not.
DEFAULT_CLEAR_SCORE = 2.5
#: Below this ``ramp_independence`` the slope is not identifiable.
DEFAULT_MIN_INDEPENDENCE = 0.2
#: Above this M1 relative residual the vacuum model does not explain the
#: channel even with a ramp: the mapping, not a drift, is the question.
DEFAULT_MAX_RESIDUAL = 0.25
#: Fewest reference shots a channel's slope reference is built from.
DEFAULT_MIN_REFERENCE = 20
#: Samples before the PF onset kept in the fit; they pin the offset.
DEFAULT_PRE_ONSET_S = 0.003
#: Fewest common-grid samples a post-plasma interval must hold to bracket
#: the fit; fewer and the check raises rather than fall back to the
#: pre-plasma window alone.
MIN_POST_PLASMA_SAMPLES = 10
#: A run of identical samples this long (as a fraction of the window) is a
#: flat or saturated stretch, not a measurement.
FLAT_RUN_FRACTION = 0.05
#: A one-sample jump larger than this fraction of the model swing, where the
#: model itself does not jump, is a step.
STEP_FRACTION = 0.25
#: ... and larger than this many robust sample-to-sample noise spreads.
STEP_NOISE_FACTOR = 10.0


@dataclass(frozen=True)
class SlopeReference:
    """One channel's slope distribution on the reference population."""

    median: float
    spread: float
    count: int


@dataclass(frozen=True)
class DriftReference:
    """Per-channel reference slopes, keyed by channel name.

    ``spread`` is the normal-consistent MAD (``1.4826 * MAD``) floored at
    ``min_spread``: shot-to-shot scatter of the slope a *healthy* channel
    fits, which is mostly vacuum-model error that varies with the PF
    waveform.  ``source`` says which shots it came from.
    """

    channels: Mapping[str, SlopeReference]
    source: str = ""

    @classmethod
    def from_slopes(
        cls,
        slopes: Mapping[str, Sequence[float]],
        *,
        source: str = "",
        min_count: int = DEFAULT_MIN_REFERENCE,
        min_spread: float = 0.0,
    ) -> "DriftReference":
        """Build a reference from each channel's slopes on reference shots.

        Channels with fewer than ``min_count`` finite slopes get no entry,
        so they are judged ``inconclusive``, never ``no_drift``.
        """
        built: dict[str, SlopeReference] = {}
        for name, values in slopes.items():
            arr = np.asarray(values, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size < int(min_count):
                continue
            centre = float(np.median(arr))
            spread = 1.4826 * float(np.median(np.abs(arr - centre)))
            built[str(name)] = SlopeReference(centre, max(spread, float(min_spread)), int(arr.size))
        return cls(channels=built, source=str(source))

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "DriftReference":
        """Inverse of :meth:`record`."""
        return cls(
            channels={
                str(name): SlopeReference(float(v["median"]), float(v["spread"]), int(v["count"]))
                for name, v in record.get("channels", {}).items()
            },
            source=str(record.get("source", "")),
        )

    def record(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "channels": {
                name: {"median": ref.median, "spread": ref.spread, "count": ref.count}
                for name, ref in sorted(self.channels.items())
            },
        }


@dataclass(frozen=True)
class ChannelDrift:
    """One channel's drift verdict on one shot."""

    kind: str
    index: int
    name: str
    family: str
    r: float
    z: float
    status: str
    reason: str
    fit: TriggeredRampFit
    relative_drive: float
    validity_fraction: float
    reference: SlopeReference | None = None

    @property
    def excess_slope(self) -> float:
        """Fitted slope minus the reference median; NaN without a reference."""
        if self.reference is None or not self.fit.finite:
            return float("nan")
        return float(self.fit.slope - self.reference.median)

    @property
    def excess_sigma(self) -> float:
        """One-sigma uncertainty of :attr:`excess_slope`: the reference spread."""
        if self.reference is None:
            return float("nan")
        return float(self.reference.spread)

    @property
    def score(self) -> float:
        """``excess_slope / excess_sigma``; NaN when either is undefined."""
        sigma = self.excess_sigma
        if not (np.isfinite(sigma) and sigma > 0):
            return float("nan")
        return float(self.excess_slope / sigma)

    def record(self) -> dict[str, Any]:
        fit = self.fit
        return {
            "kind": self.kind,
            "index": self.index,
            "name": self.name,
            "family": self.family,
            "r": self.r,
            "z": self.z,
            "status": self.status,
            "reason": self.reason,
            "relative_drive": self.relative_drive,
            "validity_fraction": self.validity_fraction,
            "slope": fit.slope,
            "slope_sigma_within_shot": fit.slope_sigma,
            "gain": fit.gain,
            "gain0": fit.gain0,
            "relative_residual": fit.relative_residual,
            "relative_residual0": fit.relative_residual0,
            "ramp_independence": fit.ramp_independence,
            "delta_bic": fit.delta_bic,
            "ramp_amplitude": fit.ramp_amplitude,
            "excess_slope": self.excess_slope,
            "excess_sigma": self.excess_sigma,
            "score": self.score,
        }


@dataclass(frozen=True)
class DriftCheck:
    """Every channel's verdict on one shot, with the window it was judged on."""

    onset_time: float
    window: tuple[float, float]
    window_end_source: str
    channels: tuple[ChannelDrift, ...]
    settings: dict[str, float] = field(default_factory=dict)
    reference_source: str = ""
    #: The second, post-plasma fit interval of a bracketed check, else None.
    post_plasma: tuple[float, float] | None = None

    def by_status(self, status: str) -> tuple[ChannelDrift, ...]:
        return tuple(ch for ch in self.channels if ch.status == status)

    def record(self) -> dict[str, Any]:
        return {
            "schema": DRIFT_CHECK_SCHEMA,
            "onset_time": self.onset_time,
            "window": list(self.window),
            "window_end_source": self.window_end_source,
            "settings": dict(self.settings),
            "reference_source": self.reference_source,
            "post_plasma": list(self.post_plasma) if self.post_plasma is not None else None,
            "channels": [ch.record() for ch in self.channels],
        }


def _input_problem(measured: np.ndarray, model: np.ndarray) -> str:
    """Why a window's samples cannot be fitted at all, or ``""``."""
    finite = np.isfinite(measured) & np.isfinite(model)
    values, predicted = measured[finite], model[finite]
    if values.size < 3:
        return ""
    swing = _swing(predicted)
    # A held sample counts only while the model moves: a quiet stretch the
    # model also predicts flat (before the onset) is not saturation.
    moving = np.abs(np.diff(predicted)) > 1e-6 * swing if swing > 0 else np.zeros(values.size - 1, bool)
    held = (np.diff(values) == 0) & moving
    run, longest = 0, 0
    for flag in held:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    if longest + 1 >= max(5, int(np.ceil(FLAT_RUN_FRACTION * values.size))):
        return f"flat or saturated: {longest + 1} identical consecutive samples while the model moves"
    if swing > 0:
        jumps = np.abs(np.diff(measured))
        model_jumps = np.abs(np.diff(model))
        # Noise sets a floor: on a weakly driven channel one sample of noise
        # can exceed a quarter of the model swing without being a step.
        finite_jumps = jumps[np.isfinite(jumps)]
        noise = 1.4826 * float(np.median(np.abs(finite_jumps - np.median(finite_jumps)))) if finite_jumps.size else 0.0
        threshold = max(STEP_FRACTION * swing, STEP_NOISE_FACTOR * noise)
        step = np.isfinite(jumps) & (jumps > threshold) & ~(model_jumps > 0.05 * swing)
        if step.any():
            return f"step of {float(np.nanmax(jumps[step]) / swing):.2f} model swings in one sample"
    return ""


def judge_drift(
    fit: TriggeredRampFit,
    *,
    relative_drive: float,
    reference: SlopeReference | None,
    input_problem: str = "",
    drift_score: float = DEFAULT_DRIFT_SCORE,
    clear_score: float = DEFAULT_CLEAR_SCORE,
    min_independence: float = DEFAULT_MIN_INDEPENDENCE,
    max_residual: float = DEFAULT_MAX_RESIDUAL,
    gain_tolerance: float = DEFAULT_GAIN_TOLERANCE,
    min_relative_drive: float = DEFAULT_MIN_RELATIVE_DRIVE,
) -> tuple[str, str]:
    """``(status, reason)`` for one channel's fit; see the module docstring."""
    if not np.isfinite(fit.gain0) and not input_problem:
        return "no_data", f"{fit.samples} finite samples"
    if not relative_drive >= min_relative_drive:
        return "undriven", f"relative drive {relative_drive:.3f}"
    if input_problem:
        return "rejected_input", input_problem
    if not np.isfinite(fit.gain0):
        return "no_data", f"{fit.samples} finite samples"
    if not fit.ramp_independence >= min_independence:
        return "inconclusive", f"slope not identifiable (ramp independence {fit.ramp_independence:.2f})"
    if not fit.finite:
        return "no_data", f"{fit.samples} finite samples"
    if not fit.relative_residual <= max_residual:
        return "inconclusive", f"vacuum model does not explain the channel (M1 residual {fit.relative_residual:.2f})"
    if not abs(fit.gain - 1.0) <= gain_tolerance:
        return "inconclusive", f"mapping not consistent (M1 gain {fit.gain:.2f})"
    if reference is None or not (np.isfinite(reference.spread) and reference.spread > 0):
        return "inconclusive", "no slope reference for this channel"
    score = (fit.slope - reference.median) / reference.spread
    if abs(score) >= drift_score:
        return "drift", f"excess slope {fit.slope - reference.median:+.3g}/s = {score:+.1f} reference spreads"
    if abs(score) < clear_score:
        return "no_drift", f"{score:+.1f} reference spreads"
    return "inconclusive", f"{score:+.1f} reference spreads"


def estimate_magnetic_drift(
    channels: Iterable[Any],
    onset_time: float,
    window: tuple[float, float],
    post_plasma: tuple[float, float] | None = None,
) -> tuple[tuple[Any, TriggeredRampFit, float], ...]:
    """``(channel, fit, relative_drive)`` for already-built vacuum channels.

    ``window`` is the half-open fit support, which should open a few
    milliseconds before ``onset_time`` so the offset is pinned by samples
    the ramp does not reach.  ``post_plasma``, a second half-open interval
    after the plasma has ended, joins the fit support: the slope is then
    *interpolated* across the plasma rather than extrapolated from the
    short window before it.  Drive is judged on ``window`` alone, as in
    :func:`vaft.validation.vacuum_mapping.check_channels`: within the family,
    and against the kind's largest swing.
    """
    channels = tuple(channels)
    lo, hi = float(window[0]), float(window[1])
    fits, swings = [], []
    for ch in channels:
        support = [(lo, hi)] if post_plasma is None else [(lo, hi), (float(post_plasma[0]), float(post_plasma[1]))]
        fits.append(fit_triggered_ramp(ch.time, ch.measured, ch.coil_eddy, onset_time, support=support))
        mask = (ch.time >= onset_time) & (ch.time < hi)
        swings.append(_swing(ch.coil_eddy[mask]))
    by_kind: dict[str, float] = {}
    by_family: dict[tuple[str, str], float] = {}
    for ch, swing in zip(channels, swings):
        by_kind[ch.kind] = max(by_kind.get(ch.kind, 0.0), swing)
        key = (ch.kind, ch.family)
        by_family[key] = max(by_family.get(key, 0.0), swing)
    out = []
    for ch, fit, swing in zip(channels, fits, swings):
        family_max, kind_max = by_family[(ch.kind, ch.family)], by_kind[ch.kind]
        drive = swing / family_max if family_max > 0 else 0.0
        if kind_max > 0 and swing / kind_max < MIN_KIND_RELATIVE_DRIVE:
            drive = 0.0
        out.append((ch, fit, float(drive)))
    return tuple(out)


def check_drift(
    channels: Iterable[Any],
    onset_time: float,
    window: tuple[float, float],
    *,
    reference: DriftReference | None = None,
    window_end_source: str = "given",
    post_plasma: tuple[float, float] | None = None,
    **thresholds: float,
) -> DriftCheck:
    """Drift verdicts for already-built vacuum channels (see :func:`judge_drift`).

    With ``post_plasma`` the fit is bracketed (see
    :func:`estimate_magnetic_drift`) and the input checks cover both
    intervals.  A reference must have been built in the same mode: a
    bracketed slope and a 12 ms slope of the same channel are different
    numbers.
    """
    lo, hi = float(window[0]), float(window[1])
    built = []
    for ch, fit, drive in estimate_magnetic_drift(channels, onset_time, (lo, hi), post_plasma):
        mask = (ch.time >= lo) & (ch.time < hi)
        if post_plasma is not None:
            mask = mask | ((ch.time >= float(post_plasma[0])) & (ch.time < float(post_plasma[1])))
        ref = reference.channels.get(str(ch.name)) if reference is not None else None
        problem = _input_problem(np.asarray(ch.measured, dtype=float)[mask], np.asarray(ch.coil_eddy, dtype=float)[mask])
        status, reason = judge_drift(fit, relative_drive=drive, reference=ref, input_problem=problem, **thresholds)
        usable = np.asarray(ch.usable, dtype=bool)[mask]
        built.append(
            ChannelDrift(
                kind=str(ch.kind),
                index=int(ch.index),
                name=str(ch.name),
                family=str(ch.family),
                r=float(ch.r),
                z=float(ch.z),
                status=status,
                reason=reason,
                fit=fit,
                relative_drive=drive,
                validity_fraction=float(usable.mean()) if usable.size else float("nan"),
                reference=ref,
            )
        )
    settings = {
        "drift_score": DEFAULT_DRIFT_SCORE,
        "clear_score": DEFAULT_CLEAR_SCORE,
        "min_independence": DEFAULT_MIN_INDEPENDENCE,
        "max_residual": DEFAULT_MAX_RESIDUAL,
        "gain_tolerance": DEFAULT_GAIN_TOLERANCE,
        "min_relative_drive": DEFAULT_MIN_RELATIVE_DRIVE,
    }
    settings.update({k: float(v) for k, v in thresholds.items()})
    return DriftCheck(
        onset_time=float(onset_time),
        window=(lo, hi),
        window_end_source=window_end_source,
        channels=tuple(built),
        settings=settings,
        reference_source=reference.source if reference is not None else "",
        post_plasma=(float(post_plasma[0]), float(post_plasma[1])) if post_plasma is not None else None,
    )


def detect_magnetic_drift(
    ods: Any,
    *,
    reference: DriftReference | None = None,
    window: tuple[float, float] | None = None,
    pre_onset: float = DEFAULT_PRE_ONSET_S,
    post_plasma: tuple[float, float] | None = None,
    **thresholds: float,
) -> DriftCheck:
    """Judge every magnetic channel of one shot for PF-triggered drift.

    *ods* must carry ``pf_active``, ``pf_passive`` (the eddy-stage wall
    currents) and the mapped ``magnetics``, as for
    :func:`vaft.validation.vacuum_mapping.vacuum_mapping_check`.  The onset
    is the earliest onset among the driven PF coils and the window ends at
    the plasma-free boundary (:func:`vacuum_mapping_window`); ``window``
    overrides the ``(onset, end)`` pair.  Every channel is judged whatever
    its validity, which is reported next to the verdict.

    ``post_plasma = (wait, horizon)`` brackets the fit: a second interval
    from ``wait`` seconds after the plasma has ended
    (:func:`~vaft.omas.vacuum_magnetics.plasma_free_after`) to ``horizon``
    seconds after the PF onset joins the support, so the slope is measured
    across the plasma instead of extrapolated from the window before it
    (#2585).  ``wait`` must outlast the wall currents the plasma induced.  On
    a shot without a plasma the second interval starts where the first
    ends, but only when the plasma timing positively finds no plasma.
    Raises :class:`~vaft.omas.vacuum_magnetics.VacuumMagneticsError` when the
    plasma end cannot be located or the second interval holds fewer than
    :data:`MIN_POST_PLASMA_SAMPLES` samples of the common record.
    """
    from dataclasses import replace

    from vaft.omas.plasma_timing import PlasmaTimingError, plasma_timing
    from vaft.omas.vacuum_magnetics import (
        FLUX_LOOP,
        VacuumMagneticsError,
        plasma_free_after,
        plasma_window,
        synthetic_vacuum_magnetics,
    )
    from vaft.validation.imas import validity_mask
    from vaft.validation.vacuum_mapping import vacuum_mapping_window

    if window is None:
        onset, end, source = vacuum_mapping_window(ods)
    else:
        onset, end, source = float(window[0]), float(window[1]), "given"
    lo = onset - float(pre_onset)
    late = None
    last = end
    if post_plasma is not None:
        wait, horizon = float(post_plasma[0]), float(post_plasma[1])
        try:
            start = plasma_free_after(plasma_window(ods))[0] + wait
        except VacuumMagneticsError as exc:
            # Extend straight on only when the timing positively finds no
            # plasma: a timing *failure* on a plasma shot would otherwise
            # bracket the fit straight through a plasma nobody located.
            try:
                found = bool(plasma_timing(ods).found)
            except (PlasmaTimingError, ValueError, TypeError):
                found = True
            if found:
                raise VacuumMagneticsError(
                    f"cannot bracket the drift fit: the plasma end is unknown ({exc})"
                ) from exc
            start = end
        late = (start, onset + horizon)
        if not late[1] > late[0]:
            raise VacuumMagneticsError(
                f"post-plasma interval is empty: it would open at {late[0]:.5f} s "
                f"but the horizon ends at {late[1]:.5f} s"
            )
        last = late[1]
    channels = synthetic_vacuum_magnetics(ods, per_family=None, window=(lo, last), min_validity=VALIDITY_INVALID)
    if late is not None:
        # The synthetic grid stops at the shortest channel record, so the
        # requested interval can hold no sample at all; a "bracketed" check
        # would then silently be the pre-plasma fit alone.
        grid = channels[0].time if channels else np.empty(0)
        held = int(np.count_nonzero((grid >= late[0]) & (grid < late[1])))
        if held < MIN_POST_PLASMA_SAMPLES:
            raise VacuumMagneticsError(
                f"post-plasma interval [{late[0]:.5f}, {late[1]:.5f}) s holds {held} samples "
                f"(the records end at {float(grid[-1]) if grid.size else float('nan'):.5f} s); "
                f"at least {MIN_POST_PLASMA_SAMPLES} are needed to bracket the fit"
            )
    channels = tuple(
        replace(
            ch,
            valid=validity_mask(
                ods,
                f"magnetics.{ch.kind}.{ch.index}.{'flux' if ch.kind == FLUX_LOOP else 'field'}",
                times=ch.time,
                min_validity=VALIDITY_VALID,
            ),
        )
        for ch in channels
    )
    return check_drift(
        channels, onset, (lo, end), reference=reference, window_end_source=source, post_plasma=late, **thresholds
    )


@dataclass(frozen=True)
class DriftCorrection:
    """A candidate corrected signal; never written back to the ODS."""

    name: str
    kind: str
    index: int
    time: np.ndarray
    uncorrected: np.ndarray
    corrected: np.ndarray
    sigma: np.ndarray
    onset_time: float
    slope: float
    slope_sigma: float
    valid_until: float


def correct_magnetic_drift(
    ods: Any,
    check: DriftCheck,
    *,
    valid_for: float,
    statuses: Sequence[str] = ("drift",),
) -> tuple[DriftCorrection, ...]:
    """Candidate corrections for the channels of *check* in ``statuses``.

    Removes the *excess* slope (fitted minus reference median) from each
    channel's full stored waveform, from the onset to ``onset + valid_for``
    -- the horizon the held-out validation supports -- and NaN after it.
    ``sigma`` is the excess slope's reference spread times the time since
    the onset.  The ODS is only read.
    """
    from vaft.omas.vacuum_magnetics import FLUX_LOOP
    from vaft.validation.imas import resolve_signal_time

    out = []
    for ch in check.channels:
        if ch.status not in statuses or not np.isfinite(ch.excess_slope):
            continue
        leaf = "flux" if ch.kind == FLUX_LOOP else "field"
        path = f"magnetics.{ch.kind}.{ch.index}.{leaf}"
        data = np.array(ods[f"{path}.data"], dtype=float)  # a copy: the ODS is only read
        time = resolve_signal_time(ods, path)
        if time is None or np.asarray(time).size != data.size:
            continue
        time = np.array(time, dtype=float)
        until = check.onset_time + float(valid_for)
        corrected, sigma = correct_triggered_ramp(
            time, data, check.onset_time, ch.excess_slope, slope_sigma=ch.excess_sigma, valid_until=until
        )
        out.append(
            DriftCorrection(
                name=ch.name,
                kind=ch.kind,
                index=ch.index,
                time=time,
                uncorrected=data,
                corrected=corrected,
                sigma=sigma,
                onset_time=check.onset_time,
                slope=ch.excess_slope,
                slope_sigma=ch.excess_sigma,
                valid_until=until,
            )
        )
    return tuple(out)


__all__ = [
    "DRIFT_CHECK_SCHEMA",
    "MIN_POST_PLASMA_SAMPLES",
    "STATUSES",
    "ChannelDrift",
    "DriftCheck",
    "DriftCorrection",
    "DriftReference",
    "SlopeReference",
    "check_drift",
    "correct_magnetic_drift",
    "detect_magnetic_drift",
    "estimate_magnetic_drift",
    "judge_drift",
]
