"""Per-shot magnetics mapping check against the vacuum forward model.

Before the plasma forms, every magnetic sensor sees only what the PF coils and
the passive wall drive, and :func:`vaft.omas.vacuum_magnetics.
synthetic_vacuum_magnetics` predicts exactly that. Fitting each measured
waveform to its own prediction, ``measured = gain * model + offset``, over the
plasma-free window therefore tests the *mapping* of the channel -- which raw
field feeds it, with which sign and calibration -- independently of any
equilibrium reconstruction:

* a correctly wired, calibrated channel reads ``gain ~ 1`` with ``|r| ~ 1``;
* a sign flip reads ``gain ~ -1`` with ``r ~ -1``;
* a wrong calibration reads ``|r| ~ 1`` but a gain far from 1;
* a dead, drifting or disconnected channel -- or one fed by a sensor at a
  different place -- does not correlate with its own model.

For a channel whose own model does not explain it, the check also asks
whether *another* position's model does -- a swapped field code -- but only
reports a candidate when it wins by a margin over both the channel's own fit
and the runner-up, since sensors sharing a radius see almost the same waveform
in vacuum (the outboard midplane column is degenerate to ~1 % in correlation)
and an unconditional "best match" would invent swaps. A consequence: a cable
crossed between two such near-degenerate positions fits its own model with
``|r| ~ 1`` and is reported as ``sign_inverted`` or ``gain_off`` with no swap
candidate (VEST's Z=+0.06/Z=-0.42 pair from 49197 is the worked case); naming
the partner then takes the plasma-phase neighbour test.

The window starts at the earliest onset among the driven PF coils (before it
there is nothing to fit) and ends at the plasma-free boundary of
:func:`~vaft.omas.vacuum_magnetics.plasma_free_boundary`; a shot without a
plasma uses a fixed stretch after the coil onset.

This module only *reports*. It never writes validity and never edits
``vest.yaml``: the verdicts it produces are evidence for a wiring or
known-fault revision, which is a reviewed decision (#2580 is the audit
this check was extracted from). The passive-wall currents must already be on the ODS
(``pf_passive``), either from the eddy stage product or from
:func:`vaft.validation.vacuum_benchmark.benchmark_wall_currents`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from vaft.validation.validity import VALIDITY_INVALID, VALIDITY_VALID

#: Schema of :func:`vacuum_mapping_check`'s record.
MAPPING_CHECK_SCHEMA = 1

#: Status of a channel, in the order a reader triages them.
STATUSES = (
    "sign_inverted",
    "gain_off",
    "uncorrelated",
    "consistent",
    "undriven",
    "no_data",
)

#: Below this |r| a channel's waveform is not the model's shape at all.
DEFAULT_MIN_CORRELATION = 0.85
#: ``|gain - 1|`` (or ``|gain + 1|`` for a sign flip) a mapping still passes.
DEFAULT_GAIN_TOLERANCE = 0.3
#: A channel whose model swing is below this fraction of the largest swing
#: in its family is not driven well enough in this window to be judged.
DEFAULT_MIN_RELATIVE_DRIVE = 0.05
#: ... nor is one below this fraction of the largest swing of its kind: a
#: whole family can sit far from the coils that a shot drives.
MIN_KIND_RELATIVE_DRIVE = 0.005
#: A swap candidate must beat both the channel's own fit and the runner-up
#: by this much in relative residual.
DEFAULT_SWAP_MARGIN = 0.10
#: Window used when the shot has no plasma: coil onset plus this.
NO_PLASMA_WINDOW_S = 0.030
#: Smallest number of model-grid samples a fit is attempted on.
MIN_SAMPLES = 10


@dataclass(frozen=True)
class GainFit:
    """``measured = gain * model + offset`` by least squares."""

    gain: float
    offset: float
    correlation: float
    relative_residual: float
    samples: int

    @property
    def finite(self) -> bool:
        return bool(np.isfinite(self.gain) and np.isfinite(self.correlation))


def fit_gain(measured: np.ndarray, model: np.ndarray) -> GainFit:
    """Least-squares ``gain``/``offset`` of *measured* on *model*.

    ``relative_residual`` is ``rms(measured - fit) / rms(measured - mean)``:
    0 for a perfect affine match, 1 when the model explains nothing. Samples
    where either input is not finite are dropped; a constant model or too few
    samples gives NaN, never a division warning.
    """
    measured = np.asarray(measured, dtype=float)
    model = np.asarray(model, dtype=float)
    ok = np.isfinite(measured) & np.isfinite(model)
    n = int(ok.sum())
    nan = GainFit(float("nan"), float("nan"), float("nan"), float("nan"), n)
    if n < 3:
        return nan
    m, v = measured[ok], model[ok]
    dv, dm = v - v.mean(), m - m.mean()
    var_v, var_m = float(dv @ dv), float(dm @ dm)
    if var_v <= 0.0 or var_m <= 0.0:
        return nan
    gain = float(dv @ dm) / var_v
    offset = float(m.mean() - gain * v.mean())
    correlation = float(dv @ dm) / float(np.sqrt(var_v * var_m))
    residual = dm - gain * dv
    return GainFit(
        gain=gain,
        offset=offset,
        correlation=correlation,
        relative_residual=float(np.sqrt((residual @ residual) / var_m)),
        samples=n,
    )


def classify(
    fit: GainFit,
    *,
    relative_drive: float,
    min_correlation: float = DEFAULT_MIN_CORRELATION,
    gain_tolerance: float = DEFAULT_GAIN_TOLERANCE,
    min_relative_drive: float = DEFAULT_MIN_RELATIVE_DRIVE,
) -> str:
    """One of :data:`STATUSES` for a channel's fit."""
    if not fit.finite or fit.samples < MIN_SAMPLES:
        return "no_data"
    if not relative_drive >= min_relative_drive:
        return "undriven"
    if abs(fit.correlation) < min_correlation:
        return "uncorrelated"
    if abs(fit.gain - 1.0) <= gain_tolerance:
        return "consistent"
    if abs(fit.gain + 1.0) <= gain_tolerance:
        return "sign_inverted"
    return "gain_off"


def vacuum_mapping_window(ods: Any, *, min_coil_fraction: float = 0.05) -> tuple[float, float, str]:
    """``(start, end, end_source)`` of the plasma-free fit window.

    ``start`` is the earliest onset among coils whose peak current exceeds
    ``min_coil_fraction`` of the largest coil's -- an idle coil's pickup
    "onset" would otherwise open the window on noise. ``end`` is the
    plasma-free boundary; without a plasma it is ``start +``
    :data:`NO_PLASMA_WINDOW_S` and ``end_source`` says ``"no_plasma"``.
    Raises :class:`~vaft.omas.vacuum_magnetics.VacuumMagneticsError` when no
    driven coil has an onset or the window is empty.
    """
    from vaft.omas.discharge_timing import coil_onsets
    from vaft.omas.vacuum_magnetics import (
        VacuumMagneticsError,
        plasma_free_boundary,
        plasma_window,
    )
    from vaft.ods_access import path_count

    peaks = []
    for index in range(path_count(ods, "pf_active.coil")):
        try:
            data = np.asarray(ods[f"pf_active.coil.{index}.current.data"], dtype=float)
            finite = np.abs(data[np.isfinite(data)])
            peaks.append(float(finite.max()) if finite.size else 0.0)
        except (KeyError, LookupError, ValueError, TypeError):
            peaks.append(0.0)
    if not peaks or max(peaks) <= 0.0:
        raise VacuumMagneticsError("no pf_active coil carries a current")
    floor = min_coil_fraction * max(peaks)
    onsets = [
        float(onset.onset.time)
        for onset in coil_onsets(ods)
        if onset.onset.time is not None and peaks[onset.index] > floor
    ]
    if not onsets:
        raise VacuumMagneticsError("no driven pf_active coil has a detectable onset")
    start = min(onsets)
    try:
        end, source = plasma_free_boundary(plasma_window(ods))
    except VacuumMagneticsError:
        end, source = start + NO_PLASMA_WINDOW_S, "no_plasma"
    if not end > start:
        raise VacuumMagneticsError(
            f"plasma-free window is empty: coil onset {start:.5f} s is not before "
            f"the plasma-free boundary {end:.5f} s ({source})"
        )
    return float(start), float(end), str(source)


@dataclass(frozen=True)
class SwapCandidate:
    """Another position whose model explains a failing channel's waveform."""

    kind: str
    index: int
    name: str
    gain: float
    relative_residual: float
    margin_over_own: float
    margin_over_runner_up: float


@dataclass(frozen=True)
class ChannelMapping:
    """One channel's mapping verdict."""

    kind: str
    index: int
    name: str
    family: str
    r: float
    z: float
    status: str
    fit: GainFit
    relative_drive: float
    #: Gain divided by the median gain of the channel's consistent or
    #: gain_off neighbours in the same family -- separates "this channel" from
    #: "this whole array reads low" (an array-wide calibration or model gap).
    family_relative_gain: float
    #: ``relative_drive``: model swing over the largest in the family (0 when
    #: below :data:`MIN_KIND_RELATIVE_DRIVE` of the kind's largest).
    #: Fraction of window samples the diagnostics stage marks usable.
    validity_fraction: float
    swap: SwapCandidate | None = None

    def record(self) -> dict[str, Any]:
        out = {
            "kind": self.kind,
            "index": self.index,
            "name": self.name,
            "family": self.family,
            "r": self.r,
            "z": self.z,
            "status": self.status,
            "gain": self.fit.gain,
            "offset": self.fit.offset,
            "correlation": self.fit.correlation,
            "relative_residual": self.fit.relative_residual,
            "samples": self.fit.samples,
            "relative_drive": self.relative_drive,
            "family_relative_gain": self.family_relative_gain,
            "validity_fraction": self.validity_fraction,
            "swap": None,
        }
        if self.swap is not None:
            out["swap"] = {
                "kind": self.swap.kind,
                "index": self.swap.index,
                "name": self.swap.name,
                "gain": self.swap.gain,
                "relative_residual": self.swap.relative_residual,
                "margin_over_own": self.swap.margin_over_own,
                "margin_over_runner_up": self.swap.margin_over_runner_up,
            }
        return out


@dataclass(frozen=True)
class MappingCheck:
    """The per-shot result: every channel's verdict plus the window."""

    window: tuple[float, float]
    window_end_source: str
    channels: tuple[ChannelMapping, ...]
    settings: dict[str, float] = field(default_factory=dict)

    def by_status(self, status: str) -> tuple[ChannelMapping, ...]:
        return tuple(ch for ch in self.channels if ch.status == status)

    def disagreements_with_validity(self, *, threshold: float = 0.5) -> dict[str, list[str]]:
        """Where the mapping verdict and the diagnostics-stage validity differ.

        ``passed_but_inconsistent``: validity keeps the channel (fraction >=
        ``threshold``) although its vacuum mapping fails;
        ``condemned_but_consistent``: validity drops a channel whose mapping
        is consistent. Undriven and data-less channels are in neither list.
        """
        failing = {"sign_inverted", "gain_off", "uncorrelated"}
        return {
            "passed_but_inconsistent": [
                ch.name for ch in self.channels
                if ch.status in failing and ch.validity_fraction >= threshold
            ],
            "condemned_but_consistent": [
                ch.name for ch in self.channels
                if ch.status == "consistent" and ch.validity_fraction < threshold
            ],
        }

    def record(self) -> dict[str, Any]:
        counts = {status: len(self.by_status(status)) for status in STATUSES}
        return {
            "schema": MAPPING_CHECK_SCHEMA,
            "window": list(self.window),
            "window_end_source": self.window_end_source,
            "settings": dict(self.settings),
            "counts": counts,
            "disagreements_with_validity": self.disagreements_with_validity(),
            "channels": [ch.record() for ch in self.channels],
        }


def _swing(signal: np.ndarray) -> float:
    finite = signal[np.isfinite(signal)]
    return float(finite.max() - finite.min()) if finite.size else 0.0


def _swap_candidate(
    target: Any,
    own: GainFit,
    pool: Sequence[Any],
    mask: np.ndarray,
    *,
    gain_tolerance: float,
    margin: float,
) -> SwapCandidate | None:
    scored = []
    for other in pool:
        if other.kind != target.kind or other.index == target.index:
            continue
        fit = fit_gain(target.measured[mask], other.coil_eddy[mask])
        if not fit.finite:
            continue
        if min(abs(fit.gain - 1.0), abs(fit.gain + 1.0)) > gain_tolerance:
            continue
        scored.append((fit.relative_residual, other, fit))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    best_residual, best, best_fit = scored[0]
    own_residual = own.relative_residual if np.isfinite(own.relative_residual) else 1.0
    runner_up = scored[1][0] if len(scored) > 1 else 1.0
    over_own, over_runner = own_residual - best_residual, runner_up - best_residual
    if over_own < margin or over_runner < margin:
        return None
    return SwapCandidate(
        kind=best.kind,
        index=best.index,
        name=best.name,
        gain=best_fit.gain,
        relative_residual=best_residual,
        margin_over_own=over_own,
        margin_over_runner_up=over_runner,
    )


def check_channels(
    channels: Iterable[Any],
    window: tuple[float, float],
    *,
    window_end_source: str = "given",
    min_correlation: float = DEFAULT_MIN_CORRELATION,
    gain_tolerance: float = DEFAULT_GAIN_TOLERANCE,
    min_relative_drive: float = DEFAULT_MIN_RELATIVE_DRIVE,
    swap_margin: float = DEFAULT_SWAP_MARGIN,
) -> MappingCheck:
    """The mapping verdicts for already-built
    :class:`~vaft.omas.vacuum_magnetics.VacuumChannel` objects.

    The fit runs on every sample in the half-open ``window`` regardless of
    validity -- the point is to judge the mapping, and the validity flags are
    reported next to the verdict instead (see
    :meth:`MappingCheck.disagreements_with_validity`).
    """
    channels = tuple(channels)
    lo, hi = float(window[0]), float(window[1])
    masks, fits, swings = [], [], []
    for ch in channels:
        mask = (ch.time >= lo) & (ch.time < hi)
        masks.append(mask)
        fits.append(fit_gain(ch.measured[mask], ch.coil_eddy[mask]))
        swings.append(_swing(ch.coil_eddy[mask]))
    # Drive is judged within the family: the outboard column sits far from
    # the coils that dominate a kind-wide maximum (it reads ~0.08 of the
    # largest probe swing on 39915) and would otherwise sit at the cutoff.
    by_kind: dict[str, float] = {}
    by_family: dict[tuple[str, str], float] = {}
    for ch, swing in zip(channels, swings):
        by_kind[ch.kind] = max(by_kind.get(ch.kind, 0.0), swing)
        key = (ch.kind, ch.family)
        by_family[key] = max(by_family.get(key, 0.0), swing)
    statuses = []
    for ch, fit, swing in zip(channels, fits, swings):
        family_max, kind_max = by_family[(ch.kind, ch.family)], by_kind[ch.kind]
        drive = swing / family_max if family_max > 0 else 0.0
        if kind_max > 0 and swing / kind_max < MIN_KIND_RELATIVE_DRIVE:
            drive = 0.0
        statuses.append(
            (drive, classify(
                fit,
                relative_drive=drive,
                min_correlation=min_correlation,
                gain_tolerance=gain_tolerance,
                min_relative_drive=min_relative_drive,
            ))
        )
    family_gains: dict[str, list[float]] = {}
    for ch, fit, (_drive, status) in zip(channels, fits, statuses):
        if status in ("consistent", "gain_off") and fit.gain > 0:
            family_gains.setdefault(ch.family, []).append(fit.gain)
    built = []
    for ch, mask, fit, (drive, status) in zip(channels, masks, fits, statuses):
        gains = family_gains.get(ch.family) or []
        reference = float(np.median(gains)) if len(gains) >= 3 else float("nan")
        usable = np.asarray(ch.usable, dtype=bool)[mask]
        swap = None
        if status in ("sign_inverted", "gain_off", "uncorrelated"):
            swap = _swap_candidate(
                ch, fit, channels, mask, gain_tolerance=gain_tolerance, margin=swap_margin
            )
        built.append(
            ChannelMapping(
                kind=ch.kind,
                index=int(ch.index),
                name=str(ch.name),
                family=str(ch.family),
                r=float(ch.r),
                z=float(ch.z),
                status=status,
                fit=fit,
                relative_drive=float(drive),
                family_relative_gain=float(fit.gain / reference) if reference > 0 else float("nan"),
                validity_fraction=float(usable.mean()) if usable.size else float("nan"),
                swap=swap,
            )
        )
    return MappingCheck(
        window=(lo, hi),
        window_end_source=window_end_source,
        channels=tuple(built),
        settings={
            "min_correlation": float(min_correlation),
            "gain_tolerance": float(gain_tolerance),
            "min_relative_drive": float(min_relative_drive),
            "swap_margin": float(swap_margin),
        },
    )


def vacuum_mapping_check(
    ods: Any,
    *,
    window: tuple[float, float] | None = None,
    **thresholds: float,
) -> MappingCheck:
    """Judge every magnetic channel's mapping on one shot's vacuum window.

    *ods* must carry ``pf_active``, ``pf_passive`` (the eddy-stage wall
    currents) and the mapped ``magnetics``. ``window`` overrides
    :func:`vacuum_mapping_window`. Every channel with finite, non-constant
    data is checked whatever its validity, so a channel the diagnostics stage
    already condemned is still judged (and reported if it is in fact fine).
    Keyword ``thresholds`` go to :func:`check_channels`.
    """
    from dataclasses import replace

    from vaft.omas.vacuum_magnetics import FLUX_LOOP, synthetic_vacuum_magnetics
    from vaft.validation.imas import validity_mask

    if window is None:
        start, end, source = vacuum_mapping_window(ods)
    else:
        start, end, source = float(window[0]), float(window[1]), "given"
    channels = synthetic_vacuum_magnetics(
        ods,
        per_family=None,
        window=(start, end),
        min_validity=VALIDITY_INVALID,
    )
    # Selected with the floor at INVALID so condemned channels are judged too;
    # the validity reported next to each verdict is the ordinary VALID floor.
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
    return check_channels(channels, (start, end), window_end_source=source, **thresholds)


__all__ = [
    "MAPPING_CHECK_SCHEMA",
    "STATUSES",
    "ChannelMapping",
    "GainFit",
    "MappingCheck",
    "SwapCandidate",
    "check_channels",
    "classify",
    "fit_gain",
    "vacuum_mapping_check",
    "vacuum_mapping_window",
]
