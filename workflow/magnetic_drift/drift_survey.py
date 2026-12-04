#!/usr/bin/env python3
"""Offline survey of PF-triggered additive drift in the magnetics (#2585).

A report-only study tool, not a production stage.  Four subcommands:

``detect``
    Run :func:`vaft.validation.magnetic_drift.detect_magnetic_drift` without
    a reference on each shot and write one JSON line per shot (the check's
    record).  Slopes of healthy channels from these lines are the population
    a reference is built from.
``reference``
    Build a :class:`~vaft.validation.magnetic_drift.DriftReference` from the
    ``detect`` lines of a shot range: per channel, the slopes of channels the
    check could judge (identifiable, consistent mapping, explained by the
    model) and that the diagnostics stage kept valid over most of the window.
``holdout``
    On plasma-free shots, fit the first ``--fit`` seconds after the PF onset
    and predict later intervals with M0 (no ramp) and M1 (ramp
    extrapolated); also refit over the whole ``--horizon``.  This is the
    held-out test of whether a linear ramp estimated on a plasma shot's short
    vacuum window may be extrapolated into the plasma phase.
``postplasma``
    On plasma shots, the ramp rate implied by measured minus the fitted
    vacuum model from 10 ms after the plasma current has ended: an estimate
    of the drift that does not extrapolate, to compare with the
    vacuum-window excess slope.
``figure``
    One channel of one shot: measured, the M0/M1 fits, the residual, the fit
    support, the extrapolation interval and the candidate correction with its
    uncertainty band.

Each shot is read from a FileDB-style tree: ``ROOT/diagnostics/SHOT/output/
diagnostics.json.gz`` with the wall currents of ``ROOT/eddy/SHOT/output/
eddy.json.gz``.  Usage::

    python drift_survey.py detect --root /srv/vest.filedb/omas --shots shots.txt --output detect.jsonl
    python drift_survey.py reference detect.jsonl --first 48000 --last 49166 --output reference.json
    python drift_survey.py holdout --root ... --shots noplasma.txt --output holdout.csv
    python drift_survey.py postplasma --root ... --shots plasma.txt --reference reference.json --output late.csv
    python drift_survey.py figure --root ... --shot 49302 --channel U-01 --reference reference.json \\
        --valid-for 0.08 --output 49302_U-01.png
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np

#: Bands after the PF onset the held-out test predicts, in seconds.
HOLDOUT_BANDS = ((0.012, 0.030), (0.030, 0.060), (0.060, 0.100), (0.100, 0.200))


def _load_shot(root: Path, shot: int) -> Any:
    from vaft.omas import load

    ods = load(root / "diagnostics" / str(shot) / "output" / "diagnostics.json.gz")
    eddy = load(root / "eddy" / str(shot) / "output" / "eddy.json.gz")
    ods["pf_passive"] = eddy["pf_passive"]
    return ods


def _shots(path: Path) -> list[int]:
    return [int(token) for token in path.read_text().split()]


def _detect(args: argparse.Namespace) -> int:
    from vaft.validation.magnetic_drift import detect_magnetic_drift

    with open(args.output, "w") as out:
        for shot in _shots(args.shots):
            try:
                record = detect_magnetic_drift(_load_shot(args.root, shot), post_plasma=args.post_plasma).record()
            except Exception as exc:  # one bad shot must not end a survey
                record = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            record["shot"] = shot
            out.write(json.dumps(record, default=float) + "\n")
    return 0


def judgeable_slopes(lines: Iterable[str], first: int, last: int, min_validity: float) -> dict[str, list[float]]:
    """Per channel, the slopes a reference may be built from."""
    slopes: dict[str, list[float]] = {}
    for line in lines:
        record = json.loads(line)
        if not first <= int(record.get("shot", -1)) <= last or "channels" not in record:
            continue
        for ch in record["channels"]:
            judged_without_reference = ch["status"] == "inconclusive" and ch["reason"].startswith("no slope reference")
            if judged_without_reference and ch["validity_fraction"] > min_validity:
                slopes.setdefault(ch["name"], []).append(float(ch["slope"]))
    return slopes


def _reference(args: argparse.Namespace) -> int:
    from vaft.validation.magnetic_drift import DriftReference

    with open(args.detect) as lines:
        slopes = judgeable_slopes(lines, args.first, args.last, args.min_validity)
    source = (
        f"detect lines of shots {args.first}-{args.last}; channels judgeable without a reference "
        f"and valid over more than {args.min_validity:.0%} of the window"
    )
    reference = DriftReference.from_slopes(slopes, source=source, min_count=args.min_count)
    Path(args.output).write_text(json.dumps(reference.record(), indent=1) + "\n")
    print(f"{len(reference.channels)} channels with a reference ({len(slopes)} seen)")
    return 0


def _holdout_rows(
    ods: Any, shot: int, fit_s: float, horizon: float, bracket: tuple[float, float] | None = None
) -> list[list[Any]]:
    from vaft.omas.vacuum_magnetics import synthetic_vacuum_magnetics
    from vaft.process.signal_processing import fit_triggered_ramp
    from vaft.validation.vacuum_mapping import vacuum_mapping_window
    from vaft.validation.validity import VALIDITY_INVALID

    onset, _end, source = vacuum_mapping_window(ods)
    if source != "no_plasma":
        return []
    lo = onset - 0.003
    channels = synthetic_vacuum_magnetics(
        ods, per_family=None, window=(lo, onset + horizon), min_validity=VALIDITY_INVALID
    )
    rows = []
    for ch in channels:
        t, y, m = ch.time, np.asarray(ch.measured, float), np.asarray(ch.coil_eddy, float)
        # A bracket adds a late interval to the support, as the bracketed
        # check does after a plasma; the bands between are then interpolated.
        support = [(lo, onset + fit_s)]
        if bracket is not None:
            support.append((onset + bracket[0], onset + bracket[1]))
        fit = fit_triggered_ramp(t, y, m, onset, support=support)
        whole = fit_triggered_ramp(t, y, m, onset, support=(lo, onset + horizon))
        if not fit.finite:
            continue
        in_fit = (t >= onset) & (t < onset + fit_s)
        swing = float(np.nanmax(m[in_fit]) - np.nanmin(m[in_fit])) if in_fit.any() else float("nan")
        m0 = fit.gain0 * m + fit.offset0
        m1 = fit.gain * m + fit.offset + fit.slope * np.clip(t - onset, 0.0, None)
        row = [shot, ch.name, ch.kind, round(float(t[-1] - onset), 4), fit.slope, whole.slope, fit.gain, fit.relative_residual0, fit.relative_residual, whole.relative_residual0, whole.relative_residual, swing]
        for a, b in HOLDOUT_BANDS:
            band = (t >= onset + a) & (t < onset + b) & np.isfinite(y)
            # A band the fit saw is not held out: leave it blank.
            in_sample = any(a < end - onset and start - onset < b for start, end in support)
            if in_sample or band.sum() < 10 or not swing > 0:
                row += [float("nan")] * 3
                continue
            e0 = float(np.sqrt(np.mean((y[band] - m0[band]) ** 2)) / swing)
            e1 = float(np.sqrt(np.mean((y[band] - m1[band]) ** 2)) / swing)
            rate = float(np.polyfit(t[band], y[band] - m0[band], 1)[0])
            row += [e0, e1, rate]
        rows.append(row)
    return rows


def _holdout(args: argparse.Namespace) -> int:
    header = ["shot", "name", "kind", "record_after_onset", "slope_fit", "slope_whole", "gain_fit", "rr0_fit", "rr1_fit", "rr0_whole", "rr1_whole", "swing"]
    for a, b in HOLDOUT_BANDS:
        tag = f"{int(a * 1e3)}_{int(b * 1e3)}ms"
        header += [f"m0_error_{tag}", f"m1_error_{tag}", f"residual_rate_{tag}"]
    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        for shot in _shots(args.shots):
            try:
                rows = _holdout_rows(_load_shot(args.root, shot), shot, args.fit, args.horizon, args.bracket)
            except Exception as exc:  # one bad shot must not end a survey
                print(f"{shot}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            writer.writerows(rows)
    return 0


def _postplasma(args: argparse.Namespace) -> int:
    from vaft.omas.vacuum_magnetics import synthetic_vacuum_magnetics
    from vaft.validation.magnetic_drift import DriftReference, detect_magnetic_drift
    from vaft.validation.validity import VALIDITY_INVALID

    reference = DriftReference.from_record(json.loads(Path(args.reference).read_text())) if args.reference else None
    if args.post_plasma is not None:
        print(
            "warning: --post-plasma fits the late interval the late_rate is measured on; "
            "late_rate is then in-sample, not an independent check",
            file=sys.stderr,
        )
    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["shot", "name", "status", "slope", "excess_slope", "late_rate", "late_start", "late_end", "late_rms_over_model_rms"])
        for shot in _shots(args.shots):
            try:
                ods = _load_shot(args.root, shot)
                check = detect_magnetic_drift(ods, reference=reference, post_plasma=args.post_plasma)
                onset = check.onset_time
                ip = np.abs(np.asarray(ods["magnetics.ip.0.data"], float))
                ip_time = np.asarray(ods["magnetics.ip.0.time"], float)
                peak = int(np.argmax(ip))
                below = np.nonzero(ip[peak:] < 0.02 * ip[peak])[0]
                if not below.size:
                    continue
                ended = float(ip_time[peak + below[0]])
                vacuum = {
                    ch.name: ch
                    for ch in synthetic_vacuum_magnetics(
                        ods, per_family=None, window=(onset - 0.003, onset + args.horizon), min_validity=VALIDITY_INVALID
                    )
                }
            except Exception as exc:  # one bad shot must not end a survey
                print(f"{shot}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            for ch in check.channels:
                if ch.name not in vacuum or not ch.fit.finite:
                    continue
                v = vacuum[ch.name]
                late = (v.time >= ended + args.after_plasma) & (v.time <= onset + args.horizon)
                if late.sum() < 20:
                    continue
                x = v.time[late] - onset
                residual = v.measured[late] - (ch.fit.gain * v.coil_eddy[late] + ch.fit.offset)
                rate = float((x @ residual) / (x @ x))
                spread = float(np.std(residual - rate * x) / (np.std(v.coil_eddy[late]) + 1e-12))
                writer.writerow([shot, ch.name, ch.status, ch.fit.slope, ch.excess_slope, rate, float(x[0]), float(x[-1]), spread])
    return 0


def _figure(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from vaft.omas.vacuum_magnetics import synthetic_vacuum_magnetics
    from vaft.validation.magnetic_drift import DriftReference, correct_magnetic_drift, detect_magnetic_drift
    from vaft.validation.validity import VALIDITY_INVALID

    ods = _load_shot(args.root, args.shot)
    reference = DriftReference.from_record(json.loads(Path(args.reference).read_text())) if args.reference else None
    check = detect_magnetic_drift(ods, reference=reference, post_plasma=args.post_plasma)
    matches = [ch for ch in check.channels if ch.name.endswith(args.channel) or f"_{args.channel}_" in ch.name]
    if len(matches) != 1:
        raise SystemExit(f"--channel {args.channel!r} matches {[ch.name for ch in matches]}; need exactly one")
    (channel,) = matches
    onset, (lo, hi) = check.onset_time, check.window
    until = onset + args.valid_for
    last = max(until, check.post_plasma[1]) if check.post_plasma is not None else until
    (vac,) = [
        ch for ch in synthetic_vacuum_magnetics(ods, per_family=None, window=(lo, last + 0.02), min_validity=VALIDITY_INVALID)
        if ch.name == channel.name
    ]
    fit = channel.fit
    t, y, m = vac.time, vac.measured, vac.coil_eddy
    ramp = np.clip(t - onset, 0.0, None)
    m0 = fit.gain0 * m + fit.offset0
    m1 = fit.gain * m + fit.offset + fit.slope * ramp
    corrections = correct_magnetic_drift(ods, check, valid_for=args.valid_for, statuses=tuple(args.statuses))
    corr = [c for c in corrections if c.name == channel.name]
    ms = 1e3
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8, 6.5), height_ratios=(2, 1))
    gap_end = min(check.post_plasma[0], until) if check.post_plasma is not None else until
    gap_label = "interpolation interval" if check.post_plasma is not None else "extrapolation interval"
    for ax in (top, bottom):
        ax.axvspan((lo - onset) * ms, (hi - onset) * ms, color="0.9", label="fit support (plasma-free)")
        ax.axvspan((hi - onset) * ms, (gap_end - onset) * ms, color="#fde9c9", label=gap_label)
        if check.post_plasma is not None:
            a, b = check.post_plasma
            ax.axvspan((a - onset) * ms, (b - onset) * ms, color="0.9")
            if b < until:
                ax.axvspan((b - onset) * ms, args.valid_for * ms, color="#fde9c9")
    x = (t - onset) * ms
    top.plot(x, y * 1e3, color="k", lw=1.2, label="measured (stored)")
    top.plot(x, m * 1e3, color="0.5", lw=1, ls=":", label="vacuum prediction (coil + wall)")
    top.plot(x, m0 * 1e3, color="tab:blue", lw=1, label="M0 fit (vacuum terms only)")
    top.plot(x, m1 * 1e3, color="tab:red", lw=1, ls="--", label="M1 fit (vacuum + ramp)")
    if corr:
        c = corr[0]
        cx = (c.time - onset) * ms
        keep = (cx >= x[0]) & (cx <= x[-1])
        top.plot(cx[keep], c.corrected[keep] * 1e3, color="tab:green", lw=1.2, label="candidate correction")
        top.fill_between(cx[keep], (c.corrected - c.sigma)[keep] * 1e3, (c.corrected + c.sigma)[keep] * 1e3, color="tab:green", alpha=0.25, lw=0, label="correction ±1σ")
    top.set_ylabel("field [mT]")
    top.legend(fontsize=7, ncol=2, loc="best")
    support = (t >= lo) & (t < hi)
    if check.post_plasma is not None:
        support |= (t >= check.post_plasma[0]) & (t < check.post_plasma[1])
    bottom.plot(x, np.where(support, y - m0, np.nan) * 1e3, color="tab:blue", lw=1, label="measured − M0")
    bottom.plot(x, np.where(support, y - m1, np.nan) * 1e3, color="tab:red", lw=1, label="measured − M1")
    bottom.axhline(0, color="k", lw=0.5)
    bottom.set_ylabel("residual [mT]")
    bottom.set_xlabel("time after PF onset [ms]")
    bottom.legend(fontsize=7)
    excess = f", excess {channel.excess_slope:+.2f}±{channel.excess_sigma:.2f} T/s" if np.isfinite(channel.excess_slope) else ""
    top.set_title(f"{args.shot} {args.channel}: {channel.status}; slope {fit.slope:+.2f} T/s{excess}", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.output, dpi=130)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    post_help = "Bracket the fit: WAIT after the plasma ends, up to HORIZON after the PF onset [s]."
    p = sub.add_parser("detect")
    p.add_argument("--post-plasma", type=float, nargs=2, metavar=("WAIT", "HORIZON"), help=post_help)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shots", type=Path, required=True, help="Whitespace-separated shot numbers.")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("reference")
    p.add_argument("detect", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--min-validity", type=float, default=0.5)
    p.add_argument("--min-count", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("holdout")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shots", type=Path, required=True)
    p.add_argument("--fit", type=float, default=0.012, help="Fit support after the onset [s].")
    p.add_argument("--horizon", type=float, default=0.2, help="Prediction horizon after the onset [s].")
    p.add_argument("--bracket", type=float, nargs=2, metavar=("START", "END"), help="Also fit this interval after the onset [s].")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("postplasma")
    p.add_argument("--post-plasma", type=float, nargs=2, metavar=("WAIT", "HORIZON"), help=post_help)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shots", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--after-plasma", type=float, default=0.010, help="Wait after Ip falls below 2 %% of its peak [s].")
    p.add_argument("--horizon", type=float, default=0.2, help="Latest time after the onset used [s].")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("figure")
    p.add_argument("--post-plasma", type=float, nargs=2, metavar=("WAIT", "HORIZON"), help=post_help)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shot", type=int, required=True)
    p.add_argument("--channel", required=True, help="Probe label, e.g. U-01.")
    p.add_argument("--reference", type=Path)
    p.add_argument("--valid-for", type=float, default=0.08, help="Correction horizon after the onset [s].")
    p.add_argument("--statuses", nargs="+", default=["drift"])
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return {
        "detect": _detect,
        "reference": _reference,
        "holdout": _holdout,
        "postplasma": _postplasma,
        "figure": _figure,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
