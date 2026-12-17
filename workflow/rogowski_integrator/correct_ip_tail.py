"""Study the field-109 tail and evaluate a candidate correction (#2516).

Some high-current shots show a negative offset of order 10 kA after the
detected discharge end. The slow return toward zero constrains an effective
decay time. It does not identify the cause of the offset or establish a
hardware RC constant.

This study uses calibration-only 109 with a pre-shot offset removed.
The production comparison calls the current ``vfit_plasma_current``, which
may apply its own correction. This script does not change production.

1. **Leak inversion.** Under the single-pole approximation
   :math:`\\dot y = -K u - y/\\tau`, the ideal integral is
   :math:`y + \\tau^{-1}\\int y\\,dt` for a zero initial baseline.
   The committed summary gives a median of 1.73 s from 137 resolved
   zero-anchored post-step exponential fits on even shots. Another 59
   fits reached the upper-bound criterion. An independent exploratory
   in-pulse fit against integrated field 275 gave about 0.76 s (README).
   This script does not reproduce that estimate. The discrepancy limits
   confidence in using one time constant throughout the discharge.
2. **Step removal.** :math:`S` is the mean of the leak-corrected trace 30-80 ms
   after the discharge end. It is subtracted from the discharge end onward.
   This assumes zero post-discharge current and could erase a real residual.

Odd shots are held out of the decay fit. Each still supplies its own S.
The later window (80 ms after the end to 10 ms before the record ends)
tests residual mean and RMS about zero. Improvement cannot independently
verify the zero-current assumption or the physical mechanism. The maximum
pre-end change measures the effect of leak inversion alone.

Usage (live VEST SQL)::

    PYTHONPATH=$PWD python workflow/rogowski_integrator/correct_ip_tail.py \\
        --shots 44795-49289 --min-peak-ka 30 \\
        --cache /tmp/ip_tail.json --figures /tmp/ip_tail_figures
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from vaft.database import raw as raw_db
from vaft.machine_mapping import magnetics as mag

#: Pre-shot window for the 109 offset [s]. 109 is a 0-1 s slow record. Events
#: appear in the fast 275 record from 0.2675 s, so the window stops at 0.26 s.
PRESHOT_WINDOW_S = (0.20, 0.26)
#: The leak integral starts where the offset is known.
LEAK_T0_S = PRESHOT_WINDOW_S[0]
#: Discharge end: first sample after the peak below this fraction of it.
END_FRACTION = 0.05
#: Window after the end for the step S [s], and the disjoint flatness window.
#: The step window starts 30 ms after the end because a few-kA transient sits
#: about 13 ms after it on many shots (origin not identified; a PF switching
#: event is one candidate).
STEP_WINDOW_S = (0.030, 0.080)
FLAT_WINDOW_S = (0.080, None)  # to the end of the record, minus a margin
RECORD_END_MARGIN_S = 0.01
#: Survey pre-filter on the 109 excursion [V]; see :func:`candidate_shots`.
MIN_109_EXCURSION_V = 0.25
#: Upper bound of the decay fit [s]; a fit at the bound is "no decay seen".
TAU_FIT_MAX_S = 100.0
#: Decay fit for tau starts this long after the end [s].
TAU_FIT_START_S = 0.010


# --------------------------------------------------------------------------
# pure functions (tested offline)


def leak_inverse(t: np.ndarray, y: np.ndarray, tau_s: float, t0: float = LEAK_T0_S) -> np.ndarray:
    """``y + (1/tau) * int_{t0}^{t} y dt``, zero before ``t0``.

    The input of a leaky integrator, :math:`\\dot y = -K u - y/\\tau`,
    integrates ideally to exactly this. ``y`` must already have its pre-shot
    offset removed: a constant offset would otherwise be integrated into a
    ramp.
    """
    out = y.astype(float).copy()
    if not math.isfinite(tau_s) or tau_s <= 0:
        return out
    after = t >= t0
    tt, yy = t[after], y[after]
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (yy[1:] + yy[:-1]) * np.diff(tt))])
    out[after] = yy + integral / tau_s
    return out


def discharge_end(t: np.ndarray, ip: np.ndarray) -> tuple[int, int] | None:
    """``(peak index, end index)``, or ``None`` if the trace never comes down."""
    k = int(np.argmax(ip))
    if ip[k] <= 0:
        return None
    below = np.where((np.arange(ip.size) > k) & (ip < END_FRACTION * ip[k]))[0]
    return (k, int(below[0])) if below.size else None


def window_mean(t: np.ndarray, y: np.ndarray, t_ref: float, bounds) -> float:
    lo, hi = bounds
    hi = (t[-1] - RECORD_END_MARGIN_S - t_ref) if hi is None else hi
    m = (t >= t_ref + lo) & (t < t_ref + hi)
    return float(y[m].mean()) if m.any() else math.nan


def window_rms_about_zero(t: np.ndarray, y: np.ndarray, t_ref: float, bounds) -> float:
    lo, hi = bounds
    hi = (t[-1] - RECORD_END_MARGIN_S - t_ref) if hi is None else hi
    m = (t >= t_ref + lo) & (t < t_ref + hi)
    return float(np.sqrt(np.mean(y[m] ** 2))) if m.any() else math.nan


def remove_step(t: np.ndarray, y: np.ndarray, t_end: float) -> tuple[np.ndarray, float]:
    """Subtract the post-end step ``S`` from ``t_end`` onward. Returns (trace, S)."""
    step = window_mean(t, y, t_end, STEP_WINDOW_S)
    out = y.copy()
    if math.isfinite(step):
        out[t >= t_end] -= step
    return out, step


def fit_decay_tau(t: np.ndarray, ip: np.ndarray, t_end: float) -> float:
    """Time constant of a zero-anchored exponential fitted after ``t_end`` [s]."""
    m = (t > t_end + TAU_FIT_START_S) & (t < t[-1] - RECORD_END_MARGIN_S)
    if m.sum() < 50:
        return math.nan
    start = float(np.mean(ip[m][:25]))
    if start >= 0:
        return math.nan  # no negative tail to follow

    def model(tt, s, tau):
        return s * np.exp(-(tt - t_end) / tau)

    try:
        (_s, tau), _ = curve_fit(
            model, t[m], ip[m], p0=(start, 2.0), bounds=([-1e7, 0.05], [0.0, TAU_FIT_MAX_S])
        )
    except (RuntimeError, ValueError):
        return math.nan
    # At the bound the tail did not decay within the record: no time
    # constant is identified (about a third of the fits).
    return float(tau) if tau < 0.99 * TAU_FIT_MAX_S else math.inf


# --------------------------------------------------------------------------
# data


def load_shot(shot: int) -> dict:
    """Calibration-only and production Ip for one shot, current-positive [A]."""
    t, calibrated = mag.vest_plasma_rogowski_current(shot)
    _, _, _, sign_config = mag._plasma_processing_for_shot(shot)
    sign = float(sign_config["multiply"])
    pre = (t >= PRESHOT_WINDOW_S[0]) & (t < PRESHOT_WINDOW_S[1])
    ip_cal = (calibrated - calibrated[pre].mean()) * sign
    tp, ip_prod = mag.vfit_plasma_current(shot)
    if tp.size != t.size or not np.allclose(tp, t):
        # anti-alias: production is computed on the same 109 slow grid; this
        # only re-times it if a revision ever changes that.
        ip_prod = np.interp(t, tp, ip_prod)
    return {"shot": shot, "t": t, "ip_cal": ip_cal, "ip_prod": ip_prod}


def correct(data: dict, tau_s: float) -> dict | None:
    t, ip_cal = data["t"], data["ip_cal"]
    ends = discharge_end(t, ip_cal)
    if ends is None:
        return None
    k_peak, k_end = ends
    t_end = float(t[k_end])
    leak = leak_inverse(t, ip_cal, tau_s)
    final, step = remove_step(t, leak, t_end)
    pre_end = t < t_end
    return {
        **data,
        "leak": leak,
        "final": final,
        "t_end": t_end,
        "peak_a": float(ip_cal[k_peak]),
        "step_a": step,
        "max_pre_end_change_a": float(np.max(np.abs(leak[pre_end] - ip_cal[pre_end]))),
    }


def metrics(c: dict) -> dict:
    t, t_end = c["t"], c["t_end"]
    out = {
        "shot": c["shot"],
        "peak_ka": c["peak_a"] / 1e3,
        "t_end_s": t_end,
        "step_ka": c["step_a"] / 1e3,
        "max_pre_end_change_ka": c["max_pre_end_change_a"] / 1e3,
    }
    for name in ("ip_prod", "ip_cal", "leak", "final"):
        out[f"tail_{name}_ka"] = window_mean(t, c[name], t_end, STEP_WINDOW_S) / 1e3
        out[f"flat_mean_{name}_ka"] = window_mean(t, c[name], t_end, FLAT_WINDOW_S) / 1e3
        out[f"flat_rms_{name}_ka"] = window_rms_about_zero(t, c[name], t_end, FLAT_WINDOW_S) / 1e3
    return out


# --------------------------------------------------------------------------
# driver


def _parse_range(text: str) -> tuple[int, int]:
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def candidate_shots(lo: int, hi: int, table: Path) -> list[int]:
    """Shots that can carry a discharge, from the field-275 survey table.

    Shots with a 275 row were examined there: keep those whose 109 record is
    active with an excursion of at least ``MIN_109_EXCURSION_V`` (below about
    25 kA at the 1e-5 calibration, half that at 2e-5). Shots without a 275 row
    were not examined and are all kept.
    """
    import csv

    keep = []
    with table.open() as handle:
        for row in csv.DictReader(handle):
            shot = int(row["shot"])
            if not lo <= shot <= hi:
                continue
            if row["status_109"] == "not_examined":
                keep.append(shot)
            elif row["status_109"] == "active":
                excursion = float(row["max_109_v"]) - float(row["min_109_v"])
                if excursion >= MIN_109_EXCURSION_V:
                    keep.append(shot)
    return keep


def plot_shots(results: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.6 * n), squeeze=False)
    for row, c in zip(axes, results):
        t = c["t"]
        for ax, (lo, hi) in zip(row, ((0.26, 0.99), (c["t_end"] - 0.02, c["t_end"] + 0.25))):
            m = (t >= lo) & (t <= hi)
            ax.plot(t[m], c["ip_prod"][m] / 1e3, lw=1.0, label="production magnetics.ip")
            ax.plot(t[m], c["ip_cal"][m] / 1e3, lw=1.0, label="109 calibration-only")
            ax.plot(t[m], c["leak"][m] / 1e3, lw=0.9, ls="--", label="+ leak inversion")
            ax.plot(t[m], c["final"][m] / 1e3, lw=1.2, color="k", label="+ step removal")
            ax.axhline(0, color="0.5", lw=0.5)
            ax.axvline(c["t_end"], color="0.7", lw=0.5, ls=":")
            ax.set_ylabel("Ip [kA]")
        row[0].set_title(f"shot {c['shot']}: peak {c['peak_a']/1e3:.0f} kA, step S = {c['step_a']/1e3:.1f} kA",
                         fontsize=9, loc="left")
        row[1].set_title("post-discharge (zoom)", fontsize=9, loc="left")
        row[1].set_ylim(-max(15, 1.6 * abs(c["step_a"]) / 1e3), max(15, 1.6 * abs(c["step_a"]) / 1e3))
    axes[0][0].legend(fontsize=7, loc="upper right")
    axes[-1][0].set_xlabel("t [s]")
    axes[-1][1].set_xlabel("t [s]")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_population(rows: list[dict], tau_s: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    peak = np.array([r["peak_ka"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, label in (("ip_prod", "production"), ("ip_cal", "109 calibration-only"),
                        ("leak", "+ leak inversion"), ("final", "+ step removal")):
        tail = np.array([r[f"tail_{name}_ka"] for r in rows])
        flat = np.array([r[f"flat_mean_{name}_ka"] for r in rows])
        if name != "final":
            axes[0].scatter(peak, tail, s=4, alpha=0.4, label=label)
        axes[1].scatter(peak, flat, s=4, alpha=0.4, label=label)
    axes[0].set_title("post-discharge offset, 30-80 ms after end\n(what step removal zeroes by construction)", fontsize=9)
    axes[1].set_title("held-out flatness: mean 80 ms - end of record\n(disjoint from the step window)", fontsize=9)
    step = np.array([r["step_ka"] for r in rows])
    axes[2].scatter(peak, step, s=4, alpha=0.5, color="k")
    axes[2].set_title(f"fitted step S (tau = {tau_s:.2f} s)", fontsize=9)
    # a handful of glitched records (spikes read as the peak) would set the
    # scale; clip the view and say how many points fall outside it
    lo, hi = -50.0, 30.0
    shown = [np.array([r[f"tail_{n}_ka"] for r in rows]) for n in ("ip_prod", "ip_cal", "leak")]
    shown_flat = [np.array([r[f"flat_mean_{n}_ka"] for r in rows])
                  for n in ("ip_prod", "ip_cal", "leak", "final")]
    for ax, groups in zip(axes, (shown, shown_flat, [step])):
        values = np.concatenate(groups)
        outside = int(np.sum(np.isfinite(values) & ((values < lo) | (values > hi))))
        ax.set_ylim(lo, hi)
        if outside:
            ax.text(0.98, 0.02, f"{outside} points outside view", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7, color="0.4")
    for ax in axes:
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_xlabel("peak Ip, calibration-only [kA]")
        ax.set_ylabel("[kA]")
    axes[0].legend(fontsize=7, markerscale=3)
    axes[1].legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def _binned(rows: list[dict], key: str, edges=(30, 100, 150, 200, 250, 1000)) -> list[dict]:
    peak = np.array([r["peak_ka"] for r in rows])
    out = []
    for lo, hi in itertools.pairwise(edges):
        m = (peak >= lo) & (peak < hi)
        vals = np.array([rows[i][key] for i in np.where(m)[0]])
        vals = vals[np.isfinite(vals)]
        if vals.size:
            out.append({"peak_ka": [lo, hi], "n": int(vals.size),
                        "median": round(float(np.median(vals)), 2),
                        "iqr": [round(float(q), 2) for q in np.percentile(vals, [25, 75])]})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shots", required=True)
    parser.add_argument("--survey", type=Path,
                        default=Path(__file__).with_name("field_275_survey.csv"))
    parser.add_argument("--min-peak-ka", type=float, default=30.0)
    parser.add_argument("--tau-min-peak-ka", type=float, default=180.0,
                        help="only shots this large carry a tail long enough to fit tau")
    parser.add_argument("--cache", type=Path, help="JSON of per-shot metrics and tau fits")
    parser.add_argument("--figures", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--plot-shots", default="",
                        help="plot only the listed shot numbers (comma-separated). No automatic selection.")
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)
    raw_db.init_pool()

    lo, hi = _parse_range(args.shots)
    shots = candidate_shots(lo, hi, args.survey)

    # pass 1: tau from even shots' decays
    cache = json.loads(args.cache.read_text()) if args.cache and args.cache.exists() else {}
    taus = cache.setdefault("tau_fits", {})
    for shot in shots:
        if shot % 2 or str(shot) in taus:
            continue
        try:
            data = load_shot(shot)
        except Exception:  # noqa: BLE001 - pragma: no cover - live data
            taus[str(shot)] = None
            continue
        ends = discharge_end(data["t"], data["ip_cal"])
        if ends is None or data["ip_cal"][ends[0]] < args.tau_min_peak_ka * 1e3:
            taus[str(shot)] = None
            continue
        taus[str(shot)] = fit_decay_tau(data["t"], data["ip_cal"], float(data["t"][ends[1]]))
    if args.cache:
        args.cache.write_text(json.dumps(cache))
    def resolved(v):
        return v is not None and math.isfinite(v) and v < 0.99 * TAU_FIT_MAX_S

    taus_here = [v for k, v in taus.items() if int(k) in set(shots)]
    fitted = np.array([v for v in taus_here if resolved(v)])
    no_decay = sum(1 for v in taus_here if v is not None and not math.isnan(v) and not resolved(v))
    tau_s = float(np.median(fitted))

    # pass 2: correct every shot, validate on odd shots
    # rows corrected with another tau (an earlier run on fewer even shots)
    # must not be mixed into this summary
    if cache.get("rows_tau_s") != tau_s:
        cache["rows"] = {}
    cache["rows_tau_s"] = tau_s
    rows = cache.setdefault("rows", {})
    keep_for_plot: dict[int, dict] = {}
    plot_list = [int(s) for s in args.plot_shots.split(",") if s.strip()]
    for shot in shots:
        if str(shot) in rows and shot not in plot_list:
            continue
        try:
            data = load_shot(shot)
        except Exception:  # noqa: BLE001 - pragma: no cover - live data
            rows[str(shot)] = None
            continue
        c = correct(data, tau_s)
        if c is None or c["peak_a"] < args.min_peak_ka * 1e3:
            rows[str(shot)] = None
            continue
        rows[str(shot)] = metrics(c)
        if shot in plot_list:
            keep_for_plot[shot] = c
    if args.cache:
        args.cache.write_text(json.dumps(cache))

    in_range = {str(s) for s in shots}
    valid = [r for k, r in rows.items() if r is not None and k in in_range]
    held_out = [r for r in valid if r["shot"] % 2]
    summary = {
        "tau_s": round(tau_s, 3),
        "tau_fits_n": int(fitted.size),
        "tau_no_decay_n": int(no_decay),
        "tau_iqr_s": [round(float(q), 3) for q in np.percentile(fitted, [25, 75])],
        "shots_corrected": len(valid),
        "held_out_n": len(held_out),
        "held_out_by_peak": {
            key: _binned(held_out, key)
            for key in (
                "tail_ip_prod_ka", "tail_ip_cal_ka", "tail_leak_ka", "step_ka",
                "flat_mean_ip_prod_ka", "flat_mean_ip_cal_ka", "flat_mean_leak_ka", "flat_mean_final_ka",
                "flat_rms_ip_cal_ka", "flat_rms_final_ka", "max_pre_end_change_ka",
            )
        },
    }
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))

    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        plot_population(held_out, tau_s, args.figures / "ip_tail_population.png")
        if keep_for_plot:
            plot_shots([keep_for_plot[s] for s in plot_list if s in keep_for_plot],
                       args.figures / "ip_tail_shots.png",
                       f"held-out shots, tau = {tau_s:.2f} s from even shots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
