"""Hybrid plasma-current reconstruction from fields 109 and 275 (#2516).

**Study script, not production.** ``magnetics.ip`` is unchanged.

The two channels fail in different places:

| phase | 109 (analog integral, 25 kHz) | 275 (raw dI/dt, 2 MHz) |
| --- | --- | --- |
| pre-discharge | offset | offset (adaptive quiet window) |
| ramp-up / flat-top | leak-corrected | digital integral, where unsaturated |
| quench | possible integrator saturation | ADC / front-end saturation |
| post-discharge | slow decay, step | integral residual |

The reconstruction runs on the 275 grid (0.26-0.36 s):

* ``J(t) = G * int(v275 - b) * unsat dt``: the 275 integral over unsaturated
  samples only. ``b`` comes from the adaptive quiet window. ``G`` [A/(V s)]
  is fitted per shot to leak-corrected 109 over the ramp and flat-top only,
  on 1 ms bins that contain no saturated sample.
* Saturated stretches closer than ``CLUSTER_GAP_S`` are merged into clusters.
  Across each cluster, the hybrid takes the jump of ``(109 - J)``. That jump
  is measured as the difference of window means just before and after the
  cluster, not by point interpolation: the 109 record carries aliased
  pickup of 10-30 kA, which a point value would pass straight through.
* After the 275 record, the hybrid continues as leak-corrected 109 plus the
  offset between the two at the end of the 275 record.

**Why this matters.** The post-discharge level of the hybrid comes from 275,
not from an assumption that the current is zero after the discharge. Comparing
it with 109 locates the step:

* the step forms where 275 is reliable: the hybrid returns to about zero
  while 109 does not, so the step is in the 109 path and the hybrid removes
  it;
* the step forms inside clusters: the hybrid inherits it. Both channels are
  unreliable there, so the shot is reported as unresolved, not corrected.

A step that forms in 109 after the 275 record ends (about 0.357 s) is also
inherited, through the handover offset, so this test only covers steps that
form before the handover window. ``leak_minus_hybrid_ka`` (109 minus hybrid,
30-80 ms after the end) and ``cluster_jump_sum_ka`` (the 109 jumps the hybrid
took across clusters from the peak on) are the per-shot quantities.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import itertools

import correct_ip_tail as ct
import survey_field_275 as sv

from vaft.database import raw as raw_db

#: Saturated samples are widened by this much on each side [s]: the front end
#: recovers over a few microseconds after leaving the rail.
SAT_DILATE_S = 5e-6
#: Saturated stretches closer than this are one cluster [s].
CLUSTER_GAP_S = 1e-3
#: Window on each side of a cluster for the jump of (109 - J) [s].
BRACKET_S = 5e-4
#: Gain fit: 1 ms bins between the end of the quiet window and the peak.
GAIN_BIN_S = 1e-3
#: End of the 275 record used for the hand-over to 109 [s before its end].
HANDOVER_S = (0.008, 0.003)


# --------------------------------------------------------------------------
# pure functions (tested offline)


def saturation_mask(values: np.ndarray, lsb: float, rails: tuple[float, float] | None,
                    dt: float) -> np.ndarray:
    if rails is None:
        return np.zeros(values.size, dtype=bool)
    hit = (values <= rails[0] + 0.5 * lsb) | (values >= rails[1] - 0.5 * lsb)
    widen = max(1, round(SAT_DILATE_S / dt))
    if hit.any():
        hit = np.convolve(hit.astype(float), np.ones(2 * widen + 1), mode="same") > 0
    return hit


def clusters(t: np.ndarray, mask: np.ndarray) -> list[tuple[int, int]]:
    """``[(first, last)]`` sample indices of merged saturated stretches."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if t[i] - t[out[-1][1]] <= CLUSTER_GAP_S:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a, b) for a, b in out]


def unsaturated_integral(t: np.ndarray, v: np.ndarray, offset: float,
                         mask: np.ndarray) -> np.ndarray:
    """``int (v - offset) dt`` over unsaturated samples only [V s]."""
    integrand = np.where(mask, 0.0, v - offset)
    return np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(t))])


def fit_gain(t: np.ndarray, j_volt_s: np.ndarray, mask: np.ndarray, t109: np.ndarray,
             ip109: np.ndarray, t_lo: float, t_hi: float) -> tuple[float, float, int]:
    """``G`` and offset of ``ip109 ~ c + G * J`` on clean 1 ms bins in ``[t_lo, t_hi]``.

    Returns ``(G, R^2, bins used)``.
    """
    edges = np.arange(t_lo, t_hi + 1e-12, GAIN_BIN_S)
    xs, ys = [], []
    for a, b in itertools.pairwise(edges):
        fast = (t >= a) & (t < b)
        slow = (t109 >= a) & (t109 < b)
        if fast.sum() < 10 or slow.sum() < 3 or mask[fast].any():
            continue
        xs.append(j_volt_s[fast].mean())
        ys.append(ip109[slow].mean())
    if len(xs) < 5:
        return math.nan, math.nan, len(xs)
    x, y = np.array(xs), np.array(ys)
    design = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    total = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / total if total > 0 else math.nan
    return float(coef[1]), r2, len(xs)


def stitch(t: np.ndarray, j_amp: np.ndarray, t109: np.ndarray, ip109: np.ndarray,
           spans: list[tuple[int, int]]) -> tuple[np.ndarray, list[float]]:
    """Hybrid on the fast grid: ``J`` plus the jump of ``(109 - J)`` across each cluster.

    Inside a cluster the jump is ramped linearly. Returns (hybrid, jumps [A]).
    """
    resid = np.interp(t, t109, ip109) - j_amp  # (109 - J) on the fast grid
    hybrid = j_amp.copy()
    jumps: list[float] = []
    for a, b in spans:
        before = (t >= t[a] - BRACKET_S) & (t < t[a])
        after = (t > t[b]) & (t <= t[b] + BRACKET_S)
        if not before.any() or not after.any():
            jumps.append(math.nan)
            continue
        jump = float(resid[after].mean() - resid[before].mean())
        jumps.append(jump)
        ramp = np.zeros_like(t)
        inside = slice(a, b + 1)
        ramp[inside] = np.linspace(0.0, jump, b + 1 - a)
        ramp[b + 1:] = jump
        hybrid += ramp
    return hybrid, jumps


def cluster_bound_test(t: np.ndarray, v: np.ndarray, offset: float, gain: float,
                       rails: tuple[float, float], lsb: float, t109: np.ndarray,
                       ip109: np.ndarray, spans: list[tuple[int, int]]) -> list[dict]:
    """Inequality test of 109 inside each saturated cluster.

    A clipped sample is a lower bound on ``|v|``. With the clipped samples kept
    at their recorded value, ``Jc = G * int(v - b) dt`` is therefore a bound on
    the true current change across a cluster *whose saturation has one sign*:

    * positive-only saturation: true change >= ``Jc`` change;
    * negative-only saturation: true change <= ``Jc`` change.

    ``excess`` is the jump of ``(109 - Jc)`` across the cluster, from window
    means. A faithful 109 has ``excess >= 0`` (positive-only) or
    ``excess <= 0`` (negative-only). ``sigma`` is the spread of
    ``(109 - Jc)`` in the bracket windows over sqrt(2). It is conservative,
    because the 109 aliasing is correlated noise. A violation beyond
    ``3 sigma`` means 109 lost area that 275 shows had to be there. Clusters
    saturated on both sides bound nothing and are reported as ``mixed``.
    """
    jc = gain * np.concatenate([[0.0], np.cumsum(0.5 * ((v - offset)[1:] + (v - offset)[:-1]) * np.diff(t))])
    resid = np.interp(t, t109, ip109) - jc
    pos = v >= rails[1] - 0.5 * lsb
    neg = v <= rails[0] + 0.5 * lsb
    out = []
    for a, b in spans:
        before = (t >= t[a] - BRACKET_S) & (t < t[a])
        after = (t > t[b]) & (t <= t[b] + BRACKET_S)
        if not before.any() or not after.any():
            continue
        n_pos, n_neg = int(pos[a:b + 1].sum()), int(neg[a:b + 1].sum())
        excess = float(resid[after].mean() - resid[before].mean())
        sigma = float(np.sqrt(0.5 * (resid[before].var() + resid[after].var())))
        kind = "positive" if n_neg == 0 and n_pos else "negative" if n_pos == 0 and n_neg else "mixed"
        if kind == "positive":
            verdict = "violated" if excess < -3 * sigma else "satisfied"
        elif kind == "negative":
            verdict = "violated" if excess > 3 * sigma else "satisfied"
        else:
            verdict = "no_bound"
        out.append({"t0": float(t[a]), "t1": float(t[b]), "n_pos": n_pos, "n_neg": n_neg,
                    "kind": kind, "excess_a": excess, "sigma_a": sigma, "verdict": verdict})
    return out


# --------------------------------------------------------------------------
# per shot


def reconstruct(shot: int, tau_s: float) -> dict:
    data = ct.load_shot(shot)
    t109, ip_cal = data["t"], data["ip_cal"]
    leak = ct.leak_inverse(t109, ip_cal, tau_s)
    ends = ct.discharge_end(t109, ip_cal)
    if ends is None:
        raise ValueError("no discharge end")
    k_peak, k_end = ends
    t_peak, t_end = float(t109[k_peak]), float(t109[k_end])

    t, v = sv._load(shot, sv.RAW_FIELD)
    row = sv.ShotRow(shot=shot)
    sv.describe_275(row, t, v)
    if row.status_275 != "active":
        raise ValueError(f"275 {row.status_275}")
    quiet, _ = sv.quiet_mask(t, v)
    offset = float(v[quiet].mean())
    dt = (t[-1] - t[0]) / (t.size - 1)
    mask = saturation_mask(v, row.lsb_275_v, sv.RAILS_275_V.get(row.adc_range_275), dt)
    j_vs = unsaturated_integral(t, v, offset, mask)

    t_gain_lo = float(t[quiet][-1]) + 2e-3
    gain, gain_r2, bins = fit_gain(t, j_vs, mask, t109, leak, t_gain_lo, t_peak)
    if not math.isfinite(gain):
        raise ValueError("gain not identifiable")
    # anchor J to leak-corrected 109 at the end of the quiet window
    q109 = (t109 >= t[quiet][0]) & (t109 <= t[quiet][-1])
    j_amp = gain * j_vs + float(leak[q109].mean() if q109.any() else 0.0)
    spans = clusters(t, mask)
    hybrid_fast, jumps = stitch(t, j_amp, t109, leak, spans)
    rails = sv.RAILS_275_V.get(row.adc_range_275)
    bounds = (cluster_bound_test(t, v, offset, gain, rails, row.lsb_275_v, t109, leak, spans)
              if rails is not None else [])
    in_quench = (t >= t_peak - 2e-3) & (t <= t_end + 2e-3)
    pos_q = int(np.sum(in_quench & (v >= rails[1] - 0.5 * row.lsb_275_v))) if rails else 0
    neg_q = int(np.sum(in_quench & (v <= rails[0] + 0.5 * row.lsb_275_v))) if rails else 0

    # hand over to 109 after the 275 record
    lo, hi = t[-1] - HANDOVER_S[0], t[-1] - HANDOVER_S[1]
    hf = (t >= lo) & (t <= hi)
    hs = (t109 >= lo) & (t109 <= hi)
    handover = float(hybrid_fast[hf].mean() - leak[hs].mean())
    hybrid = leak + handover  # 109 grid, offset carried forward
    on_fast = (t109 >= t[0]) & (t109 <= t[-1])
    hybrid[on_fast] = np.interp(t109[on_fast], t, hybrid_fast)
    hybrid[t109 < t[0]] = leak[t109 < t[0]]

    # where does the 109 step form? difference (109 - hybrid) right after the end
    after_end = ct.window_mean(t109, leak - hybrid, t_end, ct.STEP_WINDOW_S)
    cluster_part = float(np.nansum([j for (a, b), j in zip(spans, jumps)
                                    if t[a] >= t_peak - 2e-3])) if spans else 0.0
    return {
        **data, "leak": leak, "hybrid": hybrid, "t_fast": t, "hybrid_fast": hybrid_fast,
        "j_amp": j_amp, "mask": mask, "spans": spans, "jumps": jumps,
        "t_peak": t_peak, "t_end": t_end, "peak_a": float(ip_cal[k_peak]),
        "gain": gain, "gain_r2": gain_r2, "gain_bins": bins, "adc_range": row.adc_range_275,
        "handover_a": handover, "leak_minus_hybrid_a": after_end, "cluster_jump_sum_a": cluster_part,
        "sat_frac": float(mask.mean()), "bounds": bounds,
        "sat_pos_quench": pos_q, "sat_neg_quench": neg_q,
        "sat_quench_s": float(np.sum(mask & in_quench) * dt),
    }


def metrics(r: dict) -> dict:
    t, t_end = r["t"], r["t_end"]
    out = {
        "shot": r["shot"], "peak_ka": r["peak_a"] / 1e3, "adc_range": r["adc_range"],
        "gain_a_per_vs": r["gain"], "gain_r2": r["gain_r2"], "gain_bins": r["gain_bins"],
        "clusters": len(r["spans"]), "sat_frac": r["sat_frac"],
        "cluster_jump_sum_ka": r["cluster_jump_sum_a"] / 1e3,
        "leak_minus_hybrid_ka": r["leak_minus_hybrid_a"] / 1e3,
        "sat_pos_quench": r["sat_pos_quench"], "sat_neg_quench": r["sat_neg_quench"],
        "sat_quench_us": r["sat_quench_s"] * 1e6,
        "bounds": [{**b, "excess_ka": b["excess_a"] / 1e3, "sigma_ka": b["sigma_a"] / 1e3}
                   for b in r["bounds"]],
    }
    for name in ("ip_prod", "ip_cal", "leak", "hybrid"):
        out[f"tail_{name}_ka"] = ct.window_mean(t, r[name], t_end, ct.STEP_WINDOW_S) / 1e3
        out[f"flat_mean_{name}_ka"] = ct.window_mean(t, r[name], t_end, ct.FLAT_WINDOW_S) / 1e3
    return out


def plot(results: list[dict], path: Path, tau_s: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(results), 2, figsize=(13, 2.8 * len(results)), squeeze=False)
    for row, r in zip(axes, results):
        t = r["t"]
        for ax, (lo, hi) in zip(row, ((0.26, 0.99), (r["t_peak"] - 0.006, r["t_end"] + 0.04))):
            m = (t >= lo) & (t <= hi)
            ax.plot(t[m], r["ip_prod"][m] / 1e3, lw=0.9, label="production magnetics.ip")
            ax.plot(t[m], r["leak"][m] / 1e3, lw=0.9, label="109, leak-corrected")
            mf = (r["t_fast"] >= lo) & (r["t_fast"] <= hi)
            ax.plot(r["t_fast"][mf], r["j_amp"][mf] / 1e3, lw=0.6, alpha=0.7,
                    label="275 integral, unsaturated only")
            ax.plot(t[m], r["hybrid"][m] / 1e3, lw=1.3, color="k", label="hybrid 109+275")
            for a, b in r["spans"]:
                ta, tb = r["t_fast"][a], r["t_fast"][b]
                if tb >= lo and ta <= hi:
                    ax.axvspan(ta, tb, color="r", alpha=0.12, lw=0)
            ax.axhline(0, color="0.5", lw=0.5)
            ax.set_ylabel("Ip [kA]")
        row[0].set_title(
            f"shot {r['shot']} ({r['adc_range']}): peak {r['peak_a']/1e3:.0f} kA, "
            f"109 tail {ct.window_mean(t, r['leak'], r['t_end'], ct.STEP_WINDOW_S)/1e3:.1f} kA, "
            f"hybrid tail {ct.window_mean(t, r['hybrid'], r['t_end'], ct.STEP_WINDOW_S)/1e3:.1f} kA",
            fontsize=9, loc="left")
        row[1].set_title("quench (red: 275 saturated, filled from 109)", fontsize=9, loc="left")
    axes[0][0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"hybrid reconstruction, leak tau = {tau_s:.2f} s", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def summarize(rows: list[dict]) -> dict:
    """The two population questions, plus the cluster bound test.

    Q1: on shots whose 275 record never reaches a rail anywhere
    (``sat_frac == 0``, so the hybrid is the 275 integral with no 109 jump
    until the handover), does it end without the negative tail that 109
    shows? The tail window lies partly after the 275 record, where the hybrid
    is 109 plus the handover offset, so this compares 109 with 109 corrected
    by what 275 says happened up to the handover. Q2: does the 109 step track the
    amount of quench saturation in 275, also at fixed peak current?
    """
    from scipy.stats import spearmanr

    ok = [r for r in rows if "error" not in r]
    peak = np.array([r["peak_ka"] for r in ok])
    step = np.array([r["tail_leak_ka"] for r in ok])
    hyb = np.array([r["tail_hybrid_ka"] for r in ok])
    sat_us = np.array([r["sat_quench_us"] for r in ok])
    sat_any = np.array([r["sat_frac"] for r in ok]) > 0
    sat_pos = np.array([r["sat_pos_quench"] for r in ok])
    sat_neg = np.array([r["sat_neg_quench"] for r in ok])

    def stats(x):
        return {"n": int(x.size), "median": round(float(np.median(x)), 2),
                "iqr": [round(float(q), 2) for q in np.percentile(x, [25, 75])]} if x.size else None

    def rho(x, y):
        return round(float(spearmanr(x, y).correlation), 3) if x.size > 10 else None

    bins = ((100, 150), (150, 200), (200, 250), (250, 1000))
    unsat, sat = ~sat_any, sat_any
    q1 = {f"{lo}-{hi}": {"tail_109_leak_ka": stats(step[unsat & (peak >= lo) & (peak < hi)]),
                         "tail_275_integral_ka": stats(hyb[unsat & (peak >= lo) & (peak < hi)])}
          for lo, hi in bins}
    q1_sat = {f"{lo}-{hi}": {"tail_109_leak_ka": stats(step[sat & (peak >= lo) & (peak < hi)]),
                             "tail_hybrid_ka": stats(hyb[sat & (peak >= lo) & (peak < hi)])}
              for lo, hi in bins}
    q2 = {"all": {"rho_step_sat_pos": rho(step, sat_pos), "rho_step_sat_neg": rho(step, sat_neg),
                  "rho_step_sat_us": rho(step, sat_us), "rho_step_peak": rho(step, peak)}}
    for lo, hi in ((100, 150), (150, 200), (200, 1000)):
        m = sat & (peak >= lo) & (peak < hi)
        q2[f"{lo}-{hi}"] = {"n": int(m.sum()), "rho_step_sat_pos": rho(step[m], sat_pos[m]),
                            "rho_step_sat_us": rho(step[m], sat_us[m]),
                            "rho_step_sat_neg": rho(step[m], sat_neg[m])}
    bounds = [b for r in ok for b in r["bounds"]]
    # the bound's sigma is statistical only: a relative 109/275 lag (tens of
    # us, survey) and the per-shot gain error add systematic kA during a
    # quench. Count how many violations survive an added margin, and how many
    # one-sided clusters sit as far on the allowed side, as a scale check.
    margins = {}
    for m in (0.0, 2.0, 5.0, 10.0):
        one = [x for x in bounds if x["kind"] in ("positive", "negative")]
        sign = [1.0 if x["kind"] == "positive" else -1.0 for x in one]
        z = [sg * x["excess_ka"] - (3 * x["sigma_ka"] + m) for sg, x in zip(sign, one, strict=True)]
        violated = sum(1 for sg, x in zip(sign, one, strict=True)
                       if sg * x["excess_ka"] < -(3 * x["sigma_ka"] + m))
        margins[f"{m:g}_ka"] = {"violated": violated, "allowed_side_as_far": sum(1 for v in z if v > 0)}
    tally: dict[str, int] = {}
    for b in bounds:
        key = f"{b['kind']}_{b['verdict']}"
        tally[key] = tally.get(key, 0) + 1
    return {
        "reconstructed": len(ok), "failed": len(rows) - len(ok),
        "gain_a_per_vs_median": {a: round(float(np.median([r["gain_a_per_vs"] for r in ok
                                                           if r["adc_range"] == a])), -3)
                                 for a in sorted({r["adc_range"] for r in ok})},
        "q1_unsaturated": q1, "saturated_for_contrast": q1_sat, "q2_spearman": q2,
        "cluster_bound_test": tally,
        "cluster_bound_margin_check": margins,
        "positive_only_excess_ka": stats(np.array([b["excess_ka"] for b in bounds if b["kind"] == "positive"])),
        "negative_only_excess_ka": stats(np.array([b["excess_ka"] for b in bounds if b["kind"] == "negative"])),
    }


def plot_population(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if "error" not in r]
    peak = np.array([r["peak_ka"] for r in ok])
    step = np.array([r["tail_leak_ka"] for r in ok])
    hyb = np.array([r["tail_hybrid_ka"] for r in ok])
    sat_pos = np.array([r["sat_pos_quench"] for r in ok])
    unsat = np.array([r["sat_frac"] == 0 for r in ok])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].scatter(peak[unsat], step[unsat], s=12, label="109 (leak-corrected)")
    axes[0].scatter(peak[unsat], hyb[unsat], s=12, marker="x", label="hybrid (275 integral, 109 after the record)")
    axes[0].set_title(f"Q1: 275 never on a rail (n={unsat.sum()})\ntail 30-80 ms after end", fontsize=9)
    axes[0].set_xlabel("peak Ip [kA]")
    sc = axes[1].scatter(sat_pos[~unsat] + 1, step[~unsat], c=peak[~unsat], s=6, cmap="viridis")
    axes[1].set_xscale("log")
    axes[1].set_title("Q2: 109 step vs positive-rail samples in the quench\n(colour: peak Ip)", fontsize=9)
    axes[1].set_xlabel("saturated samples (+1), 0.5 us each")
    fig.colorbar(sc, ax=axes[1], label="peak Ip [kA]")
    axes[2].scatter(step[~unsat], hyb[~unsat], s=6, alpha=0.5)
    lim = [min(step.min(), hyb.min()), max(step.max(), hyb.max())]
    axes[2].plot(lim, lim, color="0.5", lw=0.6)
    axes[2].set_title("saturated shots: hybrid inherits the step\n(the step is already in 109 where the hybrid borrows it)", fontsize=9)
    axes[2].set_xlabel("109 tail [kA]")
    axes[2].set_ylabel("hybrid tail [kA]")
    for ax in axes[:2]:
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_ylabel("tail [kA]")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shots", required=True, help="comma list or range a-b")
    parser.add_argument("--tau", type=float, required=True, help="leak time constant [s]")
    parser.add_argument("--survey", type=Path, default=HERE / "field_275_survey.csv")
    parser.add_argument("--min-peak-ka", type=float, default=100.0)
    parser.add_argument("--out", type=Path, help="JSON of per-shot metrics")
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--plot-shots", default="")
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--population-figure", type=Path)
    parser.add_argument("--from-json", type=Path,
                        help="summarize/plot an earlier --out instead of reconstructing")
    args = parser.parse_args(argv)
    if args.from_json:
        rows = json.loads(args.from_json.read_text())
        summary = summarize(rows)
        if args.summary:
            args.summary.write_text(json.dumps(summary, indent=1) + "\n")
        if args.population_figure:
            plot_population(rows, args.population_figure)
        print(json.dumps(summary, indent=1))
        return 0
    logging.disable(logging.WARNING)
    raw_db.init_pool()

    if "-" in args.shots and "," not in args.shots:
        lo, hi = (int(x) for x in args.shots.split("-"))
        import csv
        with args.survey.open() as handle:
            shots = [int(r["shot"]) for r in csv.DictReader(handle)
                     if lo <= int(r["shot"]) <= hi and r["pair_verdict"] == "consistent"
                     and float(r["peak_abs_109_v"] or 0) >= 1.0]
    else:
        shots = [int(s) for s in args.shots.split(",") if s.strip()]
    plot_list = [int(s) for s in args.plot_shots.split(",") if s.strip()]
    rows, kept = [], {}
    for shot in shots:
        try:
            r = reconstruct(shot, args.tau)
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - live data
            rows.append({"shot": shot, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if r["peak_a"] < args.min_peak_ka * 1e3:
            continue
        rows.append(metrics(r))
        if shot in plot_list:
            kept[shot] = r
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1) + "\n")
    if args.figure and kept:
        plot([kept[s] for s in plot_list if s in kept], args.figure, args.tau)
    if args.summary:
        args.summary.write_text(json.dumps(summarize(rows), indent=1) + "\n")
    if args.population_figure:
        plot_population(rows, args.population_figure)
    ok = [r for r in rows if "error" not in r]
    print(f"{len(ok)} reconstructed, {len(rows) - len(ok)} failed")
    for r in ok[:40]:
        print(f"{r['shot']} {r['adc_range']} peak {r['peak_ka']:.0f} G {r['gain_a_per_vs']:.3g} "
              f"R2 {r['gain_r2']:.3f} clusters {r['clusters']} 109tail {r['tail_leak_ka']:.1f} "
              f"hybrid {r['tail_hybrid_ka']:.1f} flat {r['flat_mean_hybrid_ka']:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
