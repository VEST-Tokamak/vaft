"""Explainer figures for the #2516 inner-Rogowski negative tail (no SQL access).

Writes three PNGs into ``figures/``:

* ``explainer_signal_chain.png``: the coil feeds field 275 (raw dI/dt, fast DAQ,
  clipped at the ADC rails) and the analog integrator recorded as field 109.
* ``explainer_tail_schematic.png``: SCHEMATIC time trace of a ~220 kA shot. The
  step size (-10 kA), the decay time (1.73 s) and the residual after correction
  (about -1 kA) are the measured population values; the waveform is drawn.
* ``explainer_q1_q2.png``: Q1/Q2 numbers read from ``hybrid_summary.json``.

Run: ``python workflow/rogowski_integrator/make_explainer_figures.py``
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
TEAL, CORAL, GRAY, BLUE = "#0F6E56", "#D85A30", "#888780", "#2a78d6"


def _box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            fc=color + "22",
            ec=color,
            lw=0.8,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=11,
        color=color,
    )
    ax.text(
        x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=9, color=color
    )


def signal_chain(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    _box(ax, 0.1, 1.9, 1.9, 0.8, "Inner Rogowski", "outputs dI/dt", GRAY)
    _box(ax, 3.0, 3.6, 2.4, 0.8, "Fast DAQ (275)", "2 MHz, raw dI/dt", TEAL)
    _box(ax, 6.6, 3.6, 2.6, 0.8, "Digital integral", "limited by clipping in 275", TEAL)
    _box(ax, 3.0, 0.2, 2.4, 0.8, "Analog integrator", "response under test", CORAL)
    _box(ax, 6.6, 0.2, 2.6, 0.8, "Slow DAQ (109)", "25 kHz, Ip directly", CORAL)
    arrow = {"arrowstyle": "->", "color": GRAY, "lw": 0.9}
    ax.plot([2.0, 2.5, 2.5], [2.3, 2.3, 4.0], color=GRAY, lw=0.9)
    ax.plot([2.5, 2.5], [2.3, 0.6], color=GRAY, lw=0.9)
    ax.annotate("", (3.0, 4.0), (2.5, 4.0), arrowprops=arrow)
    ax.annotate("", (3.0, 0.6), (2.5, 0.6), arrowprops=arrow)
    ax.annotate("", (6.6, 4.0), (5.4, 4.0), arrowprops=arrow)
    ax.annotate("", (6.6, 0.6), (5.4, 0.6), arrowprops=arrow)
    # a quench dI/dt burst between the rows, clipped at the 275 rails
    rail_hi, rail_lo = 3.05, 1.55
    t = np.linspace(3.0, 8.0, 800)
    true = (
        2.3
        + 1.3 * np.exp(-(((t - 4.7) / 0.25) ** 2))
        - 1.4 * np.exp(-(((t - 5.6) / 0.3) ** 2))
        + 0.35 * np.exp(-(t - 6.0) / 0.5) * np.sin(9 * (t - 6.0)) * (t > 6.0)
    )
    for y, lab in ((rail_hi, "+ rail"), (rail_lo, "- rail")):
        ax.plot([3.0, 8.0], [y, y], ls="--", lw=0.6, color=GRAY)
        ax.text(8.1, y, lab, va="center", fontsize=9, color=GRAY)
    ax.plot(t, true, ls=":", lw=0.8, color=CORAL, alpha=0.7)
    ax.plot(t, np.clip(true, rail_lo, rail_hi), lw=1.5, color=CORAL)
    ax.text(
        6.3,
        1.27,
        "275 clips at the rails.\nHow 109 responds to bursts is uncertain.",
        fontsize=8.5,
        color=CORAL,
        ha="left",
        va="center",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tail_schematic(path: Path) -> None:
    t = np.linspace(0.25, 0.55, 3000)
    rise = np.clip((t - 0.27) / 0.025, 0, 1)
    fall = np.clip(1 - (t - 0.305) / 0.007, 0, 1)
    true = 220 * np.sin(0.5 * np.pi * rise) ** 2 * fall
    after = t > 0.312
    raw = true.copy()
    raw[after] = -10.5 * np.exp(-(t[after] - 0.312) / 1.73)
    corr = true.copy()
    corr[after] = -0.8
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 6.0), height_ratios=[1.2, 1])
    for ax in (a1, a2):
        ax.plot(
            t * 1e3,
            corr,
            color=TEAL,
            lw=1.8,
            label="after leak inversion and step removal",
        )
        ax.plot(t * 1e3, raw, color=CORAL, lw=1.8, ls="--", label="109 as recorded")
        ax.axhline(0, color=GRAY, lw=0.6, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
    a1.set_ylabel("Ip (kA), full scale")
    a1.text(390, 30, "a 10 kA step looks tiny at full scale", fontsize=9, color=GRAY)
    a1.legend(frameon=False, fontsize=9, loc="upper right")
    a2.set_xlim(310, 550)
    a2.set_ylim(-15, 5)
    a2.axvspan(342, 392, color=GRAY, alpha=0.15, lw=0)
    a2.axvspan(392, 540, fc="none", ec=GRAY, ls="--", lw=0.6)
    a2.text(367, 3.3, "step fit\n(+30..+80 ms)", ha="center", va="top", fontsize=8.5)
    a2.text(466, 3.3, "held-out check window", ha="center", va="top", fontsize=8.5)
    a2.text(
        470, -12.0, r"109 raw: slow decay, $\tau\approx1.7$ s", fontsize=9, color=CORAL
    )
    a2.text(470, -3.2, "corrected: about -1 kA", fontsize=9, color=TEAL)
    a2.set_ylabel("tail zoom (kA)")
    a2.set_xlabel("time (ms)")
    fig.suptitle(
        "Schematic waveform; step size, decay time and residual are population values",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def q1_q2(path: Path, summary: dict) -> None:
    q1 = summary["q1_unsaturated"]["100-150"]
    sat = summary["saturated_for_contrast"]
    bins = ["100-150", "150-200", "200-250", "250-1000"]
    labels = [f"never clipped\n100-150 (n={q1['tail_109_leak_ka']['n']})"] + [
        f"{'>=250' if b == '250-1000' else b}\n(n={sat[b]['tail_109_leak_ka']['n']})"
        for b in bins
    ]
    labels[1] = labels[1].replace("100-150", "clipped 100-150")
    v109 = [q1["tail_109_leak_ka"]["median"]] + [
        sat[b]["tail_109_leak_ka"]["median"] for b in bins
    ]
    vhyb = [q1["tail_275_integral_ka"]["median"]] + [
        sat[b]["tail_hybrid_ka"]["median"] for b in bins
    ]
    rho = summary["q2_spearman"]
    rows = [
        ("clipping, all", rho["all"]["rho_step_sat_pos"], BLUE),
        ("peak Ip, all", rho["all"]["rho_step_peak"], GRAY),
        ("clipping, 100-150", rho["100-150"]["rho_step_sat_pos"], BLUE),
        ("clipping, 150-200", rho["150-200"]["rho_step_sat_pos"], BLUE),
        ("clipping, >=200", rho["200-1000"]["rho_step_sat_pos"], BLUE),
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.5, 1])
    x = np.arange(len(labels))
    a1.bar(x - 0.18, v109, 0.34, color=CORAL, label="109 tail")
    a1.bar(
        x + 0.18,
        vhyb,
        0.34,
        color="white",
        ec=BLUE,
        hatch="///",
        label="hybrid / 275 integral tail",
    )
    a1.axhline(0, color=GRAY, lw=0.6)
    a1.set_xticks(x, labels, fontsize=8.5)
    a1.set_ylabel("median tail (kA)")
    a1.set_title("Q1: tail by peak-current bin (kA)", fontsize=10)
    a1.legend(frameon=False, fontsize=8.5, loc="lower left")
    names = [r[0] for r in rows][::-1]
    a2.barh(
        names, [r[1] for r in rows][::-1], color=[r[2] for r in rows][::-1], height=0.55
    )
    a2.set_xlim(-0.8, 0)
    a2.set_xlabel("Spearman rho with the 109 step")
    a2.set_title("Q2: step vs 275 clipping and vs peak Ip", fontsize=10)
    a2.text(
        -0.78,
        -0.45,
        ">=200 kA: nearly all saturated (ceiling effect)",
        fontsize=8,
        color=GRAY,
    )
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    summary = json.loads((HERE / "hybrid_summary.json").read_text())
    signal_chain(FIG / "explainer_signal_chain.png")
    tail_schematic(FIG / "explainer_tail_schematic.png")
    q1_q2(FIG / "explainer_q1_q2.png", summary)


if __name__ == "__main__":
    main()
