"""Collisionality regimes: axisymmetric neoclassical and non-axisymmetric NTV.

``neoclassical_collisionality``
    banana, plateau and Pfirsch--Schlueter along $\\hat\\nu = qR\\nu/v$, with the
    boundaries from ``vaft.formula.neoclassical.neoclassical_regime_boundaries``;
``ntv_collisionality``
    Shaing's NTV branches (1/nu, nu-sqrt(nu), superbanana-plateau, nu), non-resonant and
    resonant drawn apart -- a different axis and a different physics from the first;
``ntv_precession_regimes``
    collisionality against $E\\times B$ precession: the superbanana-plateau line
    $\\omega_d = 0$ from ``vaft.formula.ntv.ntv_precession_frequency``.

The charts are logarithmic: the model stores log10 values, and the tick
labels say so. Asymptotic orderings, not phase boundaries -- real transport
coefficients cross over smoothly, and every diagram says it is schematic
where its lines are orderings.
"""

from __future__ import annotations

import numpy as np

from vaft.formula.neoclassical import neoclassical_regime_boundaries
from vaft.formula.ntv import ntv_precession_frequency

from ._chart import Chart, render_chart
from ._render import Diagram
from ._scene import Polyline, Scene


def _decades(lo: int, hi: int):
    ticks = [float(k) for k in range(lo, hi + 1)]
    return ticks, [f"$10^{{{k}}}$" for k in range(lo, hi + 1)]


def _check_labels(labels) -> bool:
    if not isinstance(labels, bool):
        raise ValueError(f"labels must be True or False, not {labels!r}")
    return labels


#: half-width of the shaded transition range around each boundary, as a factor in nu_hat (a drawing choice)
TRANSITION_FACTOR = 3.0


def neoclassical_collisionality(*, epsilon: float = 0.1, labels: bool = True) -> Diagram:
    r"""Banana, plateau and Pfirsch--Schl\"uter: the axisymmetric neoclassical regimes.

    The horizontal axis is $\hat\nu = qR_0\nu/v$ (``collisions_per_transit``),
    not a $\nu_*$ convention; the boundaries $\hat\nu = \epsilon^{3/2}$ and
    $\hat\nu = 1$ come from ``neoclassical_regime_boundaries``. The vertical
    axis is the diffusivity in units of the plateau value, with the three
    textbook asymptotes $\hat\nu/\epsilon^{3/2}$, $1$ and $\hat\nu$ (order-unity
    coefficients set to one), which meet exactly at those boundaries. Lower
    $\epsilon$ widens the plateau. Each boundary sits in a shaded transition
    range, a factor :data:`TRANSITION_FACTOR` either side: real coefficients
    cross over smoothly, and where the crossover falls depends on the
    collisionality convention and the coefficient fits.
    """
    labels = _check_labels(labels)
    if not 0.0 < epsilon < 1.0:
        raise ValueError(f"epsilon must lie in (0, 1), not {epsilon!r}")
    banana_plateau, plateau_ps = neoclassical_regime_boundaries(epsilon)
    xb, xp = float(np.log10(banana_plateau)), float(np.log10(plateau_ps))
    x = np.linspace(-4.0, 2.0, 301)
    nu = 10.0 ** x
    banana, plateau, ps = nu / banana_plateau, np.ones_like(nu), nu / plateau_ps
    total = np.minimum(banana, np.maximum(plateau, ps))
    chart = Chart(x_range=(-4.0, 2.0), y_range=(-2.5, 2.5))
    chart.curves.update({
        "diffusivity": np.stack([x, np.log10(total)], axis=-1),
        "banana_asymptote": np.stack([x, np.log10(banana)], axis=-1),
        "pfirsch_schlueter_asymptote": np.stack([x, np.log10(ps)], axis=-1),
        "banana_plateau": np.array([[xb, -2.5], [xb, 2.5]]),
        "plateau_pfirsch_schlueter": np.array([[xp, -2.5], [xp, 2.5]]),
    })
    chart.labels.update({"banana": ((-4.0 + xb) / 2, 1.6), "plateau": ((xb + xp) / 2, 0.4),
                         "pfirsch_schlueter": ((xp + 2.0) / 2, -1.6)})
    chart.parameters.update({"epsilon": epsilon, "banana_plateau": banana_plateau,
                             "plateau_pfirsch_schlueter": plateau_ps, "transition_factor": TRANSITION_FACTOR})
    x_ticks, x_text = _decades(-4, 2)
    y_ticks, y_text = _decades(-2, 2)
    scene = render_chart(
        chart,
        x_label="$\\hat\\nu = qR_0\\nu/v$",
        y_label="$D/D_\\mathrm{plateau}$",
        curve_styles={"banana_asymptote": "approx", "pfirsch_schlueter_asymptote": "approx",
                      "banana_plateau": "approx", "plateau_pfirsch_schlueter": "approx", "diffusivity": "boundary"},
        region_text={"banana": "banana", "plateau": "plateau",
                     "pfirsch_schlueter": "\\begin{tabular}{c}Pfirsch--\\\\Schl\\\"uter\\end{tabular}"}
        if labels else {},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=y_ticks, y_tick_text=y_text,
        note=(f"Asymptotic orderings at $\\epsilon = {epsilon:g}$: boundaries $\\hat\\nu = \\epsilon^{{3/2}}$ "
              f"and 1, coefficients set to one; shaded: transition ranges ($\\times{TRANSITION_FACTOR:g}^{{\\pm1}}$), "
              "convention-dependent" if labels else ""),
    )
    lf = float(np.log10(TRANSITION_FACTOR))
    bands = tuple(Polyline.of(chart.to_cm(np.array([[xc - lf, -2.5], [xc + lf, -2.5], [xc + lf, 2.5],
                                                     [xc - lf, 2.5]])), "concept band", role="transition_range",
                              closed=True) for xc in (xb, xp))
    return Diagram("neoclassical_collisionality", Scene(bands + scene.items), model=chart)


#: Shaing's asymptotic flux exponents, $\Gamma \propto \nu^p$ in each NTV regime
NTV_EXPONENTS = {"1/nu": -1.0, "nu-sqrt(nu)": 0.5, "superbanana_plateau": 0.0, "superbanana_nu": 1.0}


def ntv_collisionality(*, labels: bool = True) -> Diagram:
    r"""Shaing's NTV regimes: the non-resonant and resonant branches of the flux against collisionality.

    Schematic in both axes: only the slopes are physics -- the asymptotic
    exponents of ``NTV_EXPONENTS`` -- and the breakpoints are placed for
    legibility. Non-resonant ($\omega_d$ bounded away from zero): $1/\nu$
    while $\nu_\mathrm{eff}$ exceeds the precession, then the
    $\nu$--$\sqrt\nu$ boundary layer, whose $\sqrt\nu$ part dominates to the
    lowest collisionality. Resonant ($\omega_d \to 0$ for some trapped
    particles): $1/\nu$ saturates into the $\nu$-independent superbanana
    plateau, then the superbanana regime $\propto\nu$. These regimes are not
    banana/plateau/Pfirsch--Schl\"uter: the ordering parameter is the
    precession $\omega_d$, not the transit or bounce frequency.
    """
    labels = _check_labels(labels)
    p = NTV_EXPONENTS
    x = np.linspace(-4.0, 2.0, 301)
    # non-resonant: 1/nu above nu_eff ~ |omega_d| (x = 0), sqrt(nu) all the way down
    nonres = np.where(x >= 0.0, p["1/nu"] * x, p["nu-sqrt(nu)"] * x)
    # resonant: 1/nu down to x = -1, plateau to x = -3, superbanana nu below
    res = np.where(x >= -1.0, p["1/nu"] * x,
                   np.where(x >= -3.0, p["1/nu"] * -1.0 + p["superbanana_plateau"] * (x + 1.0),
                            1.0 + p["superbanana_nu"] * (x + 3.0)))
    chart = Chart(x_range=(-4.0, 2.0), y_range=(-2.5, 2.5))
    chart.curves.update({"non_resonant": np.stack([x, nonres], axis=-1), "resonant": np.stack([x, res], axis=-1),
                         "precession_ordering": np.array([[0.0, -2.5], [0.0, 2.0]])})
    chart.labels.update({"ordering": (0.0, 2.3), "one_over_nu": (1.0, 0.2), "sqrt_nu": (-2.0, -1.55),
                         "sbp": (-2.0, 1.35), "superbanana_nu": (-3.45, 0.2),
                         "branch_res": (-2.0, 0.65), "branch_nonres": (-2.6, -0.8)})
    chart.parameters.update({f"exponent {k}": v for k, v in p.items()})
    scene = render_chart(
        chart,
        x_label="$\\nu_\\mathrm{eff}$ (log, schematic)",
        y_label="NTV flux (schematic)",
        curve_styles={"precession_ordering": "approx", "non_resonant": "boundary", "resonant": "boundary"},
        region_text={"ordering": "$\\nu_\\mathrm{eff} \\sim |\\omega_d|$", "one_over_nu": "$1/\\nu$",
                     "sqrt_nu": "$\\nu$--$\\sqrt\\nu$", "sbp": "superbanana plateau",
                     "superbanana_nu": "$\\nu$", "branch_res": "\\small resonant, $\\omega_d \\to 0$",
                     "branch_nonres": "\\small non-resonant"} if labels else {},
        note="Log--log, slopes only. Not banana/plateau/Pfirsch--Schl\\\"uter" if labels else "",
    )
    return Diagram("ntv_collisionality", scene, model=chart)


def ntv_precession_regimes(*, omega_magnetic: float = 1.0, band: float = 0.5, labels: bool = True) -> Diagram:
    r"""Collisionality alone does not fix the NTV regime: the precession plane.

    Axes $\nu_\mathrm{eff}/|\omega_B|$ (log) and $\omega_E/\omega_B$ for a
    magnetic precession $\omega_B$ = ``omega_magnetic``, both along the
    plasma current. From ``ntv_precession_frequency``: the resonance line
    $\omega_d = 0$ and the ordering $\nu_\mathrm{eff} = |\omega_d|$ (dashed)
    between $1/\nu$ (collisions faster than precession, right) and
    $\nu$--$\sqrt\nu$ (left). Schematic: the resonant band
    $|\omega_d| \lesssim$ ``band`` $\cdot|\omega_B|$ -- the spread of
    $\omega_B$ over trapped pitch, whose zero some particles then cross --
    holds the superbanana plateau for $\nu_\mathrm{eff} \lesssim |\omega_B|$
    and the superbanana $\nu$ regime at the lowest collisionality; both
    band edges and the split are illustrative.
    """
    labels = _check_labels(labels)
    if not (np.isfinite(omega_magnetic) and omega_magnetic != 0.0):
        raise ValueError(f"omega_magnetic must be finite and non-zero, not {omega_magnetic!r}")
    if not 0.0 < band < 1.0:
        raise ValueError(f"band must lie in (0, 1), not {band!r}")
    wb = float(omega_magnetic)
    # the resonance: omega_d = omega_E + omega_B is linear in omega_E; locate its zero from the formula
    slope = ntv_precession_frequency(1.0, 0.0)
    y_res = -ntv_precession_frequency(0.0, wb) / (slope * wb)
    x_band = float(np.log10(band))
    y = np.linspace(y_res - 2.0, y_res + 2.0, 401)
    omega_d = ntv_precession_frequency(y * wb, wb)
    with np.errstate(divide="ignore"):
        x_order = np.log10(np.abs(omega_d / wb))
    # the ordering is drawn outside the resonant band only
    upper, lower = (y - y_res) >= band, (y_res - y) >= band
    chart = Chart(x_range=(-3.0, 1.0), y_range=(y_res - 2.0, y_res + 2.0))
    x_sb = -2.3
    chart.curves.update({
        "resonance": np.array([[-3.0, y_res], [1.0, y_res]]),
        "ordering_upper": np.stack([x_order[upper], y[upper]], axis=-1),
        "ordering_lower": np.stack([x_order[lower], y[lower]], axis=-1),
        "band_upper": np.array([[-3.0, y_res + band], [x_band, y_res + band]]),
        "band_lower": np.array([[-3.0, y_res - band], [x_band, y_res - band]]),
        "band_split": np.array([[x_sb, y_res - band], [x_sb, y_res + band]]),
    })
    chart.labels.update({"one_over_nu": (0.45, y_res + 0.5), "nonres_upper": (-1.4, y_res + 1.4),
                         "nonres_lower": (-1.4, y_res - 1.4), "sbp": (-1.25, y_res + 0.25),
                         "superbanana_nu": (-2.65, y_res + 0.25), "resonance": (0.45, y_res - 0.25)})
    chart.parameters.update({"omega_magnetic": wb, "omega_exb_at_resonance": y_res * wb, "band": band})
    x_ticks, x_text = _decades(-3, 1)
    y_ticks = [float(v) for v in np.arange(np.ceil(y_res - 2.0), np.floor(y_res + 2.0) + 1.0)]
    scene = render_chart(
        chart,
        x_label="$\\nu_\\mathrm{eff}/|\\omega_B|$",
        y_label="$\\omega_E/\\omega_B$",
        curve_styles={"ordering_upper": "approx", "ordering_lower": "approx", "band_upper": "approx",
                      "band_lower": "approx", "band_split": "approx", "resonance": "boundary"},
        region_text={"one_over_nu": "$1/\\nu$", "nonres_upper": "$\\nu$--$\\sqrt\\nu$",
                     "nonres_lower": "$\\nu$--$\\sqrt\\nu$", "sbp": "\\small superbanana plateau",
                     "superbanana_nu": "\\small $\\nu$", "resonance": "\\small $\\omega_d = 0$"} if labels else {},
        x_ticks=x_ticks, x_tick_text=x_text, y_ticks=y_ticks,
        note=("Schematic band and split; the line $\\omega_d = \\omega_E + \\omega_B = 0$ and the dashed "
              "$\\nu_\\mathrm{eff} = |\\omega_d|$ are computed" if labels else ""),
    )
    return Diagram("ntv_precession_regimes", scene, model=chart)


#: Public names this module adds to :mod:`vaft.diagram`; ``python -m vaft.diagram.build --index``
#: copies them into ``_index.py``.
EXPORTS = (
    "neoclassical_collisionality", "ntv_collisionality", "ntv_precession_regimes",
)

#: The committed reference SVGs this module's builders draw: asset file name -> (builder, keyword
#: arguments). :data:`vaft.diagram.build.CANONICAL` collects them.
CANONICAL_ASSETS = {
    **{f"{name}.svg": (name, {}) for name in (
        "neoclassical_collisionality", "ntv_collisionality", "ntv_precession_regimes",
    )},
}
