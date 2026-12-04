"""Private kinetic-pressure implementation for :mod:`vaft.code.efit`.

This module layers a *kinetic pressure* constraint (``KPRFIT=1``) on top of the
untouched magnetic reconstruction implemented in :mod:`vaft.code.efit`.  It
follows the same Config / Inputs / Result + ``prepare`` / ``run`` / ``collect``
convention used by the other ``vaft.code`` adapters (``efit``, ``chease``,
``gpec``).

The physics logic and — critically — the exact namelist text formats are lifted
verbatim from the working ``ids_test`` batch scripts so that the emitted kfiles
are byte-compatible with what those scripts produce (EFIT changes behaviour if
the array formatting differs).  Sources:

* ``run_efit_raw5pts_batch.py``  : ``raw_points`` (p = e*ne*(Te+Ti), SIGPRE error
  propagation, error-weighted Ti fit vs psi_N), 5-point ``RPRESS=+R`` block.
* ``run_raw6pts_and_compare.py`` : 6th synthetic edge anchor
  (``RPRESS=-1.0``, ``PRESSR=0``, ``SIGPRE=0.05*max(p)``).
* ``run_kinetic_efit_batch.py``  : 129-pt psi-space spline block
  (``RPRESS=-psi_N``), ``scale_plasma`` PLASMA rescale, descending SCALES sweep,
  EFIT invocation, ``fmt`` array writer.
* ``run_kinetic_efit_test.py``   : half-cosine ``FWTPRE`` taper and the verified
  EFIT namelist semantics (``RPRESS<0`` => psi_N abscissa, effective weight =
  ``FWTPRE/SIGPRE``).

Design rules honoured here:

* :func:`build_kinetic_core_profiles` only *orchestrates* the existing
  :mod:`vaft.process.profile` fitters — it never re-fits anything.
* :func:`kinetic_pressure_points` implements all three encodings
  (``raw6`` default, ``raw5``, ``spline``).
* :func:`inject_pressure_constraint` inserts the ``KPRFIT`` block before the
  first IN1 ``/`` exactly like the batch scripts.
* :func:`run_kinetic_efit` reuses :func:`vaft.code.efit.run_efit` /
  :func:`collect_efit_outputs`; it does the descending PLASMA-scale sweep and
  keeps the *largest* converging scale.  When the EFIT executable cannot be
  resolved it returns a ``status='skipped'`` result instead of raising.
* Thomson-only shots (no IDS/charge_exchange ion data) fall back to the
  statistical ``Ti = ratio * Te``, where the ratio is VEST policy resolved
  from ``vest.yaml`` (``diagnostics.core_profiles.ti_te_ratio``; currently an
  assumed Ti = Te) by
  :func:`vaft.machine_mapping.core_profiles.vest_core_profiles_policy`.
  Control it via ``ti_te_ratio`` (``'auto'`` default / float / ``None`` =
  strict).  The radial coordinate the profiles are fitted in is resolved the
  same way (``coordinate='auto'``; ``rho_tor_norm`` on VEST).

Heavy dependencies (omas, vaft.process.profile, vaft.code.chease) are imported
lazily inside the functions that need them. ``vaft.code.efit.magnetic`` and
``vaft.code.efit.kfile`` are imported at module top since this module is a
sibling inside the ``vaft.code.efit`` package (no circular import). The public
symbols are re-exported by :mod:`vaft.code.efit`; this module is not a sibling
external-code adapter in its own right.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Sequence

import numpy as np

from .magnetic import (
    EFITConfig,
    EFITInputs,
    run_efit,
    find_efit_executable as _magnetic_find_efit_executable,
    _infer_shot,
    _find_outputs,
    _efit_unconfigured_reason,
)
from .kfile import generate_kfile
from .slice_name import encode_time_suffix, file_name_microseconds

# --------------------------------------------------------------------------- #
# Physical / formatting constants (lifted from the ids_test scripts)
# --------------------------------------------------------------------------- #

#: Elementary charge in J/eV (EFIT pressure is Pa = e * ne[m^-3] * T[eV]).
EQE = 1.602176634e-19

#: EFIT namelist array writer packs this many values per line.
#: (``VPL``/``VALS_PER_LINE`` in the scripts — always 5.)
VALS_PER_LINE = 5

#: Error-weighted polynomial degree for the Ti(R) / Ti(psi_N) fit.
TI_FIT_DEG = 3

#: CX channels beyond this psi_N (SOL) are excluded from the psi-space Ti fit.
TI_PSI_HI = 1.1

#: Spline (129-pt) encoding knobs — lifted from run_kinetic_efit_batch.py.
SPLINE_NPTS = 129
SPLINE_PSI_FULL = 0.40   # full FWTPRE weight for psi_N <= this
SPLINE_FWT_EDGE = 1.00   # FWTPRE floor at psi_N = 1 (1.0 == uniform, no taper)
SPLINE_SIG_FRAC = 0.15   # SIGPRE = SIG_FRAC * p_kin(axis), constant in Pa

#: Descending PLASMA-scale sweep; first (largest) converging scale wins.
DEFAULT_SCALES = (1.0, 0.94, 0.90, 0.85, 0.80, 0.75, 0.70, 0.60, 0.50, 0.40)
def _core_profiles_policy(ods=None, shot=None, policy=None):
    """The VEST kinetic-profile policy for this ODS, resolved once (cached by the resolver).

    ``shot`` wins; otherwise the ODS's own shot number; an ODS with none
    resolves the base revision and its provenance text says ``shot=unknown``.
    One rule, shared with the power-balance wrapper:
    :func:`vaft.machine_mapping.core_profiles.policy_for_ods`.
    """
    if policy is not None:
        return policy
    from vaft.machine_mapping.core_profiles import policy_for_ods

    return policy_for_ods(ods, shot)


def _resolve_ti_te_ratio(ti_te_ratio, ti_te_ratio_sigma=None, *, ods=None, shot=None, policy=None):
    """Resolve the statistical Ti/Te fallback coefficient to (ratio, sigma).

    ``'auto'`` / ``'vest'`` -> the VEST policy value
    (``vest.yaml`` ``diagnostics.core_profiles.ti_te_ratio``; currently an
    assumed Ti = Te with sigma 0.5; ``vaft.process.profile.fit_ti_te_ratio``
    is the estimator the earlier, superseded value was derived with).  A float
    is used as-is.  ``ti_te_ratio_sigma=None`` falls back to the policy sigma.

    Known limitation: the total pressure built from it is
    ``n_e T_e (1 + Ti/Te)``, i.e. ``n_i = n_e`` (no impurity dilution).  The
    physical form is ``p_e (1 + f_i Ti/Te)`` with ``f_i = n_i,tot/n_e <= 1``;
    at Z_eff ~ 1.7-2 (resistive estimates, C6+) ``f_i`` is ~0.83-0.9, so
    every ion-pressure uncertainty is currently folded into this ratio.
    Treat 1.0 +/- 0.5 and alternatives as sensitivity variants until a
    dilution-aware prior exists.

    The policy is read through :mod:`vaft.machine_mapping`; the processing
    layer holds no VEST number.
    """
    resolved = None
    if isinstance(ti_te_ratio, str):
        if ti_te_ratio.lower() not in ("auto", "vest"):
            raise ValueError(
                f"ti_te_ratio={ti_te_ratio!r}: expected 'auto'/'vest', a float, or None"
            )
        resolved = _core_profiles_policy(ods, shot, policy)
        ratio = float(resolved.ti_te_ratio)
    else:
        ratio = float(ti_te_ratio)
    if ti_te_ratio_sigma is None:
        resolved = resolved or _core_profiles_policy(ods, shot, policy)
        sigma = float(resolved.ti_te_ratio_sigma)
    else:
        sigma = float(ti_te_ratio_sigma)
    if not np.isfinite(ratio) or ratio < 0.0:
        raise ValueError(f"ti_te_ratio must be finite and non-negative, got {ratio!r}")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError(
            f"ti_te_ratio_sigma must be finite and non-negative, got {sigma!r}"
        )
    return ratio, sigma


def _ti_te_ratio_record(ti_te_ratio, ratio, sigma, policy):
    """The provenance text stored beside a ratio-derived ion temperature."""
    if isinstance(ti_te_ratio, str):
        return policy.ti_te_ratio_text()
    return f"ti_te_ratio={ratio:g}; sigma={sigma:g}; status=assumed; source=caller argument"


# --------------------------------------------------------------------------- #
# Pressure-point container
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PressurePoints:
    """Diagnostic pressure points fed to EFIT's ``KPRFIT=1`` constraint.

    Fields
    ------
    rpress : list[float]
        Abscissa per point.  ``> 0`` == real major radius R [m]; ``< 0`` ==
        ``-psi_N`` (EFIT reads the sign per element, ``pressure.F90:33-37``).
    zpress : list[float] | None
        Z [m] for the real-space (raw5/raw6) encodings (always ``0.0``); ``None``
        for the flux-space spline encoding (no ZPRESS line is emitted).
    pressr : list[float]
        Measured pressure [Pa].
    sigpre : list[float]
        Per-point sigma [Pa].
    fwtpre : list[float]
        Per-point weight; effective least-squares weight = ``FWTPRE/SIGPRE``.
    encoding : str
        One of ``{'raw6', 'raw5', 'spline'}``.
    """

    rpress: List[float]
    zpress: Optional[List[float]]
    pressr: List[float]
    sigpre: List[float]
    fwtpre: List[float]
    encoding: str = "raw6"

    def __len__(self) -> int:
        return len(self.rpress)


# --------------------------------------------------------------------------- #
# Config / Inputs / Result dataclasses (mirror vaft.code.efit shapes)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class KineticEFITConfig:
    """Configuration for a kinetic-pressure EFIT run.

    ``executable`` resolves via ``config.executable`` or the ``$EFIT``
    environment variable (see :func:`find_efit_executable`).
    """

    executable: Optional[str] = None
    workdir: Path | str = "."
    shot: Optional[int] = None
    time_ms: Optional[float] = None
    encoding: str = "raw6"
    scales: Sequence[float] = DEFAULT_SCALES
    grid_size: int = 129  # EFIT grid dimension, passed as the `efit <n>` argument
    # Thomson-only fallback: Ti = ratio*Te when the ODS has no ion (IDS/CES)
    # data. 'auto' -> the VEST policy ratio in vest.yaml; float -> forced;
    # None -> strict (raise). sigma None -> the policy sigma.
    ti_te_ratio: Any = "auto"
    ti_te_ratio_sigma: Optional[float] = None
    base_kfile: Optional[str] = None  # path to a base magnetic kfile (e.g. filedb);
    # when set, it is patched with the pressure block instead of building one from
    # the ODS via efit.generate_kfile (which needs magnetics the profile ODS lacks).
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: Optional[float] = None
    # Named EFIT configuration (vaft.code.efit.PRESETS) for the base magnetic
    # kfile when it is built from the ODS; None is the default configuration
    # (vest_standard since 2026-10-01).
    efit_preset: Optional[str] = None
    # Impurity dilution of the ion pressure: ``f(psi_N) = n_i,tot / n_e`` with
    # ``n_i,tot`` summed over every charged ion. ``None`` is the legacy
    # ``n_i = n_e``. Applied to the raw encodings, whose pressure is built here
    # from the Thomson/CX points; the ``spline`` encoding reads
    # ``core_profiles.pressure_thermal``, which already carries it.
    ion_density_ratio: Optional[Callable[[np.ndarray], np.ndarray]] = None
    #: Ordering quantities of the state being reconstructed, by
    #: ``vaft.validation.orderings.ORDERING_QUANTITIES`` name, e.g.
    #: ``vaft.process.ordering_state.ordering_inputs_from_ods(ods, t).state``.
    #: Advisory only: passed to every PLASMA-scale run's ``EFITConfig`` and
    #: recorded there as ``ordering_check``; never part of the k-file.
    ordering_state: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class KineticEFITInputs:
    """Materialized inputs for a kinetic-pressure EFIT run.

    ``base_kfile_text`` is the *magnetic* kfile (from the filedb or from
    :func:`vaft.code.efit.generate_kfile`); this module text-patches it with the
    pressure constraint and the PLASMA rescale.
    """

    workdir: Path
    ods: Any = None
    geqdsk: Any = None
    base_kfile_text: str = ""
    points: Optional[PressurePoints] = None
    kfiles: tuple[Path, ...] = ()


@dataclass
class KineticEFITResult:
    """Result of the PLASMA-scale sweep."""

    returncode: Optional[int]
    workdir: Path
    gfile: Optional[Path] = None
    scale: Optional[float] = None
    converged: bool = False
    chi2: Optional[float] = None
    status: str = "ok"          # 'ok' | 'skipped' | 'error'
    reason: str = ""
    efit_result: Any = None

    @property
    def ok(self) -> bool:
        return self.converged and self.status == "ok"


# --------------------------------------------------------------------------- #
# Namelist text helpers (byte-compatible with the ids_test scripts)
# --------------------------------------------------------------------------- #

def _fmt_array(name: str, values: Sequence[float]) -> str:
    """Format a Fortran namelist float array, ``VALS_PER_LINE`` values per line.

    Byte-identical to ``fmt()`` in run_kinetic_efit_batch.py (VPL=5) and to the
    ``B.fmt`` used by the raw5 / raw6 builders.
    """
    out: List[str] = []
    line = f"{name}="
    for i, v in enumerate(values):
        if i and i % VALS_PER_LINE == 0:
            out.append(line)
            line = f" {float(v):.6e}"
        else:
            line += f" {float(v):.6e}"
    out.append(line)
    return "\n".join(out)


def _fwt(psi_n: float,
         psi_full: float = SPLINE_PSI_FULL,
         fwt_edge: float = SPLINE_FWT_EDGE) -> float:
    """Half-cosine FWTPRE taper (lifted from run_kinetic_efit_test.py:69-73).

    Full weight for ``psi_N <= psi_full`` then a half-cosine roll-off to
    ``fwt_edge`` at ``psi_N = 1``.  With ``fwt_edge == 1.0`` this is uniform.
    """
    if psi_n <= psi_full:
        return 1.0
    x = (psi_n - psi_full) / (1.0 - psi_full)
    return fwt_edge + (1.0 - fwt_edge) * 0.5 * (1.0 + math.cos(math.pi * x))


# --------------------------------------------------------------------------- #
# psi_N mapping + error-weighted Ti fits (lifted from run_efit_raw5pts_batch.py)
# --------------------------------------------------------------------------- #

def _psin_of_r(geq: Any, r_query, z: float = 0.0) -> np.ndarray:
    """Map ``R`` (at fixed ``z``) to *raw* psi_N through a VAFT GEQDSK.

    Mirrors ``psiN_of_R`` in run_efit_raw5pts_batch.py but reads the named
    GEQDSK fields (NW, NH, RDIM, RLEFT, ZDIM, ZMID, PSIRZ, SIMAG, SIBRY) instead
    of re-parsing a gfile.  Returns raw psi_N (may exceed 1 in the SOL, needed by
    the ``TI_PSI_HI`` filter) — it does NOT clip to [0, 1].
    """
    nw = int(geq["NW"])
    nh = int(geq["NH"])
    rdim = float(geq["RDIM"])
    zdim = float(geq["ZDIM"])
    rleft = float(geq["RLEFT"])
    zmid = float(geq["ZMID"])
    simag = float(geq["SIMAG"])
    sibry = float(geq["SIBRY"])
    # VAFT GEQDSK PSIRZ is stored as (nw, nh): psi[iR, iZ] (see
    # vaft.process.profile._psi_norm_from_equilibrium_points).
    psirz = np.asarray(geq["PSIRZ"], dtype=float).reshape(nw, nh)
    r_grid = rleft + np.arange(nw) / (nw - 1) * rdim
    z_grid = (zmid - zdim / 2.0) + np.arange(nh) / (nh - 1) * zdim
    jz = int(np.argmin(np.abs(z_grid - z)))
    psi = np.interp(np.asarray(r_query, dtype=float), r_grid, psirz[:, jz])
    return (psi - simag) / (sibry - simag)


def _ti_weighted_fit(cR, cTi, csTi, R_eval):
    """Error-weighted poly fit of CX Ti(R); returns (Ti, sigma_Ti) at R_eval.

    Lifted from run_efit_raw5pts_batch.py:35-50.  Weights = 1/sigma; sigma_Ti is
    propagated from the unscaled fit covariance.  R_eval is clamped to the CX
    coverage (no blind extrapolation).
    """
    cR = np.asarray(cR, dtype=float)
    cTi = np.asarray(cTi, dtype=float)
    csTi = np.asarray(csTi, dtype=float)
    deg = min(TI_FIT_DEG, len(cR) - 1)
    w = 1.0 / np.clip(csTi, 1e-6, None)
    coef, cov = np.polyfit(cR, cTi, deg, w=w, cov="unscaled")
    x = np.clip(np.asarray(R_eval, dtype=float), cR.min(), cR.max())
    V = np.vander(x, deg + 1)
    ti = V @ coef
    sti = np.sqrt(np.einsum("ij,jk,ik->i", V, cov, V))
    return ti, sti


def _ti_weighted_fit_psin(cR, cTi, csTi, geq, R_eval, psi_hi: float = TI_PSI_HI):
    """Flux-function Ti fit: weighted poly fit of Ti vs psi_N, evaluated on curve.

    Lifted from run_efit_raw5pts_batch.py:56-81.  All CX channels are mapped
    R -> psi_N through ``geq``; Ti at ``R_eval`` is the fit evaluated at
    psi_N(R_eval) (used values lie on the fitted curve).  A channel-error floor
    is applied so SIGPRE never claims more than the data.
    """
    cR = np.asarray(cR, dtype=float)
    cTi = np.asarray(cTi, dtype=float)
    csTi = np.asarray(csTi, dtype=float)
    pcx = _psin_of_r(geq, cR)
    pev = _psin_of_r(geq, np.asarray(R_eval, dtype=float))
    keep = np.isfinite(pcx) & np.isfinite(cTi) & (pcx <= psi_hi)
    x, y, s = pcx[keep], cTi[keep], csTi[keep]
    if x.size == 0:
        raise RuntimeError(
            "no CX channels inside psi_N <= %.2f for the psi-space Ti fit" % psi_hi
        )
    deg = min(TI_FIT_DEG, x.size - 1)
    w = 1.0 / np.clip(s, 1e-6, None)
    coef, cov = np.polyfit(x, y, deg, w=w, cov="unscaled")
    xe = np.clip(pev, x.min(), min(x.max(), 1.0))
    V = np.vander(xe, deg + 1)
    ti = V @ coef
    sti = np.sqrt(np.einsum("ij,jk,ik->i", V, cov, V))
    o = np.argsort(x)
    sti = np.maximum(sti, np.interp(xe, x[o], s[o]))   # channel-error floor
    return np.maximum(ti, 0.0), sti


# --------------------------------------------------------------------------- #
# Raw TS/CX extraction (mirror raw_points(), reading from the ODS trees)
# --------------------------------------------------------------------------- #

def _raw_ne_te_ti(
    ods: Any,
    time_ms: float,
    geq: Any = None,
    *,
    ti_te_ratio: Any = "auto",
    ti_te_ratio_sigma: Optional[float] = None,
    return_fallback_meta: bool = False,
):
    """Return (R, ne, Te, sne, sTe, Ti, sTi) at the matched time.

    Mirrors ``raw_points`` in run_efit_raw5pts_batch.py:84-136 but pulls the data
    from the ODS ``thomson_scattering`` / ``charge_exchange`` trees instead of a
    JSON file.  Ti is mapped onto the TS radii: flux-function fit vs psi_N when
    ``geq`` is given, otherwise the legacy Ti(R) fit clamped to CX coverage.

    Thomson-only fallback: when the ODS carries NO usable ion data (no
    ``charge_exchange`` IDS at all, or no valid Ti channel at this time) and
    ``ti_te_ratio`` is not None, the ion temperature is estimated statistically
    as ``Ti = ratio * Te`` with
    ``sTi = sqrt((ratio*sTe)^2 + (sigma_ratio*Te)^2)`` so the ratio uncertainty
    propagates honestly into SIGPRE.  ``ti_te_ratio='auto'`` (default) resolves
    to the VEST policy value in ``vest.yaml``; a float forces that
    coefficient; ``None`` restores the strict behaviour (raise when ion data is
    missing).  Slices WITH ion data are never affected.

    ``return_fallback_meta=True`` appends ``None`` for measured Ti or the
    ``(ratio, sigma_ratio)`` pair for statistical Ti. This lets the pressure
    caller account for the shared Te uncertainty without changing the legacy
    seven-value return shape.
    """
    target_s = time_ms / 1000.0

    # --- Thomson scattering ne / Te (nearest time) ---
    ts_time = np.asarray(ods["thomson_scattering.time"], dtype=float)
    it = int(np.argmin(np.abs(ts_time - target_s)))
    n_ts = len(ods["thomson_scattering.channel"])
    R, ne, Te, sne, sTe = [], [], [], [], []
    for i in range(n_ts):
        ch = ods[f"thomson_scattering.channel.{i}"]
        R.append(float(ch["position.r"]))
        ne.append(float(ch["n_e.data"][it]))
        sne.append(float(ch["n_e.data_error_upper"][it]))
        Te.append(float(ch["t_e.data"][it]))
        sTe.append(float(ch["t_e.data_error_upper"][it]))
    R = np.array(R, dtype=float)
    ne = np.array(ne, dtype=float)
    Te = np.array(Te, dtype=float)
    sne = np.array(sne, dtype=float)
    sTe = np.array(sTe, dtype=float)

    # Drop invalid Thomson channels (the shot-suffixed NeTe schema pads dead
    # polychromators with NaN) so they never reach the EFIT pressure constraint
    # -- an unfiltered NaN pressure point makes the reconstruction diverge.
    ts_valid = np.isfinite(R) & np.isfinite(ne) & np.isfinite(Te) & (ne > 0) & (Te > 0)
    if not np.any(ts_valid):
        raise RuntimeError(f"no valid Thomson channels in ODS at {time_ms} ms")
    R, ne, Te, sne, sTe = R[ts_valid], ne[ts_valid], Te[ts_valid], sne[ts_valid], sTe[ts_valid]
    # Preserve otherwise valid channels whose uncertainty is absent or invalid,
    # but assign a conservative 10% fallback so EFIT never receives SIGPRE=NaN.
    sne = np.where(np.isfinite(sne) & (sne > 0.0), sne, 0.1 * np.abs(ne))
    sTe = np.where(np.isfinite(sTe) & (sTe > 0.0), sTe, 0.1 * np.abs(Te))

    # --- Charge exchange Ti (nearest time per channel); statistical Ti = ratio*Te
    #     fallback when the shot has no usable ion data (Thomson-only) ---
    fallback_meta = None
    try:
        n_cx = len(ods["charge_exchange.channel"])
    except Exception:
        n_cx = 0

    cR, cTi, csTi = [], [], []
    for i in range(n_cx):
        try:
            ch = ods[f"charge_exchange.channel.{i}"]
            rt = np.asarray(ch["position.r.time"], dtype=float)
            if rt.size == 0:
                raise ValueError("empty position.r.time")
            jr = int(np.argmin(np.abs(rt - target_s)))
            ion = ch[f"ion.{0}"]
            ti = np.asarray(ion["t_i.data"], dtype=float)
            if ti.size == 0:
                raise ValueError("empty t_i.data")
            try:
                sti = np.asarray(ion["t_i.data_error_upper"], dtype=float)
            except Exception:
                sti = np.zeros_like(ti)
            j = min(jr, len(ti) - 1)
            v = ti[j]
            r = float(ch["position.r.data"][jr])
            if not np.isfinite(r) or not np.isfinite(v):
                raise ValueError("non-finite position or Ti")
            s = sti[j] if j < len(sti) else None
        except Exception as exc:  # noqa: BLE001 -- one dead channel must not hide good CX data
            print(
                f"[INFO] skipped invalid CX Ti channel {i} at {time_ms} ms ({exc})"
            )
            continue
        cR.append(r)
        cTi.append(float(v))
        csTi.append(
            float(s) if (s is not None and np.isfinite(s) and s > 0) else 0.1 * abs(v)
        )

    if cR:
        cR = np.array(cR, dtype=float)
        cTi = np.array(cTi, dtype=float)
        csTi = np.array(csTi, dtype=float)
        o = np.argsort(cR)

        if geq is not None:
            Ti, sTi = _ti_weighted_fit_psin(cR, cTi, csTi, geq, R)
        else:
            try:
                Ti, sTi = _ti_weighted_fit(cR[o], cTi[o], csTi[o], R)
                # fit-curve sigma can undershoot the channel errors; keep the local
                # measurement error as a floor so SIGPRE never claims more than data.
                sTi = np.maximum(
                    sTi, np.interp(np.clip(R, cR.min(), cR.max()), cR[o], csTi[o])
                )
            except np.linalg.LinAlgError:
                Ti = np.interp(R, cR[o], cTi[o])
                sTi = np.interp(R, cR[o], csTi[o])
    else:
        if ti_te_ratio is None:
            raise RuntimeError(
                f"no valid CX Ti channels in ODS at {time_ms} ms"
            )
        ratio, rsig = _resolve_ti_te_ratio(ti_te_ratio, ti_te_ratio_sigma, ods=ods)
        print(
            f"[INFO] kinetic pressure at {time_ms} ms: no usable ion "
            f"(IDS/charge_exchange) data; statistical fallback "
            f"Ti = {ratio:.3f}*Te (sigma_ratio {rsig:.3f})"
        )
        Ti = ratio * Te
        sTi = np.sqrt((ratio * sTe) ** 2 + (rsig * Te) ** 2)
        fallback_meta = (ratio, rsig)
    Ti = np.maximum(Ti, 0.0)
    values = (R, ne, Te, sne, sTe, Ti, sTi)
    return (*values, fallback_meta) if return_fallback_meta else values


def _nearest_profile_index(ods: Any, time_ms: float) -> int:
    """The ``core_profiles.profiles_1d`` slice nearest ``time_ms``."""
    target_s = time_ms / 1000.0
    n = len(ods["core_profiles.profiles_1d"])
    if n == 0:
        raise RuntimeError("no core_profiles.profiles_1d in ODS for spline encoding")
    return min(range(n), key=lambda i: abs(float(ods[f"core_profiles.profiles_1d.{i}.time"]) - target_s))


def _ratio_pressure_fraction(ods: Any, index: int) -> Optional[float]:
    """Relative pressure uncertainty an assumed ``Ti = ratio*Te`` carries, or ``None``.

    Read from the slice's own ``ion.0.temperature_fit.parameters`` record, which
    ``core_profiles`` writes only for a ratio-derived Ti: ``p = e*ne*(1+ratio)*Te``,
    so the ratio's sigma contributes ``sigma/(1+ratio)`` of ``p``.  ``None`` for a
    measured Ti, or a record that does not state the sigma.
    """
    key = f"core_profiles.profiles_1d.{index}.ion.0.temperature_fit.parameters"
    try:
        record = str(ods[key]) if key in ods else ""
    except Exception:  # noqa: BLE001 - an unreadable record is no record
        return None
    fields = dict(
        part.strip().split("=", 1) for part in record.split(";") if "=" in part
    )
    try:
        ratio, sigma = float(fields["ti_te_ratio"]), float(fields["sigma"])
    except (KeyError, ValueError):
        return None
    return sigma / (1.0 + ratio) if ratio > -1.0 else None


def _spline_pressure(ods: Any, time_ms: float, npts: int = SPLINE_NPTS):
    """Return (psi_N grid [129], p_kin [Pa]) resampled from core_profiles.

    The 129-pt psi-space profile in the batch script comes from a saved
    ``kinetic_pressure_*.txt`` (col0 psi_N, col7 p_kin).  Here the equivalent
    profile is read from ``core_profiles.profiles_1d`` (``pressure_thermal`` =
    e*ne*(Te+Ti), written by :func:`build_kinetic_core_profiles`) and resampled
    onto a uniform 129-pt psi_N grid.
    """
    base = f"core_profiles.profiles_1d.{_nearest_profile_index(ods, time_ms)}"

    if f"{base}.grid.psi" in ods:
        psi = np.asarray(ods[f"{base}.grid.psi"], dtype=float)
        psi_n = (psi - psi[0]) / (psi[-1] - psi[0])
    else:
        rho_pol = np.asarray(ods[f"{base}.grid.rho_pol_norm"], dtype=float)
        psi_n = rho_pol ** 2

    p = np.asarray(ods[f"{base}.pressure_thermal"], dtype=float)
    grid = np.linspace(0.0, 1.0, npts)
    order = np.argsort(psi_n)
    p_grid = np.interp(grid, psi_n[order], p[order])
    return grid, np.maximum(p_grid, 0.0)


# --------------------------------------------------------------------------- #
# Public: kinetic pressure points
# --------------------------------------------------------------------------- #

def kinetic_pressure_points(
    ods: Any,
    time_ms: float,
    geq: Any = None,
    *,
    encoding: str = "raw6",
    sigma_floor: float = 0.05,
    ti_te_ratio: Any = "auto",
    ti_te_ratio_sigma: Optional[float] = None,
    ion_density_ratio: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> PressurePoints:
    """Build the EFIT ``KPRFIT`` pressure points for the requested encoding.

    Encodings
    ---------
    ``raw6`` (default)
        5 real-space TS points (``RPRESS=+R``, ``ZPRESS=0``) plus a synthetic
        edge anchor (``RPRESS=-1.0`` i.e. psi_N=1, ``PRESSR=0``,
        ``SIGPRE=sigma_floor*max(p)``) pinning the separatrix pressure to 0.
    ``raw5``
        The 5 real-space TS points only.
    ``spline``
        129-pt psi-space profile (``RPRESS=-psi_N``) with the half-cosine
        ``FWTPRE`` taper and constant ``SIGPRE = SPLINE_SIG_FRAC * p(axis)``,
        widened to the assumed ratio's ``sigma/(1+ratio)`` when the slice's Ti
        is ``ratio * Te`` (as the raw encodings propagate it).

    For measured Ti in the raw encodings ``p = e*ne*(Te+Ti)`` and
    ``SIGPRE = e*sqrt(((Te+Ti)*sne)^2 + (ne*sTe)^2 + (ne*sTi)^2)`` floored at
    ``sigma_floor * p`` (run_efit_raw5pts_batch.py:129-131).

    Thomson-only shots (no IDS/charge_exchange ion data): with the default
    ``ti_te_ratio='auto'`` the raw encodings substitute the statistical
    ``Ti = ratio * Te`` with the VEST policy ratio (see :func:`_raw_ne_te_ti`), i.e.
    ``p = e*ne*(1+ratio)*Te`` with the ratio uncertainty propagated into
    SIGPRE and the shared Te error counted once. Pass ``ti_te_ratio=None`` to
    restore the strict behaviour
    (raise when ion data is missing) or a float to force a coefficient.
    Shots with ion data are unaffected.

    Impurity dilution: ``ion_density_ratio`` is ``f(psi_N) = n_i,tot / n_e``
    and turns the raw encodings' pressure into ``p = e*ne*(Te + f*Ti)`` (the
    ions share ``Ti``), so a Z_eff = 2 C/O plasma is no longer counted as one
    ion per electron. ``f`` is taken as exact: it is an assumed composition, and
    its uncertainty is not folded into SIGPRE. It needs ``geq`` to map the
    Thomson radii to ``psi_N``, and raises without one rather than skipping the
    correction silently. ``None`` is the legacy ``n_i = n_e``.
    """
    enc = encoding.lower()
    if enc in ("raw6", "raw5"):
        R, ne, Te, sne, sTe, Ti, sTi, fallback_meta = _raw_ne_te_ti(
            ods, time_ms, geq,
            ti_te_ratio=ti_te_ratio, ti_te_ratio_sigma=ti_te_ratio_sigma,
            return_fallback_meta=True,
        )
        if ion_density_ratio is None:
            f = np.ones_like(R)
        else:
            if geq is None:
                raise ValueError(
                    "ion_density_ratio needs geq to map the Thomson radii to psi_N; "
                    "pass it, or None for n_i = n_e"
                )
            f = np.asarray(ion_density_ratio(_psin_of_r(geq, R)), dtype=float)
            if f.shape != R.shape or not np.all(np.isfinite(f)) or np.any(f <= 0.0):
                raise ValueError(
                    f"ion_density_ratio must give a finite positive n_i/n_e at each of "
                    f"the {R.size} Thomson radii, got {f!r}"
                )
        p = ne * (Te + f * Ti) * EQE
        if fallback_meta is None:
            sig = EQE * np.sqrt(
                ((Te + f * Ti) * sne) ** 2 + (ne * sTe) ** 2 + (ne * f * sTi) ** 2
            )
        else:
            # Ti = ratio*Te shares the same Te measurement, so Te and Ti are
            # correlated. Propagate p=e*ne*(1+f*ratio)*Te directly instead of
            # treating their temperature uncertainties as independent.
            ratio, ratio_sigma = fallback_meta
            sig = EQE * np.sqrt(
                ((1.0 + f * ratio) * Te * sne) ** 2
                + (ne * (1.0 + f * ratio) * sTe) ** 2
                + (ne * Te * f * ratio_sigma) ** 2
            )
        sig = np.maximum(sig, sigma_floor * p)   # floor (default 5%)

        rpress = [float(x) for x in R]
        zpress = [0.0] * len(R)
        pressr = [float(x) for x in p]
        sigpre = [float(x) for x in sig]
        fwtpre = [1.0] * len(R)

        if enc == "raw6":
            # synthetic edge anchor: separatrix p=0 pinned (run_raw6pts_and_compare.py:33-35)
            s_edge = sigma_floor * float(np.max(p))
            rpress.append(-1.0)
            zpress.append(0.0)
            pressr.append(0.0)
            sigpre.append(s_edge)
            fwtpre.append(1.0)
        return PressurePoints(rpress, zpress, pressr, sigpre, fwtpre, enc)

    if enc == "spline":
        psi_n, p = _spline_pressure(ods, time_ms)
        # An assumed Ti/Te is at least as uncertain as the ratio says: with
        # Ti = Te +/- 0.5 Te that is 25 % of p, above the fixed 15 %.
        ratio_fraction = _ratio_pressure_fraction(ods, _nearest_profile_index(ods, time_ms))
        s0 = max(SPLINE_SIG_FRAC, ratio_fraction or 0.0) * float(p[0])
        rpress = [float(-x) for x in psi_n]        # negative => psi_N abscissa
        pressr = [float(x) for x in p]
        sigpre = [s0] * len(psi_n)
        fwtpre = [float(_fwt(x)) for x in psi_n]
        return PressurePoints(rpress, None, pressr, sigpre, fwtpre, enc)

    raise ValueError(f"unknown encoding {encoding!r}; expected raw6, raw5 or spline")


# --------------------------------------------------------------------------- #
# Public: kfile text patching
# --------------------------------------------------------------------------- #

def inject_pressure_constraint(
    kfile_text: str,
    points: PressurePoints,
    *,
    encoding: str = "raw6",
) -> str:
    """Insert the ``KPRFIT=1`` pressure block before the first IN1 ``/``.

    The block layout matches the batch builders exactly:
    ``KPRFIT= 1``, ``NPRESS= N``, ``KPRESSB= 0``, then ``RPRESS`` (and
    ``ZPRESS`` for the real-space encodings), ``PRESSR``, ``SIGPRE``, ``FWTPRE``.
    ``ZPRESS`` is omitted when ``points.zpress is None`` (spline / flux-space),
    matching ``add_pressure`` in run_kinetic_efit_batch.py:73-83.
    """
    n = len(points.rpress)
    block = [
        "KPRFIT= 1",
        f"NPRESS= {n}",
        "KPRESSB= 0",
        _fmt_array("RPRESS", points.rpress),
    ]
    if points.zpress is not None:
        block.append(_fmt_array("ZPRESS", points.zpress))
    block.append(_fmt_array("PRESSR", points.pressr))
    block.append(_fmt_array("SIGPRE", points.sigpre))
    block.append(_fmt_array("FWTPRE", points.fwtpre))

    lines = kfile_text.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == "/":
            lines[i:i] = block
            return "\n".join(lines) + "\n"
    raise RuntimeError("no IN1 terminator '/' found in kfile text")


def scale_plasma(kfile_text: str, scale: float) -> str:
    """Rescale the ``PLASMA=`` value by ``scale`` (returns patched text).

    Lifted from run_kinetic_efit_batch.py:86-89 (which also returned the original
    value; here we return only the patched text per the frozen signature).
    """
    m = re.search(r"(?m)^\s*PLASMA\s*=\s*([-+0-9.eE]+)", kfile_text)
    if m is None:
        raise RuntimeError("no PLASMA= line found in kfile text")
    orig = float(m.group(1))
    return re.sub(r"(?m)^\s*PLASMA\s*=.*$", f"PLASMA= {orig * scale}", kfile_text)


# --------------------------------------------------------------------------- #
# Executable resolution (canonical $EFITHOME with legacy $EFIT compatibility)
# --------------------------------------------------------------------------- #

def _resolve_efit_executable(config: KineticEFITConfig) -> Optional[Path]:
    """Resolve EFIT through the canonical adapter configuration."""
    return _magnetic_find_efit_executable(
        EFITConfig(
            executable=config.executable,
            workdir=config.workdir,
            shot=config.shot,
            env=config.env,
            timeout=config.timeout,
        )
    )


def find_efit_executable(config: Optional[KineticEFITConfig] = None) -> Optional[Path]:
    """Public wrapper mirroring :func:`vaft.code.chease.find_chease_executable`."""
    return _resolve_efit_executable(config or KineticEFITConfig())


def _parse_chi2(logs: Sequence[Path]) -> Optional[float]:
    """Parse ``totalchi^2`` from EFIT logs (regex from run_raw6pts_and_compare.py:51)."""
    pat = re.compile(r"totalchi\^2 =\s*([0-9.Ee+-]+)")
    for lg in logs:
        try:
            text = Path(lg).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        m = pat.search(text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


# --------------------------------------------------------------------------- #
# Core-profiles orchestration (pure ODS -> ODS)
# --------------------------------------------------------------------------- #

def build_kinetic_core_profiles(
    ods: Any,
    geq: Any,
    time_ms: float,
    *,
    te_mode: str = "polynomial",
    ne_mode: str = "free_exponential",
    ti_mode: str = "polynomial",
    vtor_mode: str = "polynomial",
    ion_index: int = 0,
    time_tolerance_ms: float = 1.0,
    require_thomson: bool = False,
    require_ion: bool = False,
    ti_te_fallback: bool = True,
    ti_te_ratio: Any = "auto",
    coordinate: str = "auto",
    shot: Optional[int] = None,
) -> Any:
    """Fit whatever kinetic diagnostics are present and write ``core_profiles.profiles_1d``.

    Orchestrates (does NOT re-implement) the :mod:`vaft.process.profile` pipeline::

        equilibrium_mapping_thomson_scattering -> profile_fitting_thomson_scattering
        equilibrium_mapping_charge_exchange   -> profile_fitting_charge_exchange
          -> core_profiles(...)

    Both diagnostics are OPTIONAL: Thomson scattering supplies ne/Te (electrons)
    and the charge_exchange (IDS/CES) supplies Ti/Vtor (ions). Whatever is present
    is written -- ion-only gives ion temperature/velocity, both give the full
    kinetic slice with ``pressure_thermal``. At least one usable diagnostic is
    required (or set ``require_thomson`` / ``require_ion`` to fail loudly when
    one is missing).

    This is where VEST policy meets the machine-independent fitters.  With
    ``coordinate='auto'`` the radial coordinate the profiles are fitted in is
    taken from ``vest.yaml`` (``diagnostics.core_profiles.coordinate``,
    ``rho_tor_norm``); pass ``'rho_tor_norm'``, ``'rho_pol_norm'`` or
    ``'psi_norm'`` to override.  ``shot`` selects the policy era; it is
    inferred from the ODS when omitted.  The fitted coordinate and the ratio
    provenance are written beside the profile (``*_fit.parameters``,
    ``core_profiles.code.parameters``).

    Thomson-only slices (``ti_te_fallback=True`` and no usable ion fit): the ion
    temperature falls back to ``Ti = ti_te_ratio * Te``. The default
    ``ti_te_ratio='auto'`` resolves to the statistical VEST policy value in
    ``vest.yaml`` (currently an assumed Ti = Te; see
    :func:`vaft.machine_mapping.core_profiles.vest_core_profiles_policy`) and
    -- unlike the legacy ``Ti=Te`` fallback -- also writes
    ``pressure_thermal = e*ne*(1+ratio)*Te``, so the kinetic-EFIT spline
    encoding works for TS-only shots. Pass ``ti_te_ratio=None`` to restore the
    legacy ``Ti=Te`` fallback (no pressure written), or a float to force a
    coefficient. Slices with a real ion fit are unaffected.

    Pure ODS -> ODS: the passed ``ods`` is mutated in place and returned.

    ``time_tolerance_ms`` is forwarded to ``core_profiles`` for matching the
    equilibrium slice; widen it when the equilibrium and the diagnostic sample
    are at slightly different times.
    """
    from vaft.process import profile as _profile

    policy = None
    if coordinate == "auto" or isinstance(ti_te_ratio, str):
        policy = _core_profiles_policy(ods, shot)
    coord = policy.coordinate if coordinate == "auto" else str(coordinate)

    n_e_function = T_e_function = T_i_function = V_tor_function = None
    rho_ts = rho_cx = None

    # --- electrons: Thomson scattering (optional) ---
    if "thomson_scattering" in ods and len(ods["thomson_scattering.channel"]) > 0:
        try:
            rho_ts = _profile.equilibrium_mapping_thomson_scattering(ods, geq)
            n_e_function, T_e_function, *_ = _profile.profile_fitting_thomson_scattering(
                ods, time_ms, rho_ts,
                fitting_function_te=te_mode, fitting_function_ne=ne_mode,
                coordinate=coord,
            )
        except _profile.CoordinateUnavailableError:
            # not "no Thomson fit": the equilibrium cannot supply the policy's
            # coordinate, and the caller has to choose one, not lose the slice
            raise
        except Exception as exc:  # noqa: BLE001
            if require_thomson:
                raise
            print(f"[INFO] core_profiles at {time_ms} ms: no Thomson fit ({exc})")
            n_e_function = T_e_function = rho_ts = None
    elif require_thomson:
        raise ValueError(f"no thomson_scattering in ODS at {time_ms} ms")

    # --- ions: charge_exchange / IDS / CES (optional) ---
    if "charge_exchange" in ods and len(ods["charge_exchange.channel"]) > 0:
        try:
            rho_cx = _profile.equilibrium_mapping_charge_exchange(ods, geq)
            V_tor_function, T_i_function, *_ = _profile.profile_fitting_charge_exchange(
                ods, time_ms, rho_cx,
                fitting_function_ti=ti_mode, fitting_function_vtor=vtor_mode,
                ion_index=ion_index,
                coordinate=coord,
            )
        except _profile.CoordinateUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            if require_ion:
                raise
            print(f"[INFO] core_profiles at {time_ms} ms: no ion (charge_exchange) fit ({exc})")
            T_i_function = V_tor_function = rho_cx = None
    elif require_ion:
        raise ValueError(f"no charge_exchange in ODS at {time_ms} ms")

    if n_e_function is None and T_i_function is None:
        raise RuntimeError(
            f"no usable Thomson or charge_exchange fit at {time_ms} ms -- nothing to write"
        )

    # Resolve the statistical fallback coefficient only when it can be used
    # (Thomson-only slice with the fallback enabled); None keeps legacy Ti=Te.
    ratio = None
    record = None
    if ti_te_ratio is not None and T_i_function is None and ti_te_fallback:
        ratio, sigma = _resolve_ti_te_ratio(ti_te_ratio, ods=ods, shot=shot, policy=policy)
        record = _ti_te_ratio_record(ti_te_ratio, ratio, sigma, policy)

    _profile.core_profiles(
        ods,
        time_ms,
        rho_ts,
        n_e_function,
        T_e_function,
        T_i_function=T_i_function,
        V_tor_function=V_tor_function,
        ti_mapped_positions=rho_cx,
        time_tolerance_ms=time_tolerance_ms,
        geq=geq,
        ti_te_fallback=ti_te_fallback,
        ti_te_ratio=ratio,
        ti_te_ratio_record=record,
    )
    return ods


# --------------------------------------------------------------------------- #
# prepare / run
# --------------------------------------------------------------------------- #

#: Every KPPCUR assignment, wherever it sits on a namelist line; Fortran keeps the last.
_KPPCUR_ASSIGN = re.compile(r"(?i)(?<![A-Z0-9_])KPPCUR\s*=\s*([-+]?\d+)")


def _refuse_pressure_free_base(base_text: str, base_kfile: Any) -> None:
    """Refuse a base k-file with no p' basis (``KPPCUR = 0``, e.g. the ``rampup_force_free`` preset).

    The kinetic pressure rows constrain p'; with no p' coefficient EFIT has
    nothing to fit them with, ignores them silently and returns a
    magnetics-only, beta_p = 0 reconstruction labelled kinetic.
    """
    values = _KPPCUR_ASSIGN.findall(base_text or "")
    if values and int(values[-1]) == 0:
        raise ValueError(
            f"base k-file {base_kfile} has KPPCUR = 0 (no p' term): a kinetic pressure "
            "constraint cannot act on it; build the base with a preset that fits p'"
        )


def _select_kfile(kfiles: Sequence[Path], time_ms: Optional[float]) -> Optional[Path]:
    """Pick the kfile whose ``.<time>`` suffix is closest to ``time_ms``."""
    if not kfiles:
        return None
    if time_ms is None:
        return kfiles[0]
    best, best_d = kfiles[0], float("inf")
    for k in kfiles:
        # float("00306_320") is 306320.0 (underscores are digit separators),
        # so a sub-millisecond name must go through the shared decoder.
        microseconds = file_name_microseconds(k)
        if microseconds is None:
            continue
        t = microseconds / 1000.0
        d = abs(t - time_ms)
        if d < best_d:
            best_d, best = d, k
    return best


def prepare_kinetic_efit_inputs(
    ods: Any,
    geq: Any,
    config: KineticEFITConfig,
) -> KineticEFITInputs:
    """Generate the base magnetic kfile and build the kinetic pressure points.

    The base (magnetic) kfile text is produced with
    :func:`vaft.code.efit.generate_kfile` when the caller has not supplied one;
    the pressure points are built with :func:`kinetic_pressure_points` for the
    encoding in ``config``.
    """
    workdir = Path(config.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)

    shot = config.shot
    if shot is None:
        shot = _infer_shot(ods, None)

    if config.time_ms is None:
        raise ValueError("KineticEFITConfig.time_ms is required to build pressure points")

    if config.base_kfile is not None:
        # Patch a supplied base magnetic kfile (e.g. from the VEST filedb). The
        # profile-only ODS carries no magnetics, so generate_kfile cannot build one.
        base_kfile = Path(config.base_kfile).expanduser()
        base_text = base_kfile.read_text(encoding="utf-8")
        kfiles = (base_kfile,)
    else:
        # Base magnetic kfile via generate_kfile (needs magnetics in the ODS).
        preset = None
        if config.efit_preset:
            from .presets import efit_preset

            preset = efit_preset(config.efit_preset)
            if preset.pressure_free:
                # Refuse before building every slice's base k-file.
                _refuse_pressure_free_base(" KPPCUR = 0", f"preset {config.efit_preset!r}")
            generate_kfile(ods, shot, save_dir=str(workdir), config=preset.scientific)
        else:
            generate_kfile(ods, shot, save_dir=str(workdir))
        kfiles = _find_outputs(workdir, "k", shot)
        base_kfile = _select_kfile(kfiles, config.time_ms)
        base_text = Path(base_kfile).read_text(encoding="utf-8") if base_kfile is not None else ""
        if preset is not None and base_text:
            # A preset's &IN1 overrides (the H tapers, #2583) are part of its k-file.
            base_text = preset.kfile_text(base_text)
    _refuse_pressure_free_base(base_text, base_kfile)

    points = kinetic_pressure_points(
        ods, config.time_ms, geq, encoding=config.encoding,
        ti_te_ratio=config.ti_te_ratio,
        ti_te_ratio_sigma=config.ti_te_ratio_sigma,
        ion_density_ratio=config.ion_density_ratio,
    )

    ordered = ((base_kfile,) if base_kfile is not None else ()) + tuple(
        k for k in kfiles if k != base_kfile
    )
    return KineticEFITInputs(
        workdir=workdir,
        ods=ods,
        geqdsk=geq,
        base_kfile_text=base_text,
        points=points,
        kfiles=ordered,
    )


def run_kinetic_efit(
    inputs: KineticEFITInputs,
    config: KineticEFITConfig,
) -> KineticEFITResult:
    """Descending PLASMA-scale sweep; keep the largest converging scale.

    Reuses :func:`vaft.code.efit.run_efit` (which internally calls
    ``collect_efit_outputs``) for each scale.  Convergence is detected from a
    produced g-file; ``chi2`` is parsed from the EFIT log when available.  When
    the EFIT executable cannot be resolved (``$EFITHOME`` and ``$EFIT`` unset and
    ``config.executable`` None) a ``status='skipped'`` result is returned instead
    of raising.
    """
    workdir = Path(config.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)

    exe = _resolve_efit_executable(config)
    if exe is None:
        return KineticEFITResult(
            returncode=None,
            workdir=workdir,
            status="skipped",
            reason=_efit_unconfigured_reason(),
        )

    if not inputs.base_kfile_text:
        return KineticEFITResult(
            returncode=None,
            workdir=workdir,
            status="error",
            reason="no base kfile text to patch (inputs.base_kfile_text is empty)",
        )

    points = inputs.points
    if points is None:
        return KineticEFITResult(
            returncode=None,
            workdir=workdir,
            status="error",
            reason="no pressure points on inputs.points",
        )

    if inputs.kfiles:
        kname = Path(inputs.kfiles[0]).name
    elif config.shot is not None and config.time_ms is not None:
        # No ITIMEU is written on this path, so the name stays on the millisecond.
        kname = f"k0{config.shot}.{encode_time_suffix(int(round(config.time_ms)) * 1000)}"
    else:
        kname = "kfile.in"

    last: Any = None
    for scale in config.scales:      # descending: first success == max Ip
        scaled = scale_plasma(inputs.base_kfile_text, scale)
        patched = inject_pressure_constraint(scaled, points, encoding=config.encoding)

        scale_dir = workdir / f"s{int(round(scale * 100))}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        kpath = scale_dir / kname
        kpath.write_text(patched, encoding="utf-8")

        efit_config = EFITConfig(
            executable=str(exe),
            workdir=scale_dir,
            shot=config.shot,
            args=(str(int(config.grid_size)),),  # EFIT needs the grid size: `efit <n>`
            env=config.env,
            timeout=config.timeout,
            ordering_state=config.ordering_state,
        )
        efit_inputs = EFITInputs(
            workdir=scale_dir, kfiles=(kpath,), files=(kpath,)
        )
        efit_result = run_efit(efit_inputs, efit_config)
        last = efit_result

        if efit_result.gfiles:
            gfile = Path(efit_result.gfiles[0])
            chi2 = _parse_chi2(efit_result.logs)
            return KineticEFITResult(
                returncode=efit_result.returncode,
                workdir=scale_dir,
                gfile=gfile,
                scale=float(scale),
                converged=True,
                chi2=chi2,
                status="ok",
                efit_result=efit_result,
            )

    return KineticEFITResult(
        returncode=(last.returncode if last is not None else None),
        workdir=workdir,
        converged=False,
        status="ok",
        reason="no PLASMA scale converged",
        efit_result=last,
    )


# --------------------------------------------------------------------------- #
# End-to-end chain
# --------------------------------------------------------------------------- #

def run_kinetic_chain(
    ods: Any,
    geq: Any,
    time_ms: float,
    *,
    efit_config: KineticEFITConfig,
    chease_config: Any = None,
    **profile_modes: Any,
) -> dict:
    """Full kinetic chain: profiles -> kinetic EFIT -> optional CHEASE refine.

    Steps:
      1. :func:`build_kinetic_core_profiles` (accepts ``te_mode`` / ``ne_mode`` /
         ``ti_mode`` / ``vtor_mode`` / ``ion_index`` via ``**profile_modes``).
      2. :func:`prepare_kinetic_efit_inputs` + :func:`run_kinetic_efit`.
      3. When ``chease_config`` is given and the EFIT step converged,
         :func:`vaft.code.chease.refine_equilibrium` on the produced g-file.

    Returns ``{'ods', 'kinetic_efit': KineticEFITResult, 'chease': CHEASEResult|None}``.
    """
    from dataclasses import replace

    profile_modes.setdefault("shot", efit_config.shot)
    ods = build_kinetic_core_profiles(ods, geq, time_ms, **profile_modes)

    if efit_config.time_ms is None:
        efit_config = replace(efit_config, time_ms=time_ms)

    inputs = prepare_kinetic_efit_inputs(ods, geq, efit_config)
    kinetic_result = run_kinetic_efit(inputs, efit_config)

    chease_result = None
    if chease_config is not None and kinetic_result.ok and kinetic_result.gfile is not None:
        from vaft.code import chease as _chease

        chease_result = _chease.refine_equilibrium(kinetic_result.gfile, chease_config)

    return {
        "ods": ods,
        "kinetic_efit": kinetic_result,
        "chease": chease_result,
    }


# --------------------------------------------------------------------------- #
# Kinetic basis rule (#2583 section 2, decided 2026-12-04)
# --------------------------------------------------------------------------- #

#: The flag a slice built by a ``KINETIC_BASIS_FALLBACK`` preset carries.
KINETIC_FALLBACK_FLAG = "fallback"
#: The flag a slice whose kinetic R_out moved from the magnetic one carries.
KINETIC_REVIEW_FLAG = "review"
#: |R_out(kinetic) - R_out(magnetic selection)| above this flags ``review`` [m].
KINETIC_ROUT_GUARD_M = 0.05


def edge_anchor_sigma(points: Optional[PressurePoints]) -> Optional[float]:
    """SIGPRE [Pa] of the synthetic separatrix anchor (RPRESS = -1, PRESSR = 0), if the points carry one."""
    if points is None:
        return None
    sigmas = [float(sig) for r, p, sig in zip(points.rpress, points.pressr, points.sigpre)
              if float(r) == -1.0 and float(p) == 0.0]
    return max(sigmas) if sigmas else None


def select_kinetic_basis(
    judge: Callable[[str], Mapping[str, Any]],
    order: Optional[Sequence[str]] = None,
    fallback: Optional[Sequence[str]] = None,
) -> dict:
    """The first candidate ``judge(preset)`` accepts, trying ``order`` then ``fallback``; lazily.

    Returns ``{"preset", "flags", "candidates"}``: ``preset`` is None when
    nothing passes; a fallback selection carries ``fallback``.  Candidates after
    the selection are not judged (not run).
    """
    from .presets import KINETIC_BASIS_FALLBACK, KINETIC_BASIS_ORDER

    order = KINETIC_BASIS_ORDER if order is None else tuple(order)
    fallback = KINETIC_BASIS_FALLBACK if fallback is None else tuple(fallback)
    candidates = []
    for preset in (*order, *fallback):
        judged = dict(judge(preset))
        candidates.append({"preset": preset, **judged})
        if judged.get("accepted"):
            flags = [KINETIC_FALLBACK_FLAG] if preset in fallback else []
            return {"preset": preset, "flags": flags, "candidates": candidates}
    return {"preset": None, "flags": [], "candidates": candidates}


def judge_kinetic_solution(
    efit_result: Any,
    *,
    preset: str,
    pressure_floor_pa: Optional[float],
    criteria: Any = None,
) -> dict:
    """Judge one EFIT run of a kinetic candidate with the ramp-up ladder's acceptance.

    The same :class:`vaft.code.efit.rampup_ladder.LadderAcceptance` as the
    magnetic ladder (convergence, Ip, centre, li, beta_p, probe/loop chi2,
    diamagnetic, virial, positivity), except that the pressure may go down to
    ``-pressure_floor_pa`` (``None``: the magnetic, relative tolerance).  Returns
    ``accepted``, ``reasons``, ``metrics``, ``outcome`` and the output paths.
    """
    from vaft.data import read_aeqdsk
    from vaft.data.meqdsk import read_meqdsk

    from .presets import efit_preset
    from .rampup_ladder import (
        LadderAcceptance,
        candidate_outcome,
        converged_by_time,
        gfile_profile_checks,
        gfile_virial,
        mfile_fit_variables,
        slice_acceptance,
    )

    criteria = LadderAcceptance() if criteria is None else criteria
    text = (getattr(efit_result, "stdout", "") or "") + "\n" + (getattr(efit_result, "stderr", "") or "")
    verdicts = list(converged_by_time(text).values())
    verdict = verdicts[0] if len(verdicts) == 1 else None
    gfiles, afiles, mfiles = (list(getattr(efit_result, name, ()) or ()) for name in ("gfiles", "afiles", "mfiles"))
    gfile = Path(gfiles[0]) if len(gfiles) == 1 else None
    afile = Path(afiles[0]) if len(afiles) == 1 else None
    mfile = Path(mfiles[0]) if len(mfiles) == 1 else None
    problems, scalars, variables, virial, profile = [], None, None, None, None
    try:
        scalars = read_aeqdsk(afile).scalars if afile else None
    except Exception as error:  # noqa: BLE001 - an unreadable output rejects the candidate
        problems.append(f"a-file unreadable: {error!r}")
    try:
        variables = mfile_fit_variables(read_meqdsk(mfile)) if mfile else None
    except Exception as error:  # noqa: BLE001
        problems.append(f"m-file unreadable: {error!r}")
    if gfile is not None:
        try:
            virial = gfile_virial(gfile)
        except Exception:  # noqa: BLE001 - an unavailable virial refuses nothing
            virial = None
        try:
            profile = gfile_profile_checks(gfile, criteria.positivity_psi_n_max)
        except Exception as error:  # noqa: BLE001 - an unreadable profile fails positivity
            profile = {"error": repr(error)}
    judged = slice_acceptance(verdict=verdict, afile_scalars=scalars, mfile_variables=variables, criteria=criteria,
                              virial=virial, profile=profile, pressure_free=efit_preset(preset).pressure_free,
                              pressure_floor_pa=pressure_floor_pa)
    if problems or gfile is None:
        judged["accepted"] = False
        judged["reasons"].extend(problems + ([] if gfile is not None else ["no g-file"]))
    try:
        judged["metrics"]["chisq"] = float((scalars or {})["chisq"])
    except (KeyError, TypeError, ValueError):
        judged["metrics"]["chisq"] = None
    judged["outcome"] = candidate_outcome(verdict, judged)
    judged["exit_path"] = (verdict or {}).get("exit_path")
    judged["gfile"] = None if gfile is None else str(gfile)
    return judged


def _run_kfile_text(text: str, workdir: Path, kname: str, config: "KineticEFITConfig", exe: Path) -> Any:
    """Run EFIT once on one k-file text in ``workdir``."""
    workdir.mkdir(parents=True, exist_ok=True)
    kpath = workdir / kname
    kpath.write_text(text, encoding="utf-8")
    efit_config = EFITConfig(
        executable=str(exe), workdir=workdir, shot=config.shot,
        args=(str(int(config.grid_size)),), env=config.env, timeout=config.timeout,
        ordering_state=config.ordering_state,
    )
    return run_efit(EFITInputs(workdir=workdir, kfiles=(kpath,), files=(kpath,)), efit_config)


def run_kinetic_basis_ladder(
    ods: Any,
    geq: Any,
    time_ms: float,
    *,
    efit_config: "KineticEFITConfig",
    magnetic_rout_m: Optional[float] = None,
    criteria: Any = None,
    twin: bool = True,
    **profile_modes: Any,
) -> dict:
    """The kinetic chain with the basis chosen by the kinetic basis rule (#2583 section 2).

    Builds the profiles and the pressure points once, and the base k-file once
    with the default configuration (every candidate is the default k-file with
    its ``&IN1`` overrides).  Each candidate in
    :data:`vaft.code.efit.presets.KINETIC_BASIS_ORDER`, then
    :data:`~vaft.code.efit.presets.KINETIC_BASIS_FALLBACK`, is run at the
    measured PLASMA (scale 1.0, as the 2026-12-04 study ran them) with the
    pressure rows and judged by :func:`judge_kinetic_solution`, the pressure
    allowed down to -SIGPRE of the edge anchor; the first that passes is kept.
    The magnetic preset of the slice plays no part.

    When ``twin``, the selected preset is also run without the pressure rows
    (its unconstrained twin) and judged with the magnetic acceptance, so the
    change the pressure constraint makes can be attributed.  When
    ``magnetic_rout_m`` is given and the kept solution's R_out differs from it
    by more than :data:`KINETIC_ROUT_GUARD_M`, the slice is flagged ``review``.

    Returns ``{'ods', 'kinetic_efit': KineticEFITResult, 'basis': record}``.
    """
    from dataclasses import replace

    from .presets import DEFAULT_PRESET, KINETIC_BASIS_VERSION, efit_preset

    profile_modes.setdefault("shot", efit_config.shot)
    ods = build_kinetic_core_profiles(ods, geq, time_ms, **profile_modes)
    config = replace(efit_config, time_ms=time_ms if efit_config.time_ms is None else efit_config.time_ms,
                     efit_preset=None)
    workdir = Path(config.workdir).expanduser()
    record: dict = {"version": KINETIC_BASIS_VERSION, "preset": None, "flags": [], "candidates": [],
                    "scale": 1.0, "magnetic_rout_m": magnetic_rout_m}
    exe = _resolve_efit_executable(config)
    if exe is None:
        result = KineticEFITResult(returncode=None, workdir=workdir, status="skipped",
                                   reason=_efit_unconfigured_reason())
        return {"ods": ods, "kinetic_efit": result, "basis": record}
    inputs = prepare_kinetic_efit_inputs(ods, geq, config)
    if not inputs.base_kfile_text or inputs.points is None:
        result = KineticEFITResult(returncode=None, workdir=workdir, status="error",
                                   reason="no base kfile text or no pressure points")
        return {"ods": ods, "kinetic_efit": result, "basis": record}
    kname = Path(inputs.kfiles[0]).name if inputs.kfiles else f"k0{config.shot}.{int(round(config.time_ms)):05d}"
    floor = edge_anchor_sigma(inputs.points)
    record["pressure_floor_pa"] = floor
    runs: dict = {}

    def judge(name: str) -> dict:
        # A preset that is not an &IN1 override of the default is a registry
        # error, not a property of the slice: raised, not recorded as a reject.
        preset = efit_preset(name)
        if preset.scientific != efit_preset(DEFAULT_PRESET).scientific:
            raise ValueError(f"kinetic basis {name!r} is not an &IN1 override of {DEFAULT_PRESET}")
        try:
            text = inject_pressure_constraint(preset.kfile_text(inputs.base_kfile_text), inputs.points,
                                              encoding=config.encoding)
        except (ValueError, RuntimeError) as error:  # this slice's k-file refuses the patch: rejected
            return {"accepted": False, "outcome": "kfile_failed", "reasons": [f"k-file not built: {error!r}"],
                    "metrics": {}}
        try:
            runs[name] = _run_kfile_text(text, workdir / name, kname, config, exe)
        except Exception as error:  # noqa: BLE001 - a crashed candidate is rejected, the next is tried
            return {"accepted": False, "outcome": "not_converged", "reasons": [f"EFIT run failed: {error!r}"],
                    "metrics": {}}
        return judge_kinetic_solution(runs[name], preset=name, pressure_floor_pa=floor, criteria=criteria)

    chosen = select_kinetic_basis(judge)
    record.update(preset=chosen["preset"], flags=list(chosen["flags"]),
                  candidates=[{k: v for k, v in c.items() if k != "gfile"} for c in chosen["candidates"]])
    if chosen["preset"] is None:
        result = KineticEFITResult(returncode=None, workdir=workdir, converged=False, status="ok",
                                   reason="no kinetic basis passed the acceptance")
        return {"ods": ods, "kinetic_efit": result, "basis": record}
    selected = chosen["candidates"][-1]
    rout = selected.get("metrics", {}).get("rout_m")
    record["rout_m"] = rout
    if magnetic_rout_m is not None and rout is not None and abs(float(rout) - float(magnetic_rout_m)) > KINETIC_ROUT_GUARD_M:
        record["flags"].append(KINETIC_REVIEW_FLAG)
    if twin:
        name = chosen["preset"]
        try:
            twin_run = _run_kfile_text(efit_preset(name).kfile_text(inputs.base_kfile_text),
                                       workdir / f"{name}_twin", kname, config, exe)
            twin_judged = judge_kinetic_solution(twin_run, preset=name, pressure_floor_pa=None, criteria=criteria)
            record["twin"] = {"preset": name, "accepted": twin_judged["accepted"], "outcome": twin_judged["outcome"],
                              "reasons": twin_judged["reasons"],
                              "metrics": {k: twin_judged["metrics"].get(k)
                                          for k in ("beta_p", "li", "rout_m", "chisq", "ip_ratio", "rcntr_m")}}
        except Exception as error:  # noqa: BLE001 - the twin is for attribution, never a reason to fail
            record["twin"] = {"preset": name, "accepted": False, "outcome": "not_converged",
                              "reasons": [f"EFIT run failed: {error!r}"], "metrics": {}}
    efit_result = runs[chosen["preset"]]
    result = KineticEFITResult(
        returncode=getattr(efit_result, "returncode", None), workdir=workdir / chosen["preset"],
        gfile=Path(selected["gfile"]), scale=1.0, converged=True, chi2=selected.get("metrics", {}).get("chisq"),
        status="ok", efit_result=efit_result,
    )
    return {"ods": ods, "kinetic_efit": result, "basis": record}


__all__ = [
    "EQE",
    "PressurePoints",
    "KineticEFITConfig",
    "KineticEFITInputs",
    "KineticEFITResult",
    "build_kinetic_core_profiles",
    "kinetic_pressure_points",
    "inject_pressure_constraint",
    "scale_plasma",
    "find_efit_executable",
    "prepare_kinetic_efit_inputs",
    "run_kinetic_efit",
    "run_kinetic_chain",
    "edge_anchor_sigma",
    "judge_kinetic_solution",
    "run_kinetic_basis_ladder",
    "select_kinetic_basis",
]
