"""Read-only survey of VEST SQL field 275 and its pairing with field 109 (#2516 WP1).

Field 275 is the inner plasma-current Rogowski signal *before* integration,
according to VEST operations (2026-12-02). Field 109 (RC03) is the existing
integrated measurement that production ``magnetics.ip`` is built from.

The SQL ``shotDataField`` table labels 275 ``HI_PlasmaCurrent`` with unit
``A``. The user has stated that this label is wrong, so nothing here takes
units or meaning from it. The label is recorded in the output only as
provenance.

The survey answers WP1's questions without fitting any model:

* which shots store a 275 row at all, and in which waveform table;
* which of those rows hold a usable waveform, as opposed to a placeholder,
  non-finite values, or a flat DC level carrying only quantization noise;
* per shot: the 275 and 109 sampling, record window, rail (clipping) hits,
  and quiet-window offset and noise;
* for shots where both channels are active, one *relative* consistency check:
  a least-squares fit of the 109 trace to the numerical integral of the 275
  trace (gain, sign, linear drift and relative lag). This tests whether the
  two channels look like the same measurement chain. It is **not** an absolute
  calibration and it is **not** a transfer-function identification (WP3).

Every row also records *why* a shot could not be judged. That is part of the
coverage answer, not a gap in it.

Usage (needs live VEST SQL access; resumable through ``--cache``)::

    PYTHONPATH=$PWD python workflow/rogowski_integrator/survey_field_275.py \\
        --shots 41000-49289 --cache /tmp/f275.jsonl \\
        --table workflow/rogowski_integrator/field_275_survey.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import numpy as np

from vaft.database import raw as raw_db

RAW_FIELD = 275
INTEGRATED_FIELD = 109

#: Quiet window for offset and noise estimates [s, machine time]. VEST
#: breakdown is after 0.28 s in every era surveyed, and the 275 record starts
#: at the fast-DAQ trigger (0.26 s), so the first 10 ms precede the discharge.
QUIET_WINDOW_S = (0.260, 0.270)

#: Fit window for the 275/109 relative check [s]. This is the overlap of the
#: 275 fast record (0.26-0.36 s) with the 109 slow record.
FIT_WINDOW_S = (0.260, 0.360)

#: Relative lags (275 integral shifted against 109) searched [s].
LAG_SEARCH_S = np.arange(-200e-6, 200.1e-6, 5e-6)

#: A 275 record whose peak-to-peak spans fewer quantization steps than this is
#: called flat: a DC level with ADC noise, no waveform.
FLAT_MAX_LEVELS = 50

#: Minimum number of samples at one rail before the record is called clipped.
MIN_RAIL_HITS = 2

#: Field-275 ADC rails [V], *observed* as the saturated extremes shared by
#: every clipped record from 45000 on (-2.04717 / +2.04769). Not documented
#: hardware values; a sample within half a quantization step counts as a hit.
RAIL_275_V = (-2.04717, 2.04769)

#: Pair verdict thresholds. ``consistent`` means the 109 record is explained
#: by the integrated 275 record: R^2 of the binned fit at least
#: ``CONSISTENT_R2`` and a gain inside ``CONSISTENT_GAIN_PER_S``. The band is
#: deliberately wide around the population median (-478 1/s, unclipped,
#: 44795-47113): it must admit the clipping bias (|K| up to ~-500 1/s at many
#: rail hits) and reject records that are some other signal (K of either sign,
#: 1e2-1e7 1/s). It is a coverage criterion, not a calibration.
CONSISTENT_R2 = 0.9
CONSISTENT_GAIN_PER_S = (-600.0, -380.0)

#: Below this 109 excursion [V] a non-consistent fit is reported as
#: ``small_signal``: the binned record is then dominated by noise and pickup,
#: so a low R^2 there says nothing about the chain.
SMALL_SIGNAL_109_V = 0.1

#: Physical inboard-limiter transition (#214/#216): the empirically identified
#: carbon change. Not the legacy processing switch (47117).
CARBON_TRANSITION_SHOT = 47114

#: Fit bin [s]. The 109 slow DAQ samples a ~0.2-0.7 MHz pickup band without
#: visible anti-aliasing (a 635 kHz line in 275 appears in 109 at its 10 kHz
#: alias), so both sides are averaged over the same 1 ms bins before the fit.
FIT_BIN_S = 1e-3


@dataclass
class ShotRow:
    shot: int
    date: str = ""
    # inventory
    table_275: str = ""
    table_109: str = ""
    # field-275 content
    status_275: str = "missing_shot"
    n_275: int = 0
    dt_275_s: float = math.nan
    t0_275_s: float = math.nan
    t1_275_s: float = math.nan
    finite_frac_275: float = math.nan
    levels_275: int = 0
    lsb_275_v: float = math.nan
    min_275_v: float = math.nan
    max_275_v: float = math.nan
    quiet_mean_275_v: float = math.nan
    quiet_std_275_v: float = math.nan
    rail_hits_pos_275: int = 0
    rail_hits_neg_275: int = 0
    # field-109 content
    status_109: str = "missing_shot"
    n_109: int = 0
    dt_109_s: float = math.nan
    t0_109_s: float = math.nan
    t1_109_s: float = math.nan
    min_109_v: float = math.nan
    max_109_v: float = math.nan
    quiet_mean_109_v: float = math.nan
    quiet_std_109_v: float = math.nan
    # relative 275/109 consistency (both active and 275 unclipped)
    pair_status: str = ""
    fit_gain_per_s: float = math.nan
    fit_drift_v_per_s: float = math.nan
    fit_lag_s: float = math.nan
    fit_r2: float = math.nan
    fit_resid_rms_v: float = math.nan
    peak_abs_109_v: float = math.nan
    error: str = ""
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# inventory


def _shots_with_field(cursor, table: str, fld: int, lo: int, hi: int) -> set[int]:
    shots: set[int] = set()
    for start in range(lo, hi + 1, 1000):
        cursor.execute(
            f"SELECT DISTINCT shotCode FROM {table} "
            "WHERE shotCode BETWEEN %s AND %s AND shotDataFieldCode = %s",
            (start, min(start + 999, hi), fld),
        )
        shots |= {int(row[0]) for row in cursor.fetchall()}
    return shots


def field_inventory(lo: int, hi: int) -> dict[int, dict[str, set[int]]]:
    """``{275: {table: shots}}``: which waveform table stores a 275 row.

    One indexed range query per table and thousand-shot block: the composite
    ``(shotCode, shotDataFieldCode)`` index serves it without reading payloads.
    Field 109 is not inventoried over the whole range -- it is in nearly every
    shot, and on ``shotDataWaveform_2`` one row per *sample* makes that scan
    the slowest part of the survey. It is resolved per 275 shot instead.
    """
    if raw_db.DB_POOL is None:
        raw_db.init_pool()
    conn = raw_db.DB_POOL.get_connection()
    try:
        cursor = conn.cursor()
        try:
            return {
                fld: {
                    table: _shots_with_field(cursor, table, fld, lo, hi)
                    for table in raw_db._WAVEFORM_TABLES.values()
                }
                for fld in (RAW_FIELD,)
            }
        finally:
            cursor.close()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# per-channel description


def _quantization_step(values: np.ndarray) -> float:
    levels = np.unique(values)
    if levels.size < 2:
        return math.nan
    steps = np.diff(levels)
    steps = steps[steps > 0]
    return float(np.min(steps)) if steps.size else math.nan


def _window(time: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
    return (time >= bounds[0]) & (time < bounds[1])


def describe_275(row: ShotRow, time: np.ndarray, values: np.ndarray) -> None:
    row.n_275 = int(values.size)
    if values.size < 3:
        row.status_275 = "placeholder"
        return
    row.t0_275_s, row.t1_275_s = float(time[0]), float(time[-1])
    # The stored time strings carry 7 significant digits, so the per-sample
    # difference is quantized; the span over the sample count is exact.
    row.dt_275_s = (row.t1_275_s - row.t0_275_s) / (values.size - 1)
    finite = np.isfinite(values)
    row.finite_frac_275 = float(finite.mean())
    if not finite.all():
        row.status_275 = "nonfinite"
        return
    row.levels_275 = int(np.unique(values).size)
    row.lsb_275_v = _quantization_step(values)
    row.min_275_v, row.max_275_v = float(values.min()), float(values.max())
    quiet = _window(time, QUIET_WINDOW_S)
    if quiet.sum() > 10:
        row.quiet_mean_275_v = float(values[quiet].mean())
        row.quiet_std_275_v = float(values[quiet].std())
    lsb = row.lsb_275_v if math.isfinite(row.lsb_275_v) else 0.0
    span_levels = (row.max_275_v - row.min_275_v) / lsb if lsb > 0 else 0.0
    if span_levels < FLAT_MAX_LEVELS:
        row.status_275 = "flat"
        return
    row.rail_hits_neg_275 = int(np.sum(values <= RAIL_275_V[0] + 0.5 * lsb))
    row.rail_hits_pos_275 = int(np.sum(values >= RAIL_275_V[1] - 0.5 * lsb))
    row.status_275 = "active"


def describe_109(row: ShotRow, time: np.ndarray, values: np.ndarray) -> None:
    row.n_109 = int(values.size)
    if values.size < 3:
        row.status_109 = "placeholder"
        return
    row.t0_109_s, row.t1_109_s = float(time[0]), float(time[-1])
    row.dt_109_s = (row.t1_109_s - row.t0_109_s) / (values.size - 1)
    if not np.isfinite(values).all():
        row.status_109 = "nonfinite"
        return
    row.min_109_v, row.max_109_v = float(values.min()), float(values.max())
    quiet = _window(time, QUIET_WINDOW_S)
    if quiet.sum() > 10:
        row.quiet_mean_109_v = float(values[quiet].mean())
        row.quiet_std_109_v = float(values[quiet].std())
    if np.unique(values).size < FLAT_MAX_LEVELS:
        row.status_109 = "flat"
        return
    row.status_109 = "active"


# --------------------------------------------------------------------------
# relative consistency


def _cumulative_integral(time: np.ndarray, values: np.ndarray) -> np.ndarray:
    increments = 0.5 * (values[1:] + values[:-1]) * np.diff(time)
    return np.concatenate([[0.0], np.cumsum(increments)])


def _bin_mean(values: np.ndarray, per_bin: int) -> np.ndarray:
    usable = values.size // per_bin * per_bin
    return values[:usable].reshape(-1, per_bin).mean(axis=1)


def relative_fit(
    t275: np.ndarray, v275: np.ndarray, t109: np.ndarray, v109: np.ndarray
) -> dict[str, float]:
    """Fit ``v109(t) = a + K * int(v275 - quiet mean)(t - lag) + d * t``.

    The 275 trace is integrated on its own 2 MHz grid and only then sampled at
    the 109 times. A running integral is its own low-pass, so sampling it does
    not alias the raw 275 noise into the slow grid. Both sides are then
    averaged over the same ``FIT_BIN_S`` bins, which suppresses the aliased
    pickup that the 109 record carries (see ``FIT_BIN_S``).

    ``K`` carries the sign and gain of 109 relative to 275 [1/s]; ``d`` absorbs
    a linear drift (offset in either chain). Constant input and output offsets
    are not separately identifiable from this fit (#2516 WP3), so the 275 quiet
    mean is removed before integration and the residual linear term is
    reported, not interpreted.
    """
    quiet = _window(t275, QUIET_WINDOW_S)
    centred = v275 - v275[quiet].mean()
    integral = _cumulative_integral(t275, centred)
    in_fit = _window(t109, FIT_WINDOW_S)
    # keep a margin so every shifted sample stays inside the 275 record
    margin = float(np.max(np.abs(LAG_SEARCH_S)))
    in_fit &= (t109 >= t275[0] + margin) & (t109 <= t275[-1] - margin)
    tf, yf = t109[in_fit], v109[in_fit]
    dt109 = (t109[-1] - t109[0]) / (t109.size - 1)
    per_bin = max(1, int(round(FIT_BIN_S / dt109)))
    tb, yb = _bin_mean(tf, per_bin), _bin_mean(yf, per_bin)
    if tb.size < 20:
        raise ValueError("fewer than 20 fit bins overlap the 275 record")
    total = float(np.sum((yb - yb.mean()) ** 2))
    best: dict[str, float] | None = None
    for lag in LAG_SEARCH_S:
        xb = _bin_mean(np.interp(tf - lag, t275, integral), per_bin)
        design = np.column_stack([np.ones_like(tb), xb, tb - tb[0]])
        coef, *_ = np.linalg.lstsq(design, yb, rcond=None)
        resid = yb - design @ coef
        r2 = 1.0 - float(np.sum(resid**2)) / total if total > 0 else math.nan
        if best is None or r2 > best["r2"]:
            best = {
                "gain": float(coef[1]),
                "drift": float(coef[2]),
                "lag": float(lag),
                "r2": r2,
                "rms": float(np.sqrt(np.mean(resid**2))),
            }
    assert best is not None
    best["peak"] = float(np.max(np.abs(yb - yb[0])))
    return best


# --------------------------------------------------------------------------
# driver


def _load(shot: int, fld: int) -> tuple[np.ndarray, np.ndarray] | None:
    out = raw_db.load_raw(shot, fld)
    if out is None:
        return None
    time, values = out
    return np.asarray(time, dtype=float), np.asarray(values, dtype=float)


def _table_holding(shot: int, fld: int) -> str:
    """The waveform table that stores ``fld`` for ``shot``, or ``""``."""
    conn = raw_db.DB_POOL.get_connection()
    try:
        cursor = conn.cursor()
        try:
            for table in raw_db._WAVEFORM_TABLES.values():
                cursor.execute(
                    f"SELECT 1 FROM {table} WHERE shotCode = %s AND shotDataFieldCode = %s LIMIT 1",
                    (int(shot), int(fld)),
                )
                if cursor.fetchall():
                    return table
            return ""
        finally:
            cursor.close()
    finally:
        conn.close()


def survey_shot(shot: int, date: str, tables: dict[int, str]) -> ShotRow:
    row = ShotRow(shot=shot, date=date)
    row.table_275 = tables.get(RAW_FIELD, "")
    row.table_109 = _table_holding(shot, INTEGRATED_FIELD)
    row.status_275 = "missing_field" if not row.table_275 else row.status_275
    row.status_109 = "missing_field" if not row.table_109 else row.status_109
    try:
        data_275 = _load(shot, RAW_FIELD) if row.table_275 else None
        data_109 = _load(shot, INTEGRATED_FIELD) if row.table_109 else None
        if row.table_275:
            if data_275 is None:
                row.status_275 = "load_failed"
            else:
                describe_275(row, *data_275)
        if row.table_109:
            if data_109 is None:
                row.status_109 = "load_failed"
            else:
                describe_109(row, *data_109)
        if row.status_275 == "active" and row.status_109 == "active":
            clipped = (
                row.rail_hits_pos_275 >= MIN_RAIL_HITS
                or row.rail_hits_neg_275 >= MIN_RAIL_HITS
            )
            # A clipped derivative integrates to a wrong current, so a
            # clipped shot's fit partly measures the clipping. It is fitted
            # anyway and kept apart by its status.
            fit = relative_fit(*data_275, *data_109)
            row.pair_status = "fitted_clipped" if clipped else "fitted"
            row.fit_gain_per_s = fit["gain"]
            row.fit_drift_v_per_s = fit["drift"]
            row.fit_lag_s = fit["lag"]
            row.fit_r2 = fit["r2"]
            row.fit_resid_rms_v = fit["rms"]
            row.peak_abs_109_v = fit["peak"]
            if abs(fit["lag"]) >= float(np.max(np.abs(LAG_SEARCH_S))) - 1e-9:
                row.notes.append("lag at search edge")
    except raw_db.MixedCadenceError as exc:  # pragma: no cover - live data
        row.error = f"MixedCadenceError: {exc}"
    except Exception as exc:  # pragma: no cover - live data
        row.error = f"{type(exc).__name__}: {exc}"
    return row


def _parse_range(text: str) -> tuple[int, int]:
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def _read_cache(path: Path | None) -> dict[int, dict]:
    if path is None or not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            item = json.loads(line)
            rows[int(item["shot"])] = item
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--shots", required=True, help="inclusive range, e.g. 41000-49289")
    parser.add_argument("--cache", type=Path, help="JSONL of finished rows (resumable)")
    parser.add_argument("--table", type=Path, help="CSV output")
    parser.add_argument("--meta", type=Path, help="JSON provenance and coverage summary")
    args = parser.parse_args(argv)
    logging.disable(logging.WARNING)

    lo, hi = _parse_range(args.shots)
    raw_db.init_pool()
    shot_dates = {s: d for s, d in raw_db.list_shots(shot_min=lo, shot_max=hi)}
    inventory = field_inventory(lo, hi)

    def tables_for(shot: int) -> dict[int, str]:
        found = {}
        for fld, per_table in inventory.items():
            holders = [table for table, shots in per_table.items() if shot in shots]
            if holders:
                found[fld] = "+".join(holders)
        return found

    candidates = sorted(set(shot_dates) | {
        s for per_table in inventory.values() for shots in per_table.values() for s in shots
    })
    cache = _read_cache(args.cache)
    handle = args.cache.open("a") if args.cache else None
    try:
        for index, shot in enumerate(candidates):
            if shot in cache:
                continue
            date = shot_dates.get(shot)
            tables = tables_for(shot)
            if not tables:
                # No 275 row: recorded for coverage, 109 not examined.
                row = ShotRow(shot=shot, date=date.isoformat() if date else "")
                row.status_275 = "missing_field" if date else "missing_shot"
                row.status_109 = "not_examined"
            else:
                row = survey_shot(shot, date.isoformat() if date else "", tables)
            cache[shot] = asdict(row)
            if handle:
                handle.write(json.dumps(cache[shot]) + "\n")
                handle.flush()
            if index % 200 == 0:
                print(f"{shot} {row.status_275} {row.status_109} {row.pair_status}", flush=True)
    finally:
        if handle:
            handle.close()

    rows = [cache[s] for s in sorted(cache) if lo <= s <= hi]
    if args.table:
        names = [f.name for f in fields(ShotRow)]
        names.insert(names.index("pair_status") + 1, "pair_verdict")
        with args.table.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
            writer.writeheader()
            for item in rows:
                item = dict(item)
                item["notes"] = "; ".join(item.get("notes") or [])
                item["pair_verdict"] = pair_verdict(item)
                writer.writerow({k: _fmt(item.get(k)) for k in names})
    if args.meta:
        label = raw_db.name(RAW_FIELD)
        meta = {
            "generated": datetime.now().isoformat(timespec="seconds"),
            "shot_range": [lo, hi],
            "sql_source": "VEST SQL shot / shotDataWaveform_2 / shotDataWaveform_3 (read-only)",
            "field_275_db_label": {
                "name": label[0], "unit": label[1],
                "status": "label stated wrong by the user (2026-12-02); not used",
            },
            "field_109_db_label": dict(zip(("name", "unit"), raw_db.name(INTEGRATED_FIELD))),
            "quiet_window_s": QUIET_WINDOW_S,
            "fit_window_s": FIT_WINDOW_S,
            "flat_max_levels": FLAT_MAX_LEVELS,
            "summary": summarize(rows),
        }
        args.meta.write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return 0


def pair_verdict(row: dict) -> str:
    """``consistent`` / ``small_signal`` / ``inconsistent``, or ``""`` if unfitted."""
    if not str(row.get("pair_status", "")).startswith("fitted"):
        return ""
    gain, r2 = row.get("fit_gain_per_s"), row.get("fit_r2")
    lo, hi = CONSISTENT_GAIN_PER_S
    if r2 is not None and r2 >= CONSISTENT_R2 and gain is not None and lo < gain < hi:
        return "consistent"
    peak = row.get("peak_abs_109_v")
    if peak is not None and peak < SMALL_SIGNAL_109_V:
        return "small_signal"
    return "inconsistent"


def _fmt(value):
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    return value


def _gain_stats(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    gain = np.array([r["fit_gain_per_s"] for r in rows])
    drift = np.array([r["fit_drift_v_per_s"] for r in rows])
    return {
        "n": len(rows),
        "gain_per_s_median": round(float(np.median(gain)), 1),
        "gain_per_s_iqr": [round(float(q), 1) for q in np.percentile(gain, [25, 75])],
        "drift_v_per_s_median": round(float(np.median(drift)), 3),
    }


def summarize(rows: list[dict]) -> dict:
    def first(pred):
        hits = [r["shot"] for r in rows if pred(r)]
        return (min(hits), max(hits), len(hits)) if hits else None

    count: dict[str, int] = {}
    for r in rows:
        count[r["status_275"]] = count.get(r["status_275"], 0) + 1
    verdicts: dict[str, int] = {}
    for r in rows:
        v = pair_verdict(r)
        if v:
            verdicts[v] = verdicts.get(v, 0) + 1
    consistent = [r for r in rows if pair_verdict(r) == "consistent"]
    first_consistent = min((r["shot"] for r in consistent), default=None)
    by_era = {}
    for label, lo, hi in (
        ("pre_carbon", first_consistent or 0, CARBON_TRANSITION_SHOT - 1),
        ("carbon", CARBON_TRANSITION_SHOT, 10**9),
    ):
        for status in ("fitted", "fitted_clipped"):
            by_era[f"{label}_{status}"] = _gain_stats(
                [r for r in consistent if lo <= r["shot"] <= hi and r["pair_status"] == status]
            )
    return {
        "shots_examined": len(rows),
        "status_275_counts": count,
        "stored_275_first_last_n": first(lambda r: bool(r["table_275"])),
        "active_275_first_last_n": first(lambda r: r["status_275"] == "active"),
        "paired_active_first_last_n": first(
            lambda r: r["status_275"] == "active" and r["status_109"] == "active"
        ),
        "pair_verdict_counts": verdicts,
        "consistent_first_last_n": first(lambda r: pair_verdict(r) == "consistent"),
        "consistent_gain_by_era_and_clipping": by_era,
    }


if __name__ == "__main__":
    sys.exit(main())
