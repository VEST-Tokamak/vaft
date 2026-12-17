"""Evaluate the adopted 10 kW ECH unit correction on archived VEST shots.

This study reports candidate coupler summaries from a documented RF window.
The operational EC mapper and stored DAQ products retain their own entry points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from vaft.database import raw as raw_db

CAMPAIGN = range(44261, 44305)
DIRECTION_FIELDS = {"forward": 228, "reflected": 230}
TRIAL_VOLTAGE_BOUNDS = (0.5, 2.1)
RfState = Literal["on", "off", "unknown"]


def _summarize(power: np.ndarray) -> dict[str, float | int | None]:
    finite = power[np.isfinite(power)]
    return {
        "valid_samples": int(finite.size),
        "median_w": float(np.median(finite)) if finite.size else None,
        "p95_w": float(np.quantile(finite, 0.95)) if finite.size else None,
        "maximum_w": float(np.max(finite)) if finite.size else None,
    }


def upper_ec_candidate_summary(
    shot: int,
    *,
    raw_source: raw_db.RawSource,
    window_s: tuple[float, float],
    rf_state: RfState,
) -> dict[str, Any]:
    """Summarize upstream power for the November 2024 upper EC campaign.

    Pass an independently supported RF state and an explicit half-open DAQ
    window in seconds. The provisional voltage bounds reject samples before
    conversion. The peak is retained as a quality diagnostic. The median uses
    only accepted samples, and paired net power requires matching native clocks.
    """
    if shot not in CAMPAIGN:
        raise ValueError("The adopted candidate covers shots 44261–44304")
    start, end = window_s
    if not (np.isfinite(start) and np.isfinite(end) and start < end):
        raise ValueError("Expected a finite DAQ window with start < end")
    if rf_state not in ("on", "off", "unknown"):
        raise ValueError("Expected RF state on, off, or unknown")

    result: dict[str, Any] = {
        "shot": shot,
        "rf_state": rf_state,
        "window_s": [start, end],
        "measurement_plane": "Directional coupler, upstream of the 3-stub tuner",
        "calibration_status": "candidate",
        "calibration": "later legacy 10 kW formula with mW-to-W correction",
        "voltage_bounds_v": list(TRIAL_VOLTAGE_BOUNDS),
        "traces": {},
        "net": None,
    }
    traces = {}
    for direction, field in DIRECTION_FIELDS.items():
        report: dict[str, Any] = {"field": field, "status": rf_state}
        result["traces"][direction] = report
        if rf_state != "on":
            continue
        try:
            time, voltage = raw_db.require_signal(
                raw_db.vest_load(shot, field, sample_opt=raw_source),
                shot=shot,
                field=field,
                signal_name=f"Upper 10 kW ECH {direction} detector",
            )
        except raw_db.RawSignalUnavailableError as error:
            report.update(status="unavailable", reason=str(error))
            continue

        time = np.asarray(time, dtype=float)
        voltage = np.asarray(voltage, dtype=float)
        if (
            time.ndim != 1
            or time.shape != voltage.shape
            or not np.all(np.diff(time) > 0)
            or not np.all(np.isfinite(time))
        ):
            raise ValueError(f"Invalid native DAQ samples for field {field}")
        inside = (time >= start) & (time < end)
        time, voltage = time[inside], voltage[inside]
        low, high = TRIAL_VOLTAGE_BOUNDS
        valid = np.isfinite(voltage) & (low <= voltage) & (voltage <= high)
        power = np.full(voltage.shape, np.nan)
        # Original stored exponent includes +6.3. Convert its mW candidate
        # to W in log space, shifting the exponent by -3.
        power[valid] = 10.0 ** ((0.9768 - voltage[valid]) / 0.249 + 3.3)
        report.update(
            status="candidate" if valid.any() else "invalid",
            samples=int(power.size),
            **_summarize(power),
        )
        traces[direction] = (time, power)

    if len(traces) == 2:
        forward_time, forward = traces["forward"]
        reflected_time, reflected = traces["reflected"]
        if np.array_equal(forward_time, reflected_time):
            result["net"] = _summarize(forward - reflected)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=int)
    parser.add_argument("raw_source", type=Path)
    parser.add_argument("--window-s", required=True, type=float, nargs=2)
    parser.add_argument("--rf-state", required=True, choices=("on", "off", "unknown"))
    args = parser.parse_args()
    result = upper_ec_candidate_summary(
        args.shot,
        raw_source=args.raw_source,
        window_s=tuple(args.window_s),
        rf_state=args.rf_state,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
