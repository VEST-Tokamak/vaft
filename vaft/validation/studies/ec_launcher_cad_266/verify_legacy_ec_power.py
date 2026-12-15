"""Compare historical EC detector samples with stored FileDB conversions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from vaft.database import raw as raw_db

# Each pair records the slope and intercept of log10(stored power) against
# detector voltage. These are archival transforms used for comparison.
SLOPE_6KW = -1.0 / 0.2763
INTERCEPT_6KW = 3.0 + 1.01745 / 0.2763
KLYSTRON_CATALOG_SLOPE = -1.0 / 0.2342523835180023
LOG_ERROR_LIMIT = 0.0005

GROUPS = {
    "6kw": {
        (27, 103): {"catalogue": (SLOPE_6KW, INTERCEPT_6KW)},
        (28, 104): {"catalogue": (SLOPE_6KW, INTERCEPT_6KW)},
    },
    "7.875ghz": {
        (96, 249): {
            "historical": (-4.2552, 4.477),
            "catalogue": (KLYSTRON_CATALOG_SLOPE, 5.0144),
        },
        (97, 250): {
            "historical": (-4.2552, 7.858),
            "catalogue": (KLYSTRON_CATALOG_SLOPE, 7.7180),
        },
        (98, 251): {
            "historical": (-4.2552, 7.707),
            "catalogue": (KLYSTRON_CATALOG_SLOPE, 7.7144),
        },
    },
    "diagnostics": {
        (159, 164): {"catalogue": (SLOPE_6KW, INTERCEPT_6KW)},
        (160, 165): {"catalogue": (SLOPE_6KW, INTERCEPT_6KW)},
        (161, 166): {"catalogue": (SLOPE_6KW, INTERCEPT_6KW)},
        (162, 167): {"catalogue": (SLOPE_6KW, INTERCEPT_6KW)},
    },
}


def verify_legacy_ec_power(
    shot: int, *, raw_source: raw_db.RawSource, group: str
) -> dict[str, Any]:
    """Compare formulas on aligned native clocks and report missing evidence.

    Positive finite stored values enter the comparison in log space. The
    comparison includes off and rail samples where they were exported, so
    a match describes the stored transform only.
    """
    reports = []
    for (raw_field, stored_field), models in GROUPS[group].items():
        report: dict[str, Any] = {"raw_field": raw_field, "stored_field": stored_field}
        reports.append(report)
        signals = {}
        for field in (raw_field, stored_field):
            try:
                signals[field] = raw_db.require_signal(
                    raw_db.vest_load(shot, field, sample_opt=raw_source),
                    shot=shot,
                    field=field,
                    signal_name=f"Historical EC field {field}",
                )
            except raw_db.RawSignalUnavailableError:
                continue
        if len(signals) != 2:
            report.update(
                status="missing",
                missing_fields=[field for field in (raw_field, stored_field) if field not in signals],
            )
            continue
        raw_time, voltage = signals[raw_field]
        stored_time, power = signals[stored_field]
        if not np.array_equal(raw_time, stored_time):
            report.update(status="clock_mismatch")
            continue
        valid = np.isfinite(voltage) & np.isfinite(power) & (power > 0)
        voltage, power = voltage[valid], power[valid]
        report["samples_compared"] = int(power.size)
        if power.size < 20 or np.ptp(voltage) < 0.03:
            report.update(status="insufficient_variation")
            continue
        log_power = np.log10(power)
        residuals = {
            name: float(np.quantile(np.abs(log_power - (slope * voltage + intercept)), 0.95))
            for name, (slope, intercept) in models.items()
        }
        report.update(
            status="matched" if min(residuals.values()) <= LOG_ERROR_LIMIT else "unmatched",
            matching_models=[key for key, err in residuals.items() if err <= LOG_ERROR_LIMIT],
            p95_absolute_log_error=residuals,
        )
    return {"shot": shot, "group": group, "pairs": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=int)
    parser.add_argument("raw_source", type=Path)
    parser.add_argument("group", choices=tuple(GROUPS))
    args = parser.parse_args()
    result = verify_legacy_ec_power(args.shot, raw_source=args.raw_source, group=args.group)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
