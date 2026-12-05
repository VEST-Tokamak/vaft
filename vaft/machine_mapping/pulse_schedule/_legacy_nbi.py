"""Source-bound conversion of verified legacy NBI controller T0 settings."""

from __future__ import annotations

from typing import NamedTuple


class _Evidence(NamedTuple):
    sheet: str
    t0_cell: str
    width_cell: str
    t0_ms: int
    width_ms: int
    channel: int
    onset_ms: float


_JAN_2020 = (
    "ShotLog_2020_01 #24420-24857.xlsx",
    "e18daa83671e48dcf3501ca3a50b79e218e3cd586d76a12c476536e2c0d43db1",
)
_JUN_2020 = (
    "ShotLog_2020_06 #26122-26949.xlsx",
    "87ecf6d8f97a2db9608d3458bf67c5ad5ef394edef712ba2e99cc6d33c518edf",
)
_MAR_2021 = (
    "ShotLog_2021_03 #31098-31960.xlsx",
    "d0703bb271f475157d58bc9a0820ae07a8a39bc42e9037908c28003e9ca93402",
)

# Audit records: vest_nbi_t0_verification_2026-12-05.json and the reviewed
# 24444/24560/31935 edges in vest_nbi_t0_candidate_edges_2026-12-05.json.
# Use the same FileDB edge estimator for all onsets. Preserve programmed widths.
_REVIEWED = {
    24440: (_JAN_2020, _Evidence("200102", "O52", "O54", -6000, 10, 140, 300.20)),
    24444: (_JAN_2020, _Evidence("200102", "O80", "O82", -6000, 10, 140, 300.20)),
    24560: (_JAN_2020, _Evidence("200111", "O10", "O12", -6000, 10, 140, 300.12)),
    24562: (_JAN_2020, _Evidence("200111", "O24", "O26", -6000, 4, 140, 300.12)),
    24646: (_JAN_2020, _Evidence("200115", "O193", "O195", -5990, 2, 140, 310.20)),
    24659: (_JAN_2020, _Evidence("200116", "O80", "O82", -5996, 2, 140, 304.12)),
    24661: (_JAN_2020, _Evidence("200116", "O94", "O96", -5994, 2, 140, 306.20)),
    24663: (_JAN_2020, _Evidence("200116", "O108", "O110", -5992, 2, 140, 308.20)),
    26532: (_JUN_2020, _Evidence("200616", "O150", "O152", -5994, 10, 140, 306.24)),
    26782: (_JUN_2020, _Evidence("200624", "O103", "O105", -5994, 2, 140, 306.20)),
    26783: (_JUN_2020, _Evidence("200624", "O110", "O112", -5992, 2, 140, 308.20)),
    26785: (_JUN_2020, _Evidence("200624", "O124", "O126", -5990, 2, 140, 310.20)),
    26786: (_JUN_2020, _Evidence("200624", "O131", "O133", -5990, 2, 140, 310.20)),
    26787: (_JUN_2020, _Evidence("200624", "O138", "O140", -5988, 2, 140, 312.20)),
    26788: (_JUN_2020, _Evidence("200624", "O145", "O147", -5986, 2, 140, 314.20)),
    31916: (_MAR_2021, _Evidence("210331", "R126", "T131", -5994, 10, 107, 306.04)),
    31923: (_MAR_2021, _Evidence("210331", "R176", "T181", -5993, 10, 107, 307.16)),
    31935: (_MAR_2021, _Evidence("210331", "R262", "T267", -5993, 10, 107, 307.08)),
    31936: (_MAR_2021, _Evidence("210331", "R269", "T274", -5993, 10, 107, 307.04)),
    31949: (_MAR_2021, _Evidence("210331", "R361", "T366", -5993, 4, 107, 307.08)),
    31951: (_MAR_2021, _Evidence("210331", "R375", "T380", -5993, 2, 107, 307.08)),
    31954: (_MAR_2021, _Evidence("210331", "R396", "T401", -5990, 7, 107, 310.24)),
}

_METHOD = "verified_legacy_nbi_t0"
_T0_IDENTIFIER = "NBI T0 (ms)"
_OFFSET_MS = 6300


def with_reviewed_nbi_timing(record: dict) -> dict:
    """Expose the reviewed beam window without changing the native ShotLog cells."""
    shot = record.get("shot")
    reviewed = _REVIEWED.get(shot)
    if reviewed is None:
        return record

    (workbook, sha256), evidence = reviewed
    source = record.get("source", {})
    entries = record.get("effective_timing", [])
    # Revalidate generated entries against the source, including records saved
    # by a previous extraction. Native entries remain available on a mismatch.
    native = [entry for entry in entries if entry.get("timing_conversion", {}).get("method") != _METHOD]
    fallback = record if native == entries else {**record, "effective_timing": native}
    if record.get("ambiguous") or (source.get("workbook"), source.get("sha256"), source.get("sheet")) != (
        workbook, sha256, evidence.sheet
    ):
        return fallback
    raw_t0 = str(evidence.t0_ms)
    raw_width = str(evidence.width_ms)
    if not any(
        {(evidence.t0_cell, raw_t0), (evidence.width_cell, raw_width)}
        <= {(cell["cell"], cell["raw"]) for cell in occurrence.get("cells", [])}
        for occurrence in record.get("source_occurrences", [])
    ):
        return fallback

    end_ms = evidence.t0_ms + evidence.width_ms
    nbi = [entry for entry in entries if entry.get("system") == "nbi"]
    if nbi and (
        len(nbi) != 1
        or nbi[0].get("identifier") != _T0_IDENTIFIER
        or nbi[0].get("cell") != evidence.t0_cell
        or nbi[0].get("raw") != raw_t0
        or nbi[0].get("inherited")
        or nbi[0].get("source_shot", shot) != shot
        or nbi[0].get("window_ms") not in ([evidence.t0_ms, evidence.t0_ms], [evidence.t0_ms, end_ms])
    ):
        return fallback

    entry = {
        **(nbi[0] if nbi else {}),
        "system": "nbi",
        "identifier": _T0_IDENTIFIER,
        "cell": evidence.t0_cell,
        "raw": raw_t0,
        "window_ms": [evidence.t0_ms, end_ms],
        "source_shot": shot,
        "inherited": False,
        "validation_flags": [],
        "daq_offset_ms": _OFFSET_MS,
        "timing_conversion": {
            "method": _METHOD,
            "logged_t0_ms": evidence.t0_ms,
            "daq_window_ms": [evidence.t0_ms + _OFFSET_MS, end_ms + _OFFSET_MS],
            "width_cell": evidence.width_cell,
            "logged_width_ms": evidence.width_ms,
            "waveform": {"filedb_channel": evidence.channel, "daq_onset_ms": evidence.onset_ms},
            "controller": {
                "file": "VEST_control_New_20180205.vi",
                "sha256": "2c12aa973598266db0e55d2551c9dc24bd800f4aafdfbf69f7b61c6a20fe0e1e",
                "daq_reference_ms": -200,
                "inferred_command_to_extraction_ms": 6500,
            },
        },
    }
    effective = [entry if item.get("system") == "nbi" else item for item in entries]
    if not nbi:
        effective.append(entry)
    return {**record, "effective_timing": effective}
