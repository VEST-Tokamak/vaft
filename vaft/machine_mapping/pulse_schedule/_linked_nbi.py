"""NBI timing recovered from explicit beam-test links and paired waveforms."""

from __future__ import annotations

from typing import NamedTuple


class _Review(NamedTuple):
    sheet: str
    test: int
    reference_cell: str
    t0_cell: str
    setting_width_cell: str
    output_width_cell: str
    logged_output_width_ms: float
    scope_sha256: str
    scope_edges_ms: tuple[float, float]
    daq_sha256: str
    daq_edges_ms: tuple[float, float]


class _CollapseReview(NamedTuple):
    test: int
    reference_cell: str
    t0_cell: str
    setting_width_cell: str
    output_width_cell: str
    logged_output_width_ms: float
    vest_marker: tuple[str, str]
    vest_t0_cell: str
    scope_filename: str
    scope_sha256: str
    scope_edges_ms: tuple[float, float]
    scope_anchor_ms: float
    daq_sha256: str
    daq_anchor_ms: float
    daq_fields: tuple[int, ...]
    daq_sampling_ms: float
    anchor_description: str


_VEST_WORKBOOK = "ShotLog_2022_12 #38129-38327.xlsx"
_VEST_SHA256 = "99c3e7c684200c2ac489e35f6c02a8bbf06e1770c27f175d7dca24dcb854dce4"
_NB_WORKBOOK = "NB ShotLog_2022_12 #1039~.xlsx"
_NB_SHA256 = "1b710f68ec2cc6ece8a719174ef242a7af24e4dc5be04e90e0b4e310ba54e724"

# Compare the scope's CH2 rise and CH1 collapse with both edges of the
# coincident response on DAQ fields 229 and 231. The field dictionary labels
# them ECH monitors. The responses are timing evidence, not NBI calibrations.
_REVIEWS = {
    38325: _Review(
        "221227", 1079, "AC60", "M63", "N63", "X62", 10,
        "cc6283c85272c6e401d21f3630fb30a277ce3926fc3643fc02f8bc7d0f17749e",
        (0.061, 10.020),
        "f57d0ffda6c775687aab5251bfbb3a23170ba3186c40d6e908fb072688080a83",
        (306.02, 315.94),
    ),
    38326: _Review(
        "221228", 1126, "AC244", "M247", "N247", "X246", 1.7,
        "b0b4681f6e52698669acf8a36bbe985efa26dcecae7ce60a6ce17f58695a8e43",
        (0.091, 1.693),
        "a7d36dcc5ed121424c8703895b22b9a9457a31e2de7b54d3212f2ca7beca1315",
        (306.01, 307.64),
    ),
}

_OCTOBER = {
    "sheet": "231025",
    "vest_workbook": "ShotLog_2023_10 #41125-41542.xlsx",
    "vest_sha256": "6283c69477e11e36a9d44226ec0c9477e3767af5b6a8a30c4d695252a45b0830",
    "nb_workbook": "NB ShotLog_2023_10 #1382~1458.xlsx",
    "nb_sha256": "bf6a3a0b6a93b5f51f901f6aba4e51fb77b5afe0deb9798edde258136fe435f6",
    "scope_folder": "2023_10_#1382~",
}
_NOVEMBER = {
    "sheet": "231107",
    "vest_workbook": "ShotLog_2023_11 #41543-41789.xlsx",
    "vest_sha256": "a866106bedd0b3863e8232961d8c49f8184086312fbabf63fa027f909b0a1494",
    "nb_workbook": "NB ShotLog_2023_11 #1459~1476.xlsx",
    "nb_sha256": "6e6a6d2593f9d2f0f951c4af2419291e23125d794dcfaf4017d7e6da554ce3c8",
    "scope_folder": "2023_11_#1458~",
}
_SHARED_NOVEMBER_CARD = ("A4", "41627-41629")
_SLOPE = "Scope CH1 voltage-collapse slope and concurrent DAQ transients."
_IMPULSE = "Scope CH1 negative spike and CH2 positive spike at collapse, matched to the DAQ transient."
_ROUNDED_START_MS = 300.0

_COLLAPSE_REVIEWS = {
    41456: (_OCTOBER, _CollapseReview(
        1433, "AD84", "M87", "N87", "Y86", 10, ("A30", "41456"), "P30",
        "41456_ALL.csv", "cf45783ceecc1ea5f712e8389fdb82a262613c0b58ff58f148c6013d3d1ce27d",
        (0.07486, 10.01540), 10.01540,
        "4d064c5467576557b40ee398ca12b56931f0d0a087786e695f9cbf21a5609972",
        309.98, (109, 216), 0.04, _SLOPE,
    )),
    41464: (_OCTOBER, _CollapseReview(
        1439, "AD132", "M135", "N135", "Y134", 10, ("A57", "41464"), "P57",
        "41464_ALL.csv", "fd618e7f23f7e29a1502d9bb38f7e968cc86ac4998d36d8835df00ec4b33f7d0",
        (0.07512, 10.02505), 10.02505,
        "a0e4303e207fa7d5310c624503d1f5d73171a5d6e2409e057db098f4fa153476",
        309.98, (109, 216), 0.04, _SLOPE,
    )),
    41627: (_NOVEMBER, _CollapseReview(
        1462, "AD28", "M31", "N31", "Y30", 10, _SHARED_NOVEMBER_CARD, "P4",
        "1462_ALL.csv", "4e5c71de5f1857944dc6d4bedc29bfb5d268928704ca4221a6f3af228ec02db8",
        (0.06933, 8.81511), 8.83011,
        "191566bcaf5f21bcdb145d3d15d71454c75928f2d1fa978cbcb7e2fb320cd385",
        308.776, (129, 177), 0.004, _IMPULSE,
    )),
    41628: (_NOVEMBER, _CollapseReview(
        1463, "AD36", "M39", "N39", "Y38", 1.5, _SHARED_NOVEMBER_CARD, "P4",
        "1463_ALL.csv", "5d264aa2319be3018050dca6a1a8af0fd8f1597f600b13bac81afe276e2bbac7",
        (0.05193, 1.50524), 1.51024,
        "dc4d3c9cd0c2a36131f6245f613b4281c5d7eb899ca84fc3b4dbde48d48b76b2",
        301.464, (75, 187, 189), 0.004, _IMPULSE,
    )),
    41629: (_NOVEMBER, _CollapseReview(
        1464, "AD44", "M47", "N47", "Y46", 10, _SHARED_NOVEMBER_CARD, "P4",
        "1464_ALL.csv", "aab5d386b9d2346ee30af8a16a54c3f9323041bf30c430e7dd6b58ba8e0fc65a",
        (0.05627, 10.02527), 10.02527,
        "42003d5a268e24e4e3736d2985521cb52eac82812ce6da2b6143ab5e5841aeed",
        309.98, (109, 216), 0.04, _SLOPE,
    )),
}


def _extraction_event(shot, source, cell, window, conversion):
    return {
        "system": "nbi",
        "identifier": "Beam extraction",
        "type_description": "Neutral-beam extraction timing from paired scope and DAQ waveforms",
        "provider": "VEST NB ShotLog and aligned scope/DAQ waveforms",
        "source": source,
        "cell": cell,
        "raw": "6.498",
        "source_shot": shot,
        "window_ms": list(window),
        "daq_offset_ms": 0,
        "timing_conversion": conversion,
    }


def _reviewed_collapse_event(record: dict) -> dict | None:
    shot = record.get("shot")
    case = _COLLAPSE_REVIEWS.get(shot)
    if case is None:
        return None
    campaign, review = case
    source = record.get("source", {})
    if (source.get("workbook"), source.get("sha256"), source.get("sheet")) != (
        campaign["vest_workbook"], campaign["vest_sha256"], campaign["sheet"]
    ):
        return None
    marker_cell, marker = review.vest_marker
    occurrences = [
        {cell["cell"]: cell["raw"] for cell in block["cells"]}
        for block in record.get("source_occurrences", [])
    ]
    matching = [cells for cells in occurrences if cells.get(marker_cell) == marker]
    if not matching or any(cells.get(review.vest_t0_cell) not in (None, "") for cells in matching):
        return None

    offset = review.daq_anchor_ms - review.scope_anchor_ms
    daq_window = [round(edge + offset, 3) for edge in review.scope_edges_ms]
    width_ms = round(daq_window[1] - daq_window[0], 3)
    schedule_window = [_ROUNDED_START_MS, round(_ROUNDED_START_MS + width_ms, 3)]
    nb_source = {"workbook": campaign["nb_workbook"], "sha256": campaign["nb_sha256"], "sheet": campaign["sheet"]}
    return _extraction_event(shot, nb_source, review.t0_cell, schedule_window, {
        "method": "paired_nb_shotlog_scope_daq_collapse",
        "time_reference": "vest_daq",
        "daq_synchronization": "matched_collapse_transient",
        "start_reconstructed": True,
        "schedule_window_ms": schedule_window,
        "schedule_basis": "Use a nominal 300 ms onset and retain the waveform-derived pulse duration.",
        "nbi_test_number": review.test,
        "vest_reference_cell": review.reference_cell,
        "vest_shotlog": {
            **source,
            "shot_cell": marker_cell,
            "shot_cell_raw": marker,
            "t0": {"cell": review.vest_t0_cell, "raw": None, "unit": "ms"},
        },
        "logged_t0": {"value": 6.498, "unit": None},
        "logged_setting_width_ms": {"value": 13, "cell": review.setting_width_cell},
        "logged_output_width_ms": {"value": review.logged_output_width_ms, "cell": review.output_width_cell},
        "scope": {
            "path": f"6. user/정윤호/{campaign['scope_folder']}/{review.scope_filename}",
            "sha256": review.scope_sha256,
            "beam_edge_channels": ["CH2", "CH1"],
            "edge_times_ms": list(review.scope_edges_ms),
        },
        "daq": {
            "path": f"raw/{shot}/vest_{shot}_daq_raw.json.gz",
            "sha256": review.daq_sha256,
            "timing_proxy_fields": list(review.daq_fields),
            "sample_interval_ms": review.daq_sampling_ms,
        },
        "alignment": {
            "anchor": review.anchor_description,
            "scope_anchor_ms": review.scope_anchor_ms,
            "daq_anchor_ms": review.daq_anchor_ms,
            "scope_zero_on_daq_ms": round(offset, 6),
            "daq_window_ms": daq_window,
        },
    })


def reviewed_linked_nbi_event(record: dict) -> dict | None:
    """Return an already DAQ-aligned event for a verified source card."""
    shot = record.get("shot")
    if record.get("ambiguous") or any(entry.get("system") == "nbi" for entry in record.get("effective_timing", [])):
        return None
    review = _REVIEWS.get(shot)
    if review is None:
        return _reviewed_collapse_event(record)
    source = record.get("source", {})
    if (source.get("workbook"), source.get("sha256"), source.get("sheet")) != (
        _VEST_WORKBOOK, _VEST_SHA256, review.sheet
    ):
        return None
    if not any(
        {("A2", str(shot)), ("P3", "NB &camera")} <= {(cell["cell"], cell["raw"]) for cell in block["cells"]}
        for block in record.get("source_occurrences", [])
    ):
        return None

    nb_source = {"workbook": _NB_WORKBOOK, "sha256": _NB_SHA256, "sheet": review.sheet}
    return _extraction_event(shot, nb_source, review.t0_cell, review.daq_edges_ms, {
        "method": "paired_nb_shotlog_scope_daq",
        "time_reference": "vest_daq",
        "daq_synchronization": "matched_waveform_edges",
        "nbi_test_number": review.test,
        "vest_reference_cell": review.reference_cell,
        "vest_shotlog": {**source, "shot_cell": "A2", "remark_cell": "P3"},
        "logged_t0": {"value": 6.498, "unit": None},
        "logged_setting_width_ms": {"value": 13, "cell": review.setting_width_cell},
        "logged_output_width_ms": {"value": review.logged_output_width_ms, "cell": review.output_width_cell},
        "scope": {
            "path": f"6. user/정윤호/2022_12_#1039~/{review.test}_ALL.csv",
            "sha256": review.scope_sha256,
            "beam_edge_channels": ["CH2", "CH1"],
            "edge_times_ms": list(review.scope_edges_ms),
        },
        "daq": {
            "path": f"raw/{shot}/vest_{shot}_daq_raw.json.gz",
            "sha256": review.daq_sha256,
            "timing_proxy_fields": [229, 231],
            "sample_interval_ms": 0.04,
            "edge_times_ms": list(review.daq_edges_ms),
        },
    })
