"""Pair EFIT results by native microseconds, including missing slices."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "workflow/efit_temporal"))
    import compare_468
    import qualify_468

    return qualify_468, compare_468


def test_fine_clock_keeps_both_endpoints(study):
    qualify, _ = study
    clock = qualify.cadence_times([0.318, 0.319], 200)
    np.testing.assert_array_equal(np.rint(clock * 1e6), np.arange(318000, 319001, 200))


@pytest.fixture
def pair(tmp_path):
    paths = tmp_path / "coarse", tmp_path / "fine"
    for path in paths:
        path.mkdir()
        report = dict(shot=39916, window_half_s=0.0005, efit_binary_sha256="binary",
                      scientific_sha256="config", box="routine", table_identity="table",
                      rows=[dict(time_us=318000, usable=True, status="usable")])
        (path / "report.json").write_text(json.dumps(report))
    return paths


@pytest.mark.parametrize("key", ["shot", "window_half_s", "efit_binary_sha256",
                                 "scientific_sha256", "table_identity", "duplicate", "absent"])
def test_incompatible_pairs_raise_before_loading_geometry(study, pair, key):
    _, compare = study
    path = pair[1] / "report.json"
    report = json.loads(path.read_text())
    if key == "duplicate":
        report["rows"] *= 2
    elif key == "absent":
        report["rows"].clear()
    else:
        report[key] = "changed"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        compare.compare(*pair)


def test_submillisecond_result_cannot_replace_lost_anchor(study, pair, monkeypatch):
    _, compare = study
    path = pair[1] / "report.json"
    report = json.loads(path.read_text())
    report["rows"] = [dict(time_us=318000, status="missing"),
                      dict(time_us=318200, status="usable", usable=True)]
    path.write_text(json.dumps(report))
    monkeypatch.setattr(compare, "paired_geometry", lambda left, right, times: {})
    result = compare.compare(*pair)
    assert result["lost_usable_us"] == [318000]
    assert result["additional"] == {"usable": 1}
    assert result["paired_usable"] == 0
