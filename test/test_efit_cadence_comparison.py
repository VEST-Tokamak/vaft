"""Pair EFIT results by native microseconds, including missing slices."""

import json
from pathlib import Path
import sys
from unittest.mock import Mock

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


def write_case(path, box, interval_us, shot=39916, *, times=(318000,), vacuum=()):
    from qualify_468 import BOXES

    path.mkdir(parents=True)
    report = dict(shot=shot, window_half_s=0.0005, efit_binary_sha256="binary",
                  scientific_sha256="config", box=box, domain=BOXES[box], interval_us=interval_us,
                  table_identity=f"table-{box}", vacuum=vacuum, nominal_count=len(times) + len(vacuum),
                  seconds={}, storage={"bytes": 1},
                  rows=[dict(time_us=t, usable=True, status="usable") for t in times])
    (path / "report.json").write_text(json.dumps(report))
    (path / "validation.json").write_text("{}")
    return path


@pytest.fixture
def pair(tmp_path, study):
    return write_case(tmp_path / "coarse", "routine", 1000), write_case(tmp_path / "fine", "routine", 200)


@pytest.fixture
def geometry(study, monkeypatch):
    mock = Mock(return_value={})
    monkeypatch.setattr(study[1], "paired_geometry", mock)
    return mock


@pytest.mark.parametrize("left,right", [
    (("routine", 1000), ("b02", 200)),
    (("routine", 200), ("routine", 1000)),
    (("routine", 1000), ("routine", 1000)),
    (("b02", 200), ("routine", 200)),
    (("routine", 500), ("b02", 500)),
])
def test_invalid_pair_rejected_before_geometry(study, tmp_path, geometry, left, right):
    paths = write_case(tmp_path / "left", *left), write_case(tmp_path / "right", *right)
    with pytest.raises(ValueError):
        study[1].compare(*paths)
    geometry.assert_not_called()


@pytest.fixture
def study_root(study, tmp_path, monkeypatch):
    qualify, compare = study
    monkeypatch.setattr(compare, "load_omas_json", lambda *args, **kwargs: {})
    monkeypatch.setattr(compare, "classify_equilibrium_regimes", lambda source: [])
    for shot in (39916, 42929, 42962):
        base = tmp_path / "pilot" if shot == 39916 else tmp_path / "full" / str(shot)
        for box in qualify.BOXES:
            write_case(base / f"{box}-1000", box, 1000, shot, times=(318000, 319000))
            write_case(base / f"{box}-200", box, 200, shot, times=(318000, 318200, 318600, 318800, 319000),
                       vacuum=[(0.3184, 1000.0)])
    return tmp_path


def test_main_compares_both_clocks_and_boxes_with_vacuum_gap(study, study_root, geometry):
    study[1].main(study_root)
    results = json.loads((study_root / "comparison.json").read_text())
    assert set(results) == {"39916", "42929", "42962"}
    for shot in results.values():
        for box in ("routine", "b02"):
            assert shot[box]["runs"]["200"]["vacuum"] == 1
            assert shot[box]["cadence_comparison"]["paired_usable"] == 2
            assert shot[box]["cadence_comparison"]["additional"] == {"usable": 3}
        for dt, count in (("1000", 2), ("200", 5)):
            domain = shot["domain_comparison"][dt]
            assert domain["paired_usable"] == count
            assert domain["additional"] == {}


@pytest.mark.parametrize("wrong", ["shot", "box", "interval_us", "domain"])
def test_main_rejects_consistently_mislabeled_reports(study, study_root, geometry, wrong):
    qualify, compare = study
    for path in (study_root / "pilot").glob("*/report.json"):
        report = json.loads(path.read_text())
        other = "b02" if report["box"] == "routine" else "routine"
        if wrong == "shot":
            report["shot"] = 42929
        elif wrong == "interval_us":
            report["interval_us"] = 200 if report["interval_us"] == 1000 else 1000
        else:
            report["domain"] = qualify.BOXES[other]
            if wrong == "box":
                report.update(box=other, table_identity=f"table-{other}")
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=wrong):
        compare.main(study_root)
    geometry.assert_not_called()


def test_main_checks_domain_clocks_before_cadence_geometry(study, study_root, geometry):
    path = study_root / "pilot/b02-200/report.json"
    report = json.loads(path.read_text())
    report["rows"].pop(1)
    report["vacuum"].insert(0, [0.3182, 1000.0])
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="requested times"):
        study[1].main(study_root)
    geometry.assert_not_called()


@pytest.mark.parametrize("extra_side", ["routine", "b02"])
def test_domain_pair_requires_identical_requested_times(study, tmp_path, geometry, extra_side):
    paths = [write_case(tmp_path / box, box, 200, times=(318000, 318200) if box == extra_side else (318000,))
             for box in ("routine", "b02")]
    with pytest.raises(ValueError, match="requested times"):
        study[1].compare(*paths)
    geometry.assert_not_called()


@pytest.mark.parametrize("key", ["shot", "window_half_s", "efit_binary_sha256",
                                 "scientific_sha256", "table_identity", "duplicate", "absent", "off_clock"])
def test_incompatible_pairs_raise_before_loading_geometry(study, pair, geometry, key):
    _, compare = study
    path = pair[1] / "report.json"
    report = json.loads(path.read_text())
    if key == "duplicate":
        report["rows"] *= 2
    elif key == "absent":
        report["rows"].clear()
    elif key == "off_clock":
        report["rows"].append(dict(time_us=318201, status="missing"))
    else:
        report[key] = "changed"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        compare.compare(*pair)
    geometry.assert_not_called()


def test_submillisecond_result_cannot_replace_lost_anchor(study, pair, geometry):
    _, compare = study
    path = pair[1] / "report.json"
    report = json.loads(path.read_text())
    report["rows"] = [dict(time_us=318000, status="missing"),
                      dict(time_us=318200, status="usable", usable=True)]
    path.write_text(json.dumps(report))
    result = compare.compare(*pair)
    assert result["lost_usable_us"] == [318000]
    assert result["additional"] == {"usable": 1}
    assert result["paired_usable"] == 0


@pytest.mark.parametrize("native_times,reason", [
    ([0.318, 0.31800001], "duplicate native time"),
    ([0.3182], "missing native times"),
])
def test_geometry_requires_one_native_slice_per_usable_time(study, pair, monkeypatch, native_times, reason):
    _, compare = study

    def load(path):
        times = native_times if path.parent == pair[1] else [0.318]
        return {"equilibrium.time_slice": {i: {"time": t} for i, t in enumerate(times)}}

    monkeypatch.setattr(compare, "load", load)
    with pytest.raises(ValueError, match=f"{reason}.*318000"):
        compare.compare(*pair)


def test_geometry_matches_native_microseconds_in_any_order(study, pair, monkeypatch):
    _, compare = study

    def load(path):
        times = [0.318, 0.3182] if path.parent == pair[0] else [0.3182, 0.318]
        return {"equilibrium.time_slice": {
            i: {"time": t, "profiles_1d.psi": np.array([0., 1.]), "profiles_1d.q": [i, 2.]}
            for i, t in enumerate(times)
        }}

    monkeypatch.setattr(compare, "load", load)
    result = compare.paired_geometry(*pair, [318000, 318200])
    assert result[318000]["native_q0"] == [0., 1.]
    assert result[318200]["native_q0"] == [1., 0.]
