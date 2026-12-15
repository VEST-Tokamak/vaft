"""Achieved magnetic-axis evidence in free-boundary scans."""

import json

import numpy as np
import pytest

from test_tokamaker_free_boundary import _config, _scan
from tokamaker_fakes import make_fake_oft
from vaft.code.tokamaker import free_boundary as fb


@pytest.fixture
def recording_solver(monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    solver = fb.import_oft().TokaMaker
    get_stats = solver.get_stats

    def stats(self):
        centroid = [0.3, 0.0] if self._solve_count == 1 else [0.5, 0.0]
        return {**get_stats(self), "Ip_centroid": centroid}

    monkeypatch.setattr(solver, "get_stats", stats)
    return solver, calls


def test_jump_tracks_reused_o_point_independently_of_centroid(tmp_path, monkeypatch, recording_solver):
    solver, calls = recording_solver
    solve = solver.solve

    def solve_in_place(self):
        solve(self)
        if self._solve_count == 3:
            self.o_point[:] = [0.46, -0.08]

    monkeypatch.setattr(solver, "solve", solve_in_place)
    first, second, third = _scan(tmp_path).run().cases
    assert tuple(first.achieved["o_point"]) == (0.4, 0.0)
    assert first.achieved["Ip_centroid"] == [0.3, 0.0]
    assert second.achieved["Ip_centroid"] == third.achieved["Ip_centroid"] == [0.5, 0.0]
    assert second.discontinuity["axis_jump_m"] == 0.0
    assert second.discontinuity["flagged"] is False
    assert third.discontinuity["axis_jump_m"] == pytest.approx(0.1)
    assert third.discontinuity["flagged"] is True

    resumed = _scan(tmp_path, jump_thresholds={"axis_m": 0.11}).run(resume=True)
    assert resumed.cases[2].achieved["o_point"] == [0.46, -0.08]
    assert resumed.cases[2].discontinuity["axis_jump_m"] == pytest.approx(0.1)
    assert resumed.cases[2].discontinuity["flagged"] is False
    assert sum(call[0] == "solve" for call in calls) == 3


@pytest.mark.parametrize("invalid", [
    AttributeError(), RuntimeError(), None, [-1, 0], [0, 0], [np.inf, 0], [0.4, np.nan],
    [0.4], [0.4, 0, 0], ["0.4", 0], [True, 0], [[0.4], [0]],
    [np.timedelta64(1, "ns"), 0], [0.4, np.timedelta64(1, "ps")],
    np.array([1, 2], dtype="timedelta64[ns]"),
])
def test_unavailable_axis_omits_both_adjacent_jumps(tmp_path, monkeypatch, recording_solver, invalid):
    solver, _ = recording_solver

    def point(self):
        if self._solve_count != 2:
            return [0.4, 0.0]
        if isinstance(invalid, Exception):
            raise invalid
        return invalid

    monkeypatch.setattr(solver, "o_point", property(point, lambda self, value: None), raising=False)
    config = _config(tmp_path, r0_target=0.35, v0_target=0.01)
    result = _scan(tmp_path, config=config, hold=("axis_position",)).run()
    assert len(result.succeeded) == 3
    assert "o_point" not in result.cases[1].achieved
    for case in result.cases[1:]:
        assert "axis_jump_m" not in case.discontinuity
        assert case.discontinuity["flagged"] is False


@pytest.mark.parametrize("axis", [(0.46, -0.08), None], ids=["valid", "unavailable"])
def test_failed_wall_check_uses_pre_stats_axis(tmp_path, monkeypatch, recording_solver, axis):
    solver, _ = recording_solver
    solve, get_stats, wall_check = solver.solve, solver.get_stats, fb._wall_check

    def solve_in_place(self):
        solve(self)
        if self._solve_count == 2:
            self.o_point[:] = axis if axis is not None else [np.nan, 0.0]

    def stats(self):
        self.o_point[:] = [0.55, 0.02]
        return {**get_stats(self), "o_point": [0.61, 0.03]}

    def check(mygs, limiter):
        if mygs._solve_count == 2:
            raise RuntimeError("wall check failed")
        return wall_check(mygs, limiter)

    monkeypatch.setattr(solver, "solve", solve_in_place)
    monkeypatch.setattr(solver, "get_stats", stats)
    monkeypatch.setattr(fb, "_wall_check", check)
    first, failed, third = _scan(tmp_path).run().cases
    assert first.ok and third.ok
    assert failed.status is fb.CaseStatus.FAILED
    assert "wall check failed" in failed.error
    payload = json.loads(failed.manifest.read_text())
    assert payload["status"] == fb.CaseStatus.FAILED.value
    if axis is None:
        assert "o_point" not in failed.achieved
        assert "o_point" not in payload["achieved"]
    else:
        assert failed.achieved["o_point"] == axis
        assert payload["achieved"]["o_point"] == list(axis)


def test_resume_clears_legacy_centroid_flag_without_losing_drsep(tmp_path, recording_solver):
    _, calls = recording_solver
    first, second, third = _scan(tmp_path).run().cases
    for case in (second, third):
        payload = json.loads(case.manifest.read_text())
        if case is second:
            del payload["achieved"]["o_point"]
            payload["discontinuity"].update(axis_jump_m=0.2, flagged=True)
            payload["topology"]["d_r_sep"] = 0.0
        else:
            payload["topology"].update(topology="limited", d_r_sep=0.04)
        case.manifest.write_text(json.dumps(payload))

    _, second, third = _scan(tmp_path).run(resume=True).cases
    assert sum(call[0] == "solve" for call in calls) == 3
    assert second.discontinuity == {
        "reference": first.case_id, "flagged": False, "topology_changed": False,
    }
    assert json.loads(second.manifest.read_text())["discontinuity"] == second.discontinuity
    assert "axis_jump_m" not in third.discontinuity
    assert third.discontinuity["topology_changed"] is True
    assert third.discontinuity["d_r_sep_jump_m"] == pytest.approx(0.04)
    assert third.discontinuity["flagged"] is True
