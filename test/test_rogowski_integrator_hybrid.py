"""Offline checks for the #2516 hybrid 109+275 reconstruction (no SQL access).

Synthetic truth: a known current, its derivative clipped at a rail as field 275
would record it, and an analog integral that either keeps the full area
(faithful 109) or loses the area beyond the rail (saturating 109).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "workflow" / "rogowski_integrator"
FAST = np.linspace(0.26, 0.36, 200_000)
SLOW = np.linspace(0.0, 1.0, 25_000)
RAILS = (-2.04717, 2.04769)
LSB = 6.2e-5
GAIN = 4.78e7  # A per (V s)


@pytest.fixture(scope="module")
def hy():
    sys.path.insert(0, str(HERE))
    try:
        spec = importlib.util.spec_from_file_location("hybrid_ip", HERE / "hybrid_ip.py")
        loaded = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = loaded
        spec.loader.exec_module(loaded)
        yield loaded
    finally:
        sys.modules.pop("hybrid_ip", None)
        sys.path.remove(str(HERE))


def _current(t):
    up = np.clip((t - 0.28) / 0.015, 0.0, 1.0)
    down = np.clip(1.0 - (t - 0.305) / 0.004, 0.0, 1.0)
    base = 150e3 * np.sin(0.5 * np.pi * up) ** 2 * down
    # one current spike during the quench: a 30 us rise clips the positive
    # rail, the 300 us decay stays well inside the negative one
    dt = np.clip(t - 0.3065, 0.0, None)
    spike = 8e3 * (1.0 - np.exp(-dt / 30e-6)) * np.exp(-dt / 300e-6)
    return base + spike


def _signals():
    current = _current(FAST)
    true_v = np.gradient(current, FAST) / GAIN
    v275 = np.round(np.clip(true_v, *RAILS) / LSB) * LSB
    return current, true_v, v275


def _integral(t, v):
    return np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])


def test_clusters_merge_close_stretches(hy):
    mask = np.zeros(FAST.size, dtype=bool)
    mask[1000:1010] = True
    mask[1500:1505] = True      # 0.25 ms later: same cluster
    mask[100_000:100_003] = True  # far away: its own cluster
    spans = hy.clusters(FAST, mask)
    assert spans == [(1000, 1504), (100_000, 100_002)]


def test_spike_is_clipped_and_masked(hy):
    _, true_v, v275 = _signals()
    assert true_v.max() > RAILS[1]
    mask = hy.saturation_mask(v275, LSB, RAILS, FAST[1] - FAST[0])
    assert mask.any()
    assert len(hy.clusters(FAST, mask)) >= 1


def test_bound_test_flags_a_saturating_109_and_passes_a_faithful_one(hy):
    current, true_v, v275 = _signals()
    mask = hy.saturation_mask(v275, LSB, RAILS, FAST[1] - FAST[0])
    spans = hy.clusters(FAST, mask)
    faithful = np.interp(SLOW, FAST, current, left=0.0, right=current[-1])
    # a 109 chain that clips at the SAME rail as 275 sits exactly on the bound;
    # one that limits harder (here at 60 % of the rail) loses more area than
    # the clipped 275 record allows, and that is what a violation means
    same_fast = GAIN * _integral(FAST, np.clip(true_v, *RAILS))
    same = np.interp(SLOW, FAST, same_fast, left=0.0, right=same_fast[-1])
    lossy_fast = GAIN * _integral(FAST, np.clip(true_v, 0.6 * RAILS[0], 0.6 * RAILS[1]))
    lossy = np.interp(SLOW, FAST, lossy_fast, left=0.0, right=lossy_fast[-1])

    good = hy.cluster_bound_test(FAST, v275, 0.0, GAIN, RAILS, LSB, SLOW, faithful, spans)
    bad = hy.cluster_bound_test(FAST, v275, 0.0, GAIN, RAILS, LSB, SLOW, lossy, spans)
    positive_good = [b for b in good if b["kind"] == "positive"]
    positive_bad = [b for b in bad if b["kind"] == "positive"]
    assert positive_good and positive_bad
    assert all(b["verdict"] == "satisfied" for b in positive_good)
    assert any(b["verdict"] == "violated" for b in positive_bad)
    on_bound = hy.cluster_bound_test(FAST, v275, 0.0, GAIN, RAILS, LSB, SLOW, same, spans)
    assert all(abs(b["excess_a"]) < 0.01 * 8e3 for b in on_bound if b["kind"] == "positive")


def test_stitch_takes_109_across_clusters(hy):
    current, _, v275 = _signals()
    mask = hy.saturation_mask(v275, LSB, RAILS, FAST[1] - FAST[0])
    spans = hy.clusters(FAST, mask)
    j = GAIN * hy.unsaturated_integral(FAST, v275, 0.0, mask)
    ip109 = np.interp(SLOW, FAST, current, left=0.0, right=current[-1])
    hybrid, _jumps = hy.stitch(FAST, j, SLOW, ip109, spans)
    end = FAST > 0.33
    # with a faithful 109 the hybrid ends where the current ends
    assert np.abs(hybrid[end] - current[end]).max() < 0.02 * current.max()
    # and without the cluster jumps the unsaturated integral would not
    assert np.abs(j[end] - current[end]).max() > np.abs(hybrid[end] - current[end]).max()


def test_fit_gain_recovers_gain(hy):
    current, true_v, _ = _signals()
    j = _integral(FAST, true_v)
    mask = np.zeros(FAST.size, dtype=bool)
    ip109 = np.interp(SLOW, FAST, current, left=0.0, right=current[-1])
    gain, r2, bins = hy.fit_gain(FAST, j, mask, SLOW, ip109, 0.272, 0.300)
    assert gain == pytest.approx(GAIN, rel=0.01)
    assert r2 > 0.999 and bins >= 20
