"""#2685 WP3. Characterize OFT 26.9 sampling independently of absolute q accuracy.

Both conventions are explicit test inputs. Physical s runs from 0 at the
axis to 1 at the separatrix. Only pressure is evaluated on the axis.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import tokamaker_diverted_probe as probe


def test_stats_requires_opt_in_before_launch_or_import(monkeypatch):
    monkeypatch.delenv("VAFT_RUN_OFT_DIVERTED", raising=False)
    for run in (probe.probe, probe._native):
        with pytest.raises(RuntimeError, match="VAFT_RUN_OFT_DIVERTED=1"):
            run(0, "stats")


def test_stats_preserves_raw_results_and_changed_coordinates():
    def get_q(psi, compute_geo=False):
        if compute_geo:
            np.testing.assert_array_equal(psi, [0.99, 0.95, 0.02])
            psi[:] = [0.75, 0.5, 0.25]  # Even in-place changes must be visible.
            return psi, [3, np.nan, 5]
        np.testing.assert_allclose(psi, [0.98, 0.95, 0.05, 0.02])
        return psi, [6, 7, 8, 9]

    eq = SimpleNamespace(
        psi_convention=1,
        get_stats=lambda: {"q_95": 11, "q_0": 12, "P_ax": 13},
        get_q=get_q,
        get_profiles=lambda psi: (psi, None, None, 2 * psi, None),
    )
    data = probe.sample_stats(eq)
    json.dumps(data, allow_nan=False)
    assert [data[k] for k in ("q_95", "q_0", "P_ax")] == [11, 12, 13]
    assert data["native_q"] == {
        "requested": [0.99, 0.95, 0.02],
        "returned": [0.75, 0.5, 0.25],
        "s": [0.25, 0.5, 0.75],
        "q": [3, None, 5],
    }
    assert data["physical_q"]["q"] == [6, 7, 8, 9]
    assert data["native_p"]["P"] == [0.002]
    np.testing.assert_allclose(data["physical_p"]["P"], [2, 1.998, 0.002])


def _samples(record, field, psi, s):
    # Decimal complements can differ by a rounding unit. OFT echoes psi exactly.
    np.testing.assert_allclose(record["requested"], psi, rtol=0, atol=2e-16)
    np.testing.assert_array_equal(record["returned"], record["requested"])
    np.testing.assert_allclose(record["s"], s, rtol=0, atol=2e-16)
    values = np.asarray(record[field], dtype=float)
    assert values.shape == (len(s),)
    assert np.isfinite(values).all() and (values > 0).all()
    return values


@pytest.mark.skipif(
    os.environ.get("VAFT_RUN_OFT_DIVERTED") != "1", reason="Opt in to native OFT 26.9"
)
@pytest.mark.slow
def test_diverted_stats_follow_native_psi_across_conventions():
    native_psi = [0.99, 0.95, 0.02]
    q_s = [0.02, 0.05, 0.95, 0.98]
    p_s = [0, 0.001, 0.999]
    controls = []
    for c in (0, 1):
        report = probe.probe(c, "stats")
        assert report["version"] == "26.9" and report["convention"] == c
        assert report["state"]["diverted"] and report["state"]["free_boundary"]
        data = report["get_stats"]
        native_s = [0.01, 0.05, 0.98] if c else native_psi
        q = _samples(data["native_q"], "q", native_psi, native_s)
        p = _samples(data["native_p"], "P", [0.001], [0.999 if c else 0.001])
        stats = [data["q_95"], data["q_0"], data["P_ax"]]
        # Same-order repeats agree to roundoff. No absolute floor for small P_ax.
        np.testing.assert_allclose(stats, [q[1], q[2], p[0]], rtol=1e-10, atol=0)

        q_psi = [0.98, 0.95, 0.05, 0.02] if c else q_s
        p_psi = [1, 0.999, 0.001] if c else p_s
        physical_q = _samples(data["physical_q"], "q", q_psi, q_s)
        pressure = _samples(data["physical_p"], "P", p_psi, p_s)
        controls.append(np.r_[physical_q, pressure])
        # Changing trace order shifts q by up to 1.9e-5 relative on the 22 mm mesh.
        expected = [physical_q[q_s.index(s)] for s in native_s[1:]]
        np.testing.assert_allclose(stats[:2], expected, rtol=5e-5, atol=0)
        np.testing.assert_allclose(stats[2], pressure[1 + c], rtol=1e-10, atol=0)
        assert 0 < stats[2] < pressure[0]
        if c:
            assert stats[0] < 0.5 * physical_q[2] and stats[1] > 2 * physical_q[0]
            assert stats[2] < 1e-5 * pressure[0]
        else:
            assert stats[2] > 0.99 * pressure[0]

    # Same physical order gave identical results. Allow small independent solve drift.
    np.testing.assert_allclose(controls[1], controls[0], rtol=1e-7, atol=0)
