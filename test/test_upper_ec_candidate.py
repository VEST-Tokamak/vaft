import numpy as np
import pytest

from vaft.validation.studies.ec_launcher_cad_266 import upper_ec_candidate as ec


@pytest.mark.parametrize("state", ["off", "unknown"])
def test_upper_ec_requires_observed_rf(monkeypatch, state):
    def unexpected_load(*args, **kwargs):
        pytest.fail("RF-off or unknown shots must not read or calibrate detector samples")

    monkeypatch.setattr(ec.raw_db, "vest_load", unexpected_load)
    summary = ec.upper_ec_candidate_summary(
        44291, raw_source="unused", window_s=(0.296, 0.304), rf_state=state
    )
    assert summary["net"] is None
    assert summary["traces"]["forward"]["status"] == state


def test_upper_ec_milliwatt_offset_and_paired_native_mask(monkeypatch):
    times = np.array([0.295, 0.296, 0.297, 0.304])
    signals = {
        228: np.array([0.9768, 0.9768, -5.0, 0.9768]),
        230: np.array([1.2258, 1.2258, 1.2258, 1.2258]),
    }
    monkeypatch.setattr(
        ec.raw_db, "vest_load", lambda shot, field, sample_opt: (times, signals[field])
    )
    summary = ec.upper_ec_candidate_summary(
        44276, raw_source="unused", window_s=(0.296, 0.304), rf_state="on"
    )

    assert summary["traces"]["forward"]["samples"] == 2
    assert summary["traces"]["forward"]["median_w"] == pytest.approx(10**3.3)
    assert summary["traces"]["reflected"]["median_w"] == pytest.approx(10**2.3)
    assert summary["net"]["valid_samples"] == 1
    assert summary["net"]["median_w"] == pytest.approx(10**3.3 - 10**2.3)


def test_upper_ec_rejects_other_conversion_eras():
    with pytest.raises(ValueError, match="44261"):
        ec.upper_ec_candidate_summary(
            41766, raw_source="unused", window_s=(0.296, 0.304), rf_state="on"
        )


def test_upper_ec_retains_directional_summaries_on_distinct_clocks(monkeypatch):
    def load(shot, field, sample_opt):
        time = np.array([0.300, 0.301]) + (0.00004 if field == 230 else 0.0)
        return time, np.full(2, 0.9768)

    monkeypatch.setattr(ec.raw_db, "vest_load", load)
    summary = ec.upper_ec_candidate_summary(
        44276, raw_source="unused", window_s=(0.296, 0.304), rf_state="on"
    )

    assert summary["traces"]["forward"]["valid_samples"] == 2
    assert summary["traces"]["reflected"]["valid_samples"] == 2
    assert summary["net"] is None
