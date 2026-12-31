"""The corrective stages' validation figures: declared once, optional, and drawn from the stage product."""

from __future__ import annotations

import numpy as np
import pytest
from omas import ODS

from vaft.database import production_qa as qa
from vaft.database.corrective_lineage import CORRECTIVE_LINEAGE


def test_the_profile_lineage_declares_optional_plots_and_hxr_has_no_plot_recipe():
    assert set(CORRECTIVE_LINEAGE) - set(qa.stages()) == {"hard_x_rays"}
    for stage in set(CORRECTIVE_LINEAGE) & set(qa.stages()):
        entries = qa.validation_plots(stage)
        assert entries, stage
        assert all(not entry.required for entry in entries), (
            f"{stage}: most shots have no upload, so a figure can never be a stage failure"
        )
        assert qa.stage_plot_filenames(stage, required_only=True) == ()


def test_the_filenames_are_unique_within_a_stage_and_png():
    for stage in set(CORRECTIVE_LINEAGE) & set(qa.stages()):
        names = qa.stage_plot_filenames(stage)
        assert len(set(names)) == len(names) and all(n.endswith(".png") for n in names), stage


def test_every_declared_recipe_is_a_registered_plot():
    from vaft.plot import canonical_names

    known = set(canonical_names())
    for stage in set(CORRECTIVE_LINEAGE) & set(qa.stages()):
        for entry in qa.validation_plots(stage):
            assert entry.plot in known, (stage, entry.plot)


@pytest.mark.parametrize("stage, count", [("thomson", 2), ("interferometer", 1)])
def test_a_stage_with_no_data_records_every_figure_as_skipped_not_failed(tmp_path, stage, count):
    """The normal result for most shots: the product is a bare shell and nothing can be drawn."""
    shell = ODS(consistency_check=False)
    shell["dataset_description.data_entry.pulse"] = 48226
    manifest = qa.render_stage_plots(stage, shell, tmp_path)
    assert [p["status"] for p in manifest["plots"]] == ["skipped"] * count
    assert all("does not carry the data" in p["reason"] for p in manifest["plots"])
    assert list(tmp_path.glob("*.png")) == []


def _lid(data, *, channel_time=None, shared_time=None):
    ods = ODS(consistency_check=False)
    ods["interferometer.channel.0.n_e_line.data"] = np.asarray(data, dtype=float)
    if channel_time is not None:
        ods["interferometer.channel.0.n_e_line.time"] = np.asarray(channel_time, dtype=float)
    if shared_time is not None:
        ods["interferometer.time"] = np.asarray(shared_time, dtype=float)
    return ods


@pytest.mark.parametrize(
    "channel_time, shared_time, reason",
    [
        ([0.3], None, "one sample"),
        (None, [0.3], "one sample"),
        ([0, 1, 3], [0, 1, 2], "nonuniform"),
        # The last step differs by 0.12% from the median, but only 0.08% from the mean.
        (None, [0, 10000, 20000, 30012], "nonuniform"),
    ],
)
def test_lid_skips_overview_for_unsuitable_sampling(tmp_path, channel_time, shared_time, reason):
    time = channel_time if channel_time is not None else shared_time
    ods = _lid(np.arange(len(time)), channel_time=channel_time, shared_time=shared_time)
    manifest = qa.render_stage_plots("interferometer", ods, tmp_path)
    assert "status" not in manifest
    (plot,) = manifest["plots"]
    assert plot["name"] == "interferometer_overview"
    assert plot["status"] == "skipped"
    assert "channel 0 spectrogram" in plot["reason"] and reason in plot["reason"]
    assert not (tmp_path / plot["file"]).exists()


def test_lid_overview_renders_with_uniform_channel_time_despite_shared_gap(tmp_path):
    pytest.importorskip("matplotlib")
    time = np.arange(1024) / 20000
    shared = time.copy()
    shared[512:] += 0.01
    ods = _lid(1e19 + 1e17 * np.sin(2 * np.pi * 2000 * time), channel_time=time, shared_time=shared)
    (plot,) = qa.render_stage_plots("interferometer", ods, tmp_path)["plots"]
    assert plot["status"] == "generated"
    assert (tmp_path / plot["file"]).stat().st_size > 1000


@pytest.mark.parametrize(
    "time, data",
    [
        ([0, 1, 2], [1, 2, 3]),
        ([0, 1000, 2000, 3001], [1, 2, 3, 4]),  # Exactly at the tolerance.
        ([[0]], [1]),
        ([0], [[1]]),
        ([[0]], [[1]]),
        ([0], [1, 2]),
        ([np.nan], [1]),
        ([0, 1, 3], [1, np.inf, 3]),
        ([0, 1, 1], [1, 2, 3]),
        ([0, 2, 1], [1, 2, 3]),
    ],
)
def test_lid_preflight_leaves_render_errors_visible(tmp_path, monkeypatch, time, data):
    def fail(entry, source):
        raise ValueError("renderer failed")

    monkeypatch.setattr(qa, "_render_ods_plot", fail)
    ods = _lid(data, channel_time=time)
    with pytest.raises(ValueError, match="renderer failed"):
        qa.render_stage_plots("interferometer", ods, tmp_path)


def test_a_composed_profile_product_draws_its_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from omas import ODS

    rho = np.linspace(0.0, 0.99, 30)
    ods = ODS(consistency_check=False)
    ods["core_profiles.time"] = np.array([0.3])
    base = "core_profiles.profiles_1d.0"
    ods[f"{base}.time"] = 0.3
    ods[f"{base}.grid.rho_tor_norm"] = rho
    ods[f"{base}.electrons.temperature"] = 10.0 + 150.0 * (1 - rho**2)
    ods[f"{base}.electrons.density"] = 0.4e19 + 1.4e19 * (1 - rho**2)
    ods[f"{base}.zeff"] = 1.0 + 1.0 * (1 - rho**2)
    ods[f"{base}.zeff_fit.parameters"] = "origin=derived; method=openadas_coronal; target_zeff=2.0"
    manifest = qa.render_stage_plots("resistive_zeff", ods, tmp_path)
    statuses = {p["name"]: p["status"] for p in manifest["plots"]}
    assert statuses == {"core_profiles_profile_zeff": "generated"}
    assert (tmp_path / "resistive_zeff_profile.png").stat().st_size > 1000
