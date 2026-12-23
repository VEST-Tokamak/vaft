"""The offline preset summary equals the database one for the same data.

``vaft.database.summary(odss=...)`` / ``summary_from_ods`` run the preset's
extractor on in-memory ODS. The database path is exercised with ``open``
replaced by a function that serves what the lazy database view serves: only
the root IDS named in ``paths``, copied from the same packaged sample, with a
requested IDS the shot does not store failing on first access the way the
lazy store's ``h5pyd.File`` does (``OSError(404)``), not at open. The two tables must be
identical, including where an IDS outside the preset would change the result.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy

import pandas as pd
import pytest

import vaft
from vaft import database

SHOT = 39915


@pytest.fixture(scope="module")
def sample():
    return vaft.omas.sample_ods(SHOT)


def _head(location) -> str:
    first = location[0] if isinstance(location, (list, tuple)) and location else location
    return str(first).split(".", 1)[0].split("[", 1)[0]


def _lazy_view_class(missing: tuple[str, ...]):
    """An ODS whose top level answers a missing requested IDS with a 404."""
    from omas import ODS

    class LazyView(ODS):
        def __contains__(self, location):
            if not self.location and _head(location) in missing:
                raise OSError(404, "Not Found")
            return super().__contains__(location)

        def __getitem__(self, location, *args, **kwargs):
            if not self.location and _head(location) in missing:
                raise OSError(404, "Not Found")
            return super().__getitem__(location, *args, **kwargs)

    return LazyView


def _serve(stored, opened):
    """``open`` as the lazy database view behaves: only the requested root IDS."""

    @contextmanager
    def fake_open(shot, *, source=None, paths=None, **kwargs):
        opened.append((shot, source, tuple(paths)))
        if shot not in stored:
            raise FileNotFoundError(f"shot {shot} not stored")
        ods = stored[shot]
        roots = tuple(dict.fromkeys(path.split(".", 1)[0] for path in paths))
        view = _lazy_view_class(tuple(name for name in roots if name not in ods))(
            imas_version=ods.imas_version, consistency_check=False
        )
        for name in roots:
            if name in ods:
                view[name] = copy.deepcopy(ods[name])
        yield view

    return fake_open


@pytest.mark.parametrize(
    ("preset", "shot"),
    [("equilibrium_global", 39915), ("equilibrium_global", 41672),
     ("shot_overview", 39915), ("core_profiles", 48224), ("volume_averaged", 48224)],
)
def test_the_offline_table_equals_the_database_table(monkeypatch, preset, shot):
    stored = {shot: vaft.omas.sample_ods(shot)}
    opened = []
    monkeypatch.setattr(database, "open", _serve(stored, opened))
    from_database = database.summary((shot, shot), preset=preset, source="public")
    offline = database.summary(odss=stored, preset=preset, source="public")

    assert opened and len(from_database) > 0
    pd.testing.assert_frame_equal(offline, from_database)
    assert offline.attrs["skipped"] == from_database.attrs["skipped"] == []
    assert tuple(offline.columns) == database.get_summary_preset(preset).columns


def test_an_ids_outside_the_preset_does_not_change_the_table(sample):
    """Only the IDS the preset requests reach the table.

    equilibrium_global requests equilibrium, magnetics (the measured
    diamagnetic flux) and tf; pf_active is stored by the sample
    but requested by no column, so dropping it must leave every value alone.
    """
    from omas import ODS

    assert "pf_active" in sample
    assert "pf_active" not in {p.split(".", 1)[0] for p in database.get_summary_preset("equilibrium_global").paths}
    without = ODS(imas_version=sample.imas_version, consistency_check=False)
    for name in sample.keys():
        if name != "pf_active":
            without[name] = copy.deepcopy(sample[name])
    pd.testing.assert_frame_equal(
        database.summary_from_ods({SHOT: sample}),
        database.summary_from_ods({SHOT: without}),
    )


def test_a_missing_requested_ids_reads_the_same_on_both_paths(monkeypatch):
    """The packaged 48224 stores core_profiles but no magnetics or tf.

    The core_profiles preset requests both; the lazy view fails only when one
    is read, and the extractor tolerates that, so both paths give the row.
    """
    stored = {48224: vaft.omas.sample_ods(48224)}
    assert "magnetics" not in stored[48224] and "tf" not in stored[48224]
    monkeypatch.setattr(database, "open", _serve(stored, []))
    from_database = database.summary((48224, 48224), preset="core_profiles", source="public")
    assert from_database["shot"].tolist() == [48224]
    pd.testing.assert_frame_equal(
        database.summary(odss=stored, preset="core_profiles", source="public"), from_database
    )


def _snapshot(ods) -> dict:
    import numpy as np

    return {key: np.asarray(value).tolist() if hasattr(value, "shape") else value
            for key, value in ods.flat().items()}


def test_summary_from_ods_is_the_same_call(sample):
    pd.testing.assert_frame_equal(
        database.summary_from_ods({SHOT: sample}, preset="shot_overview"),
        database.summary(odss={SHOT: sample}, preset="shot_overview"),
    )


def test_the_shot_can_come_from_the_ods(sample):
    by_key = database.summary_from_ods({SHOT: sample}, preset="shot_overview")
    by_record = database.summary_from_ods([sample], preset="shot_overview")
    pd.testing.assert_frame_equal(by_key, by_record)


def test_the_callers_ods_is_not_modified(sample):
    keys, values = list(sample.keys()), _snapshot(sample)
    database.summary_from_ods({SHOT: sample}, preset="equilibrium_global")
    database.summary_from_ods([sample], preset="shot_overview")
    assert list(sample.keys()) == keys
    assert _snapshot(sample) == values


def test_an_ods_without_its_shot_is_not_modified_by_the_refusal():
    from omas import ODS

    ods = ODS(consistency_check=False)
    ods["equilibrium.time"] = [0.1]
    with pytest.raises(ValueError, match="mapping"):
        database.summary_from_ods([ods])
    assert list(ods.keys()) == ["equilibrium"]


def test_a_shot_given_twice_is_refused(sample):
    with pytest.raises(ValueError, match="more than once"):
        database.summary_from_ods([sample, sample], preset="shot_overview")


def test_source_none_means_local(sample, monkeypatch):
    import vaft.database._summary as summary_module

    monkeypatch.setitem(summary_module.PRESETS, "labelled", _labelled_preset(fail_for=-1))
    table = database.summary_from_ods({SHOT: sample}, preset="labelled", source=None)
    assert table["source"].iloc[0] == "local"


def _labelled_preset(fail_for: int):
    """A preset with both source columns whose extractor fails for one shot."""
    import vaft.database._summary as summary_module

    def extract(ods, shot):
        if shot == fail_for:
            raise KeyError("equilibrium.time")
        return [{"shot": shot, "eq_index": 0, "time_s": 0.1}]

    return summary_module.SummaryPreset(
        columns=("shot", "pulse_time_begin", "eq_index", "time_s", "source", "equilibrium_source"),
        paths=("equilibrium",),
        key_columns=("shot", "eq_index", "time_s"),
        replace_groups=("shot",),
        sort_columns=("shot", "time_s", "eq_index"),
        extractor=extract,
    )


def test_a_failing_shot_is_skipped_and_recorded(sample, monkeypatch, caplog):
    import vaft.database._summary as summary_module

    monkeypatch.setitem(summary_module.PRESETS, "labelled", _labelled_preset(fail_for=1))
    table = database.summary_from_ods({SHOT: sample, 1: sample}, preset="labelled")
    assert table["shot"].tolist() == [SHOT]
    assert table.attrs["skipped"] == [{"shot": 1, "reason": "KeyError: 'equilibrium.time'"}]
    assert "Shot 1" in caplog.text


def test_the_database_path_records_skipped_shots_too(sample, monkeypatch):
    monkeypatch.setattr(database, "open", _serve({SHOT: sample}, []))
    table = database.summary((SHOT, SHOT + 1), preset="shot_overview", source="public")
    assert [entry["shot"] for entry in table.attrs["skipped"]] == [SHOT + 1]


def test_odss_excludes_a_shot_range(sample):
    with pytest.raises(TypeError, match="omit shot_range"):
        database.summary((SHOT, SHOT), odss={SHOT: sample})


def test_an_ods_without_its_shot_needs_a_mapping():
    from omas import ODS

    with pytest.raises(ValueError, match="mapping"):
        database.summary_from_ods([ODS(consistency_check=False)])


def test_the_source_label_defaults_to_local(sample, monkeypatch):
    import vaft.database._summary as summary_module

    monkeypatch.setitem(summary_module.PRESETS, "labelled", _labelled_preset(fail_for=-1))
    table = database.summary_from_ods({SHOT: sample}, preset="labelled")
    assert table[["source", "equilibrium_source"]].iloc[0].tolist() == ["local", "local"]
    named = database.summary(odss={SHOT: sample}, preset="labelled", source="campaign-a")
    assert named["source"].iloc[0] == "campaign-a"


def test_efit_scalar_projection_preserves_canonical_values(sample, monkeypatch):
    from vaft.database._equilibrium_scalars import materialize_efit_scalars
    from vaft.database._summary import summary_from_ods

    sample = copy.deepcopy(sample)
    sample["equilibrium.code.parameters"] = '{"efit_collection": {"status": "success"}}'
    original = summary_from_ods({SHOT: sample})
    record = materialize_efit_scalars(sample, SHOT, diagnostics=sample)
    assert record and record["stored"]["q_min"]
    assert "summary.global_quantities.energy_mhd.value" in sample
    original_geometry = vaft.omas.update_equilibrium_profiles_1d_geometry
    traced = []

    def observe_geometry(ods, *, time_slice=None, **kwargs):
        traced.extend(range(len(ods["equilibrium.time_slice"])) if time_slice is None else time_slice)
        return original_geometry(ods, time_slice=time_slice, **kwargs)

    observe_geometry.__name__ = original_geometry.__name__
    monkeypatch.setattr(vaft.omas, "update_equilibrium_profiles_1d_geometry", observe_geometry)
    after = summary_from_ods({SHOT: sample}, provenance=True)
    pd.testing.assert_frame_equal(original, after)
    assert len(traced) < len(after)
    provenance = after.attrs["provenance"].table
    reused = provenance.loc[provenance.reason.eq("verified EFIT scalar projection")]
    assert set(reused.column) == {
        "q_min", "area_m2", "volume_m3", "energy_mhd_J",
        "beta_pol", "beta_tor", "beta_normal", "li_3",
    }
    assert reused.status.eq("copied").all()


def test_scalar_fill_checks_native_index_time_and_preserves_populated_values(tmp_path):
    import h5py
    import numpy as np

    from vaft.database._equilibrium_scalars import IMAS_EMPTY_FLOAT, plan_legacy_scalar_fill

    with h5py.File(tmp_path / "equilibrium.h5", "w") as handle:
        root = handle.create_group("equilibrium")
        root["time_slice[]&AOS_SHAPE"] = np.array([3], dtype="int32")
        root["time_slice[]&time"] = [0.1, 0.2, 0.3]
        name = "time_slice[]&global_quantities&volume"
        root.create_dataset(name, data=[IMAS_EMPTY_FLOAT, 0.0, 1.0], fillvalue=IMAS_EMPTY_FLOAT)
        candidates = [
            {"eq_index": 0, "time_s": 0.1, "volume_m3": 2.0, "area_m2": 0.5},
            {"eq_index": 1, "time_s": 0.2, "volume_m3": 2.0},
            {"eq_index": 2, "time_s": 0.3, "volume_m3": 1.0},
        ]
        updates, conflicts, unchanged = plan_legacy_scalar_fill(root, candidates)
        assert updates[name]["after"].tolist() == [2.0, 0.0, 1.0]
        assert root[name][()].tolist() == [IMAS_EMPTY_FLOAT, 0.0, 1.0]
        assert conflicts == [{"field": "volume_m3", "index": 1, "stored": 0.0, "candidate": 2.0}]
        assert unchanged == 1
        area = updates["time_slice[]&global_quantities&area"]
        assert not area["existed"] and area["after"].tolist() == [0.5, IMAS_EMPTY_FLOAT, IMAS_EMPTY_FLOAT]
        with pytest.raises(ValueError, match="mismatched"):
            plan_legacy_scalar_fill(root, [{"eq_index": 0, "time_s": 0.2, "volume_m3": 2.0}])


def test_scalar_patch_checks_revision_journals_and_verifies_readback(monkeypatch, tmp_path):
    import json
    from contextlib import contextmanager

    import h5py
    import h5pyd
    import numpy as np

    from vaft.database import metadata, ods
    from vaft.database._equilibrium_scalars import IMAS_EMPTY_FLOAT, patch_legacy_equilibrium_scalars

    path = tmp_path / "equilibrium.h5"
    journal = tmp_path / "repair.jsonl"
    with h5py.File(path, "w") as handle:
        root = handle.create_group("equilibrium")
        root["time_slice[]&AOS_SHAPE"] = np.array([2], dtype="int32")
        root["time_slice[]&time"] = [0.1, 0.2]
        root["code&parameters"] = '{"efit_collection": {"status": "success"}}'
        root.create_dataset("time_slice[]&global_quantities&volume",
                            data=[1.0, IMAS_EMPTY_FLOAT], fillvalue=IMAS_EMPTY_FLOAT)

    @contextmanager
    def local_domain(_uri, mode):
        with h5py.File(path, mode) as handle:
            handle.modified = "new"
            yield handle

    monkeypatch.setattr(metadata, "_domain", local_domain)
    monkeypatch.setattr(h5pyd, "File", local_domain)
    monkeypatch.setattr(ods, "_source_revision", lambda *_: ("rev", {"equilibrium.h5": {"last_modified": "old"}}))
    rows = [{"eq_index": 1, "time_s": 0.2, "volume_m3": 2.0, "area_m2": 0.6}]
    args = {"source": "main", "evidence": "test frozen inputs", "journal": journal}
    with pytest.raises(ValueError, match="revision changed"):
        patch_legacy_equilibrium_scalars(SHOT, rows, expected_revision="stale", **args)
    preview = patch_legacy_equilibrium_scalars(SHOT, rows, expected_revision="rev", **args)
    assert preview["status"] == "would_fill"
    with h5py.File(path) as handle:
        assert handle["equilibrium/time_slice[]&global_quantities&volume"][1] == IMAS_EMPTY_FLOAT
    applied = patch_legacy_equilibrium_scalars(SHOT, rows, expected_revision="rev", dry_run=False, **args)
    assert applied["status"] == "verified" and applied["compatibility_marker"]
    with h5py.File(path) as handle:
        root = handle["equilibrium"]
        assert root["time_slice[]&global_quantities&volume"][()].tolist() == [1.0, 2.0]
        record = json.loads(root["code&parameters"][()])
        assert record["efit_collection"] == {"status": "success"}
        assert record["vaft_equilibrium_scalars"]["stored"] == {"area_m2": [1], "volume_m3": [1]}
    assert [json.loads(line)["status"] for line in journal.read_text().splitlines()] == [
        "would_fill", "prepared", "verified",
    ]
