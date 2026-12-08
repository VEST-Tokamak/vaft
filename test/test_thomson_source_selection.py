"""Which Thomson MAT wins when a shot has more than one.

Eleven VEST shots carry two Thomson files. Before this rule existed the
library resolver read a fixed candidate list that placed ``_v9`` ahead of
``_v9_rev``, so nine shots resolved to a superseded analysis whose ``T_e``
differs from the revision by up to 58%; and the corrective updater did not use
that resolver at all, picking whichever path ``os.listdir`` yielded last. The
library and the pipeline could therefore disagree about which file was
authoritative for the same shot.

These tests pin the rule itself, both entry points that apply it, and the
refusal to invent a timebase.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from vaft.machine_mapping.thomson_scattering import (
    _set_dynamic_from_simple,
    _recover_simple_time,
    _resolve_thomson_mat_file,
    thomson_scattering,
    thomson_source_rank,
)

ODS = pytest.importorskip("omas").ODS

#: Real competing pairs from /srv/vest.diagnostic.
V9_PAIR_SHOTS = (40323, 40324, 40325, 40329, 40330, 40331)
OLD_VS_REV_SHOTS = (39915, 39916)

CHANNELS = 5
SAMPLES = 10
TAGS = ("poly1R1", "poly2R2", "poly3R3", "poly4R4", "poly5R5")


def _write_v9(path: Path, *, te: float, ne: float) -> None:
    """A v9-schema MAT: per-polychromator fits keyed on ``time_TS``."""
    payload = {"time_TS": np.linspace(300.0, 309.0, SAMPLES)}
    for tag in TAGS:
        payload[f"{tag}_Te"] = np.full(SAMPLES, te)
        payload[f"{tag}_Ne"] = np.full(SAMPLES, ne)
        payload[f"{tag}_sigmaTe"] = np.full(SAMPLES, 1.0)
        payload[f"{tag}_sigmaNe"] = np.full(SAMPLES, 1e17)
    savemat(str(path), payload)


def _write_simple(path: Path, *, te: float, ne: float, with_time: bool) -> None:
    """The oldest schema: bare Ne/Te arrays, and sometimes no time at all."""
    payload = {
        "Te": np.full((SAMPLES, CHANNELS), te),
        "Ne": np.full((SAMPLES, CHANNELS), ne),
        "sigmaTe": np.full((SAMPLES, CHANNELS), 1.0),
        "sigmaNe": np.full((SAMPLES, CHANNELS), 1e17),
    }
    if with_time:
        payload["time"] = np.linspace(300.0, 309.0, SAMPLES)
    savemat(str(path), payload)


def _channel_te(ods) -> np.ndarray:
    return np.asarray(ods["thomson_scattering.channel.0.t_e.data"], dtype=float)


class TestRankingRule:
    @pytest.mark.parametrize("shot", V9_PAIR_SHOTS)
    def test_a_revision_outranks_the_version_it_revises(self, shot: int) -> None:
        assert thomson_source_rank(f"NeTe_Shot{shot}_v9_rev.mat", shot) > thomson_source_rank(
            f"NeTe_Shot{shot}_v9.mat", shot
        )

    @pytest.mark.parametrize("shot", OLD_VS_REV_SHOTS)
    def test_a_revision_outranks_the_oldest_schema(self, shot: int) -> None:
        assert thomson_source_rank(f"NeTe_Shot{shot}_v9_rev.mat", shot) > thomson_source_rank(
            f"{shot}_NeTe.mat", shot
        )

    def test_a_later_version_outranks_an_earlier_one(self) -> None:
        """So a future _v10 needs no edit to this module to be preferred."""
        assert thomson_source_rank("NeTe_Shot40330_v10.mat", 40330) > thomson_source_rank(
            "NeTe_Shot40330_v9_rev.mat", 40330
        )

    @pytest.mark.parametrize(
        "name",
        [
            "NeTe_Shot4033_v9_rev.mat",   # a shorter shot number
            "NeTe_Shot403300_v9.mat",     # a longer one
            "NeTe_Shot40323_v9.mat",      # a different shot entirely
            "IDS_40330.mat",              # charge exchange, not Thomson
            "notes.txt",
        ],
    )
    def test_a_file_belonging_to_another_shot_is_not_ranked(self, name: str) -> None:
        assert thomson_source_rank(name, 40330) is None


class TestLibraryResolver:
    @pytest.mark.parametrize("shot", V9_PAIR_SHOTS)
    def test_the_revision_wins_over_v9(self, shot: int, tmp_path: Path) -> None:
        _write_v9(tmp_path / f"NeTe_Shot{shot}_v9.mat", te=10.0, ne=1e18)
        _write_v9(tmp_path / f"NeTe_Shot{shot}_v9_rev.mat", te=20.0, ne=2e18)
        assert _resolve_thomson_mat_file(shot, data_root=tmp_path).name == (
            f"NeTe_Shot{shot}_v9_rev.mat"
        )

    @pytest.mark.parametrize("shot", OLD_VS_REV_SHOTS)
    def test_the_revision_wins_over_the_oldest_schema(self, shot: int, tmp_path: Path) -> None:
        _write_simple(tmp_path / f"{shot}_NeTe.mat", te=10.0, ne=1e18, with_time=True)
        _write_v9(tmp_path / f"NeTe_Shot{shot}_v9_rev.mat", te=20.0, ne=2e18)
        assert _resolve_thomson_mat_file(shot, data_root=tmp_path).name == (
            f"NeTe_Shot{shot}_v9_rev.mat"
        )

    def test_the_values_read_come_from_the_revision(self, tmp_path: Path) -> None:
        """The point of the rule: the revised numbers are what reach the IDS."""
        _write_v9(tmp_path / "NeTe_Shot40330_v9.mat", te=10.0, ne=1e18)
        _write_v9(tmp_path / "NeTe_Shot40330_v9_rev.mat", te=20.0, ne=2e18)
        ods = ODS(consistency_check=False)
        thomson_scattering(ods, 40330, data_root=tmp_path)
        np.testing.assert_allclose(_channel_te(ods), np.full(SAMPLES, 20.0))

    def test_selection_does_not_depend_on_directory_order(self, tmp_path: Path) -> None:
        """Same two files, opposite creation order, same answer."""
        first, second = tmp_path / "a", tmp_path / "b"
        first.mkdir(), second.mkdir()
        _write_v9(first / "NeTe_Shot40330_v9.mat", te=10.0, ne=1e18)
        _write_v9(first / "NeTe_Shot40330_v9_rev.mat", te=20.0, ne=2e18)
        _write_v9(second / "NeTe_Shot40330_v9_rev.mat", te=20.0, ne=2e18)
        _write_v9(second / "NeTe_Shot40330_v9.mat", te=10.0, ne=1e18)
        assert (
            _resolve_thomson_mat_file(40330, data_root=first).name
            == _resolve_thomson_mat_file(40330, data_root=second).name
            == "NeTe_Shot40330_v9_rev.mat"
        )

    def test_a_lone_file_is_still_found(self, tmp_path: Path) -> None:
        """Shots with one file must be unaffected by the ranking."""
        _write_simple(tmp_path / "46051_NeTe.mat", te=10.0, ne=1e18, with_time=True)
        assert _resolve_thomson_mat_file(46051, data_root=tmp_path).name == "46051_NeTe.mat"


class TestUpdaterAgreesWithTheLibrary:
    @staticmethod
    def _updater():
        script = (
            Path(__file__).resolve().parents[1]
            / "workflow"
            / "automatic_pipeline_2_corrective_data_update"
            / "legacy"
            / "update_thomson_scattering_and_core_profile.py"
        )
        spec = importlib.util.spec_from_file_location("ts_updater", script)
        module = importlib.util.module_from_spec(spec)
        sys.modules["ts_updater"] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # pragma: no cover - needs the production env
            pytest.skip(f"updater not importable here: {type(exc).__name__}: {exc}")
        return module

    def test_both_entry_points_choose_the_same_file(self, tmp_path: Path) -> None:
        """The defect was that they could differ; this is what stops it."""
        updater = self._updater()
        for shot in (39915, 40330):
            _write_v9(tmp_path / f"NeTe_Shot{shot}_v9.mat", te=10.0, ne=1e18)
            _write_v9(tmp_path / f"NeTe_Shot{shot}_v9_rev.mat", te=20.0, ne=2e18)
        _write_simple(tmp_path / "39915_NeTe.mat", te=10.0, ne=1e18, with_time=True)

        chosen = updater.select_thomson_sources(tmp_path)
        for shot in (39915, 40330):
            assert chosen[shot] == _resolve_thomson_mat_file(shot, data_root=tmp_path).name
            assert chosen[shot] == f"NeTe_Shot{shot}_v9_rev.mat"

    def test_one_file_is_selected_per_shot(self, tmp_path: Path) -> None:
        """Not one entry per file, which is what let the last one win."""
        updater = self._updater()
        _write_v9(tmp_path / "NeTe_Shot40330_v9.mat", te=10.0, ne=1e18)
        _write_v9(tmp_path / "NeTe_Shot40330_v9_rev.mat", te=20.0, ne=2e18)
        _write_simple(tmp_path / "40330_NeTe.mat", te=1.0, ne=1e17, with_time=True)
        chosen = updater.select_thomson_sources(tmp_path)
        assert list(chosen) == [40330]
        assert chosen[40330] == "NeTe_Shot40330_v9_rev.mat"

    def test_non_thomson_files_are_left_alone(self, tmp_path: Path) -> None:
        """IDS_/CES_ names yield no shot number, so they never reach ranking."""
        updater = self._updater()
        _write_v9(tmp_path / "NeTe_Shot40330_v9_rev.mat", te=20.0, ne=2e18)
        (tmp_path / "IDS_48224.mat").write_bytes(b"")
        (tmp_path / "CES_47514.mat").write_bytes(b"")
        assert list(updater.select_thomson_sources(tmp_path)) == [40330]

    def test_an_unrecognised_layout_is_reported_not_dropped(
        self, tmp_path: Path, capsys
    ) -> None:
        """The branch the previous test did not reach.

        A name the updater can parse a shot out of but the ranking rule does
        not recognise used to be skipped in silence. This loop previously
        processed every file it could name a shot for, so a quiet skip loses
        coverage -- the exact way whole campaigns went missing before.
        """
        updater = self._updater()
        updater._unparsed_reported.clear()
        (tmp_path / "45408_NeTe (1).mat").write_bytes(b"")

        assert updater.select_thomson_sources(tmp_path) == {}
        assert "45408_NeTe (1).mat" in capsys.readouterr().out

    def test_a_bare_shot_layout_is_ingested(self, tmp_path: Path) -> None:
        """`Shot40330_v10.mat` is the first example in the updater's own
        filename docstring. The rule must rank it, or the pipeline drops it."""
        updater = self._updater()
        _write_v9(tmp_path / "NeTe_Shot40330_v9_rev.mat", te=10.0, ne=1e18)
        _write_v9(tmp_path / "Shot40330_v10.mat", te=20.0, ne=2e18)
        assert updater.select_thomson_sources(tmp_path) == {40330: "Shot40330_v10.mat"}


class TestTimeIsRecoveredOrRefused:
    def test_a_timeless_file_with_no_sibling_is_refused(self, tmp_path: Path) -> None:
        """39915_NeTe.mat carries no time field. Inventing one would misplace
        every measurement, so the mapping must fail instead."""
        _write_simple(tmp_path / "39915_NeTe.mat", te=10.0, ne=1e18, with_time=False)
        with pytest.raises(KeyError, match="Refusing to invent timestamps"):
            thomson_scattering(ODS(consistency_check=False), 39915, data_root=tmp_path)

    def test_a_matching_sibling_timebase_is_adopted(self, tmp_path: Path) -> None:
        """Named explicitly, because that is the only way to reach this path.

        ``{shot}_NeTe`` is the lowest-ranked family, so whenever a sibling
        exists the resolver returns the sibling and the timeless file is never
        opened. Adoption is therefore live only when a caller names the
        timeless file itself -- which the legacy positional form does, and the
        corrective updater used to do for every file it found. Passing
        ``data_root`` here would silently exercise the v9 reader instead and
        assert nothing about time recovery.
        """
        timeless = tmp_path / "39915_NeTe.mat"
        _write_simple(timeless, te=10.0, ne=1e18, with_time=False)
        _write_v9(tmp_path / "NeTe_Shot39915_v9_rev.mat", te=20.0, ne=2e18)

        ods = ODS(consistency_check=False)
        thomson_scattering(ods, 39915, str(timeless))

        time = np.asarray(ods["thomson_scattering.time"], dtype=float)
        np.testing.assert_allclose(time, np.linspace(300.0, 309.0, SAMPLES) / 1e3)
        # The values must still come from the file that was named, not the donor.
        np.testing.assert_allclose(_channel_te(ods), np.full(SAMPLES, 10.0))

    def test_a_suffixed_campaign_file_can_donate_its_timebase(self, tmp_path: Path) -> None:
        """`tsTime_<shot>` is the whole 48xxx campaign's time key."""
        timeless = tmp_path / "48224_NeTe.mat"
        _write_simple(timeless, te=10.0, ne=1e18, with_time=False)
        savemat(
            str(tmp_path / "NeTe_48224.mat"),
            {"tsTime_48224": np.linspace(300.0, 309.0, SAMPLES)},
        )
        mat_data = loadmat(str(timeless))
        recovered = _recover_simple_time(mat_data, 48224, timeless)
        np.testing.assert_allclose(recovered, np.linspace(300.0, 309.0, SAMPLES))

    def test_a_donor_is_still_found_behind_a_wrong_length_key(self, tmp_path: Path) -> None:
        """A wrong-length `time` must not hide a correct-length `time_TS`."""
        timeless = tmp_path / "39915_NeTe.mat"
        _write_simple(timeless, te=10.0, ne=1e18, with_time=False)
        savemat(
            str(tmp_path / "NeTe_Shot39915_v9.mat"),
            {
                "time": np.linspace(0.0, 1.0, 3),
                "time_TS": np.linspace(300.0, 309.0, SAMPLES),
            },
        )
        mat_data = loadmat(str(timeless))
        recovered = _recover_simple_time(mat_data, 39915, timeless)
        np.testing.assert_allclose(recovered, np.linspace(300.0, 309.0, SAMPLES))

    def test_a_channel_major_file_is_matched_on_its_time_axis(self, tmp_path: Path) -> None:
        """`(channel, time)` is as real a layout as `(time, channel)`.

        The recovery took `Te.shape[0]` as the sample count, so a channel-major
        file was refused for "a time axis of 5 samples" that no sibling has.
        The axis that matches the sibling is the time axis, as `_extract_channel_series` then reads it.
        """
        from omas import ODS

        timeless = tmp_path / "39915_NeTe.mat"
        savemat(
            str(timeless),
            {
                "Te": np.full((CHANNELS, SAMPLES), 10.0),
                "Ne": np.full((CHANNELS, SAMPLES), 1e18),
                "sigmaTe": np.full((CHANNELS, SAMPLES), 1.0),
                "sigmaNe": np.full((CHANNELS, SAMPLES), 1e17),
            },
        )
        _write_v9(tmp_path / "NeTe_Shot39915_v9_rev.mat", te=20.0, ne=2e18)
        mat_data = loadmat(str(timeless))
        recovered = _recover_simple_time(mat_data, 39915, timeless)
        np.testing.assert_allclose(recovered, np.linspace(300.0, 309.0, SAMPLES))

        ods = ODS(consistency_check=False)
        _set_dynamic_from_simple(mat_data, ods, shotnumber=39915, source_file=timeless)
        np.testing.assert_allclose(_channel_te(ods), np.full(SAMPLES, 10.0))

    def test_a_square_block_cannot_say_which_axis_is_time(self, tmp_path: Path) -> None:
        timeless = tmp_path / "39915_NeTe.mat"
        savemat(str(timeless), {key: np.full((5, 5), 1.0) for key in ("Te", "Ne", "sigmaTe", "sigmaNe")})
        savemat(str(tmp_path / "NeTe_Shot39915_v9.mat"), {"time_TS": np.linspace(300.0, 304.0, 5)})
        with pytest.raises(KeyError, match="square"):
            _recover_simple_time(loadmat(str(timeless)), 39915, timeless)

    def test_a_sibling_of_the_wrong_length_is_not_adopted(self, tmp_path: Path) -> None:
        """A timebase that cannot be matched sample-for-sample is not a match.

        Exercised on the helper rather than through ``thomson_scattering``: every
        other layout outranks the bare ``{shot}_NeTe`` file, so a shot that has a
        sibling at all never resolves to the timeless one. The guard still has to
        hold for the day a sibling exists but does not line up.
        """
        source = tmp_path / "39915_NeTe.mat"
        _write_simple(source, te=10.0, ne=1e18, with_time=False)
        savemat(str(tmp_path / "NeTe_Shot39915_v1.mat"), {"time": np.linspace(0.0, 1.0, 3)})
        mat_data = loadmat(str(source))
        with pytest.raises(KeyError, match="Refusing to invent timestamps"):
            _recover_simple_time(mat_data, 39915, source)

    def test_disagreeing_siblings_are_refused_rather_than_picked_between(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "39915_NeTe.mat"
        _write_simple(source, te=10.0, ne=1e18, with_time=False)
        savemat(
            str(tmp_path / "NeTe_Shot39915_v1.mat"),
            {"time": np.linspace(300.0, 309.0, SAMPLES)},
        )
        savemat(
            str(tmp_path / "NeTe_Shot39915_v2.mat"),
            {"time": np.linspace(400.0, 409.0, SAMPLES)},
        )
        mat_data = loadmat(str(source))
        with pytest.raises(KeyError, match="disagree about"):
            _recover_simple_time(mat_data, 39915, source)


class TestNotFoundNamesWhereItLooked:
    def test_the_error_lists_the_directories_and_layouts_tried(self, tmp_path: Path) -> None:
        """Discovery returns nothing to enumerate, so the roots must be named.

        The fixed candidate list used to put ten concrete paths in this
        message; an operator chasing a missing shot needs the equivalent.
        """
        with pytest.raises(FileNotFoundError) as excinfo:
            _resolve_thomson_mat_file(99999, data_root=tmp_path)
        message = str(excinfo.value)
        assert message.rstrip().endswith(")"), "message must not trail a bare colon"
        assert str(tmp_path / "legacy") in message
        assert "NeTe_Shot99999_v<n>[_rev].mat" in message


class TestUnmappableLayoutsReportTheirSchema:
    """Widening discovery must not turn "not found" into a cryptic KeyError."""

    def test_a_v9_like_file_with_unknown_polychromator_keys_is_named(
        self, tmp_path: Path
    ) -> None:
        """Shot 22027 has `time_TS` beside `poly1R1_REM_Te` / `poly2R3_...`.

        That layout is not one this module maps. Before discovery was widened
        the file was simply never found; now that it is reachable, it must say
        which schema it has instead of raising KeyError on the first tag the
        reader happens to miss.
        """
        savemat(
            str(tmp_path / "NeTe_Shot22027.mat"),
            {
                "time_TS": np.linspace(300.0, 309.0, SAMPLES),
                "poly1R1_REM_Te": np.full(SAMPLES, 20.0),
                "poly2R3_REM_Te": np.full(SAMPLES, 20.0),
            },
        )
        with pytest.raises(KeyError, match="Unsupported Thomson MAT schema"):
            thomson_scattering(ODS(consistency_check=False), 22027, data_root=tmp_path)

    def test_a_complete_v9_file_still_maps(self, tmp_path: Path) -> None:
        """The guard must not reject the layout it exists to protect."""
        _write_v9(tmp_path / "NeTe_Shot40330_v9_rev.mat", te=20.0, ne=2e18)
        ods = ODS(consistency_check=False)
        thomson_scattering(ods, 40330, data_root=tmp_path)
        np.testing.assert_allclose(_channel_te(ods), np.full(SAMPLES, 20.0))


def test_legacy_bayesian_fit_preserves_radial_slots_and_asymmetric_errors(tmp_path):
    path = tmp_path / "NeTe_Shot22700_v4.mat"
    payload = {"time_TS": [308, 309]}
    for tag, filters, value in (
        ("poly1R1", "234", 15.0),
        ("poly2R3", "234", 20.0),
        ("poly2R3", "2345", 25.0),
    ):
        for quantity, scale in (("Te", 1.0), ("Ne", 1e17)):
            payload[f"{tag}_{quantity}_bay_{filters}"] = [value * scale, 0]
            payload[f"{tag}_{quantity}_bay_under{filters}"] = [(value - 2) * scale, 0]
            payload[f"{tag}_{quantity}_bay_upper{filters}"] = [(value + 3) * scale, 0]
    savemat(path, payload)

    ods = ODS()
    thomson_scattering(ods, 22700, mat_file=path)
    assert len(ods["thomson_scattering.channel"]) == 2
    np.testing.assert_allclose(ods["thomson_scattering.time"], [0.308, 0.309])
    channel = ods["thomson_scattering.channel.1"]
    assert channel["name"] == "Polychrometer 2R3"
    assert channel["position.r"] == pytest.approx(0.370)
    np.testing.assert_allclose(channel["t_e.data"], [25, np.nan])
    np.testing.assert_allclose(channel["t_e.data_error_lower"], [2, np.nan])
    np.testing.assert_allclose(channel["t_e.data_error_upper"], [3, np.nan])
    np.testing.assert_allclose(channel["n_e.data"], [2.5e18, np.nan])


def test_versioned_fit_prefers_asymmetric_endpoints_and_preserves_sigma_fallback(tmp_path):
    path = tmp_path / "NeTe_Shot40330_v10.mat"
    _write_v9(path, te=20.0, ne=2e18)

    payload = loadmat(path)
    payload["poly1R1_Te"][0, 0] = 0
    payload["poly1R1_Te_under"] = np.full(SAMPLES, 18.0)
    payload["poly1R1_Te_upper"] = np.full(SAMPLES, 27.0)
    payload["poly1R1_Te_under"][1] = 21.0
    savemat(path, {key: value for key, value in payload.items() if not key.startswith("__")})

    ods = ODS()
    thomson_scattering(ods, 40330, mat_file=path)
    channel = ods["thomson_scattering.channel.0"]
    np.testing.assert_allclose(channel["t_e.data"][:3], [0, 20, 20])
    np.testing.assert_allclose(channel["t_e.data_error_upper"][:3], [np.nan, 7, 7])
    np.testing.assert_allclose(channel["t_e.data_error_lower"][:3], [np.nan, np.nan, 2])
    np.testing.assert_allclose(channel["n_e.data_error_upper"], 1e17)
    assert "n_e.data_error_lower" not in channel
