from __future__ import annotations

import numpy as np
import pytest

from vaft.database import lazy_ods
from vaft.database.lazy_ods import HSDSODS, HSDSStore, LazyODSClosedError


class FakeDataset:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.shape = self.value.shape
        self.dtype = self.value.dtype
        self.reads = []

    def __getitem__(self, selection):
        self.reads.append(selection)
        return self.value[selection]


class FakeGroup(dict):
    def items(self):
        return super().items()


class FakeFile(FakeGroup):
    def __init__(self, root_name, root):
        super().__init__({root_name: root})
        self.closed = False

    def close(self):
        self.closed = True


class FakeH5pyd:
    def __init__(self, files):
        self.files = files
        self.opened = []
        self.folder_calls = []

    def File(self, uri, mode):
        assert mode == "r"
        self.opened.append(uri)
        return self.files[uri]

    def Folder(self, path, mode=None):
        self.folder_calls.append(path)
        shot = path.strip("/").split("/")[-1]
        return [name.rsplit("/", 1)[-1] for name in self.files if f"/{shot}/" in name]


@pytest.fixture
def fake_hsds():
    logical_psi = np.arange(24).reshape(2, 1, 3, 4)
    datasets = {
        "time": FakeDataset([0.1, 0.2]),
        "time_slice[]&AOS_SHAPE": FakeDataset([2]),
        "time_slice[]&global_quantities&ip": FakeDataset([10.0, 20.0]),
        "time_slice[]&boundary&outline&r": FakeDataset(
            [[1.0, 2.0, 3.0, -1.0, -1.0], [4.0, 5.0, -1.0, -1.0, -1.0]]
        ),
        "time_slice[]&boundary&outline&r_SHAPE": FakeDataset([[3], [2]]),
        "time_slice[]&profiles_2d[]&AOS_SHAPE": FakeDataset([[1], [1]]),
        # IMAS HDF5 stores the two trailing leaf dimensions in reverse order.
        "time_slice[]&profiles_2d[]&psi": FakeDataset(
            logical_psi.transpose(0, 1, 3, 2)
        ),
        "time_slice[]&boundary&x_point[]&AOS_SHAPE": FakeDataset([[2], [1]]),
        "time_slice[]&boundary&x_point[]&r": FakeDataset([[6.0, 7.0], [8.0, -1.0]]),
        "ids_properties&comment": FakeDataset(np.asarray(b"synthetic")),
    }
    equilibrium = FakeFile("equilibrium", FakeGroup(datasets))
    other_signal = FakeDataset([99.0])
    other = FakeFile("core_profiles", FakeGroup({"time": other_signal}))
    module = FakeH5pyd(
        {
            "hdf5://main/39915/equilibrium.h5": equilibrium,
            "hdf5://main/39915/core_profiles.h5": other,
        }
    )
    return module, datasets, equilibrium, other, other_signal


def make_ods(fake_hsds, ids=("equilibrium", "core_profiles")):
    module, *_ = fake_hsds
    store = HSDSStore(39915, ids=ids, h5pyd_module=module)
    return HSDSODS(store=store, consistency_check=False), store


def test_selected_optional_domain_404_is_cached_absence(fake_hsds):
    module, *_ = fake_hsds
    original = module.File
    attempts = []

    def open_domain(uri, mode):
        if uri.endswith('/spectrometer_uv.h5'):
            attempts.append(uri)
            raise OSError(404, 'Not Found')
        return original(uri, mode)

    module.File = open_domain
    store = HSDSStore(39915, ids=('spectrometer_uv', 'equilibrium'), h5pyd_module=module)
    ods = HSDSODS(store=store, consistency_check=False)
    from vaft.ods_access import path_value
    with ods:
        assert path_value(ods, 'spectrometer_uv.channel.0.processed_line.0.intensity.data') is None
        assert path_value(ods, 'spectrometer_uv.time') is None
        assert ods['equilibrium.time_slice.0.global_quantities.ip'] == 10.
        assert 'spectrometer_uv' not in store.keys([])
    assert len(attempts) == 1
    assert store.closed


def test_missing_optical_domain_still_allows_canonical_current_timing():
    from _plasma_timing_fixtures import current, grid
    from vaft.database._summary import extract_shot_overview
    from vaft.omas.plasma_timing import SOURCE_IP
    t = grid()
    magnetics = FakeFile('magnetics', FakeGroup({
        'ip[]&AOS_SHAPE': FakeDataset([1]),
        'ip[]&data': FakeDataset([current(t)]),
        'ip[]&time': FakeDataset([t]),
    }))
    module = FakeH5pyd({'hdf5://main/39915/magnetics.h5': magnetics})
    original = module.File
    missing_opens = []
    def open_domain(uri, mode):
        if uri not in module.files:
            missing_opens.append(uri)
            raise OSError(404, 'Not Found')
        return original(uri, mode)
    module.File = open_domain
    store = HSDSStore(39915, ids=('spectrometer_uv', 'magnetics', 'tf', 'barometry'), h5pyd_module=module)
    with HSDSODS(store=store, consistency_check=False) as ods:
        row = extract_shot_overview(ods, 39915)[0]
    assert row['plasma_onset_source'] == SOURCE_IP
    assert row['max_ip_kA'] > 40 and row['pulse_duration_s'] > .01
    assert row['shot_class'] == 'Plasma'
    assert np.isnan(row['mean_b_t_T'])
    assert missing_opens.count('hdf5://main/39915/spectrometer_uv.h5') == 1
    assert magnetics.closed


@pytest.mark.parametrize('status', [401, 403, 429, 500, 503])
def test_selected_optional_domain_transport_errors_are_not_absence(fake_hsds, status):
    module, *_ = fake_hsds
    def fail(*args):
        raise OSError(status, 'request failed')
    module.File = fail
    ods, store = make_ods(fake_hsds, ids='spectrometer_uv')
    with pytest.raises(OSError) as error:
        with ods:
            _ = ods['spectrometer_uv.time']
    assert error.value.errno == status
    assert store.closed


def test_metadata_trie_opens_only_visited_ids_and_does_not_read_leaf(fake_hsds):
    module, datasets, *_ = fake_hsds
    ods, store = make_ods(fake_hsds)

    assert set(ods.keys()) == {"core_profiles", "equilibrium"}
    assert module.opened == []
    assert "equilibrium.time_slice.0.profiles_2d.0.psi" in ods
    assert store.opened_ids == ("equilibrium",)
    assert datasets["time_slice[]&profiles_2d[]&psi"].reads == []
    assert "hdf5://main/39915/core_profiles.h5" not in module.opened


def test_store_reports_client_side_lazy_read_metrics(fake_hsds):
    ods, store = make_ods(fake_hsds, ids="equilibrium")
    value = ods["equilibrium.time_slice.0.profiles_2d.0.psi"]
    _ = ods["equilibrium.time_slice.0.profiles_2d.0.psi"]

    metrics = store.metrics
    assert metrics["ids_domain_open_count"] == 1
    assert metrics["metadata_dataset_count"] > 0
    # One selection for two reads is the guarantee that matters: the payload is
    # not re-read. The second read is served by the ODS and
    # never reaches the store, so the store's own `leaf_cache_hits` no longer
    # fires through this path -- it is checked directly below instead.
    assert metrics["payload_selection_count"] == 1
    assert metrics["returned_logical_bytes"] == value.nbytes


def test_the_store_still_caches_for_a_caller_that_bypasses_the_ods(fake_hsds):
    """`leaf_cache_hits` is shadowed by the ODS-level cache, so it
    is exercised here at the level where it still applies: a caller holding the
    store directly."""
    _ods, store = make_ods(fake_hsds, ids="equilibrium")
    path = ["equilibrium", "time_slice", 0, "profiles_2d", 0, "psi"]

    first = store[path]
    assert store.metrics["leaf_cache_hits"] == 0
    second = store[path]
    assert store.metrics["leaf_cache_hits"] >= 1
    assert store.metrics["payload_selection_count"] == 1
    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))


def test_leaf_selection_shape_slicing_and_value_conversion(fake_hsds):
    ods, _ = make_ods(fake_hsds, ids="equilibrium")
    datasets = fake_hsds[1]

    assert ods["equilibrium.time_slice.1.global_quantities.ip"] == 20.0
    np.testing.assert_array_equal(
        ods["equilibrium.time_slice.0.boundary.outline.r"],
        np.asarray([1.0, 2.0, 3.0]),
    )
    np.testing.assert_array_equal(
        ods["equilibrium.time_slice.1.profiles_2d.0.psi"],
        np.arange(24).reshape(2, 1, 3, 4)[1, 0],
    )
    assert ods["equilibrium.time_slice.0.boundary.x_point.1.r"] == 7.0
    assert ods["equilibrium.ids_properties.comment"] == "synthetic"

    assert datasets["time_slice[]&global_quantities&ip"].reads == [(1,)]
    assert datasets["time_slice[]&boundary&outline&r"].reads == [
        (0, slice(0, 3))
    ]
    assert datasets["time_slice[]&profiles_2d[]&psi"].reads == [
        (1, 0, slice(None), slice(None))
    ]


def test_nested_aos_lengths_come_from_aos_shape(fake_hsds):
    ods, _ = make_ods(fake_hsds, ids="equilibrium")

    assert ods["equilibrium.time_slice"].keys() == [0, 1]
    assert ods["equilibrium.time_slice.0.boundary.x_point"].keys() == [0, 1]
    assert ods["equilibrium.time_slice.1.boundary.x_point"].keys() == [0]


def test_leaf_is_cached_and_uncached_access_fails_after_close(fake_hsds):
    ods, store = make_ods(fake_hsds, ids="equilibrium")
    signal = fake_hsds[1]["time_slice[]&global_quantities&ip"]

    assert ods["equilibrium.time_slice.0.global_quantities.ip"] == 10.0
    assert len(signal.reads) == 1
    ods.close()
    assert store.closed
    assert ods["equilibrium.time_slice.0.global_quantities.ip"] == 10.0
    assert len(signal.reads) == 1
    with pytest.raises(Exception) as error:
        ods["equilibrium.time_slice.1.global_quantities.ip"]
    assert "closed" in str(error.value).lower()


def test_context_manager_returns_ods_and_closes_all_handles(fake_hsds):
    _, _, equilibrium, other, _ = fake_hsds
    ods, store = make_ods(fake_hsds)
    with ods as opened:
        assert opened is ods
        opened["equilibrium.time"]
        opened["core_profiles.time"]
    assert store.closed
    assert equilibrium.closed
    assert other.closed


def test_discovered_ids_and_cached_leaf_remain_usable_after_close(fake_hsds):
    module, *_ = fake_hsds
    store = HSDSStore(39915, h5pyd_module=module)
    ods = HSDSODS(store=store, consistency_check=False)
    assert ods["equilibrium.time"] is not None
    ods.close()
    np.testing.assert_array_equal(ods["equilibrium.time"], [0.1, 0.2])
    assert module.folder_calls == ["/main/39915/"]


def test_public_open_ods_uses_direct_h5pyd_without_folder_when_ids_given(
    fake_hsds, monkeypatch
):
    module, *_ = fake_hsds
    monkeypatch.setattr(lazy_ods, "h5pyd", module)

    ods = lazy_ods.open_ods(39915, ids="equilibrium", consistency_check=False)
    assert isinstance(ods, HSDSODS)
    assert ods["equilibrium.time_slice.0.global_quantities.ip"] == 10.0
    assert module.folder_calls == []


def test_store_rejects_empty_ids(fake_hsds):
    module, *_ = fake_hsds
    with pytest.raises(ValueError, match="at least one"):
        HSDSStore(39915, ids=[], h5pyd_module=module)


def test_a_write_to_a_stored_leaf_is_kept_not_clobbered(fake_hsds):
    """Regression guard for #329: ``__getitem__`` re-fetched on every read of a path the store
    holds, so an assignment appeared to succeed and the next read handed back the
    stored value again -- silently. That made every in-place updater a no-op on
    HSDS-backed data for any leaf the database already had, while writes to
    leaves it lacked did persist: the same column of the same sheet could mix
    VAFT-derived and database-stored values with no marker.

    The class fetches leaves that are *missing*; a present one is the caller's.
    """
    ods, store = make_ods(fake_hsds, ids="equilibrium")

    assert float(ods["equilibrium.time_slice.0.global_quantities.ip"]) == 10.0
    ods["equilibrium.time_slice.0.global_quantities.ip"] = 1234.5
    assert float(ods["equilibrium.time_slice.0.global_quantities.ip"]) == 1234.5
    # Still there on a third read -- the fetch does not creep back.
    assert float(ods["equilibrium.time_slice.0.global_quantities.ip"]) == 1234.5
    # And the sibling slice is untouched, so the override is not global.
    assert float(ods["equilibrium.time_slice.1.global_quantities.ip"]) == 20.0


def test_a_write_before_any_read_is_also_kept(fake_hsds):
    """The clobber did not need a prior read: the fetch ran on the write's own
    read-back."""
    ods, _store = make_ods(fake_hsds, ids="equilibrium")
    ods["equilibrium.time_slice.0.global_quantities.ip"] = 7.5
    assert float(ods["equilibrium.time_slice.0.global_quantities.ip"]) == 7.5


def test_an_array_leaf_can_be_replaced(fake_hsds):
    """Profiles are what the equilibrium updaters actually rewrite."""
    ods, _store = make_ods(fake_hsds, ids="equilibrium")
    original = np.asarray(ods["equilibrium.time_slice.0.profiles_2d.0.psi"])
    assert original.size

    replacement = np.zeros_like(original) + 3.0
    ods["equilibrium.time_slice.0.profiles_2d.0.psi"] = replacement
    np.testing.assert_array_equal(
        np.asarray(ods["equilibrium.time_slice.0.profiles_2d.0.psi"]), replacement
    )


def test_a_cached_leaf_is_not_fetched_twice(fake_hsds):
    """The same change makes the cache actually a cache: the second read must not
    go back to the store."""
    _module, datasets, *_ = fake_hsds
    ods, _store = make_ods(fake_hsds, ids="equilibrium")
    dataset = datasets["time_slice[]&profiles_2d[]&psi"]

    _ = ods["equilibrium.time_slice.0.profiles_2d.0.psi"]
    reads_after_first = len(dataset.reads)
    _ = ods["equilibrium.time_slice.0.profiles_2d.0.psi"]
    assert len(dataset.reads) == reads_after_first


def test_lazy_fetching_still_works_for_leaves_never_written(fake_hsds):
    """The fix must not turn lazy loading off."""
    module, datasets, *_ = fake_hsds
    ods, store = make_ods(fake_hsds, ids="equilibrium")

    assert datasets["time_slice[]&global_quantities&ip"].reads == []
    assert float(ods["equilibrium.time_slice.1.global_quantities.ip"]) == 20.0
    assert datasets["time_slice[]&global_quantities&ip"].reads
    np.testing.assert_array_equal(ods["equilibrium.time"], [0.1, 0.2])


def _long_aos_ods():
    """Twelve coils: enough that string order (0, 1, 10, 11, 2, ...) differs from numeric."""
    count = 12
    datasets = {
        "coil[]&AOS_SHAPE": FakeDataset([count]),
        "coil[]&name": FakeDataset(np.asarray([f"c{i}".encode() for i in range(count)])),
        "coil[]&element[]&AOS_SHAPE": FakeDataset([[1]] * count),
        "coil[]&element[]&turns_with_sign": FakeDataset([[float(i)] for i in range(count)]),
    }
    module = FakeH5pyd({"hdf5://main/39915/pf_active.h5": FakeFile("pf_active", FakeGroup(datasets))})
    store = HSDSStore(39915, ids="pf_active", h5pyd_module=module)
    return HSDSODS(store=store, consistency_check=False)


def test_aos_children_are_listed_in_numeric_order():
    """Regression guard: children were sorted as strings, so `flat()` visited coil 10 right
    after coil 1 and OMAS refused the gap -- `em_coupling`'s static signature
    raised IndexError on every DB shot with more than ten elements."""
    ods = _long_aos_ods()
    assert ods["pf_active.coil"].keys() == list(range(12))


def test_prefetch_reads_each_dataset_once_and_serves_every_leaf_from_memory():
    ods = _long_aos_ods()
    ods.store._ensure_index("pf_active")
    turns = ods.store._record_by_template["pf_active"][
        ("pf_active", "coil", lazy_ods._AOS, "element", lazy_ods._AOS, "turns_with_sign")
    ].dataset
    assert ods.prefetch("pf_active.coil") == 4  # two leaves and two AOS shapes
    assert turns.reads == [Ellipsis]              # the one bulk read
    flat = ods["pf_active"].flat()
    assert turns.reads == [Ellipsis]              # nothing more reached the server
    assert flat["coil.11.element.0.turns_with_sign"] == 11.0
    assert flat["coil.3.name"] == "c3"


def test_flat_walks_every_element_of_a_long_lazy_aos():
    ods = _long_aos_ods()
    flat = ods["pf_active"].flat()
    assert flat["coil.11.element.0.turns_with_sign"] == 11.0
    assert flat["coil.2.name"] == "c2"


class _UnreachableFile(FakeFile):
    """An IDS file whose remote listing fails as h5pyd reports it.

    h5pyd 0.24 raises ``OSError`` from ``keys()`` (a plain GET), answers
    ``name in group`` with ``False`` and turns a failed link lookup into
    ``KeyError``; ``items()`` yields ``None`` for a child it could not fetch.
    A reader that trusts any of these takes the failure for an empty IDS.
    """

    def __init__(self, failure, *args):
        super().__init__(*args)
        self.failure = failure

    def __contains__(self, name):
        return False

    def keys(self):
        if self.failure == "listing":
            raise OSError("403 for hs_user at http://hsds.internal")
        return super().keys()

    def __getitem__(self, name):
        if self.failure == "lookup":
            raise KeyError("Unable to open object (403 for hs_user at http://hsds.internal)")
        return super().__getitem__(name)


@pytest.mark.parametrize("failure, raised", [
    ("listing", OSError),                    # what production hits: OSError from the link listing
    ("lookup", lazy_ods.HSDSIndexError),     # a KeyError from a link lookup must not read as absent
    ("missing", lazy_ods.HSDSIndexError),    # items() yielding None for a child it could not fetch
])
def test_an_ids_that_cannot_be_indexed_is_an_error_not_an_absence(failure, raised):
    group = FakeGroup({"time": None if failure == "missing" else FakeDataset([0.1])})
    unreachable = _UnreachableFile(failure, "magnetics", group)
    module = FakeH5pyd({"hdf5://main/39915/magnetics.h5": unreachable})
    store = HSDSStore(39915, h5pyd_module=module)
    ods = HSDSODS(store=store, consistency_check=False)
    with pytest.raises(raised) as caught:
        ods["magnetics.time"]
    assert isinstance(caught.value, OSError)
    if raised is lazy_ods.HSDSIndexError:
        assert "hsds.internal" not in str(caught.value)
    assert unreachable.closed and store.opened_ids == ()
    with pytest.raises(OSError):  # not cached as an empty IDS: the second access fails again
        "magnetics.time" in store


def _in_flight_probe(monkeypatch, delay=0.05):
    """Make every FakeDataset read take ``delay`` and record the peak concurrency."""
    import threading
    import time

    state = {"now": 0, "peak": 0}
    lock = threading.Lock()
    original = FakeDataset.__getitem__

    def slow(self, selection):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(delay)
        try:
            return original(self, selection)
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(FakeDataset, "__getitem__", slow)
    return state


def test_prefetch_reads_its_datasets_concurrently(monkeypatch):
    """#1870: prefetch issued one full-dataset GET after another (207 for 39915's
    three IDS), each a whole round trip. They are independent, so they overlap."""
    state = _in_flight_probe(monkeypatch)
    ods = _long_aos_ods()
    assert ods.prefetch("pf_active.coil") == 4
    assert state["peak"] > 1
    assert ods["pf_active"].flat()["coil.11.element.0.turns_with_sign"] == 11.0


def test_one_prefetch_worker_reads_the_same_values_one_at_a_time(monkeypatch):
    monkeypatch.setenv("VAFT_HSDS_PREFETCH_WORKERS", "1")
    state = _in_flight_probe(monkeypatch, delay=0.0)
    serial, parallel = _long_aos_ods(), None
    assert serial.prefetch("pf_active.coil") == 4
    assert state["peak"] == 1
    monkeypatch.delenv("VAFT_HSDS_PREFETCH_WORKERS")
    parallel = _long_aos_ods()
    parallel.prefetch("pf_active.coil")
    assert serial["pf_active"].flat() == parallel["pf_active"].flat()


def test_a_failed_prefetch_read_raises_and_replaces_nothing(monkeypatch):
    """A read that fails mid-prefetch surfaces its error; no dataset of that
    pass is swapped for an in-memory copy, so nothing half-read is served."""
    original = FakeDataset.__getitem__
    calls = {"n": 0}

    def flaky(self, selection):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("503 Service Unavailable")
        return original(self, selection)

    monkeypatch.setattr(FakeDataset, "__getitem__", flaky)
    ods = _long_aos_ods()
    store = ods.store
    with pytest.raises(OSError):
        ods.prefetch("pf_active.coil")
    assert not any(isinstance(record.dataset, np.ndarray) for record in store._records["pf_active"])
    assert not any(isinstance(d, np.ndarray) for d in store._aos_shape_datasets["pf_active"].values())
    monkeypatch.setattr(FakeDataset, "__getitem__", original)
    assert ods.prefetch("pf_active.coil") == 4


def test_the_equilibrium_branch_probe_sees_unfetched_lazy_branches(fake_hsds):
    """An unfetched branch of a lazy ODS holds data in its store, not in omas_data."""
    from vaft.process._equilibrium_parametric import _ods_get

    ods, _store = make_ods(fake_hsds)
    absent = object()
    for path in (
        "equilibrium.time_slice",
        "equilibrium.time_slice.0.global_quantities",
        "equilibrium.time_slice.0.boundary.outline",
    ):
        assert _ods_get(ods, path, absent) is not absent, path
