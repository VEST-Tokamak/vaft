"""EFIT Green-table identity, baseline lock and resolution (#2330).

Everything runs without EFUND and without the network: EFUND is mocked present
or absent, and the baseline Release is a local HTTP server.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import shutil
import struct
import subprocess
import threading
from pathlib import Path

import f90nml
import numpy as np
import pytest
from lfs_assets import is_lfs_pointer

from vaft.code.efit import efund as efund_module
from vaft.code.efit import tables
from vaft.code.efit.efund import (
    EFUNDConfig,
    EFUNDResult,
    _table_digest,
    calculation_identity,
    calculation_identity_payload,
    table_calculation_identity,
)

REPO = Path(__file__).resolve().parents[1]
PACKAGED = REPO / "vaft" / "data" / "efit"


# -- a small synthetic table ------------------------------------------------
def _namelist(**changes) -> f90nml.Namelist:
    nml = f90nml.Namelist()
    nml["machinein"] = {"device": "VEST", "nfcoil": 2, "nfsum": 2, "nsilop": 1, "magpri": 1, "nvesel": 1}
    nml["in5"] = {"rleft": 0.05, "rright": 1.2, "zbotto": -1.5, "ztop": 1.5, "mgaus1": 8, "mgaus2": 10}
    nml["in3"] = {
        "rf": [0.1, 0.2], "zf": [0.3, -0.3], "fcname": ["PF1", "PF2"],
        "rvs": [0.9], "zvs": [0.0], "rsi": [0.5], "zsi": [0.1], "xmp2": [0.6], "ymp2": [0.0],
    }
    nml["incheck"] = {"aminor_max": 75.0, "rcntr_min": 30.0}
    for dotted, value in changes.items():
        group, name = dotted.split("__")
        nml[group][name] = value
    return nml


def _write_mhdin(nml: f90nml.Namelist, path: Path, header: str = "! synthetic\n") -> Path:
    nml.float_format = ".17g"
    path.write_text(header + str(nml) + "\n", encoding="utf-8")
    return path


def _record(payload: bytes) -> bytes:
    marker = struct.pack(">i", len(payload))
    return marker + payload + marker


def _ec(values: np.ndarray, nw: int = 3, nh: int = 3) -> bytes:
    return _record(np.array([nw, nh], dtype=">i4").tobytes()) + _record(values.astype(">f8").tobytes())


def _make_table(directory: Path, *, nml=None, values=None, label="test-baseline", era="era-test") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    _write_mhdin(nml or _namelist(), directory / "mhdin.dat")
    (directory / "lim.dat").write_text("      0            3\n", encoding="ascii")
    values = np.linspace(-1.0, 2.0, 9) if values is None else values
    files = {
        "ec33.ddd": _ec(values),
        "rv33.ddd": _record(np.arange(4, dtype=">f8").tobytes()),
        "mhdout.dat": b"echo of the namelist\n",
    }
    for name, data in files.items():
        (directory / name).write_bytes(data)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = {
        "label": label,
        "machine": {"era": era},
        "efund": {
            "config": EFUNDConfig(nw=3, nh=3).to_dict(),
            "input": {"name": "mhdin.dat", "sha256": hashlib.sha256((directory / "mhdin.dat").read_bytes()).hexdigest()},
        },
        "table": {
            "identity": _table_digest(hashes),
            "files": {name: {"sha256": hashes[name], "size": len(data)} for name, data in files.items()},
        },
    }
    (directory / "efund_table_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


@pytest.fixture
def baseline(tmp_path):
    """A checkout-like baseline directory and the lock it implies."""
    checkout = _make_table(tmp_path / "checkout")
    lock = tables.build_baseline_lock(checkout)
    return checkout, lock


@pytest.fixture
def server(baseline):
    """A local stand-in for the Release, serving the baseline's assets."""
    checkout, lock = baseline
    served = {a["asset"]: (checkout / a["path"]).read_bytes() for a in lock["baseline"]["assets"]}
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.rsplit("/", 1)[-1]
            requests.append(name)
            if name not in served:
                self.send_error(404)
                return
            body = served[name]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield {"url": f"http://127.0.0.1:{httpd.server_address[1]}/assets", "served": served, "requests": requests}
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("VAFT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv(tables.OFFLINE_ENV, raising=False)
    for name in ("EFITHOME", "EFIT"):
        monkeypatch.delenv(name, raising=False)


def _no_efund(monkeypatch):
    monkeypatch.setattr(tables, "_efund_available", lambda config: False)


def _efund_must_not_run(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("EFUND must not be run here")

    monkeypatch.setattr(tables, "_efund_available", lambda config: True)
    monkeypatch.setattr(efund_module, "generate_era_table", fail)


# -- identity ---------------------------------------------------------------
def test_same_inputs_give_the_same_identity_in_memory_and_on_disk(tmp_path):
    nml = _namelist()
    path = _write_mhdin(_namelist(), tmp_path / "mhdin.dat")
    assert calculation_identity(nml, 3, 3) == calculation_identity(path, 3, 3)
    assert calculation_identity(nml, 3, 3) == calculation_identity(_namelist(), 3, 3)


@pytest.mark.parametrize(
    "change",
    [
        {"in3__rf": [0.1, 0.2000001]},  # PF coil geometry
        {"in3__rvs": [0.91]},  # passive (vessel) geometry
        {"in3__xmp2": [0.61]},  # magnetic probe geometry
        {"in3__rsi": [0.51]},  # flux loop geometry
        {"in5__rleft": 0.06},  # computational box
        {"in5__mgaus1": 6},  # quadrature
        {"machinein__nfsum": 1},  # counts
    ],
)
def test_a_geometry_box_or_setting_change_gives_a_different_identity(change):
    assert calculation_identity(_namelist(**change), 3, 3) != calculation_identity(_namelist(), 3, 3)


def test_a_grid_change_gives_a_different_identity():
    assert calculation_identity(_namelist(), 3, 3) != calculation_identity(_namelist(), 5, 3)
    assert calculation_identity(_namelist(), 3, 3) != calculation_identity(_namelist(), 3, 5)


def test_what_efund_does_not_read_does_not_change_the_identity(tmp_path):
    reference = calculation_identity(_namelist(), 3, 3)
    # &incheck is EFIT's acceptance envelope (#649), the header is a comment.
    changed = _namelist(incheck__aminor_max=32.8)
    assert calculation_identity(changed, 3, 3) == reference
    path = _write_mhdin(_namelist(), tmp_path / "mhdin.dat", header="! another header\n! line two\n")
    assert calculation_identity(path, 3, 3) == reference


def test_numbers_and_one_element_arrays_are_normalised():
    as_floats = _namelist(machinein__nfsum=2.0, in3__rvs=0.9)
    assert calculation_identity(as_floats, 3, 3) == calculation_identity(_namelist(), 3, 3)
    assert calculation_identity(_namelist(in3__zvs=[-0.0]), 3, 3) == calculation_identity(_namelist(), 3, 3)


def test_array_offsets_are_part_of_the_identity():
    shifted = f90nml.reads("&in3\n rf(2:3) = 1.0, 2.0\n/\n")
    plain = f90nml.reads("&in3\n rf = 1.0, 2.0\n/\n")
    explicit = f90nml.reads("&in3\n rf(1:2) = 1.0, 2.0\n/\n")
    assert calculation_identity(shifted, 3, 3) != calculation_identity(plain, 3, 3)
    assert calculation_identity(explicit, 3, 3) == calculation_identity(plain, 3, 3)
    with pytest.raises(ValueError, match="more than once"):
        calculation_identity(f90nml.reads("&in3\n rf = 1.0\n/\n&in3\n rf = 2.0\n/\n"), 3, 3)


def test_the_payload_states_its_schema_and_refuses_bad_input():
    payload = calculation_identity_payload(_namelist(), 3, 3)
    assert payload["schema"] == efund_module.CALCULATION_IDENTITY_SCHEMA
    assert "incheck" not in payload["namelist"]
    with pytest.raises(ValueError):
        calculation_identity_payload(_namelist(), 0, 3)
    with pytest.raises(ValueError):
        calculation_identity_payload(_namelist(in5__rleft=float("nan")), 3, 3)


def test_a_table_directory_reads_its_grid_from_the_manifest_or_the_file_suffix(tmp_path):
    table = _make_table(tmp_path / "t")
    expected = calculation_identity(_namelist(), 3, 3)
    assert table_calculation_identity(table) == expected
    (table / "efund_table_manifest.json").unlink()
    assert table_calculation_identity(table) == expected
    (table / "mhdin.dat").unlink()
    assert table_calculation_identity(table) is None


def test_the_packaged_mhdin_and_todays_era_geometry_give_the_locked_identity():
    """Resolves #2330's known fact: the recorded mhdin/static-geometry hashes drifted, the identity did not."""
    from vaft.machine_mapping.efund_geometry import efund_geometry_from_static
    from vaft.omas.vest_upstream import build_static_ods

    lock = tables.load_baseline_lock()
    identity = lock["baseline"]["calculation_identity"]
    assert table_calculation_identity(PACKAGED) == identity
    config = efund_module.efund_config_from_manifest({"efund": {"config": lock["baseline"]["efund_config"]}})
    ods, manifest = build_static_ods(lock["baseline"]["era"])
    geometry = efund_geometry_from_static(ods, manifest=manifest)
    assert efund_module.geometry_calculation_identity(geometry, config) == identity
    # The output digest is the one the storage policy names.
    assert lock["baseline"]["table_digest"].startswith("e28142c7")


def test_every_mhdin_committed_since_the_table_was_installed_has_the_locked_identity(tmp_path):
    identity = tables.load_baseline_lock()["baseline"]["calculation_identity"]
    try:
        log = subprocess.run(
            ["git", "-C", str(REPO), "log", "--format=%H", "e2f73cea8^..HEAD", "--", "vaft/data/efit/mhdin.dat"],
            capture_output=True, text=True, check=True,
        ).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("no Git history with the table's installation commit")
    if not log:
        pytest.skip("shallow clone")
    for commit in log:
        text = subprocess.run(
            ["git", "-C", str(REPO), "show", f"{commit}:vaft/data/efit/mhdin.dat"],
            capture_output=True, check=True,
        ).stdout
        path = tmp_path / f"{commit}.dat"
        path.write_bytes(text)
        assert calculation_identity(path, 129, 129) == identity, commit


# -- the lock ----------------------------------------------------------------
def test_the_committed_lock_is_current_and_names_the_lfs_objects():
    lock = tables.load_baseline_lock()
    assert lock["baseline"]["status"] in {"pending", "published"}
    assets = {a["path"]: a for a in lock["baseline"]["assets"]}
    assert set(assets) == {"brzgfc.dat", "ec129129.ddd", "ep129129.ddd", "mhdout.dat", "rfcoil.ddd", "rv129129.ddd"}
    # The LFS pointer committed in Git names each object by its SHA-256: the
    # published bytes are the LFS objects, whether or not they are checked out.
    for name in ("ec129129.ddd", "ep129129.ddd", "rfcoil.ddd", "rv129129.ddd"):
        try:
            pointer = subprocess.run(
                ["git", "-C", str(REPO), "cat-file", "-p", f"HEAD:vaft/data/efit/{name}"],
                capture_output=True, text=True, check=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("not a Git checkout")
        if not pointer.startswith("version https://git-lfs"):
            pytest.skip(f"{name} is not an LFS pointer in HEAD (LFS already removed)")
        fields = dict(line.split(" ", 1) for line in pointer.strip().splitlines())
        assert fields["oid"] == f"sha256:{assets[name]['sha256']}", name
        assert int(fields["size"]) == assets[name]["size"], name
    if any(is_lfs_pointer(PACKAGED / name) for name in assets):
        pytest.skip("LFS objects are not checked out; the full lock check needs them")
    assert tables.check_baseline_lock() == []


def test_the_lock_refuses_bytes_that_disagree_with_the_manifest(baseline):
    checkout, _ = baseline
    (checkout / "rv33.ddd").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(tables.BaselineLockError, match="LFS pointer"):
        tables.build_baseline_lock(checkout)


def test_the_baseline_never_changes_and_status_is_carried_over(baseline, tmp_path):
    checkout, lock = baseline
    lock["baseline"]["status"] = "published"
    assert tables.build_baseline_lock(checkout, lock)["baseline"]["status"] == "published"
    other = _make_table(tmp_path / "other", nml=_namelist(in5__rleft=0.07))
    with pytest.raises(tables.BaselineLockError, match="never changes"):
        tables.build_baseline_lock(other, lock)


def test_check_reports_a_missing_or_stale_lock(baseline):
    checkout, _ = baseline
    assert "does not exist" in tables.check_baseline_lock(checkout)[0]
    tables.write_baseline_lock(checkout)
    assert tables.check_baseline_lock(checkout) == []
    path = tables.lock_path(checkout)
    path.write_text(path.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    assert "stale" in tables.check_baseline_lock(checkout)[0]


# -- resolution: the baseline identity -------------------------------------
def test_baseline_resolves_to_a_verified_checkout(baseline, monkeypatch):
    checkout, lock = baseline
    _efund_must_not_run(monkeypatch)
    resolved = tables.resolve_green_table(table_dir=checkout, lock=lock)
    assert (resolved.source, resolved.directory, resolved.baseline) == ("checkout", checkout, True)
    assert resolved.identity == tables.baseline_identity(lock)
    assert resolved.runnable


def test_baseline_downloads_verifies_and_then_uses_the_cache(baseline, server, tmp_path, monkeypatch):
    checkout, lock = baseline
    _efund_must_not_run(monkeypatch)
    (checkout / "rv33.ddd").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")  # an LFS pointer
    resolved = tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    assert resolved.source == "baseline-download"
    for asset in lock["baseline"]["assets"]:
        assert hashlib.sha256((resolved.directory / asset["path"]).read_bytes()).hexdigest() == asset["sha256"]
    # EFIT gets a view: the verified tables plus this package's companions.
    namespace = tmp_path / "cache" / "references" / "efit-baseline"
    key = resolved.identity[: tables.ENTRY_KEY_CHARS]
    assert resolved.directory.parent == namespace and resolved.directory.name.startswith(f"{key}-")
    assert (resolved.directory / "mhdin.dat").read_bytes() == (checkout / "mhdin.dat").read_bytes()
    assert not (namespace / key / "mhdin.dat").exists()  # the downloaded entry holds the tables only
    assert resolved.runnable and resolved.record["table_digest"] == lock["baseline"]["table_digest"]
    count = len(server["requests"])

    # Same companions: the same view, from the cache, without the network.
    again = tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    assert again.source == "baseline-cache" and again.directory == resolved.directory
    assert len(server["requests"]) == count

    # Changed companions (an &incheck edit) get a new view; the old one is untouched.
    before = (resolved.directory / "mhdin.dat").read_bytes()
    _write_mhdin(_namelist(incheck__aminor_max=1.0), checkout / "mhdin.dat")
    third = tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    assert third.directory != resolved.directory and third.directory.name.startswith(f"{key}-")
    assert (third.directory / "mhdin.dat").read_bytes() == (checkout / "mhdin.dat").read_bytes()
    assert (resolved.directory / "mhdin.dat").read_bytes() == before
    assert len(server["requests"]) == count


def test_a_checkout_whose_mhdin_describes_another_geometry_is_not_the_baseline(baseline, server):
    checkout, lock = baseline
    _write_mhdin(_namelist(in3__rvs=[0.95]), checkout / "mhdin.dat")  # tables untouched, geometry edited
    resolved = tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    assert resolved.source == "baseline-download"
    # Its mhdin.dat would frame the tables with the wrong geometry: not copied.
    assert "mhdin.dat" in resolved.missing


def test_a_damaged_baseline_cache_entry_is_reported_not_returned(baseline, server):
    checkout, lock = baseline
    shutil.rmtree(checkout)
    resolved = tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    path = resolved.directory / "rv33.ddd"
    path.write_bytes(bytes(path.stat().st_size))  # same size, other bytes
    with pytest.raises(tables.GreenTableUnavailable, match="does not hold the locked baseline files"):
        tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])


def test_baseline_download_with_wrong_bytes_leaves_nothing(baseline, server, tmp_path, monkeypatch):
    checkout, lock = baseline
    shutil.rmtree(checkout)
    name = next(a["asset"] for a in lock["baseline"]["assets"] if a["path"] == "ec33.ddd")
    server["served"][name] = server["served"][name][:-1] + b"\x00"
    with pytest.raises(tables.GreenTableUnavailable, match="lock says"):
        tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    namespace = tmp_path / "cache" / "references" / "efit-baseline"
    assert [p.name for p in namespace.iterdir() if not p.name.startswith(".")] == []
    assert not [p for p in namespace.iterdir() if p.name.endswith(".part")]


def test_baseline_offline_never_downloads_and_never_regenerates(baseline, server, monkeypatch):
    checkout, lock = baseline
    shutil.rmtree(checkout)
    _efund_must_not_run(monkeypatch)
    monkeypatch.setenv(tables.OFFLINE_ENV, "1")
    with pytest.raises(tables.GreenTableUnavailable, match=tables.OFFLINE_ENV) as error:
        tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    assert "not used in its place" in str(error.value)
    assert server["requests"] == []
    monkeypatch.delenv(tables.OFFLINE_ENV)
    with pytest.raises(tables.GreenTableUnavailable, match="download=False"):
        tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"], download=False)
    assert server["requests"] == []


def test_baseline_outside_a_checkout_is_found_but_not_runnable(baseline, server, tmp_path):
    checkout, lock = baseline
    shutil.rmtree(checkout)  # a wheel install: no vaft/data/efit
    resolved = tables.resolve_green_table(table_dir=checkout, lock=lock, base_url=server["url"])
    assert resolved.source == "baseline-download"
    assert resolved.missing == ("mhdin.dat", "lim.dat") and not resolved.runnable


@pytest.mark.parametrize("value, expected", [("1", True), ("true", True), (" Yes ", True), ("0", False), ("", False)])
def test_offline_switch(monkeypatch, value, expected):
    monkeypatch.setenv(tables.OFFLINE_ENV, value)
    assert tables.offline() is expected


# -- resolution: any other identity ----------------------------------------
@pytest.fixture
def other_identity():
    return calculation_identity(_namelist(in5__rleft=0.08), 3, 3)


def _fake_generator(calls, nml):
    def generate(era, output, *, config, base_table_dir=None, **kwargs):
        calls.append((era, Path(output), config))
        _make_table(Path(output), nml=nml, era=era)
        return EFUNDResult(returncode=0, workdir=Path(output), status="success")

    return generate


def test_another_identity_is_generated_with_efund_and_then_cached(baseline, other_identity, monkeypatch, tmp_path):
    checkout, lock = baseline
    calls = []
    monkeypatch.setattr(tables, "_efund_available", lambda config: True)
    monkeypatch.setattr(tables, "_request_identity", lambda era, config: other_identity)
    monkeypatch.setattr(efund_module, "generate_era_table", _fake_generator(calls, _namelist(in5__rleft=0.08)))
    resolved = tables.resolve_green_table(era="era-2507", table_dir=checkout, lock=lock)
    assert resolved.source == "generated" and not resolved.baseline
    assert resolved.directory.parent == tmp_path / "cache" / "generated" / "efund"
    assert table_calculation_identity(resolved.directory) == other_identity
    assert resolved.record["era"] == "era-2507" and len(calls) == 1
    assert not (resolved.directory / "table").exists()

    again = tables.resolve_green_table(other_identity, table_dir=checkout, lock=lock)
    assert again.source == "generated-cache" and again.directory == resolved.directory and len(calls) == 1


def test_a_generated_table_with_another_identity_is_not_kept(baseline, other_identity, monkeypatch, tmp_path):
    checkout, lock = baseline
    monkeypatch.setattr(tables, "_efund_available", lambda config: True)
    monkeypatch.setattr(tables, "_request_identity", lambda era, config: other_identity)
    monkeypatch.setattr(efund_module, "generate_era_table", _fake_generator([], _namelist(in5__rleft=0.09)))
    with pytest.raises(tables.GreenTableUnavailable, match="not the requested"):
        tables.resolve_green_table(era="era-2507", table_dir=checkout, lock=lock)
    assert tables.storage.entries(tables.GENERATED_NAMESPACE) == []


def test_another_identity_without_efund_fails_naming_both_identities(baseline, other_identity, monkeypatch):
    checkout, lock = baseline
    _no_efund(monkeypatch)
    monkeypatch.setattr(tables, "_request_identity", lambda era, config: other_identity)
    with pytest.raises(tables.GreenTableUnavailable) as error:
        tables.resolve_green_table(era="era-2507", table_dir=checkout, lock=lock)
    message = str(error.value)
    assert other_identity in message and tables.baseline_identity(lock) in message
    assert "EFUND is not available" in message and "EFITHOME" in message


def test_another_identity_without_an_era_cannot_be_generated(baseline, other_identity, monkeypatch):
    checkout, lock = baseline
    monkeypatch.setattr(tables, "_efund_available", lambda config: True)
    with pytest.raises(tables.GreenTableUnavailable, match="names no machine era"):
        tables.resolve_green_table(other_identity, table_dir=checkout, lock=lock)
    monkeypatch.setattr(tables, "_request_identity", lambda era, config: other_identity)
    with pytest.raises(tables.GreenTableUnavailable, match="generate=False"):
        tables.resolve_green_table(other_identity, era="x", table_dir=checkout, lock=lock, generate=False)


def test_an_era_that_disagrees_with_the_requested_identity_is_refused(baseline, other_identity, monkeypatch):
    checkout, lock = baseline
    monkeypatch.setattr(tables, "_request_identity", lambda era, config: tables.baseline_identity(lock))
    with pytest.raises(tables.GreenTableUnavailable, match="has identity"):
        tables.resolve_green_table(other_identity, era="era-test", table_dir=checkout, lock=lock)


def test_a_local_table_with_exactly_that_identity_is_used(baseline, other_identity, monkeypatch, tmp_path):
    _, lock = baseline
    _efund_must_not_run(monkeypatch)
    local = _make_table(tmp_path / "local", nml=_namelist(in5__rleft=0.08))
    resolved = tables.resolve_green_table(other_identity, table_dir=local, lock=lock)
    assert (resolved.source, resolved.directory) == ("checkout", local)


def test_an_edited_mhdin_beside_tables_built_from_another_is_refused(baseline, other_identity, monkeypatch):
    checkout, lock = baseline
    _no_efund(monkeypatch)
    # The geometry was edited by hand; the tables are still the baseline's.
    _write_mhdin(_namelist(in5__rleft=0.08), checkout / "mhdin.dat")
    assert table_calculation_identity(checkout) == other_identity
    with pytest.raises(tables.GreenTableUnavailable, match="built from another mhdin.dat"):
        tables.resolve_green_table(other_identity, table_dir=checkout, lock=lock)


def test_a_local_table_whose_bytes_left_its_manifest_is_refused(other_identity, monkeypatch, tmp_path, baseline):
    _, lock = baseline
    _no_efund(monkeypatch)
    local = _make_table(tmp_path / "local", nml=_namelist(in5__rleft=0.08))
    (local / "rv33.ddd").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(tables.GreenTableUnavailable, match="rv33.ddd is missing or not the size"):
        tables.resolve_green_table(other_identity, table_dir=local, lock=lock)


def test_a_cache_entry_with_the_wrong_identity_is_refused(baseline, other_identity, monkeypatch):
    checkout, lock = baseline
    _no_efund(monkeypatch)

    def populate(directory):
        _make_table(directory, nml=_namelist(in5__rleft=0.5))

    tables.storage.publish_entry(
        tables.GENERATED_NAMESPACE, tables.entry_key(other_identity), populate,
        record={"calculation_identity": other_identity},
    )
    with pytest.raises(tables.GreenTableUnavailable, match="does not hold identity"):
        tables.resolve_green_table(other_identity, table_dir=checkout, lock=lock)


def test_identities_are_validated():
    with pytest.raises(ValueError):
        tables.entry_key("e28142c7")
    with pytest.raises(ValueError):
        tables.entry_key("Z" * 64)


# -- regeneration vs baseline ---------------------------------------------
def test_an_identical_regeneration_passes_at_the_stated_tolerance(tmp_path):
    a, b = _make_table(tmp_path / "a"), _make_table(tmp_path / "b")
    report = tables.compare_green_tables(a, b)
    assert report["passed"] and report["max_rel"] == 0.0
    assert report["tolerance"] == tables.SUBSTITUTION_TOLERANCE
    assert set(report["files"]) == {"ec33.ddd", "rv33.ddd"}  # mhdout.dat is not a table
    assert all(block["identical_bytes"] for block in report["files"].values())


def test_a_numerical_difference_is_measured_against_the_tolerance(tmp_path):
    values = np.linspace(-1.0, 2.0, 9)
    a = _make_table(tmp_path / "a", values=values * (1 + 1e-6))
    b = _make_table(tmp_path / "b", values=values)
    strict = tables.compare_green_tables(a, b)
    assert not strict["passed"] and 1e-7 < strict["max_rel"] < 1e-5
    record = strict["files"]["ec33.ddd"]["records"][1]
    assert record["max_abs"] == pytest.approx(2e-6) and record["scale"] == 2.0
    assert tables.compare_green_tables(a, b, tolerance=1e-5)["passed"]


def test_a_nan_fails_and_is_not_hidden_in_the_summary(tmp_path):
    values = np.linspace(-1.0, 2.0, 9)
    broken = values.copy()
    broken[3] = np.nan
    report = tables.compare_green_tables(_make_table(tmp_path / "a", values=broken), _make_table(tmp_path / "b", values=values))
    assert not report["passed"] and report["max_rel"] == float("inf")


def test_missing_files_and_changed_integers_fail(tmp_path):
    a, b = _make_table(tmp_path / "a"), _make_table(tmp_path / "b")
    (a / "ec33.ddd").write_bytes(_ec(np.linspace(-1.0, 2.0, 9), nw=4))
    report = tables.compare_green_tables(a, b)
    assert not report["passed"] and report["files"]["ec33.ddd"]["records"][0]["equal"] is False
    (a / "rv33.ddd").unlink()
    assert tables.compare_green_tables(a, b)["files"]["rv33.ddd"]["present"] == [False, True]


def test_the_recorded_regeneration_passed():
    record = json.loads((REPO / "workflow/efit_tables/reference/regenerated_vs_baseline.json").read_text())
    lock = tables.load_baseline_lock()
    assert record["passed"] and record["max_rel"] <= record["tolerance"]
    assert record["candidate"]["calculation_identity"] == record["baseline"]["calculation_identity"]
    assert record["baseline"]["calculation_identity"] == lock["baseline"]["calculation_identity"]


# -- the publisher -----------------------------------------------------------
def _publisher():
    path = REPO / "workflow" / "efit_tables" / "publish_baseline.py"
    spec = importlib.util.spec_from_file_location("publish_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_publisher_plans_uploads_and_never_overwrites(baseline):
    _, lock = baseline
    publisher = _publisher()
    uploads, conflicts = publisher.plan(lock, None)
    assert [a["path"] for a in uploads] == [a["path"] for a in lock["baseline"]["assets"]] and not conflicts
    first, second = lock["baseline"]["assets"][:2]
    uploads, conflicts = publisher.plan(lock, {first["asset"]: first["size"], second["asset"]: 1})
    assert first not in uploads and second not in uploads
    assert conflicts == [f"{second['asset']}: release has 1 bytes, lock {second['size']}"]


def test_the_publisher_is_a_dry_run_by_default(monkeypatch, capsys):
    publisher = _publisher()
    calls = []

    def fake_gh(*args, check=True):
        calls.append(args)
        return subprocess.CompletedProcess(args, 1, "", "HTTP 404: Not Found")

    monkeypatch.setattr(publisher, "gh", fake_gh)
    monkeypatch.setattr(publisher.tables, "check_baseline_lock", list)
    assert publisher.main([]) == 0
    assert all(args[0] == "api" for args in calls)  # read-only: no create/upload
    assert "Dry run" in capsys.readouterr().out
