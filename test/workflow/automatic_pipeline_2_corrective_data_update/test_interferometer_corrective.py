"""Exercise the corrective generator with local MAT uploads and FileDB products."""

from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import runpy
import shutil

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from vaft.database import replication
from vaft.database.filedb import FileDB
from vaft.omas import load, vest_upstream


SCRIPT = (Path(__file__).resolve().parents[3] / "workflow"
          / "automatic_pipeline_2_corrective_data_update" / "generate_interferometer_ods.py")
pytestmark = pytest.mark.skipif(not SCRIPT.is_file(), reason="requires workflow sources")
PULSE = "dataset_description.data_entry.pulse"
SOURCES = "interferometer.ids_properties.provenance.node.0.sources"


@pytest.fixture
def stage(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    filedb = FileDB(tmp_path / "filedb")
    shot = 48755
    output = filedb.omas_product("interferometer", shot=shot)
    metadata = filedb.omas_manifest("interferometer", shot=shot)
    generate = runpy.run_path(str(SCRIPT))["generate"]
    return incoming, filedb, shot, output, lambda: generate(shot, str(incoming), filedb.root, output, metadata)


def _mat(path, shot, time, density):
    savemat(path, {"shotNum": shot, "time": time[:, None], "line_den": density})


def test_lid_arrivals_update_one_product_and_keep_both_native_timebases(stage):
    incoming, db, shot, output, generate = stage
    h = incoming / f"{shot}_056789_LID.mat"
    v = incoming / f"{shot}_ALL_LID.mat"
    h_time = np.array([0.24, 0.241, 0.242])
    v_time = np.array([0.29, 0.2901])
    h_density = np.arange(15).reshape(3, 5) * -1e17
    v_density = np.array([[1e18], [2e18]])
    _mat(h, shot, h_time, h_density)

    first = generate()
    assert first["status"] == "success" and first["systems"] == ["94ghz"]
    np.testing.assert_array_equal(load(output, imas_version="3.41.0")["interferometer.time"], h_time)
    assert generate()["output"] == first["output"]
    h.unlink()  # leave the archived horizontal input as the source for the next run
    _mat(v, shot, v_time, v_density)
    both = generate()
    assert both["status"] == "success"
    node = load(output, imas_version="3.41.0")["interferometer"]
    assert node["ids_properties.homogeneous_time"] == 0
    for index in range(5):
        np.testing.assert_array_equal(node["channel"][index]["n_e_line.time"], h_time)
        np.testing.assert_array_equal(node["channel"][index]["n_e_line.data"], h_density[:, index])
    np.testing.assert_array_equal(node["channel"][5]["n_e_line.time"], v_time)
    np.testing.assert_array_equal(node["channel"][5]["n_e_line.data"], v_density[:, 0])
    legacy = db.legacy("interferometer", shot)
    assert len(list(legacy.rglob("*.mat"))) == 2
    assert generate()["output"] == both["output"]


@pytest.mark.parametrize("change", ["update", "add", "update_one_of_two"])
@pytest.mark.parametrize("retry", ["missing", "malformed", "legacy_failure"])
def test_lid_split_publication_requires_missing_upload(stage, monkeypatch, change, retry):
    incoming, db, shot, output, generate = stage
    metadata = db.omas_manifest("interferometer", shot=shot)
    horizontal = incoming / f"{shot}_056789_LID.mat"
    vertical = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    if change != "update":
        _mat(horizontal, shot, time, np.ones((2, 5)))
    if change != "add":
        _mat(vertical, shot, time, values)
    prior = generate()
    assert prior["status"] == "success"
    if horizontal.exists():
        horizontal.unlink()  # Recovery must retain this unchanged archive.
    _mat(vertical, shot, time, 3 * values)
    replacement = vertical.read_bytes()

    def interrupt(staged, target):
        if target == metadata:
            raise OSError("metadata rename interrupted")
        staged.replace(target)

    with monkeypatch.context() as patch:
        patch.setattr("vaft.omas._replace_with_retry", interrupt)
        publish = runpy.run_path(str(SCRIPT))["generate"]
        with pytest.raises(OSError, match="metadata rename interrupted"):
            publish(shot, str(incoming), db.root, output, metadata)

    product = output.read_bytes()
    assert json.loads(metadata.read_text(encoding="utf-8")) == prior
    assert sha256(product).hexdigest() != prior["output"]["sha256"]
    index = 0 if change == "update" else 5
    density = f"interferometer.channel.{index}.n_e_line.data"
    np.testing.assert_array_equal(load(output)[density], 3 * values[:, 0])
    if retry == "legacy_failure":
        # Older generators attached the retained product hash to stale inputs.
        failed = dict(prior, status="failed", output={"name": output.name, "sha256": sha256(product).hexdigest()})
        for key in ("channels", "systems", "archive_snapshot_verified"):
            failed.pop(key)
        metadata.write_text(json.dumps(failed), encoding="utf-8")
    elif retry == "malformed":
        _mat(vertical, shot, time, np.full((2, 1), np.nan))
        failed = generate()
        assert failed["status"] == "failed" and "non-finite" in failed["error"]
        assert "282ghz" not in failed["input"]["sources"]
        assert output.read_bytes() == product

    vertical.unlink()
    for _ in range(2):
        failed = generate()
        assert failed["status"] == "failed" and vertical.name in failed["error"]
        assert "282ghz" not in failed["input"]["sources"]
        assert output.read_bytes() == product

    vertical.write_bytes(replacement)
    recovered = generate()
    assert recovered["status"] == "success"
    assert recovered["input"]["sources"]["282ghz"]["sha256"] == sha256(replacement).hexdigest()
    if change != "update":
        assert recovered["input"]["sources"]["94ghz"] == prior["input"]["sources"]["94ghz"]
    np.testing.assert_array_equal(load(output)[density], 3 * values[:, 0])
    assert generate() == recovered


@pytest.mark.parametrize("system,token,columns,index", [
    ("94ghz", "056789", 5, 0), ("282ghz", "ALL", 1, 5),
])
@pytest.mark.parametrize("origin", ["versioned", "canonical", "discovered"])
def test_transient_archive_change_during_load(stage, monkeypatch, system, token, columns, index, origin):
    incoming, db, shot, output, generate = stage
    legacy = db.legacy("interferometer", shot)
    legacy.mkdir(parents=True)
    name = f"{shot}_{token}_LID.mat"
    source = (incoming if origin == "versioned" else legacy) / name
    time = np.array([0.24, 0.26])
    values = np.full((2, columns), 1e18)
    _mat(source, shot, time, values)
    original = source.read_bytes()
    digest = sha256(original).hexdigest()
    archive = legacy / "versions" / digest / name if origin == "versioned" else source
    if origin != "discovered":
        assert generate()["status"] == "success"
        if origin == "versioned":
            source.unlink()

    other, width = ("ALL", 1) if columns == 5 else ("056789", 5)
    _mat(incoming / f"{shot}_{other}_LID.mat", shot, time + 0.01, np.ones((2, width)))
    mapper = import_module("vaft.machine_mapping.interferometer")
    loadmat = mapper.loadmat
    reads = []

    def substitute(path):
        if Path(path).name != name:
            return loadmat(path)
        reads.append(path)
        try:
            _mat(archive, shot, time, 9 * values)
            return loadmat(path)
        finally:
            archive.write_bytes(original)

    monkeypatch.setattr(mapper, "loadmat", substitute)
    result = generate()
    assert reads and result["status"] == "success"
    assert result["input"]["sources"][system] == {
        "source": source.resolve().as_uri(), "sha256": digest,
        "archive": archive.relative_to(legacy).as_posix(),
    }
    ods = load(output, imas_version="3.41.0")
    np.testing.assert_array_equal(ods[f"interferometer.channel.{index}.n_e_line.data"], values[:, 0])


def test_unmarked_prior_success_rebuilds_once_then_noops(stage, monkeypatch):
    incoming, db, shot, output, generate = stage
    _mat(incoming / f"{shot}_ALL_LID.mat", shot, np.array([0.24, 0.26]), np.array([[1e18], [2e18]]))
    first = generate()
    assert first["status"] == "success" and first["archive_snapshot_verified"] is True
    metadata = db.omas_manifest("interferometer", shot=shot)
    legacy_success = {k: v for k, v in first.items() if k != "archive_snapshot_verified"}
    metadata.write_text(json.dumps(legacy_success), encoding="utf-8")
    mapper = import_module("vaft.machine_mapping.interferometer")
    loadmat = mapper.loadmat
    reads = []
    monkeypatch.setattr(mapper, "loadmat", lambda path: reads.append(path) or loadmat(path))

    rebuilt = generate()
    assert reads and rebuilt["status"] == "success" and rebuilt["archive_snapshot_verified"] is True
    assert rebuilt["input"] == first["input"]
    mapped, product = len(reads), output.read_bytes()
    loads = []
    monkeypatch.setattr("vaft.omas.load", lambda path: loads.append(path) or load(path))
    assert generate() == rebuilt
    assert len(loads) == 1
    assert len(reads) == mapped and output.read_bytes() == product


@pytest.mark.parametrize("matching_upload", [False, True])
def test_archive_drift_blocks_publication_until_retry(stage, monkeypatch, matching_upload):
    incoming, db, shot, output, generate = stage
    legacy = db.legacy("interferometer", shot)
    legacy.mkdir(parents=True)
    v = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    _mat(v, shot, time, values)
    original = v.read_bytes()
    if matching_upload:
        (legacy / v.name).write_bytes(original)
    first = generate()
    assert first["status"] == "success"
    product = output.read_bytes()
    archive = legacy / first["input"]["sources"]["282ghz"]["archive"]
    if matching_upload:
        assert archive == legacy / v.name
    else:
        v.unlink()
    _mat(incoming / f"{shot}_056789_LID.mat", shot, time, np.ones((2, 5)))
    mapper = import_module("vaft.machine_mapping.interferometer")
    loadmat = mapper.loadmat

    def drift(path):
        data = loadmat(path)
        if Path(path).name == v.name:
            if matching_upload:
                archive.unlink()
            else:
                _mat(archive, shot, time, 9 * values)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(mapper, "loadmat", drift)
        failed = generate()
    assert failed["status"] == "failed"
    assert failed["input"] == first["input"] and failed["output"] == first["output"]
    assert output.read_bytes() == product
    assert not list(legacy.rglob("*_056789_LID.mat"))
    archive.write_bytes(original)
    retry = generate()
    assert retry["status"] == "success" and retry["systems"] == ["94ghz", "282ghz"]
    assert retry["input"]["sources"]["282ghz"] == first["input"]["sources"]["282ghz"]


@pytest.fixture
def transport(monkeypatch):
    calls, sent = [], []

    def save(ods, shot, **options):
        calls.append("save")
        sent.append((ods, shot, options))

    def read_back(shot, **options):
        calls.append("read")
        return sent[-1][0]

    monkeypatch.setattr("vaft.database.utils.require_source_exists", lambda source: calls.append("probe"))
    monkeypatch.setattr(replication, "shot_master_lock", lambda *args: nullcontext())
    monkeypatch.setattr(replication, "_published_ids", lambda *args: calls.append("list") or ())
    monkeypatch.setattr(replication, "_fetch_remote_master", lambda *args: calls.append("fetch"))
    monkeypatch.setattr(replication, "merge_remote_master", lambda *args: ())
    monkeypatch.setattr("vaft.database.save", save)
    monkeypatch.setattr("vaft.database.load", read_back)
    return calls, sent


def test_absent_or_invalid_input_and_recovery_keep_existing_product(stage, transport):
    incoming, db, shot, output, generate = stage
    calls, sent = transport
    assert generate()["status"] == "unavailable"
    assert replication.replicate_stage("interferometer", shot, filedb=db).state == "skipped"
    v = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    legacy = db.legacy("interferometer", shot)
    legacy.mkdir(parents=True)
    canonical = legacy / v.name
    _mat(canonical, shot, time, values)
    first = generate()
    assert first["status"] == "success"
    original = canonical.read_bytes()
    _mat(v, shot, time, np.full((2, 1), np.nan))
    failed = generate()
    assert failed["status"] == "failed" and "non-finite" in failed["error"]
    assert failed["output"] == first["output"]
    assert replication.replicate_stage("interferometer", shot, filedb=db).state == "skipped"
    assert not calls
    assert canonical.read_bytes() == original
    assert list(legacy.rglob("*.mat")) == [canonical]

    _mat(v, shot, time, 2 * values)
    fixed = generate()
    assert fixed["status"] == "success" and fixed["output"] != first["output"]
    assert canonical.read_bytes() == original
    assert len(list(legacy.rglob("*.mat"))) == 2
    replica = replication.replicate_stage("interferometer", shot, filedb=db, validate=False)
    assert replica.replicated and replica.ids == ("interferometer",)
    ods, published_shot, options = sent[0]
    assert set(ods.keys()) == {"dataset_description", "interferometer"}
    assert published_shot == shot and options["source"] == "main"
    np.testing.assert_array_equal(ods["interferometer.channel.0.n_e_line.data"], (2 * values)[:, 0])


@pytest.mark.parametrize("omission,stale", [
    ("source", False), ("consistent_summary", True), ("legacy", False), ("input", True),
])
def test_lid_bound_success_requires_all_measured_systems(stage, transport, omission, stale):
    incoming, db, shot, output, generate = stage
    calls, _ = transport
    metadata = db.omas_manifest("interferometer", shot=shot)
    horizontal = incoming / f"{shot}_056789_LID.mat"
    vertical = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    _mat(horizontal, shot, time, np.ones((2, 5)))
    _mat(vertical, shot, time, values)
    original = generate()
    assert original["status"] == "success" and original["channels"] == 6
    product = output.read_bytes()
    damaged = json.loads(metadata.read_text(encoding="utf-8"))
    del damaged["input"]["sources"]["282ghz"]
    if omission == "consistent_summary":
        damaged.update(systems=["94ghz"], channels=5)
    elif omission == "legacy":
        for key in ("systems", "channels", "archive_snapshot_verified"):
            del damaged[key]
    elif omission == "input":
        del damaged["input"]
    metadata.write_text(json.dumps(damaged), encoding="utf-8")
    vertical.unlink()
    if stale:
        _mat(db.legacy("interferometer", shot) / vertical.name, shot, time, 9 * values)
    _mat(horizontal, shot, time, np.full((2, 5), 3e18))

    for _ in range(2):
        failed = generate()
        assert failed["status"] == "failed" and vertical.name in failed["error"]
        assert "282ghz" not in failed["input"]["sources"]
        assert failed["output"] == original["output"] and output.read_bytes() == product
        assert replication.replicate_stage("interferometer", shot, filedb=db).state == "skipped"
        assert not calls

    if omission == "source":
        metadata.write_text(json.dumps(original), encoding="utf-8")
    else:
        _mat(vertical, shot, time, 2 * values)
    recovered = generate()
    assert recovered["status"] == "success" and recovered["systems"] == ["94ghz", "282ghz"]
    saved = load(output)
    np.testing.assert_array_equal(saved["interferometer.channel.0.n_e_line.data"], np.full(2, 3e18))
    expected = values if omission == "source" else 2 * values
    np.testing.assert_array_equal(saved["interferometer.channel.5.n_e_line.data"], expected[:, 0])


def test_lid_bound_success_recovers_omitted_matching_canonical_source(stage):
    incoming, db, shot, output, generate = stage
    legacy = db.legacy("interferometer", shot)
    legacy.mkdir(parents=True)
    horizontal = legacy / f"{shot}_056789_LID.mat"
    vertical = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    _mat(horizontal, shot, time, np.ones((2, 5)))
    _mat(vertical, shot, time, values)
    original = generate()
    assert original["status"] == "success" and original["channels"] == 6
    metadata = db.omas_manifest("interferometer", shot=shot)
    record = original["input"]["sources"].pop("94ghz")
    metadata.write_text(json.dumps(original), encoding="utf-8")
    _mat(vertical, shot, time, 3 * values)

    recovered = generate()
    assert recovered["status"] == "success" and recovered["channels"] == 6
    assert recovered["input"]["sources"]["94ghz"] == record
    np.testing.assert_array_equal(load(output)["interferometer.channel.5.n_e_line.data"], 3 * values[:, 0])


@pytest.fixture
def lid_products(stage, tmp_path):
    incoming, db, shot, output, generate = stage
    upload = incoming / f"{shot}_ALL_LID.mat"
    values = np.array([[1e18], [2e18]])
    other = tmp_path / "other.h5"
    for scale in (9, 1):
        _mat(upload, shot, np.array([0.24, 0.26]), scale * values)
        manifest = generate()
        assert manifest["status"] == "success"
        if scale == 9:
            shutil.copyfile(output, other)
    return db, shot, output, manifest, other, values[:, 0]


@pytest.mark.parametrize("change", ["pulse", "mat", "unreadable"])
def test_lid_retry_repairs_digest_matching_output_once(stage, lid_products, monkeypatch, change):
    incoming, _, _, _, generate = stage
    db, shot, output, original, other, values = lid_products
    metadata = db.omas_manifest("interferometer", shot=shot)
    correct = load(output, imas_version="3.41.0")
    if change == "pulse":
        correct[PULSE] = shot + 1
        vest_upstream.save(correct, output)
    elif change == "mat":
        shutil.copyfile(other, output)
    else:
        output.write_bytes(b"invalid HDF5")
    # Reproduce the success recorded when the swap precedes the producer's hash.
    binding = {"name": output.name, "sha256": sha256(output.read_bytes()).hexdigest()}
    metadata.write_text(json.dumps(dict(original, output=binding)), encoding="utf-8")

    repaired = generate()
    assert repaired["status"] == "success" and repaired["input"] == original["input"]
    assert repaired["output"] != binding
    assert repaired["output"]["sha256"] == sha256(output.read_bytes()).hexdigest()
    ods = load(output, imas_version="3.41.0")
    assert ods[PULSE] == shot
    np.testing.assert_array_equal(ods[SOURCES], correct[SOURCES])
    np.testing.assert_array_equal(ods["interferometer.channel.0.n_e_line.data"], values)

    def unexpected(*args, **kwargs):
        pytest.fail("Healthy LID retry must not remap MAT or rewrite the product")

    monkeypatch.setattr(import_module("vaft.machine_mapping.interferometer"), "loadmat", unexpected)
    monkeypatch.setattr(vest_upstream, "save", unexpected)
    assert generate() == repaired
    (incoming / f"{shot}_ALL_LID.mat").unlink()
    assert generate() == repaired


def test_lid_replication_checks_manifest_before_reuse_or_force(lid_products, transport):
    db, shot, output, manifest, _, _ = lid_products
    calls, sent = transport
    metadata = db.omas_manifest("interferometer", shot=shot)
    record = db.omas_replication_record("interferometer", shot=shot)
    first = replication.replicate_stage("interferometer", shot, filedb=db)
    assert first.validated and first.product_sha256 == manifest["output"]["sha256"]
    assert "read" in calls and len(sent) == 1
    calls.clear()
    assert replication.replicate_stage("interferometer", shot, filedb=db).validated
    assert not calls
    prior = record.read_bytes()
    binding = manifest["output"]
    source = manifest["input"]["sources"]["282ghz"]
    changes = (
        {"stage": "diagnostics"}, {"shot": shot + 1}, {"shot": str(shot)}, {"shot": float(shot)},
        {"output": None}, {"output": []}, {"output": {"name": output.name}},
        {"output": dict(binding, name="other.h5")}, {"output": dict(binding, sha256="0" * 64)},
        {"input": None}, {"input": {"sources": {}}},
        {"systems": ["94ghz"]}, {"systems": ["282ghz", "282ghz"]},
        {"input": {"sources": {"282ghz": None}}},
        {"input": {"sources": {"282ghz": dict(source, sha256="0" * 64)}}},
        {"input": {"sources": {"282ghz": dict(source, source="file:///other.mat")}}},
    )
    invalid = [json.dumps({**manifest, **change}) for change in changes]
    for content in [*invalid, "[]", '{"status": "success",']:
        metadata.write_text(content, encoding="utf-8")
        for force in (False, True):
            with pytest.raises(replication.ProductNotEligibleError):
                replication.replicate_stage("interferometer", shot, filedb=db, force=force)
            assert not calls and record.read_bytes() == prior


def test_lid_checks_chord_geometry_wavelengths_and_optional_average(stage):
    incoming, _, shot, _, _ = stage
    horizontal = incoming / f"{shot}_056789_LID.mat"
    vertical = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    _mat(horizontal, shot, time, np.ones((2, 5)))
    _mat(vertical, shot, time + 0.01, np.ones((2, 1)))
    script = runpy.run_path(str(SCRIPT))
    check = script["_check_mapped_data"]
    mapped = script["_shot_ods"](shot)
    script["interferometer"](
        mapped, shot, mat_file_94ghz=horizontal, mat_file_282ghz=vertical, compute_line_average=True,
    )
    saved = mapped.copy()
    check(mapped, saved)
    third = "interferometer.channel.5.line_of_sight.third_point"
    assert third not in mapped and third not in saved
    saved[f"{third}.z"] = 0.0
    with pytest.raises(ValueError, match="third_point"):
        check(mapped, saved)

    prefix = "interferometer.channel.2"
    fields = [
        "wavelength.0.value", "wavelength.0.phase_to_n_e_line",
        "n_e_line_average.data", "n_e_line_average.time",
    ]
    for point in ("first_point", "second_point", "third_point"):
        fields.extend(f"line_of_sight.{point}.{coord}" for coord in ("r", "phi", "z"))
    for field in fields:
        path = f"{prefix}.{field}"
        saved = mapped.copy()
        saved[path] = np.nextafter(mapped[path], np.inf)
        with pytest.raises(ValueError, match=field):
            check(mapped, saved)
        del saved[path]
        with pytest.raises(ValueError, match=field):
            check(mapped, saved)
        with pytest.raises(ValueError, match=field):
            check(saved, mapped)

    saved = mapped.copy()
    saved[f"{prefix}.wavelength.1"] = mapped[f"{prefix}.wavelength.0"].copy()
    with pytest.raises(ValueError, match="wavelength"):
        check(mapped, saved)


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("change", ["pulse", "source", "density", "time", "channel", "unreadable", "name", "identifier"])
def test_lid_rejects_corruption_before_hash_and_retries(stage, monkeypatch, combined, change):
    incoming, db, shot, output, generate = stage
    vertical = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    _mat(vertical, shot, time, values)
    prior = generate()
    assert prior["status"] == "success"
    original = output.read_bytes()
    _mat(vertical, shot, time, 2 * values)
    if combined:
        _mat(incoming / f"{shot}_056789_LID.mat", shot, time + 0.01, np.ones((2, 5)))

    channel = f"interferometer.channel.{5 if combined else 0}"
    density = f"{channel}.n_e_line.data"
    axis = f"{channel}.n_e_line.time" if combined else "interferometer.time"
    save = vest_upstream.save
    injected = []

    def corrupt(*args, **kwargs):
        path = save(*args, **kwargs)
        if change == "unreadable":
            path.write_bytes(b"invalid HDF5")
        else:
            with h5py.File(path, "r+") as product:
                if change == "pulse":
                    product[PULSE.replace(".", "/")][()] = shot + 1
                elif change == "source":
                    product[SOURCES.replace(".", "/")][0] = b"file:///wrong.mat"
                elif change == "channel":
                    del product[channel.replace(".", "/")]
                elif change in ("name", "identifier"):
                    product[f"interferometer/channel/{3 if combined else 0}/{change}"][()] = b"wrong"
                else:
                    field = axis if change == "time" else density
                    data = product[field.replace(".", "/")]
                    data[0] = np.nextafter(data[0], np.inf)
        injected.append(path)
        return path

    with monkeypatch.context() as patch:
        patch.setattr(vest_upstream, "save", corrupt)
        failed = generate()
    assert len(injected) == 1 and injected[0].name == output.name and injected[0] != output
    assert failed["status"] == "failed" and failed["error"]
    if change in ("name", "identifier"):
        assert f".{change} differs from mapping" in failed["error"]
    assert not {"channels", "systems", "archive_snapshot_verified"}.intersection(failed)
    assert failed["input"] == prior["input"] and failed["output"] == prior["output"]
    assert output.read_bytes() == original
    metadata = db.omas_manifest("interferometer", shot=shot)
    assert json.loads(metadata.read_text(encoding="utf-8")) == failed

    retry = generate()
    assert retry["status"] == "success" and retry["archive_snapshot_verified"] is True
    assert retry["output"]["sha256"] == sha256(output.read_bytes()).hexdigest()
    ods = load(output)
    np.testing.assert_array_equal(ods[density], 2 * values[:, 0])
    np.testing.assert_array_equal(ods[axis], time)
    monkeypatch.setattr(vest_upstream, "save", lambda *a, **kw: pytest.fail("Unexpected save on no-op"))
    assert generate() == retry


@pytest.mark.parametrize("change", ["density", "archive", "verified"])
def test_lid_publication_keeps_reference_independent_of_writer(stage, monkeypatch, change):
    incoming, db, shot, output, _ = stage
    metadata = db.omas_manifest("interferometer", shot=shot)
    generate = runpy.run_path(str(SCRIPT))["generate"]

    def run():
        return generate(shot, str(incoming), db.root, output, metadata)

    vertical = incoming / f"{shot}_ALL_LID.mat"
    time = np.array([0.24, 0.26])
    values = np.array([[1e18], [2e18]])
    _mat(vertical, shot, time, values)
    prior = run()
    assert prior["status"] == "success"
    original = output.read_bytes()
    _mat(vertical, shot, time, 2 * values)
    density = "interferometer.channel.0.n_e_line.data"
    write = generate.__globals__["write_stage_product"]
    calls = []

    def mutate(ods, manifest, **kwargs):
        # Mutate only the writer's arguments, as a serializer side effect could.
        if change == "density":
            ods[density] = 3 * ods[density]
        elif change == "archive":
            next(iter(manifest["input"]["sources"].values()))["archive"] = "wrong.mat"
        result = write(ods, manifest, **kwargs)
        if change == "verified":
            staged = json.loads(kwargs["metadata"].read_text(encoding="utf-8"))
            assert staged["archive_snapshot_verified"] is True
            staged["archive_snapshot_verified"] = 1
            kwargs["metadata"].write_text(json.dumps(staged), encoding="utf-8")
        calls.append(kwargs["output"])
        return result

    with monkeypatch.context() as patch:
        patch.setitem(generate.__globals__, "write_stage_product", mutate)
        failed = run()
    assert len(calls) == 1 and calls[0] != output
    assert failed["status"] == "failed" and "differs from mapping" in failed["error"]
    assert failed["input"] == prior["input"] and failed["output"] == prior["output"]
    assert output.read_bytes() == original
    assert json.loads(metadata.read_text(encoding="utf-8")) == failed

    retry = run()
    assert retry["status"] == "success" and retry["archive_snapshot_verified"] is True
    assert retry["input"]["sources"] != prior["input"]["sources"]
    assert retry["output"]["sha256"] == sha256(output.read_bytes()).hexdigest()
    np.testing.assert_array_equal(load(output)[density], 2 * values[:, 0])


@pytest.mark.parametrize("change", ["pulse", "mat"])
def test_lid_swap_after_save_before_hash(lid_products, transport, change):
    db, shot, output, original, other, values = lid_products
    calls, _ = transport
    correct = load(output, imas_version="3.41.0")
    if change == "pulse":
        # Isolate the pulse check by keeping every source identical.
        correct[PULSE] = shot + 1
        vest_upstream.save(correct, other)
    # Construct the former producer's digest-matching success independently.
    shutil.copyfile(other, output)
    binding = {"name": output.name, "sha256": sha256(output.read_bytes()).hexdigest()}
    manifest = dict(original, output=binding)
    metadata = db.omas_manifest("interferometer", shot=shot)
    metadata.write_text(json.dumps(manifest), encoding="utf-8")
    assert manifest["status"] == "success" and manifest["input"] == original["input"]
    assert replication.sha256_file(output) == manifest["output"]["sha256"]
    swapped = load(output, imas_version="3.41.0")
    if change == "pulse":
        assert swapped[PULSE] == shot + 1
        np.testing.assert_array_equal(swapped[SOURCES], correct[SOURCES])
    else:
        assert swapped[PULSE] == shot
        assert not np.array_equal(swapped[SOURCES], correct[SOURCES])
        np.testing.assert_array_equal(swapped["interferometer.channel.0.n_e_line.data"], 9 * values)
    for force in (False, True):
        with pytest.raises(replication.ProductNotEligibleError):
            replication.replicate_stage("interferometer", shot, filedb=db, force=force)
        assert not calls


def test_lid_both_sources_checked_before_reuse(stage, transport, monkeypatch):
    incoming, db, shot, output, generate = stage
    calls, sent = transport
    time = np.array([0.24, 0.26])
    _mat(incoming / f"{shot}_056789_LID.mat", shot, time, np.ones((2, 5)))
    _mat(incoming / f"{shot}_ALL_LID.mat", shot, time, np.ones((2, 1)))
    manifest = generate()
    assert manifest["status"] == "success"
    ods = load(output, imas_version="3.41.0")
    sources = ods[SOURCES].copy()
    assert len(sources) == 2
    monkeypatch.setattr("vaft.omas.load", lambda path: ods)
    first = replication.replicate_stage("interferometer", shot, filedb=db)
    assert first.validated and len(sent) == 1
    record = db.omas_replication_record("interferometer", shot=shot)
    prior = record.read_bytes()
    calls.clear()
    ods[SOURCES] = sources[::-1]
    assert replication.replicate_stage("interferometer", shot, filedb=db) == first
    assert not calls

    def rejected():
        for force in (False, True):
            with pytest.raises(replication.ProductNotEligibleError):
                replication.replicate_stage("interferometer", shot, filedb=db, force=force)
            assert not calls and record.read_bytes() == prior

    entry = ods["dataset_description.data_entry"]
    for invalid in (float(shot), str(shot), np.array([shot, shot])):
        entry.setraw("pulse", invalid)
        rejected()
    del entry["pulse"]
    rejected()
    entry.setraw("pulse", np.int64(shot))
    node = ods["interferometer.ids_properties.provenance.node.0"]
    for invalid in (sources[:1], sources[1:], np.append(sources, sources[0]), sources[:, None]):
        node.setraw("sources", invalid)
        rejected()
    del node["sources"]
    rejected()


def test_lid_provenance_accepts_exact_unc_source_uri():
    from pathlib import PureWindowsPath

    uri = PureWindowsPath(r"\\nas\shared diagnostics\48755_ALL_LID.mat").as_uri()
    assert uri == "file://nas/shared%20diagnostics/48755_ALL_LID.mat"
    digest = "0" * 64

    def check(source, embedded=None):
        manifest = {"input": {"sources": {"94ghz": {"source": source, "sha256": digest}}}}
        line = f"{embedded or source} sha256={digest} (94ghz; line_den, m^-2)"
        ods = {
            "dataset_description.data_entry.pulse": 48755,
            "interferometer.ids_properties.provenance.node.0.sources": [line],
        }
        replication._check_interferometer_provenance(ods, manifest, 48755)

    check(uri)
    check("file:///C:/data/48755_ALL_LID.mat")
    for bad in ("file://nas/48755_ALL_LID.mat", "file://nas//x.mat", "file://nas/share/",
                "file://nas/shared diagnostics/x.mat", "https://nas/share/x.mat"):
        with pytest.raises(replication.ProductNotEligibleError):
            check(bad)
    with pytest.raises(replication.ProductNotEligibleError):
        check(uri, embedded="file://nas/shared%20diagnostics/48756_ALL_LID.mat")


def test_lid_replication_rejects_swapped_product(lid_products, transport):
    db, shot, output, _, other, _ = lid_products
    calls, _ = transport
    shutil.copyfile(other, output)
    with pytest.raises(replication.ProductNotEligibleError):
        replication.replicate_stage("interferometer", shot, filedb=db, force=True)
    assert not calls


@pytest.mark.parametrize("change", ["transient", "product", "manifest", "both", "load_error"])
def test_lid_replication_binds_load_to_verified_bytes(lid_products, transport, monkeypatch, change):
    db, shot, output, manifest, other, values = lid_products
    calls, sent = transport
    metadata = db.omas_manifest("interferometer", shot=shot)
    snapshots = []

    def substitute(path):
        snapshots.append(Path(path))
        if change == "load_error":
            raise OSError("HDF5 read failed")
        original = output.with_suffix(".original")
        if change != "manifest":
            shutil.copyfile(output, original)
            shutil.copyfile(other, output)
        if change in {"manifest", "both"}:
            manifest["output"]["sha256"] = replication.sha256_file(other)
            metadata.write_text(json.dumps(manifest), encoding="utf-8")
        try:
            return load(path)
        finally:
            if change == "transient":
                original.replace(output)

    monkeypatch.setattr("vaft.omas.load", substitute)
    if change == "transient":
        result = replication.replicate_stage("interferometer", shot, filedb=db)
        assert result.validated and len(sent) == 1
        np.testing.assert_array_equal(sent[0][0]["interferometer.channel.0.n_e_line.data"], values)
    else:
        with pytest.raises(replication.ProductNotEligibleError):
            replication.replicate_stage("interferometer", shot, filedb=db)
        assert not calls
    assert len(snapshots) == 1 and snapshots[0].suffix == ".h5" and not snapshots[0].exists()


def test_pipeline_preserves_the_original_backfill_provenance(stage):
    incoming, db, shot, _, generate = stage
    metadata = db.omas_manifest("interferometer", shot=shot)
    metadata.parent.mkdir(parents=True)
    backfill = {"shot": shot, "products": [{"output_sha256": "prior"}],
                "sources": [{"nas_paths": ["original/48755_ALL_LID.mat"]}]}
    metadata.write_text(json.dumps(backfill), encoding="utf-8")
    v = incoming / f"{shot}_ALL_LID.mat"
    _mat(v, shot, np.array([0.24, 0.26]), np.array([[1e18], [2e18]]))
    assert generate()["backfill"] == backfill
