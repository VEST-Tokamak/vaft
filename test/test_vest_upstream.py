import copy
import gzip
import json

import numpy as np
import pytest
from scipy import ndimage, signal

from vaft.database import raw as raw_db
from vaft.database._local import load_ods
from omas import ODS

from vaft.omas import save as save_ods
from vaft.omas.vest_upstream import (
    _canonical_diagnostics_time,
    _validate_diagnostics_time_coordinates,
    archive_raw_source,
    build_diagnostics_ods,
    build_eddy_ods,
    build_mhd_linear_ods,
    build_static_ods,
    machine_era_for_shot,
    write_stage_product,
)
from vaft.machine_mapping.pf_active import vfit_pf
from vaft.machine_mapping.utils import (
    DiagnosticsTimePolicy,
    DiagnosticsTimePolicyTable,
)
from vaft.process.magnetics import VestMagneticsProcessingConfig, vest_equilibrium_magnetics_signals


@pytest.mark.parametrize(
    ("shot", "expected"),
    [
        (43016, "vest-pre-43017-pf1906"),
        (43017, "vest-43017-45967-pf1906"),
        (45967, "vest-43017-45967-pf1906"),
        (45968, "vest-45968-plus-pf2507"),
    ],
)
def test_machine_era_boundaries_are_explicit(shot, expected):
    assert machine_era_for_shot(shot).name == expected


@pytest.mark.parametrize(
    ("shot", "pf", "wall"),
    [(43016, "1906", "1512"), (43017, "1906", "2409"), (45967, "1906", "2409"), (45968, "2507", "2409")],
)
def test_each_era_names_the_conductors_its_shots_select(shot, pf, wall):
    """An era's declared geometry is what the mappers pick for its shots."""
    from vaft.machine_mapping.pf_active import pf_geometry_version_for_shot
    from vaft.machine_mapping.pf_passive import wall_geometry_version_for_shot

    era = machine_era_for_shot(shot)
    assert (era.pf_geometry, era.wall_geometry) == (pf, wall)
    for probe in {era.reference_shot, shot, era.first_shot or shot, era.last_shot or shot}:
        assert pf_geometry_version_for_shot(probe) == era.pf_geometry
        assert wall_geometry_version_for_shot(probe) == era.wall_geometry


def test_default_diagnostics_grid_is_half_open_and_25_khz():
    time = _canonical_diagnostics_time(0.26, 0.36, 4e-5)

    assert time.size == 2_500
    assert time[0] == pytest.approx(0.26)
    assert time[-1] < 0.36
    np.testing.assert_allclose(np.diff(time), 4e-5)


def test_native_mirnov_coordinate_marks_magnetics_heterogeneous():
    analysis = DiagnosticsTimePolicy("analysis", 0.26, 0.36, 4e-5)
    processed_time = _canonical_diagnostics_time(0.26, 0.36, 4e-5)
    native_time = np.arange(0.26, 0.36, 4e-6)
    ods = ODS(consistency_check=False)
    ods["magnetics.time"] = processed_time
    ods["magnetics.b_field_pol_probe.0.voltage.time"] = native_time
    ods["magnetics.b_field_pol_probe.0.voltage.data"] = np.ones(native_time.size)

    metadata = _validate_diagnostics_time_coordinates(
        ods,
        {"magnetics": processed_time},
        policies=DiagnosticsTimePolicyTable(
            {"magnetics": analysis}, windows={"analysis": analysis}, default=analysis
        ),
    )

    assert ods["magnetics.ids_properties.homogeneous_time"] == 0
    assert metadata["native_mirnov"][0]["sampling_rate"] == pytest.approx(250_000.0)


def test_static_product_is_not_a_reference_shot_container():
    ods, manifest = build_static_ods("vest-45968-plus-pf2507")

    assert set(ods.keys()) == {
        "wall",
        "pf_active",
        "pf_passive",
        "em_coupling",
        "magnetics",
        "tf",
        # Pipe exits only: machine geometry, no shot data.
        "gas_injection",
    }
    assert "dataset_description" not in ods
    assert "pf_active.time" not in ods
    assert "pf_passive.time" not in ods
    assert "pf_passive.loop.0.current" not in ods
    # Wall 2409: the 950 base loops plus fifteen SUS316LN elements.
    assert np.shape(ods["em_coupling.mutual_passive_passive"]) == (965, 965)
    assert manifest["machine_era"]["wall_geometry"] == "2409"
    assert manifest["input"]["wall_additions"]["name"] == "VEST_passive_wall_2409.npz"
    # PF2 is not in this list: it has an acquisition channel (field 4) and
    # shot 46742 uses it. The four that remain have no channel at all -- the
    # donor gives PF3/PF4 the same code as PF5 and none of the four a gain --
    # so "disabled" is still the honest word for them.
    assert manifest["channel_status"]["pf_active"]["disabled_channels"] == [
        "PF3",
        "PF4",
        "PF7",
        "PF8",
    ]


def test_static_product_marks_time_independent_ids_as_such():
    """No IDS in the static product ever gets a `.time` node.

    Per the IMAS DD, `homogeneous_time` must be 2 when only constant/static
    nodes are filled. `pf_active`/`magnetics`/`tf` default to 1 in their
    shared static builders (correct once the per-shot diagnostics stage adds
    `.time`), and `pf_passive` inherits 1 from the packaged asset -- both
    need an explicit override here since this product never adds `.time`.
    `wall` and `em_coupling` have no dynamic counterpart at all, so they are
    fixed at the source instead.
    """
    ods, _ = build_static_ods("vest-45968-plus-pf2507")

    for ids_name in ("wall", "em_coupling", "pf_active", "pf_passive", "magnetics", "tf"):
        assert ods[f"{ids_name}.ids_properties.homogeneous_time"] == 2
        assert f"{ids_name}.time" not in ods


def test_static_wall_completeness():
    """The wall's limiter description is self-describing without its manifest.

    `description_2d.type` is a distinct node from `limiter.type` and was
    never populated; the outline is a genuinely closed polygon but the DD's
    `closed` flag was never set to say so.
    """
    ods, _ = build_static_ods("vest-45968-plus-pf2507")

    description = ods["wall.description_2d.0"]
    assert description["type.index"] == 1
    assert "vessel" not in description

    n_units = len(description["limiter.unit"])
    assert n_units >= 1
    for unit_index in range(n_units):
        unit = description[f"limiter.unit.{unit_index}"]
        r = unit["outline.r"]
        z = unit["outline.z"]
        assert unit["closed"] == int(r[0] == r[-1] and z[0] == z[-1])
        assert unit["name"]


def _write_raw_dump(path, shot, fields, pulse_datetime=None):
    payload = {
        "shot": shot,
        "fields": {
            str(field): {"data": values, "type": "slow"}
            for field, values in fields.items()
        },
    }
    if pulse_datetime is not None:
        payload["pulse_datetime"] = pulse_datetime
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)


@pytest.mark.parametrize("stuck_at_rail", [False, True])
def test_unavailable_diagnostic_does_not_corrupt_barometry_sibling(tmp_path, stuck_at_rail):
    shot = 43017
    raw = tmp_path / "raw.json.gz"
    voltage = np.full(200, -5.0) if stuck_at_rail else np.linspace(1.0, 2.0, 200)
    _write_raw_dump(raw, shot, {12: voltage.tolist()})
    static_path = tmp_path / "static.json.gz"
    static_manifest = tmp_path / "static-manifest.json"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(
        static,
        manifest,
        output=static_path,
        metadata=static_manifest,
    )

    ods, diagnostics_manifest = build_diagnostics_ods(
        shot=shot,
        raw_source=raw,
        static_ods=static_path,
        tstart=0.0,
        tend=0.005,
        dt=4e-5,
    )

    assert diagnostics_manifest["status"] == "partial"
    barometry = diagnostics_manifest["channel_status"]["barometry"]
    rejected = diagnostics_manifest["quality_summary"]["rejected"]
    pressure = np.asarray(ods["barometry.gauge.0.pressure.data"])
    if stuck_at_rail:
        assert barometry["status"] == "partial"
        assert barometry["main_gauge"]["status"] == "invalid"
        assert barometry["main_gauge"]["reason"] == "adc_rail_stuck"
        assert rejected == ["barometry:gauge.0"]
        assert pressure.size and np.isnan(pressure).all()
    else:
        assert barometry["status"] == "success"
        assert "main_gauge" not in barometry
        assert rejected == []
        assert np.all(pressure > 0)
    for name in ("pf_active", "spectrometer_uv", "tf", "magnetics"):
        assert diagnostics_manifest["channel_status"][name]["status"] == "unavailable"
    # IMPA is not part of this product at all: it has its own
    # stage and its own source, so the baseline verdict never mentions it.
    assert "impa" not in diagnostics_manifest["channel_status"]
    assert not any(
        "impa" in entry for entry in diagnostics_manifest["quality_summary"]["missing"]
    )
    assert {216, 217, 218}.issubset(
        diagnostics_manifest["channel_status"]["magnetics"]["missing_channels"]
    )
    assert {
        "magnetics:field-216",
        "magnetics:field-217",
        "magnetics:field-218",
    }.issubset(diagnostics_manifest["quality_summary"]["missing"])
    assert "barometry" in ods
    assert "tf" not in ods
    # No ECH detector fields (27/28) in the dump: EC power is unavailable, not
    # zero, and leaves no realized grid behind.
    ec_status = diagnostics_manifest["channel_status"]["ec_launchers"]
    assert ec_status["status"] == "unavailable"
    assert "field 27" in ec_status["reason"]
    # EC is hardware a shot may not have run: absent, it never makes the stage partial.
    assert ec_status["optional"] is True
    assert "ec_launchers" not in ods
    assert "ec_power" not in diagnostics_manifest["time_grid"]["components"]


def test_diagnostics_ods_carries_the_raw_dumps_pulse_datetime(tmp_path):
    """A raw dump carrying pulse_datetime must reach dataset_description.

    dump_all_raw_signals_for_shot() writes pulse_datetime from the SQL `shot`
    table when it runs against live SQL; build_diagnostics_ods() must read it
    back out of the archived dump and set dataset_description.pulse_time_begin,
    with no live SQL call of its own.
    """
    shot = 43017
    raw = tmp_path / "raw.json.gz"
    _write_raw_dump(
        raw,
        shot,
        {13: np.linspace(1.0, 2.0, 200).tolist()},
        pulse_datetime="2026-05-01T08:30:00",
    )
    static_path = tmp_path / "static.json.gz"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(
        static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json"
    )

    ods, _ = build_diagnostics_ods(
        shot=shot,
        raw_source=raw,
        static_ods=static_path,
        tstart=0.0,
        tend=0.005,
        dt=4e-5,
    )

    assert ods["dataset_description.pulse_time_begin"] == "2026-04-30T23:30:00Z"


def test_diagnostics_ods_leaves_pulse_time_unset_for_a_dump_without_one(tmp_path):
    """Older dumps written before pulse_datetime existed must not break the stage."""
    shot = 43017
    raw = tmp_path / "raw.json.gz"
    _write_raw_dump(raw, shot, {13: np.linspace(1.0, 2.0, 200).tolist()})
    static_path = tmp_path / "static.json.gz"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(
        static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json"
    )

    ods, _ = build_diagnostics_ods(
        shot=shot,
        raw_source=raw,
        static_ods=static_path,
        tstart=0.0,
        tend=0.005,
        dt=4e-5,
    )

    assert "dataset_description.pulse_time_begin" not in ods


def test_barometry_time_is_heterogeneous_not_homogeneous(tmp_path):
    """barometry stores time per-gauge, so homogeneous_time must be 0, not 1.

    Per the DD, homogeneous_time=1 means the IDS's dynamic quantities share a
    single time array at the IDS root (`<ids>.time`); barometry never writes
    one, only `gauge.0.pressure.time`. homogeneous_time=1 without a root
    `.time` claims a time base that does not exist -- the correct value for
    "time values are stored in the various time fields at lower levels" is 0.
    """
    shot = 43017
    raw = tmp_path / "raw.json.gz"
    _write_raw_dump(raw, shot, {12: np.linspace(1.0, 2.0, 200).tolist()})
    static_path = tmp_path / "static.json.gz"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(
        static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json"
    )

    ods, diagnostics_manifest = build_diagnostics_ods(
        shot=shot,
        raw_source=raw,
        static_ods=static_path,
        tstart=0.0,
        tend=0.005,
        dt=4e-5,
    )
    assert diagnostics_manifest["channel_status"]["barometry"]["status"] == "success"

    assert ods["barometry.ids_properties.homogeneous_time"] == 0
    assert "barometry.time" not in ods
    assert "barometry.gauge.0.pressure.time" in ods

    output_path = tmp_path / "diagnostics.json"
    metadata_path = tmp_path / "diagnostics-manifest.json"
    write_stage_product(ods, diagnostics_manifest, output=output_path, metadata=metadata_path)

    from omas import load_omas_json

    reloaded = load_omas_json(str(output_path), consistency_check=True)
    assert reloaded["barometry.ids_properties.homogeneous_time"] == 0


def test_eddy_ods_carries_no_stage_specific_impedance_cache_keys(tmp_path):
    """pf_passive comes from the curated static ODS, which never holds a cache.

    A previous stage-specific workaround stripped `pf_passive.{R,L,M}_mat` from
    the eddy product after the fact. Nothing writes those keys any more: the
    solver keeps the impedance matrices as locals, and the versioned static
    ODS carries only `pf_passive.{ids_properties,loop}`. This asserts the
    invariant holds without any stripping step, including a consistency-checked
    reload (those keys are not valid IMAS locations).
    """
    shot = 43017
    static_path = tmp_path / "static.json"
    static_manifest = tmp_path / "static-manifest.json"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, manifest, output=static_path, metadata=static_manifest)

    diagnostics = ODS(consistency_check=False)
    time = np.linspace(0.0, 0.01, 50)
    # pf_active must carry real per-coil currents: build_eddy_ods does not
    # backfill it from the static ODS the way build_diagnostics_ods does.
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    diagnostics["pf_active.time"] = time
    n_coils = len(diagnostics["pf_active.coil"])
    for coil_index in range(n_coils):
        diagnostics[f"pf_active.coil.{coil_index}.current.time"] = time
        diagnostics[f"pf_active.coil.{coil_index}.current.data"] = np.zeros_like(time)
    diagnostics["magnetics.ip.0.time"] = time
    diagnostics["magnetics.ip.0.data"] = 1e4 * np.sin(np.linspace(0.0, 1.0, 50))
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)

    ods, eddy_manifest = build_eddy_ods(
        shot=shot,
        diagnostics_ods=diagnostics_path,
        static_ods=static_path,
        filament_r=[0.35, 0.35, 0.35],
        filament_z=[0.25, 0.0, -0.25],
        filament_fraction=[1 / 3, 1 / 3, 1 / 3],
        dt_sub=5e-5,
    )

    assert "pf_passive.R_mat" not in ods
    assert "pf_passive.L_mat" not in ods
    assert "pf_passive.M_mat" not in ods

    output_path = tmp_path / "eddy.json"
    metadata_path = tmp_path / "eddy-manifest.json"
    write_stage_product(ods, eddy_manifest, output=output_path, metadata=metadata_path)

    # A stray cache key is not a valid IMAS location, so a consistency-checked
    # reload is the strongest check that none survived.
    from omas import load_omas_json

    reloaded = load_omas_json(str(output_path), consistency_check=True)
    assert "pf_passive.R_mat" not in reloaded
    assert "pf_passive.L_mat" not in reloaded
    assert "pf_passive.M_mat" not in reloaded


def _minimal_eddy_product(tmp_path, shot: int):
    """Build a real eddy product from the smallest inputs the solve accepts.

    Shared by the shape tests below: they are about what the product contains,
    so they need the real builder rather than a hand-assembled ODS, but nothing
    about the physics.
    """
    static_path = tmp_path / "static.json"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(
        static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json"
    )

    diagnostics = ODS(consistency_check=False)
    time = np.linspace(0.0, 0.01, 50)
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    diagnostics["pf_active.time"] = time
    for coil_index in range(len(diagnostics["pf_active.coil"])):
        diagnostics[f"pf_active.coil.{coil_index}.current.time"] = time
        diagnostics[f"pf_active.coil.{coil_index}.current.data"] = np.zeros_like(time)
    diagnostics["magnetics.ip.0.time"] = time
    diagnostics["magnetics.ip.0.data"] = 1e4 * np.sin(np.linspace(0.0, 1.0, 50))
    diagnostics["dataset_description.data_entry.pulse"] = int(shot)
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)

    ods, _ = build_eddy_ods(
        shot=shot,
        diagnostics_ods=diagnostics_path,
        static_ods=static_path,
        filament_r=[0.35, 0.35, 0.35],
        filament_z=[0.25, 0.0, -0.25],
        filament_fraction=[1 / 3, 1 / 3, 1 / 3],
        dt_sub=5e-5,
    )
    return ods


def test_eddy_ods_updates_homogeneous_time_for_ids_that_gain_a_time_node(tmp_path):
    """pf_passive goes from independent (2) to homogeneous (1) once eddy adds `.time`.

    pf_passive is copied from the static product, which is independent
    (homogeneous_time=2, no `.time`). compute_eddy_currents() then adds
    `pf_passive.time`, so the flag must flip to 1 to match -- copying the
    static value forward unchanged would leave it claiming "no time" while a
    time array is actually present.

    wall and em_coupling are inputs to the solve, not outputs of it: eddy does
    not own them, so they are not in the product at all and there is no flag of
    theirs to get wrong.
    """
    shot = 43017
    static_path = tmp_path / "static.json"
    static_manifest = tmp_path / "static-manifest.json"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, manifest, output=static_path, metadata=static_manifest)
    assert static["pf_passive.ids_properties.homogeneous_time"] == 2

    diagnostics = ODS(consistency_check=False)
    time = np.linspace(0.0, 0.01, 50)
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    diagnostics["pf_active.time"] = time
    n_coils = len(diagnostics["pf_active.coil"])
    for coil_index in range(n_coils):
        diagnostics[f"pf_active.coil.{coil_index}.current.time"] = time
        diagnostics[f"pf_active.coil.{coil_index}.current.data"] = np.zeros_like(time)
    diagnostics["magnetics.ip.0.time"] = time
    diagnostics["magnetics.ip.0.data"] = 1e4 * np.sin(np.linspace(0.0, 1.0, 50))
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)

    ods, _ = build_eddy_ods(
        shot=shot,
        diagnostics_ods=diagnostics_path,
        static_ods=static_path,
        filament_r=[0.35, 0.35, 0.35],
        filament_z=[0.25, 0.0, -0.25],
        filament_fraction=[1 / 3, 1 / 3, 1 / 3],
        dt_sub=5e-5,
    )

    assert "pf_passive.time" in ods
    assert ods["pf_passive.ids_properties.homogeneous_time"] == 1
    assert "wall" not in ods
    assert "em_coupling" not in ods


def test_the_eddy_product_carries_no_ids_it_does_not_own(tmp_path):
    """The workspace holds the diagnostics IDS; the product must not.

    `build_eddy_ods` solves on the diagnostics ODS, so every IDS diagnostics
    wrote is in hand when the product is built. Returning that ODS is what used
    to make an eddy product ~2.5x the size of the diagnostics product it had
    copied, and `replication._project` would still have stripped it on the way
    to HSDS -- so nothing downstream of replication would have noticed. That is
    exactly why this has to be asserted on the local product.

    An exact set comparison, not a series of `not in`: a *new* IDS appearing in
    the product is the same defect and would slip past the weaker form.
    """
    shot = 43017
    ods = _minimal_eddy_product(tmp_path, shot)
    assert {key.split(".")[0] for key in ods.keys()} == {
        "dataset_description",
        "pf_passive",
    }


def test_the_eddy_product_is_exactly_its_declared_projection(tmp_path):
    """The local product and what replication publishes are the same set.

    This is the invariant the de-duplication buys: `_project` becomes an
    identity on the eddy product, so what is on disk and what reaches HSDS can
    no longer disagree about which stage owns what.
    """
    from vaft.database.replication import _project
    from vaft.database.sources import STAGE_REPLICATION

    ods = _minimal_eddy_product(tmp_path, 43017)
    projected, present = _project(ods, STAGE_REPLICATION["eddy"].ids)
    assert set(projected.keys()) == set(ods.keys())
    assert present == STAGE_REPLICATION["eddy"].ids


def test_explicit_raw_archive_is_copied_with_machine_readable_provenance(tmp_path):
    source = tmp_path / "source.json.gz"
    output = tmp_path / "raw" / "output" / "vest_daq_raw.json.gz"
    _write_raw_dump(source, 39915, {13: [1.0, 2.0]})

    manifest = archive_raw_source(shot=39915, source=source, output=output)

    assert output.read_bytes() == source.read_bytes()
    assert manifest["source"] == {"kind": "archive", "name": source.name}
    assert manifest["output"]["sha256"]


def test_plain_raw_archive_is_normalized_to_the_gzip_workflow_product(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps({"shot": 39915, "fields": {"13": {"data": [1.0]}}}),
        encoding="utf-8",
    )
    output = tmp_path / "vest_daq_raw.json.gz"

    archive_raw_source(shot=39915, source=source, output=output)

    with gzip.open(output, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["shot"] == 39915
    assert set(payload["fields"]) == {"13"}


def test_live_raw_export_honors_a_plain_json_output(tmp_path, monkeypatch):
    output = tmp_path / "vest_daq_raw.json"

    def fake_dump(shot, path):
        assert shot == 39915
        assert path.endswith(".json.gz")
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            json.dump({"shot": shot, "fields": {"13": {"data": [1.0]}}}, handle)
        return True

    monkeypatch.setattr(raw_db, "dump_all_raw_signals_for_shot", fake_dump)

    manifest = archive_raw_source(shot=39915, output=output)

    assert json.loads(output.read_text(encoding="utf-8"))["shot"] == 39915
    assert manifest["source"] == {"kind": "vest-sql", "name": None}
    assert sorted(path.name for path in tmp_path.iterdir()) == [output.name]


def test_explicit_raw_archive_rejects_a_different_shot(tmp_path):
    source = tmp_path / "source.json.gz"
    _write_raw_dump(source, 39916, {13: [1.0, 2.0]})

    with pytest.raises(ValueError, match="shot mismatch"):
        archive_raw_source(
            shot=39915,
            source=source,
            output=tmp_path / "vest_daq_raw.json.gz",
        )


def test_stage_writer_produces_reloadable_gzip_ods(tmp_path):
    ods, manifest = build_static_ods("vest-pre-43017-pf1906")
    output = tmp_path / "static.json.gz"
    metadata = tmp_path / "manifest.json"
    write_stage_product(ods, manifest, output=output, metadata=metadata)

    reloaded, _ = load_ods(output)
    assert len(reloaded["pf_passive.loop"]) == 950
    recorded = json.loads(metadata.read_text(encoding="utf-8"))
    assert recorded["output"]["name"] == "static.json.gz"
    assert recorded["output"]["sha256"]


def test_stage_writer_is_byte_deterministic(tmp_path):
    ods, manifest = build_static_ods("vest-pre-43017-pf1906")
    outputs = []
    for index in range(2):
        output = tmp_path / str(index) / "static.json.gz"
        write_stage_product(
            ods,
            manifest,
            output=output,
            metadata=tmp_path / str(index) / "manifest.json",
        )
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1]


def _write_gpec_output(
    workdir, module, mode, *, time_label="00319", mlow=-8, mhigh=16, **variables
):
    import numpy as np
    import xarray as xr

    run_dir = workdir / time_label / module / f"nn={mode}"
    run_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{module}_output_n{mode}.nc"
    mpert = mhigh - mlow + 1
    attrs = {"mlow": mlow, "mhigh": mhigh, "mpert": mpert, "mband": 0, "n": mode}
    if module == "dcon":
        ds = xr.Dataset(
            {"W_t_eigenvalue": (("mode", "i"), [[variables["w_t"], 0.0]])},
            coords={"i": [0, 1], "mode": [1]},
            attrs=attrs,
        )
    else:
        m_values = variables.get("m_values", [mlow + 4])
        msing = len(m_values)
        delta_prime = np.zeros((msing, msing, 2), dtype=float)
        delta_prime[0, 0, 0] = variables["delta_prime"]
        ds = xr.Dataset(
            {
                "Delta_prime": (("r", "r_prime", "i"), delta_prime),
                "r": (("r",), m_values),
                "psi_n_rational": (("r",), [0.1 * (i + 1) for i in range(msing)]),
                "q_rational": (("r",), [float(m) / mode for m in m_values]),
            },
            coords={"i": [0, 1]},
            attrs=attrs,
        )
    ds.to_netcdf(run_dir / filename)
    return run_dir


def test_build_mhd_linear_ods_reuses_the_adapters_directory_layout_and_round_trips(tmp_path):
    workdir = tmp_path / "gpec"
    _write_gpec_output(workdir, "dcon", 1, w_t=-0.42)
    _write_gpec_output(workdir, "rdcon", 1, delta_prime=1.23)
    # STRIDE mode 1 deliberately left unrun -- exercises the "missing" cell.

    ods, manifest = build_mhd_linear_ods(
        shot=39915,
        time_values=["00319"],
        workdir=workdir,
        modules=("dcon", "rdcon", "stride"),
        modes=(1,),
    )

    assert ods["mhd_linear.ids_properties.homogeneous_time"] == 1
    assert ods["mhd_linear.time"] == pytest.approx([0.319])
    # The AOS is a dense grid over the *requested* modes, so one entry per
    # n_tor -- not one per (module, n_tor). Both DCON and RDCON contribute to
    # the n=1 cell; which module produced what stays in the manifest.
    modes = ods["mhd_linear"]["time_slice"][0]["toroidal_mode"]
    assert len(modes) == 1
    assert modes[0]["n_tor"] == 1
    assert modes[0]["energy_perturbed"] == pytest.approx(-0.42)  # from DCON
    assert modes[0]["ballooning_type"]["name"] == "Tearing"  # from RDCON

    assert manifest["status"] == "success"
    assert manifest["modules_modes"]["t=00319/dcon/n=1"]["status"] == "success"
    assert manifest["modules_modes"]["t=00319/rdcon/n=1"]["status"] == "success"
    assert manifest["modules_modes"]["t=00319/stride/n=1"]["status"] == "missing"
    assert manifest["input"]  # at least one .nc file hashed

    output = tmp_path / "mhd_linear.json"
    metadata = tmp_path / "mhd_linear_manifest.json"
    write_stage_product(ods, manifest, output=output, metadata=metadata)
    reloaded, _ = load_ods(output)
    assert len(reloaded["mhd_linear"]["time_slice"][0]["toroidal_mode"]) == 1


def test_build_mhd_linear_ods_covers_multiple_refined_time_slices(tmp_path):
    workdir = tmp_path / "gpec"
    _write_gpec_output(workdir, "dcon", 1, time_label="00300", w_t=-0.1)
    _write_gpec_output(workdir, "dcon", 1, time_label="00320", w_t=-0.2)

    ods, manifest = build_mhd_linear_ods(
        shot=39915,
        time_values=["00300", "00320"],
        workdir=workdir,
        modules=("dcon",),
        modes=(1,),
    )

    assert ods["mhd_linear.time"] == pytest.approx([0.300, 0.320])
    assert len(ods["mhd_linear"]["time_slice"]) == 2
    assert ods["mhd_linear"]["time_slice"][0]["toroidal_mode"][0]["energy_perturbed"] == pytest.approx(-0.1)
    assert ods["mhd_linear"]["time_slice"][1]["toroidal_mode"][0]["energy_perturbed"] == pytest.approx(-0.2)
    assert manifest["modules_modes"]["t=00300/dcon/n=1"]["status"] == "success"
    assert manifest["modules_modes"]["t=00320/dcon/n=1"]["status"] == "success"


def test_build_mhd_linear_ods_reads_separate_canonical_module_work_trees(tmp_path):
    dcon_workdir = tmp_path / "gpec" / "dcon" / "39915" / "n=1" / "work"
    rdcon_workdir = tmp_path / "gpec" / "rdcon" / "39915" / "n=1" / "work"
    _write_gpec_output(dcon_workdir, "dcon", 1, w_t=-0.42)
    _write_gpec_output(rdcon_workdir, "rdcon", 1, delta_prime=1.23)

    ods, manifest = build_mhd_linear_ods(
        shot=39915,
        time_values=["00319"],
        module_workdirs={("dcon", 1): dcon_workdir, ("rdcon", 1): rdcon_workdir},
        modules=("dcon", "rdcon"),
        modes=(1,),
    )

    # One dense grid cell for the single requested mode; both solvers write
    # into it, and the manifest keeps their statuses apart per (time, module, n).
    assert len(ods["mhd_linear"]["time_slice"][0]["toroidal_mode"]) == 1
    assert manifest["modules_modes"]["t=00319/dcon/n=1"]["status"] == "success"
    assert manifest["modules_modes"]["t=00319/rdcon/n=1"]["status"] == "success"


def test_build_mhd_linear_ods_does_not_construct_a_gpec_case_inputs(tmp_path, monkeypatch):
    """`build_mhd_linear_ods` used to fabricate a `GPECCaseInputs` with a fake
    `geqdsk=Path("unused")` just to call `module_dir`. It must resolve run
    directories directly from `workdir`/`time_ms` instead."""
    import vaft.code.gpec as gpec_pkg

    workdir = tmp_path / "gpec"
    _write_gpec_output(workdir, "dcon", 1, w_t=-0.42)

    def _fail_if_constructed(*args, **kwargs):
        raise AssertionError("build_mhd_linear_ods must not construct GPECCaseInputs")

    monkeypatch.setattr(gpec_pkg, "GPECCaseInputs", _fail_if_constructed)

    ods, manifest = build_mhd_linear_ods(
        shot=39915,
        time_values=["00319"],
        workdir=workdir,
        modules=("dcon",),
        modes=(1,),
    )

    assert manifest["modules_modes"]["t=00319/dcon/n=1"]["status"] == "success"


def test_pf_current_processing_matches_the_reference_filter(tmp_path):
    shot = 39915
    source = tmp_path / "raw.json.gz"
    samples = np.sin(np.linspace(0.0, 20.0, 1200)) + np.linspace(0.0, 0.2, 1200)
    _write_raw_dump(
        source,
        shot,
        {field: samples.tolist() for field in (5, 59, 62, 65)},
    )

    _time, currents = vfit_pf(shot, raw_source=source)
    centered = samples - np.mean(samples)
    taps = signal.firwin(251, 2500.0, pass_zero="lowpass", fs=25_000.0)
    expected = ndimage.uniform_filter1d(
        signal.filtfilt(taps, 1, centered), size=10
    ) * -5e4
    np.testing.assert_allclose(currents[0], expected)


def test_missing_md_channel_keeps_later_channel_in_its_ordered_slot():
    time = np.arange(1200, dtype=float) * 4e-6
    waveform = np.sin(np.linspace(0.0, 10.0, time.size))
    channels = [
        {"field_code": 1, "kind": "b_field_pol_probe", "calibration": 1.0},
        {"field_code": 2, "kind": "b_field_pol_probe", "calibration": 1.0},
    ]

    _target_time, _flux, probes = vest_equilibrium_magnetics_signals(
        39915,
        channels,
        lambda _shot, field: None if field == 1 else (time, waveform),
        config=VestMagneticsProcessingConfig(),
        allow_missing=True,
    )

    assert len(probes) == 2
    assert probes[0].size == 0
    assert probes[1].size > 0


def test_build_mhd_linear_ods_is_a_dense_time_by_n_tor_grid(tmp_path):
    """The IDS is laid out for a regular (time, n_tor) analysis grid: every
    requested time slice exists, every requested mode holds the same array
    position in each of them, and cells no solver filled are padding that
    states its own `n_tor` and nothing else."""
    workdir = tmp_path / "gpec"
    # DCON for n=1 only, and only at the first and last of three times.
    _write_gpec_output(workdir, "dcon", 1, time_label="00300", w_t=-0.1)
    _write_gpec_output(workdir, "dcon", 1, time_label="00320", w_t=-0.3)

    ods, manifest = build_mhd_linear_ods(
        shot=39915,
        time_values=["00300", "00310", "00320"],
        workdir=workdir,
        modules=("dcon",),
        modes=(1, 2),
    )

    assert len(ods["mhd_linear"]["time_slice"]) == 3
    for time_slice in range(3):
        row = ods["mhd_linear"]["time_slice"][time_slice]["toroidal_mode"]
        assert len(row) == 2
        # Position is layout; `n_tor` is written explicitly everywhere, so a
        # fixed-n_tor time trace is a fixed array position across slices.
        assert [row[position]["n_tor"] for position in range(2)] == [1, 2]

    # Solved cells carry the payload; padded ones carry no fabricated value.
    solved = ods["mhd_linear"]["time_slice"][0]["toroidal_mode"][0]
    assert solved["energy_perturbed"] == pytest.approx(-0.1)
    for time_slice, position in ((1, 0), (0, 1), (1, 1), (2, 1)):
        padded = ods["mhd_linear"]["time_slice"][time_slice]["toroidal_mode"][position]
        assert "energy_perturbed" not in padded

    # The time axis marks the unsolved slice unusable rather than dropping it.
    assert list(ods["mhd_linear.code.output_flag"]) == [0, -1, 0]

    # The manifest stays the authoritative per-(time, module, n) run record,
    # distinguishing states the ODS deliberately does not encode.
    assert manifest["modules_modes"]["t=00310/dcon/n=1"]["status"] == "missing"
    assert manifest["modules_modes"]["t=00300/dcon/n=2"]["status"] == "missing"
    assert manifest["modules_modes"]["t=00300/dcon/n=1"]["status"] == "success"


def test_build_mhd_linear_ods_pads_a_shot_no_solver_produced_anything_for(tmp_path):
    """A shot with no usable result is still structurally dense, but must not
    look like a successful run: the manifest says `empty`, every flag is
    negative, and the validation precondition reports it as an empty product."""
    from vaft.validation.stage_evidence import STAGE_PRECONDITIONS

    workdir = tmp_path / "gpec"
    workdir.mkdir(parents=True)

    ods, manifest = build_mhd_linear_ods(
        shot=39915,
        time_values=["00300", "00310"],
        workdir=workdir,
        modules=("dcon", "rdcon"),
        modes=(1, 2),
    )

    assert manifest["status"] == "empty"
    assert len(ods["mhd_linear"]["time_slice"]) == 2
    for time_slice in range(2):
        row = ods["mhd_linear"]["time_slice"][time_slice]["toroidal_mode"]
        assert [row[position]["n_tor"] for position in range(2)] == [1, 2]
        for position in range(2):
            assert "energy_perturbed" not in row[position]
            assert "ballooning_type" not in row[position]
    assert list(ods["mhd_linear.code.output_flag"]) == [-1, -1]
    # `ntms` has no requested grid to pad against, so it stays absent entirely.
    assert "ntms" not in ods
    assert "padding only" in STAGE_PRECONDITIONS["mhd_linear"](ods)


def test_a_fully_saturated_component_is_unavailable_not_a_stage_failure():
    """Refusing to reconstruct a clipped waveform is correct; losing the shot's
    whole diagnostics product over it is not.

    88 shots in the 39000-45000 range produced nothing at all because one
    diamagnetic-flux signal was saturated end to end.
    """
    import inspect

    from vaft.omas import vest_upstream
    from vaft.process.signal_processing import SignalRepairError

    source = inspect.getsource(vest_upstream.build_diagnostics_ods)
    assert "SignalRepairError" in source
    # It must be handled where components are isolated, beside the other
    # "this component has no usable data" conditions.
    handler = source.split("except (")[1].split(")")[0]
    assert "SignalRepairError" in handler
    assert "RawSignalUnavailableError" in handler


def test_the_diagnostics_product_carries_no_ids_it_does_not_own(tmp_path):
    """The same ownership rule, checked on the stage eddy used to copy.

    `build_diagnostics_ods` copies `pf_active`, `tf` and `magnetics` out of the
    static product -- and those are exactly three of the six IDS it owns, so
    what it stores is already its own subtree. This records that, so the
    question does not have to be re-derived the next time a product's size is
    investigated.

    A subset rather than an equality: a component with no usable raw fields is
    recorded `unavailable` and its IDS is legitimately absent.
    """
    from vaft.database.sources import STAGE_REPLICATION

    shot = 39915
    raw = tmp_path / "raw.json.gz"
    _write_raw_dump(raw, shot, {12: np.linspace(1.0, 2.0, 200).tolist()})
    static_path = tmp_path / "static.json.gz"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(
        static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json"
    )

    ods, _ = build_diagnostics_ods(
        shot=shot, raw_source=raw, static_ods=static_path,
        tstart=0.0, tend=0.005, dt=4e-5,
    )

    top_level = {key.split(".")[0] for key in ods.keys()} - {"dataset_description"}
    assert top_level <= set(STAGE_REPLICATION["diagnostics"].ids), sorted(
        top_level - set(STAGE_REPLICATION["diagnostics"].ids)
    )


def _built_static(tmp_path, shot):
    static_path = tmp_path / "static.json.gz"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json")
    return static_path


def test_a_langmuir_era_gap_leaves_the_rest_of_the_product(tmp_path):
    """42138-42144 and 42641 have no known mid-assembly bias or tip geometry.
    Refusing to guess is right; losing magnetics, PF and every other
    diagnostic of the shot over it is not."""
    shot = 42140
    raw = tmp_path / "raw.json.gz"
    ramp = np.linspace(1.0, 2.0, 200).tolist()
    _write_raw_dump(raw, shot, {12: ramp, 99: ramp, 100: ramp})

    ods, manifest = build_diagnostics_ods(
        shot=shot,
        raw_source=raw,
        static_ods=_built_static(tmp_path, shot),
        tstart=0.0,
        tend=0.005,
        dt=4e-5,
    )

    langmuir = manifest["channel_status"]["langmuir_probes"]
    assert langmuir["status"] == "unavailable"
    assert "unresolved era gap" in langmuir["reason"]
    assert "optional" not in langmuir  # a real gap in the record: the stage is partial
    assert manifest["status"] == "partial"
    assert manifest["channel_status"]["barometry"]["status"] == "success"
    assert "langmuir_probes" not in ods
    assert "barometry" in ods


def test_a_langmuir_configuration_bug_still_fails_the_stage(tmp_path, monkeypatch):
    """Only the documented gap is a component's absence; an overlap or a
    missing key is a broken configuration and must stop the run."""
    from vaft.machine_mapping.langmuir_probes import LangmuirProbeConfigError
    from vaft.omas import vest_upstream

    shot = 42140
    raw = tmp_path / "raw.json.gz"
    _write_raw_dump(raw, shot, {12: np.linspace(1.0, 2.0, 200).tolist()})

    def broken(*args, **kwargs):
        raise LangmuirProbeConfigError("Overlapping langmuir_probes.mid shot_era_overrides apply to shot 42140")

    monkeypatch.setattr(vest_upstream, "langmuir_probes", broken)
    with pytest.raises(LangmuirProbeConfigError, match="Overlapping"):
        build_diagnostics_ods(
            shot=shot,
            raw_source=raw,
            static_ods=_built_static(tmp_path, shot),
            tstart=0.0,
            tend=0.005,
            dt=4e-5,
        )


def test_langmuir_unfiltered_counts_reach_the_manifest(tmp_path, monkeypatch):
    """The counts of samples left unfiltered are visible in the manifest
    without opening the ODS."""
    from vaft.omas import vest_upstream

    shot = 42145
    raw = tmp_path / "raw.json.gz"
    _write_raw_dump(raw, shot, {12: np.linspace(1.0, 2.0, 200).tolist()})
    counts = {"runs_unfiltered": 3, "samples_unfiltered": 40, "target_samples_invalidated": 4}

    def fake_langmuir(component, shot, tstart, tend, dt, *, report=None, **kwargs):
        component["langmuir_probes.embedded.0.identifier"] = "langmuir_probes:mid"
        component["langmuir_probes.embedded.0.time"] = _canonical_diagnostics_time(tstart, tend, dt)
        report["mid"] = {"n_e": dict(counts), "t_e": dict(counts)}

    monkeypatch.setattr(vest_upstream, "langmuir_probes", fake_langmuir)
    _, manifest = build_diagnostics_ods(
        shot=shot,
        raw_source=raw,
        static_ods=_built_static(tmp_path, shot),
        tstart=0.0,
        tend=0.005,
        dt=4e-5,
    )

    langmuir = manifest["channel_status"]["langmuir_probes"]
    assert langmuir["status"] == "success"
    assert manifest["time_grid"]["langmuir_probe_axes"]["langmuir_probes:mid"]["sample_count"] > 0
    assert "#915" in langmuir["anti_alias"]["policy"]
    assert langmuir["anti_alias"]["unfiltered"] == {"mid": {"n_e": counts, "t_e": counts}}
    json.dumps(manifest)  # the manifest is written as JSON


def test_one_unrecorded_pf_channel_keeps_the_other_circuits(tmp_path):
    """PF5's field 5 was not recorded on 48644-48760; PF1/PF2/PF6/PF9/10 were."""
    shot = 48700
    raw = tmp_path / "raw.json.gz"
    samples = (np.sin(np.linspace(0.0, 20.0, 1200)) + np.linspace(0.0, 0.2, 1200)).tolist()
    _write_raw_dump(raw, shot, {field: samples for field in (4, 59, 62, 65)})
    static_path = tmp_path / "static.json.gz"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json")

    ods, diagnostics_manifest = build_diagnostics_ods(
        shot=shot, raw_source=raw, static_ods=static_path, tstart=0.26, tend=0.27, dt=4e-5,
    )

    pf_status = diagnostics_manifest["channel_status"]["pf_active"]
    assert pf_status["status"] == "partial"
    assert pf_status["unacquired_channels"] == ["PF5"]
    assert "pf_active:PF5" in diagnostics_manifest["quality_summary"]["missing"]
    assert np.all(np.isnan(ods["pf_active.coil.4.current.data"]))
    assert np.all(np.isfinite(ods["pf_active.coil.0.current.data"]))


def test_eddy_refuses_a_diagnostics_product_with_an_unrecorded_pf_coil(tmp_path):
    shot = 48700
    static_path = tmp_path / "static.json"
    static, manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, manifest, output=static_path, metadata=tmp_path / "static-manifest.json")
    diagnostics = ODS(consistency_check=False)
    time = np.linspace(0.0, 0.01, 50)
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    diagnostics["pf_active.time"] = time
    for coil_index in range(len(diagnostics["pf_active.coil"])):
        diagnostics[f"pf_active.coil.{coil_index}.current.time"] = time
        diagnostics[f"pf_active.coil.{coil_index}.current.data"] = (
            np.full_like(time, np.nan) if coil_index == 4 else np.zeros_like(time)
        )
    diagnostics["magnetics.ip.0.time"] = time
    diagnostics["magnetics.ip.0.data"] = 1e4 * np.sin(np.linspace(0.0, 1.0, 50))
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)

    with pytest.raises(raw_db.RawSignalUnavailableError, match="PF5 current was not acquired"):
        build_eddy_ods(
            shot=shot, diagnostics_ods=diagnostics_path, static_ods=static_path,
            filament_r=[0.35], filament_z=[0.0], filament_fraction=[1.0], dt_sub=5e-5,
        )


def test_an_eddy_with_no_input_is_a_recorded_result_not_a_failure(tmp_path):
    """The routine stage writes no_output and why; build_eddy_ods still raises."""
    from vaft.database.production_qa import empty_stage_plot_manifest
    from vaft.omas.vest_upstream import EDDY_INPUT_UNAVAILABLE, eddy_no_output_product

    diagnostics, static = tmp_path / "d.json", tmp_path / "s.json"
    diagnostics.write_text("{}")
    static.write_text("{}")
    product, manifest = eddy_no_output_product(
        shot=48700, diagnostics_ods=diagnostics, static_ods=static, reason="PF5 current was not acquired"
    )
    assert manifest["status"] == "no_output" and manifest["stage"] == "eddy"
    assert manifest["eddy_status"].startswith(EDDY_INPUT_UNAVAILABLE)
    assert "PF5" in manifest["eddy_status"]
    assert "pf_passive" not in product

    plots = empty_stage_plot_manifest("eddy", "PF5 current was not acquired")
    assert plots["status"] == "empty" and plots["plots"]
    assert all(row["status"] == "skipped" for row in plots["plots"])


def test_an_eddy_input_absent_from_the_raw_data_is_recognised_only_from_the_diagnostics_record(tmp_path):
    """no_output only when the diagnostics manifest records the raw signal as absent."""
    from vaft.omas.vest_upstream import eddy_inputs_absent_from_data

    time = np.linspace(0.0, 0.01, 5)
    without_ip = ODS(consistency_check=False)
    without_ip["pf_active.time"] = time
    diagnostics = tmp_path / "diagnostics.json"
    save_ods(without_ip, diagnostics)

    def manifest(**status):
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps({"channel_status": status}), encoding="utf-8")
        return path

    raw_absent = {"status": "unavailable",
                  "reason": "Required VEST raw signal is unavailable for shot 46076, field 109 (plasma-current Rogowski coil): the data source returned no waveform."}
    reason = eddy_inputs_absent_from_data(diagnostics, manifest(magnetics=raw_absent))
    assert reason is not None and reason.startswith("magnetics: Required VEST raw signal is unavailable")

    # Unavailable for another reason, or not recorded at all: possibly a fault, so not a result.
    saturated = {"status": "unavailable", "reason": "Every sample is saturated at [-5.0, 5.0]"}
    assert eddy_inputs_absent_from_data(diagnostics, manifest(magnetics=saturated)) is None
    # Same raw-error prefix, but unusable data rather than absent data.
    unusable = {"status": "unavailable",
                "reason": "Required VEST raw signal is unavailable for shot 46076, field 109: time and data lengths differ"}
    assert eddy_inputs_absent_from_data(diagnostics, manifest(magnetics=unusable)) is None
    assert eddy_inputs_absent_from_data(diagnostics, manifest()) is None
    assert eddy_inputs_absent_from_data(diagnostics, tmp_path / "missing.json") is None

    # Two inputs missing, only one recorded as raw-absent: still not a result.
    neither = ODS(consistency_check=False)
    neither["dataset_description.data_entry.pulse"] = 46076
    save_ods(neither, diagnostics)
    assert eddy_inputs_absent_from_data(diagnostics, manifest(magnetics=raw_absent)) is None
    pf_absent = {"status": "unavailable", "reason": "Required VEST raw signal is unavailable for shot 45071, field 2 (PF active coil current): the data source returned no waveform."}
    both = eddy_inputs_absent_from_data(diagnostics, manifest(magnetics=raw_absent, pf_active=pf_absent))
    assert both is not None and "pf_active:" in both and "magnetics:" in both

    # Nothing missing: nothing to explain.
    complete = ODS(consistency_check=False)
    complete["pf_active.time"] = time
    complete["magnetics.ip.0.time"] = time
    complete["magnetics.ip.0.data"] = np.ones_like(time)
    save_ods(complete, diagnostics)
    assert eddy_inputs_absent_from_data(diagnostics, manifest(magnetics=raw_absent)) is None


def test_the_eddy_stage_records_a_raw_absent_input_and_still_fails_without_the_record(tmp_path):
    """Stage level: generate_eddy_ods.py writes no_output only with the diagnostics record."""
    import subprocess
    import sys
    from pathlib import Path

    repository = Path(__file__).resolve().parents[1]
    script = repository / "workflow" / "automatic_pipeline_1_routine_data_processing" / "generate_eddy_ods.py"
    shot = 46076
    static_path = tmp_path / "static.json"
    static, static_manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, static_manifest, output=static_path, metadata=tmp_path / "static-manifest.json")
    diagnostics = ODS(consistency_check=False)
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    diagnostics["pf_active.time"] = np.linspace(0.0, 0.01, 5)
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)
    record = tmp_path / "diagnostics-manifest.json"
    record.write_text(json.dumps({"channel_status": {"magnetics": {
        "status": "unavailable",
        "reason": "Required VEST raw signal is unavailable for shot 46076, field 109 (plasma-current Rogowski coil): the data source returned no waveform."}}}),
        encoding="utf-8")
    shim = ("import runpy, sys; "
            "sys.meta_path[:] = [f for f in sys.meta_path if '__editable__' not in type(f).__module__]; "
            "sys.path.insert(0, sys.argv[1]); script = sys.argv[2]; sys.argv = sys.argv[2:]; "
            "runpy.run_path(script, run_name='__main__')")

    def run(*extra):
        output, metadata = tmp_path / "eddy.json", tmp_path / "eddy-manifest.json"
        for path in (output, metadata):
            path.unlink(missing_ok=True)
        result = subprocess.run(
            [sys.executable, "-c", shim, str(repository), str(script), "--shot", str(shot),
             "--diagnostics-ods", str(diagnostics_path), "--static-ods", str(static_path),
             "--output", str(output), "--metadata", str(metadata), *extra],
            capture_output=True, text=True, cwd=repository,
        )
        return result, metadata

    result, metadata = run("--diagnostics-manifest", str(record))
    assert result.returncode == 0, result.stderr[-2000:]
    written = json.loads(metadata.read_text(encoding="utf-8"))
    assert written["status"] == "no_output" and "Rogowski" in written["eddy_status"]

    result, metadata = run()  # no record: it may be a configuration fault, so it stays a failure
    assert result.returncode != 0 and not metadata.exists()


def test_the_eddy_stage_still_records_an_unacquired_pf_circuit_as_no_output(tmp_path):
    """Through the script: UnacquiredPFCircuitError subclasses RawSignalUnavailableError,
    so its handler must come first."""
    import subprocess
    import sys
    from pathlib import Path

    repository = Path(__file__).resolve().parents[1]
    script = repository / "workflow" / "automatic_pipeline_1_routine_data_processing" / "generate_eddy_ods.py"
    shot = 48700
    static_path = tmp_path / "static.json"
    static, static_manifest = build_static_ods(machine_era_for_shot(shot).name)
    write_stage_product(static, static_manifest, output=static_path, metadata=tmp_path / "static-manifest.json")
    diagnostics = ODS(consistency_check=False)
    time = np.linspace(0.0, 0.01, 50)
    diagnostics["pf_active"] = copy.deepcopy(static["pf_active"])
    diagnostics["pf_active.time"] = time
    for coil_index in range(len(diagnostics["pf_active.coil"])):
        diagnostics[f"pf_active.coil.{coil_index}.current.time"] = time
        diagnostics[f"pf_active.coil.{coil_index}.current.data"] = (
            np.full_like(time, np.nan) if coil_index == 4 else np.zeros_like(time)
        )
    diagnostics["magnetics.ip.0.time"] = time
    diagnostics["magnetics.ip.0.data"] = 1e4 * np.sin(np.linspace(0.0, 1.0, 50))
    diagnostics_path = tmp_path / "diagnostics.json"
    save_ods(diagnostics, diagnostics_path)
    record = tmp_path / "diagnostics-manifest.json"
    record.write_text(json.dumps({"channel_status": {}}), encoding="utf-8")
    shim = ("import runpy, sys; "
            "sys.meta_path[:] = [f for f in sys.meta_path if '__editable__' not in type(f).__module__]; "
            "sys.path.insert(0, sys.argv[1]); script = sys.argv[2]; sys.argv = sys.argv[2:]; "
            "runpy.run_path(script, run_name='__main__')")
    metadata = tmp_path / "eddy-manifest.json"
    result = subprocess.run(
        [sys.executable, "-c", shim, str(repository), str(script), "--shot", str(shot),
         "--diagnostics-ods", str(diagnostics_path), "--diagnostics-manifest", str(record),
         "--static-ods", str(static_path), "--output", str(tmp_path / "eddy.json"), "--metadata", str(metadata)],
        capture_output=True, text=True, cwd=repository,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    written = json.loads(metadata.read_text(encoding="utf-8"))
    assert written["status"] == "no_output" and "PF5" in written["eddy_status"]
