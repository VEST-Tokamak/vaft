"""VEST gas-injection pipe exits (LFS, HFS, SMBI) in the static machine ODS.

Positions are VEST operations' (R, clock angle, Z), the clock angle clockwise
from 12 o'clock; IMAS phi is counter-clockwise, so the angle is reflected.
"""

from __future__ import annotations

import math

import pytest
from omas import ODS

from vaft.machine_mapping.gas_injection import gas_injection_pipes, gas_injection_static
from vaft.machine_mapping.registry import port_clock_angle


EXPECTED = {
    # identifier: (r [m], clock angle [deg], imas phi [deg], z [m])
    "LFS": (0.40, 90.0, 270.0, 1.20),
    "HFS": (0.13, 120.0, 240.0, 0.82),
    "SMBI": (0.17, 180.0, 180.0, -0.82),
}


def test_the_three_pipes_are_written_in_a_stable_order():
    ods = ODS(consistency_check=False)
    gas_injection_static(ods)
    assert [ods[f"gas_injection.pipe.{i}.identifier"] for i in range(3)] == ["LFS", "HFS", "SMBI"]
    assert ods["gas_injection.ids_properties.homogeneous_time"] == 2


@pytest.mark.parametrize("identifier", sorted(EXPECTED))
def test_each_exit_is_where_operations_put_it(identifier):
    ods = ODS(consistency_check=False)
    gas_injection_static(ods)
    index = ["LFS", "HFS", "SMBI"].index(identifier)
    r, _clock, phi_deg, z = EXPECTED[identifier]
    node = f"gas_injection.pipe.{index}.exit_position"
    assert ods[f"{node}.r"] == pytest.approx(r)
    assert ods[f"{node}.z"] == pytest.approx(z)
    assert math.degrees(ods[f"{node}.phi"]) % 360.0 == pytest.approx(phi_deg)


def test_a_pipe_with_a_port_sits_at_that_ports_clock():
    for pipe in gas_injection_pipes():
        if pipe["port"] is not None:
            assert port_clock_angle(pipe["port"]) == pytest.approx(pipe["clock_angle_deg"])


def test_sgi_is_named_smbi_and_its_unidentified_port_is_flagged():
    smbi = next(p for p in gas_injection_pipes() if p["identifier"] == "SMBI")
    assert smbi["port"] is None and smbi["geometry_status"] == "provisional"
    assert all("SGI" not in p["identifier"] for p in gas_injection_pipes())
    ods = ODS(consistency_check=False)
    gas_injection_static(ods)
    assert "Provisional position: SMBI" in ods["gas_injection.ids_properties.comment"]


def test_a_clock_angle_that_disagrees_with_its_port_is_refused(tmp_path):
    from vaft.machine_mapping.utils import VestConfigurationError

    info = tmp_path / "vest.yaml"
    info.write_text(
        "0:\n"
        "  gas_injection:\n"
        "    pipes:\n"
        "      lfs: {name: LFS, identifier: LFS, port: 3T6, clock_angle_deg: 120.0,"
        " exit_position: {r: 0.4, z: 1.2}}\n"
    )
    with pytest.raises(VestConfigurationError, match="is not port 3T6"):
        gas_injection_pipes(info_file=str(info))
