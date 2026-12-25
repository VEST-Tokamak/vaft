"""Check the LHFW antenna design geometry recorded in vest.yaml."""

import numpy as np

from vaft.machine_mapping.conventions import port_toroidal_angle
from vaft.machine_mapping.utils import load_yaml, package_data_path


def _antenna():
    return load_yaml(package_data_path("vest.yaml"))[0]["lh_antennas"]["antennas"]["lhfw_500mhz"]


def _port_clock(name):
    ports = load_yaml(package_data_path("vest.yaml"))["port_map"]["ports"]
    return next(p["clock"] for p in ports if p["name"] == name)


def test_reference_phi_is_midway_between_the_feed_ports():
    antenna = _antenna()
    feeds = [np.rad2deg(port_toroidal_angle(_port_clock(antenna["ports"][k])))
             for k in ("input", "transmitted_dummy_load")]
    assert np.allclose(sorted(feeds), [240.0, 270.0])
    assert np.isclose(antenna["reference_point"]["phi_deg"], np.mean(feeds))


def test_reference_point_lies_on_the_plasma_facing_face():
    antenna = _antenna()
    assert antenna["geometry_status"] == "design"
    point, face = antenna["reference_point"], antenna["face"]
    assert point["r"] == face["r"][0]
    assert face["phi_deg"][0] < point["phi_deg"] < face["phi_deg"][1]
    assert np.isclose(point["phi_deg"], np.mean(face["phi_deg"]))
    assert np.isclose(point["z"], np.mean(face["z"]))
    assert np.isclose(np.linalg.norm(antenna["normal"]), 1.0)
    assert antenna["normal"][0] < 0  # faces the plasma, inward along -e_R
    np.testing.assert_array_equal(antenna["normal"], [-1.0, 0.0, 0.0])
