"""Source-backed VEST engineering geometry."""

import numpy as np

from .conventions import port_toroidal_angle
from .registry import port_phi
from .utils import _resolve_info_file_path, load_yaml


def resolve_engineering_positions(family: str, shot: int | None, *, info_file: str | None = None) -> tuple[dict, ...]:
    """Return shot observations, or dated installation references when shot is None.

    The named port is the mount. Where the source explicitly places a tip
    away from that clock, its position uses the separate tip clock.
    """
    content = load_yaml(_resolve_info_file_path(info_file))
    defaults = content.get(0) or content.get("0")
    positions = []
    for index, record in enumerate(defaults["diagnostics"][f"{family}_geometry"]["records"]):
        if shot is None:
            if "reference_date" not in record:
                continue
        elif shot not in record.get("shots", ()):
            continue
        for placement in record.get("ports", ({},)):
            port = placement.get("mount")
            phi = port_phi(port, info_file) if port else None
            if "tip_clock" in placement:
                phi = port_toroidal_angle(placement["tip_clock"])
            positions.append({
                **record, "index": index, "mount": port, "phi_rad": phi,
                "tip_clock": placement.get("tip_clock"),
            })
    return tuple(positions)


def resolve_mach_probe_settings(shot: int, *, info_file: str | None = None) -> dict | None:
    """Return a documented 2014 insertion setting without assigning a tip position."""
    content = load_yaml(_resolve_info_file_path(info_file))
    defaults = content.get(0) or content.get("0")
    config = defaults["diagnostics"]["mach_probe_geometry"]
    settings = config["insertion_settings"]
    observation = settings["shots"].get(shot)
    if observation is None:
        return None
    return {
        **observation, "source": settings["source"], "distance_datum": settings["distance_datum"],
        "rotation_frame": settings["rotation_frame"], "daq": config["daq"],
        "instrument": config["instrument"],
    }


def movable_limiter_tile_vertices(position: dict) -> np.ndarray:
    """Return the two graphite envelopes as (tile, vertex, XYZ) in metres.

    Each tile starts with the four plasma-facing corners in perimeter order,
    followed by their four partners on the back face.
    """
    tile = position["tile_geometry"]
    r, z = position["rz_m"]
    phi = position["phi_rad"]
    radial = np.array([np.cos(phi), np.sin(phi), 0.0])
    toroidal = np.array([-np.sin(phi), np.cos(phi), 0.0])
    seam = r * radial + np.array([0.0, 0.0, z])
    height = np.array([0.0, 0.0, tile["tile_height_m"] / 2])
    fold = np.deg2rad((180 - tile["face_included_angle_deg"]) / 2)
    # Radial translation leaves the rear seam shared and gives the specified
    # thickness measured normal to each sloped face.
    thickness = radial * (tile["tile_thickness_m"] / np.cos(fold))
    vertices = []
    for sign in (-1, 1):
        edge = tile["tile_length_toroidal_m"] * (np.sin(fold) * radial + sign * np.cos(fold) * toroidal)
        front = np.array([seam - height, seam + edge - height, seam + edge + height, seam + height])
        vertices.append(np.concatenate((front, front + thickness)))
    return np.array(vertices)


def resolve_see_detector_geometry(*, info_file: str | None = None) -> dict:
    """Return the schematic SEE aperture and axis and nominal CAD feed-through.

    Both locations are references without a shot validity range. The axis
    points from the aperture toward the neutral-beam entry. Coordinates are
    in metres with IMAS phi in radians and a unit Cartesian direction.
    """
    content = load_yaml(_resolve_info_file_path(info_file))
    defaults = content.get(0) or content.get("0")
    config = defaults["diagnostics"]["nbi_see_geometry"]
    aperture = config["aperture"]
    center = np.asarray(aperture["center_px"])
    scale = aperture["radius_reference_m"] / np.linalg.norm(aperture["radius_reference_px"] - center)
    aperture_xy, port_xy = (np.asarray([aperture["aperture_px"], aperture["nbi_opening_midpoint_px"]])
                            - center) * [scale, -scale]
    rotation = port_phi(aperture["nbi_port"], info_file) - np.arctan2(port_xy[1], port_xy[0])
    rotation_matrix = np.array([[np.cos(rotation), -np.sin(rotation)],
                                [np.sin(rotation), np.cos(rotation)]])
    x, y = rotation_matrix @ aperture_xy
    delta = rotation_matrix @ (port_xy - aperture_xy)
    distance = np.linalg.norm(delta)
    feedthrough = config["feedthrough"]
    return {
        **config,
        "aperture": {
            **aperture, "r_m": float(np.hypot(x, y)),
            "phi_rad": float(np.arctan2(y, x) % (2 * np.pi)),
            "direction_xyz": [*map(float, delta / distance), 0.0],
            "schematic_nbi_port_distance_m": float(distance),
        },
        "feedthrough": {**feedthrough, "phi_rad": port_phi(feedthrough["port"], info_file)},
    }
