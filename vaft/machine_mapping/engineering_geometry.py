"""Source-backed VEST gun-tip and movable-limiter locations."""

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
