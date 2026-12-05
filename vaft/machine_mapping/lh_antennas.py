"""Write qualified VEST LHFW power samples into the IMAS antenna power nodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re

import numpy as np
from numpy.typing import ArrayLike
from omas import ODS

from vaft.ods_access import path_exists


@dataclass(frozen=True)
class LHFWPowerProvenance:
    """Evidence for a shot's calibrated power at the back of the antenna.

    'source_sha256' identifies the consumed waveform artifact. 'calibration'
    identifies the applied revision, including any transfer from the instrument
    plane to the antenna feed. 'trigger' identifies the evidence for aligning
    both channels to the VEST shot trigger.
    """

    shot: int
    source: str
    source_sha256: str
    forward_channel: str
    reflected_channel: str
    calibration: str
    reference_plane: str
    trigger: str

    def __post_init__(self) -> None:
        if isinstance(self.shot, bool) or not isinstance(self.shot, int) or self.shot <= 0:
            raise ValueError("LHFW provenance requires a positive VEST shot number")
        for field in (
            "source", "forward_channel", "reflected_channel", "calibration", "trigger"
        ):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"LHFW provenance requires {field}")
        if not isinstance(self.source_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.source_sha256
        ):
            raise ValueError("LHFW source_sha256 must be a lowercase SHA-256 digest")
        if self.forward_channel.strip() == self.reflected_channel.strip():
            raise ValueError("LHFW forward and reflected channels must be distinct")
        if self.reference_plane != "antenna_feed":
            raise ValueError("LHFW IDS power requires the reference plane at the antenna feed")


def write_lh_antenna_power(
    ods: ODS,
    *,
    antenna_name: str,
    antenna_identifier: str,
    frequency_hz: float,
    time_s: ArrayLike,
    forward_w: ArrayLike,
    reflected_w: ArrayLike,
    provenance: LHFWPowerProvenance,
) -> None:
    """Write one antenna's verified, trigger-relative power series.

    The caller supplies real waveform samples on a common time grid in seconds
    relative to the VEST shot trigger, with both powers in watts at the antenna
    feed. This writer has no raw-source or calibration inference. It validates
    both inputs and builds a schema-checked IDS before touching the destination.
    An exact repeat is a no-op. A conflicting existing IDS raises ValueError.
    """

    if not isinstance(provenance, LHFWPowerProvenance):
        raise TypeError("provenance must be an LHFWPowerProvenance record")
    if not all(
        isinstance(value, str) and value.strip()
        for value in (antenna_name, antenna_identifier)
    ):
        raise ValueError("LHFW antenna name and identifier are required")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("LHFW frequency must be finite and positive in Hz")

    if np.iscomplexobj(time_s):
        raise ValueError("LHFW requires a real time axis in seconds")
    time = np.asarray(time_s, dtype=float)
    if (
        time.ndim != 1 or time.size < 2 or not np.all(np.isfinite(time))
        or np.any(time[1:] <= time[:-1])
    ):
        raise ValueError("LHFW requires a finite, strictly increasing time axis in seconds")

    payload = {
        "lh_antennas.ids_properties.homogeneous_time": 0,
        "lh_antennas.ids_properties.comment": json.dumps(
            {"lhfw_power": asdict(provenance)}, sort_keys=True
        ),
        "lh_antennas.antenna.0.name": antenna_name,
        "lh_antennas.antenna.0.identifier": antenna_identifier,
        "lh_antennas.antenna.0.frequency": float(frequency_hz),
    }
    for quantity, values in (("power_forward", forward_w), ("power_reflected", reflected_w)):
        if np.iscomplexobj(values):
            raise ValueError(f"LHFW {quantity} requires real power in watts")
        power = np.asarray(values, dtype=float)
        if power.shape != time.shape or not np.all(np.isfinite(power)) or np.any(power < 0):
            raise ValueError(f"LHFW {quantity} requires finite, nonnegative watts on the time axis")
        base = f"lh_antennas.antenna.0.{quantity}"
        payload[f"{base}.time"] = time.copy()
        payload[f"{base}.data"] = power.copy()

    if path_exists(ods, "lh_antennas"):
        if all(
            path_exists(ods, path) and np.array_equal(ods[path], value)
            for path, value in payload.items()
        ):
            return
        raise ValueError("A different or incomplete lh_antennas IDS already exists")

    staged = ODS(imas_version=ods.imas_version, consistency_check=True)
    for path, value in payload.items():
        staged[path] = value
    ods["lh_antennas"] = staged["lh_antennas"]


__all__ = ["LHFWPowerProvenance", "write_lh_antenna_power"]
