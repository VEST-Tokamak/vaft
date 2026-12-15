"""Write qualified VEST LHFW power samples into the IMAS antenna power nodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import io
import json
from pathlib import Path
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

    _write_payload(ods, payload)


def _write_payload(ods: ODS, payload: dict) -> None:
    if path_exists(ods, "lh_antennas"):
        if all(
            path_exists(ods, path)
            and np.array_equal(ods[path], value, equal_nan=isinstance(value, np.ndarray))
            for path, value in payload.items()
        ):
            return
        raise ValueError("A different or incomplete lh_antennas IDS already exists")

    staged = ODS(imas_version=ods.imas_version, consistency_check=True)
    for path, value in payload.items():
        staged[path] = value
    ods["lh_antennas"] = staged["lh_antennas"]


def _monitor_samples(raw: bytes, source: Path, channel: dict) -> np.ndarray:
    """Read the archived channel without modifying the original export."""
    channel_name = channel["scope_channel"].split()[-1]
    layout = channel.get("scope_csv_layout", "tektronix_header")
    stream = io.StringIO(raw.decode("ascii"))
    rows = csv.reader(stream)
    if layout == "tektronix_five_column":
        first = next(rows, [])
        second = next(rows, [])
        if (
            first[:1] != ["Record Length"] or len(first) != 5
            or second[:1] != ["Sample Interval"] or second[2:3] != ["s"]
            or not re.search(rf"(?i)(?:_|-){re.escape(channel_name)}\.csv$", source.name)
        ):
            raise ValueError(f"LHFW legacy monitor CSV channel or layout mismatch: {source.name}")
        stream.seek(0)
        return np.loadtxt(stream, delimiter=",", usecols=(3, 4), quotechar='"', ndmin=2)
    if layout != "tektronix_header":
        raise ValueError(f"Unknown LHFW monitor scope CSV layout: {layout}")
    units = []
    time_unit = None
    for header in rows:
        if header and header[0] == "TIME":
            break
        if header[:1] == ["Vertical Units"]:
            units = header[1:]
        if header[:1] == ["Horizontal Units"]:
            time_unit = header[1]
    else:
        header = []
    if header.count(channel_name) != 1:
        raise ValueError(f"LHFW monitor CSV channel mismatch: {source.name}")
    column = header.index(channel_name)
    if units[column - 1:column] != ["V"] or time_unit != "s":
        raise ValueError(f"LHFW monitor CSV must use seconds and volts: {source.name}")
    return np.loadtxt(stream, delimiter=",", usecols=(0, column), ndmin=2)


def write_lh_antenna_monitor(ods: ODS, shot: int, root: Path, path: Path) -> dict:
    """Map archived scope time to the IDS with explicit missing feed powers."""
    raw_manifest = path.read_bytes()
    record = json.loads(raw_manifest)
    evidence = record["provenance"]
    if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
        raise ValueError("LHFW monitor input requires schema_version 1")
    if type(evidence.get("shot")) is not int or evidence["shot"] != shot:
        raise ValueError(f"LHFW monitor input does not belong to shot {shot}")
    blockers = evidence["absolute_power_blockers"]
    if (
        evidence.get("power_status") != "unavailable"
        or not isinstance(blockers, list)
        or not blockers
        or not all(isinstance(reason, str) and reason.strip() for reason in blockers)
    ):
        raise ValueError("LHFW monitor input requires reasons for missing absolute power")
    frequency = float(evidence["frequency_hz"])
    offset = float(evidence["timebase"]["offset_s"])
    if (
        not np.isfinite(frequency) or frequency <= 0 or not np.isfinite(offset)
        or evidence["timebase"].get("units") != "s"
    ):
        raise ValueError("LHFW monitor frequency and VEST time offset must be valid")

    identity = (record["antenna_name"], record["antenna_identifier"])
    if not all(isinstance(value, str) and value.strip() for value in identity):
        raise ValueError("LHFW monitor antenna name and identifier are required")
    channels = evidence["channels"]
    fields = ("power_forward", "power_reflected")
    if (
        set(channels) != set(fields)
        or channels[fields[0]]["scope_channel"] == channels[fields[1]]["scope_channel"]
    ):
        raise ValueError("LHFW monitor input requires distinct forward and reflected channels")
    payload = {
        "lh_antennas.ids_properties.homogeneous_time": 0,
        "lh_antennas.ids_properties.comment": json.dumps(evidence, ensure_ascii=True, sort_keys=True),
        "lh_antennas.antenna.0.name": identity[0],
        "lh_antennas.antenna.0.identifier": identity[1],
        "lh_antennas.antenna.0.frequency": frequency,
    }
    grids = []
    for field in fields:
        channel = channels[field]
        if channel.get("validity") != "invalid" or channel.get("scope_units") != "V":
            raise ValueError(f"LHFW {field} requires invalid power with scope voltage in V")
        source = (root / channel["raw_filedb_path"]).resolve()
        if source.parent != path.resolve().parent or source.suffix.lower() != ".csv":
            raise ValueError("LHFW monitor CSV must be beside the input manifest")
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != channel["source_sha256"]:
            raise ValueError(f"LHFW monitor CSV SHA-256 mismatch: {source.name}")
        samples = _monitor_samples(raw, source, channel)
        if (
            samples.ndim != 2 or samples.shape[0] < 2 or samples.shape[1] != 2
            or not np.isfinite(samples).all() or np.any(np.diff(samples[:, 0]) <= 0)
        ):
            raise ValueError(f"LHFW monitor CSV has invalid time or voltages: {source.name}")
        grids.append(samples[:, 0])
        base = f"lh_antennas.antenna.0.{field}"
        payload[f"{base}.time"] = grids[-1] + offset
        payload[f"{base}.data"] = np.full(grids[-1].shape, np.nan)
    if not np.array_equal(*grids):
        raise ValueError("LHFW forward and reflected monitor time grids differ")
    _write_payload(ods, payload)
    return {
        "scope_input": path.relative_to(root).as_posix(),
        "scope_input_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "lhfw_monitor": evidence,
    }


__all__ = ["LHFWPowerProvenance", "write_lh_antenna_monitor", "write_lh_antenna_power"]
