"""VEST hard X-ray mapping for the OMAS ``hard_x_rays`` IDS (prototype).

The June 2020 shot CSVs store time-binned events in arbitrary units. Their
mapping preserves the archived display histogram and labels it as counts
rather than physical radiance. The later digitizer Eflux product is separate.

The later VEST HXR detector (Lim, Jo et al., Fusion Eng. Des. 170 (2021) 112522) is
four BC-408 scintillator films of 10/100/200/300 um on SiPM arrays, read in
current mode on digitizer 17592 channels 61-64 -- the same digitizer, record
and TTL trigger as the 17592 soft X-ray channels 1-40.  The acquisition script
(``sample_v4.py``) did not keep those traces.  It averaged them into 1 ms bins,
L2-normalised each bin, ran a neural-network unfolding model
(``deconvolution1.model``) and wrote the result as
``digitizer_hxr_Eflux_{daq}_{shot}.csv``: one row per bin, one column per
nominal energy.  That file is what survives for almost every shot, so it is
what this mapping reads.

What the file is, and is not:

* **Relative intensity.** The detector has no absolute calibration; values are
  arbitrary units, not photons s^-1 m^-2 sr^-1 as the IDS ``radiance`` unit
  states.  ``ids_properties.comment`` says so.
* **Five of six energies.** The model returns 40/60/80/110/140/210 keV, but
  the writer's ``[0:-1]`` slice dropped the 210 keV column from every file.
* **Nominal energies, not bands.** The labels are the film thicknesses'
  sensitivity peaks, not calibrated bin edges, so ``energies`` carries the
  label and ``lower_bound``/``upper_bound`` are left unset rather than invented.
* **Signed.** The unfolding rescales by the signed channel sum, and on most
  archived shots some bins are negative.  Those bins are marked suspect (-1)
  in ``radiance.validity_timed``, not removed; ``radiance.validity`` is the
  worst bin, as ``vaft.validation.validity.aggregate_validity`` defines it.
  Every value in a bin shares the sign of that sum, so this flags only bins
  whose sum went negative.  A 0 means "sum non-negative", not "inputs
  physical": per-channel polarity is unvalidated (on 40140, 38 of 40 bins have
  a negative channel mean and 15 a negative sum), and an Eflux-only file cannot
  show it.
* **One record per file, usually.** The writer appended, so a re-run adds a
  second 40-row block to the same file; such files are rejected because which
  block belongs to the shot is not recorded.

Machine time is the HXR trigger from the ShotLog-derived trigger settings.
When a shot has no HXR entry the SXR entry is used instead: HXR is read from
the same digitizer record as SXR, so the two share one trigger.  With neither,
the axis stays trigger-relative and a warning is raised.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Mapping
import warnings
from xml.etree import ElementTree as ET

import numpy as np

from .soft_x_rays import _load_trigger_settings, resolve_sxr_trigger_settings
from .utils import path_value, resolve_data_root, set_path

HXR_DAQ_LABEL = "17592"
HXR_FLUX_ENERGIES_KEV: tuple[float, ...] = (40.0, 60.0, 80.0, 110.0, 140.0)
"""Energy labels of the archived Eflux columns, in file order."""
HXR_MODEL_ENERGIES_KEV: tuple[float, ...] = (*HXR_FLUX_ENERGIES_KEV, 210.0)
"""Energy labels the unfolding model returns; the last never reached a file."""
HXR_BIN_WIDTH_S = 1e-3
HXR_BINS_PER_RECORD = 40
HXR_RAW_CHANNELS = 4
HXR_HISTORICAL_COLUMNS = 30
HXR_DISPLAY_BANDS = 100
HXR_DISPLAY_UNITS = "events per 1 ms time bin and 1 A.U. display-energy bin"
HXR_SCINTILLATOR_THICKNESS_M: tuple[float, ...] = (10e-6, 100e-6, 200e-6, 300e-6)
"""BC-408 film thickness of digitizer channels 61-64, in order (paper table)."""
HXR_UNFOLDING_MODEL = {
    "name": "deconvolution1.model",
    "saved_model.pb": "bf92f47fe23e4b29391ed132976b128cd2fc7b66d4d228131b15456eaba11cf5",
    "variables.data-00000-of-00001": "faac44f848ed1250b96dbfebf49582848772001e9b9646514724a75ac1bbad50",
    "variables.index": "ed84a56c167f36a494d570b6e838ea9d8ac52f71dbafa916403076a62fbc8d0f",
}
"""SHA-256 of the one unfolding model found with the archived Eflux files."""

_HISTORICAL_CHANNEL = "Archived HXR events (uncalibrated)"
_EFLUX_IDENTIFIER = f"{HXR_DAQ_LABEL}:hxr:Eflux"
_COMMENT = (
    "VEST hard X-ray unfolded energy flux (sample_v4 Eflux CSV); relative intensity in "
    "arbitrary units, not absolute radiance. Energies are nominal labels; the 210 keV "
    "output was dropped by the legacy writer. validity_timed -1 marks bins whose signed channel "
    "sum was negative; 0 does not certify per-channel polarity, which is unvalidated."
)


@dataclass(frozen=True)
class HXRTimeAlignment:
    """Resolved relation between the trigger-relative HXR axis and the shot clock."""

    offset_seconds: float
    source: str
    detail: str


def resolve_hxr_time_alignment(
    shot: int,
    *,
    trigger_settings_path: str | Path | None = None,
) -> HXRTimeAlignment:
    """Resolve the machine-time offset of an HXR record.

    An ``HXR`` trigger entry is authoritative.  Without one the ``SXR`` entry
    is used, because the HXR channels are part of the same digitizer-17592
    record as the SXR channels.  With neither, time stays trigger-relative.
    """
    path = resolve_sxr_trigger_settings(trigger_settings_path)
    entry: Any = None
    if path is not None:
        settings = _load_trigger_settings(str(path))
        entry = settings.get(int(shot), settings.get(str(int(shot))))
    if isinstance(entry, Mapping):
        for label, source in (("HXR", "hxr_trigger"), ("SXR", "sxr_cotrigger")):
            item = entry.get(label)
            if isinstance(item, Mapping) and item.get("start_time_ms") is not None:
                start_ms = float(item["start_time_ms"])
                return HXRTimeAlignment(start_ms * 1e-3, source, f"{label} start_time_ms={start_ms:g}")
    detail = f"Shot {shot} has no usable HXR or SXR trigger setting; using trigger-relative time."
    warnings.warn(detail, RuntimeWarning, stacklevel=2)
    return HXRTimeAlignment(0.0, "trigger_relative", detail)


def hxr_file_candidates(
    shot: int,
    variant: str = "Eflux",
    data_root: str | Path | None = None,
    daq_label: str = HXR_DAQ_LABEL,
) -> list[Path]:
    """Candidate locations of one archived HXR CSV.

    ``{root}/{shot}/`` is the ``legacy/hard_x_rays/{shot}/`` layout
    ``vaft.database.filedb.FileDB.legacy`` resolves; the flat candidate covers
    a hand-assembled directory.
    """
    root = resolve_data_root(data_root)
    filename = (
        f"{int(shot)}HXR.csv" if variant == "historical"
        else f"digitizer_hxr_{variant}_{daq_label}_{int(shot)}.csv"
    )
    return [root / str(int(shot)) / filename, root / filename, root / "hard_x_rays" / str(int(shot)) / filename]


def hxr_archive_inputs(shot: int, data_root: str | Path | None = None) -> tuple[Path, ...]:
    """Existing files the default archive mapping reads, CSV first.

    Eflux retains precedence if the two processing generations coexist.
    A missing historical sidecar is reported by the mapper as invalid provenance.
    """
    for variant in ("Eflux", "historical"):
        for source in hxr_file_candidates(shot, variant, data_root):
            if source.is_file():
                sidecar = source.with_name("provenance.json")
                return (source, sidecar) if variant == "historical" and sidecar.is_file() else (source,)
    return ()


def _historical_counts(source: Path, contents: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Return energy-by-time counts and per-column totals, zeros and overflow."""
    header = b"," + b",".join(str(i).encode() for i in range(HXR_HISTORICAL_COLUMNS))
    if contents.partition(b"\n")[0].strip() != header:
        raise ValueError(f"{source}: invalid historical HXR header.")
    table = np.loadtxt(BytesIO(contents), delimiter=",", skiprows=1, ndmin=2, comments=None)
    if (table.shape != (50_000, HXR_HISTORICAL_COLUMNS + 1)
            or not np.isfinite(table).all()
            or not np.array_equal(table[:, 0], np.arange(len(table)))):
        raise ValueError(f"{source}: invalid historical HXR table or row indices.")
    counts = np.zeros((HXR_DISPLAY_BANDS, HXR_HISTORICAL_COLUMNS), dtype=int)
    accounting = np.zeros((3, HXR_HISTORICAL_COLUMNS), dtype=int)
    for index, column in enumerate(table[:, 1:].T):
        length = int(column[0])
        if not (0 <= length < len(column) and length == column[0]):
            raise ValueError(f"{source}: invalid event count in column {index}.")
        occupied = column[1:1 + length]
        if np.any(occupied < 0) or column[1 + length:].any():
            raise ValueError(f"{source}: invalid event values or nonzero padding in column {index}.")
        signal = np.round(occupied[occupied > 0], 9)
        overflow = signal >= 100 * HXR_DISPLAY_BANDS
        bins = np.floor(signal[~overflow] / 100).astype(int)
        counts[:, index] = np.bincount(bins, minlength=HXR_DISPLAY_BANDS)
        accounting[:, index] = length, length - len(signal), np.count_nonzero(overflow)
    return counts, accounting


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject a key repeated within one JSON object, even with an equal value."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate provenance key")
    return obj


def _remove_historical_source(props: Any) -> None:
    """Remove only the previous CSV URI, keeping other sources and node indices."""
    source = props.get("source")
    sources = list(path_value(props, "provenance.node.0.sources", []))
    # The mapper records one canonical absolute path; never resolve against the cwd.
    if not source or not sources or not Path(source).is_absolute():
        return
    uri = Path(source).as_uri()
    if uri not in sources:
        return
    sources.remove(uri)
    provenance = props["provenance"]
    nodes = provenance["node"]
    if sources:
        nodes[0]["sources"] = sources
    else:
        del nodes[0]["sources"]
        if len(nodes) == 1 and not nodes[0]:
            del provenance["node"]
            if not provenance:
                del props["provenance"]


def _prepare_hxr_channel(ods: Any, *, historical: bool) -> None:
    """Retire format-specific fields only after validating the new record."""
    channel = path_value(ods, "hard_x_rays.channel.0", {})
    props = path_value(ods, "hard_x_rays.ids_properties", {})
    if historical and channel.get("identifier") == _EFLUX_IDENTIFIER:
        del channel["identifier"]
        radiance = channel.get("radiance", {})
        if "time" in radiance:
            del radiance["time"]
        if "creation_date" in props:
            del props["creation_date"]
    elif channel.get("name") == _HISTORICAL_CHANNEL:
        _remove_historical_source(props)
    else:
        return

    # The two spectra have different coordinates. Keep the channel itself.
    if "energy_band" in channel:
        del channel["energy_band"]


def hard_x_rays_historical(
    ods: Any,
    shot: int,
    *,
    csv_file: str | Path,
    provenance_file: str | Path | None = None,
) -> None:
    """Map the June 2020 counts proxy with the verified archival time edges."""
    from omas import ODS

    source = Path(csv_file).expanduser()
    # Canonical absolute path fixed at ingestion so cleanup is independent of a later cwd.
    canonical = source.resolve()
    sidecar = Path(provenance_file).expanduser() if provenance_file is not None else source.with_name("provenance.json")
    contents = source.read_bytes()
    checksum = sha256(contents).hexdigest()
    try:
        provenance = json.loads(sidecar.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        if provenance["shot"] != int(shot) or provenance["diagnostic"] != "hard_x_rays":
            raise ValueError("shot or diagnostic mismatch")
        record, = (record for record in provenance["files"] if record["file"] == source.name)
        if record["variant"] != "historical_shot_csv" or record["sha256"] != checksum:
            raise ValueError("CSV variant or SHA-256 mismatch")
        timing = record["historical_spectrum_review"]["time_axis"]
        if timing["unit"] != "ms" or timing["status"] != "reconstructed_from_plotted_spectrum":
            raise ValueError("no reconstructed shot-time axis")
        raw_edges = timing["approx_edges_ms"]
        # JSON true/false would otherwise be coerced to 1/0 by numpy.
        if isinstance(raw_edges, bool) or (
            isinstance(raw_edges, list) and any(isinstance(value, bool) for value in raw_edges)
        ):
            raise ValueError("boolean time edge")
        edges = np.asarray(raw_edges, dtype=float)
        if edges.shape != (HXR_HISTORICAL_COLUMNS + 1,) or not np.isfinite(edges).all() or not np.allclose(np.diff(edges), 1):
            raise ValueError("expected 31 finite edges at 1 ms intervals")
    except (OSError, KeyError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{sidecar}: invalid historical HXR provenance: {error}") from error

    counts, accounting = _historical_counts(source, contents)
    time_edges = edges * 1e-3
    time = (time_edges[:-1] + time_edges[1:]) / 2
    props = "hard_x_rays.ids_properties"
    base = "hard_x_rays.channel.0"
    source_uri = canonical.as_uri()
    _prepare_hxr_channel(ods, historical=True)
    set_path(ods, f"{props}.homogeneous_time", 1)
    set_path(ods, f"{props}.name", "VEST historical HXR event counts")
    set_path(ods, f"{props}.comment",
             "Uncalibrated HXR event counts in radiance.data; see code.parameters for actual units and A.U. bin edges. "
             "Validity -2 applies to use as physical radiance. Shot time was reconstructed from the archived spectrum.")
    version = getattr(ods, "imas_version", "3.41.0")
    if version.startswith("4."):
        set_path(ods, f"{props}.provenance.node.0.reference.0.name", source_uri)
    else:
        set_path(ods, f"{props}.source", str(canonical))
        sources_path = f"{props}.provenance.node.0.sources"
        set_path(ods, sources_path, [source_uri, *path_value(ods, sources_path, [])])
    set_path(ods, "hard_x_rays.time", time)
    set_path(ods, f"{base}.name", _HISTORICAL_CHANNEL)
    for index in range(HXR_DISPLAY_BANDS):
        band_path = f"{base}.energy_band.{index}"
        if isinstance(ods, dict):
            set_path(ods, band_path, {})
            continue
        # A bare ODS has omas_data None until consistency checking types it, so
        # a reloaded unchecked ODS would serialize the band as null, not {}.
        empty_band = ODS(imas_version=version)
        empty_band.omas_data = {}
        set_path(ods, band_path, empty_band)
        stored = ods[band_path]  # path_value reads an empty branch as absent
        if isinstance(stored, ODS) and stored.omas_data is None:
            stored.omas_data = {}
    set_path(ods, f"{base}.radiance.data", counts.astype(float))
    set_path(ods, f"{base}.radiance.validity", -2)
    set_path(ods, f"{base}.radiance.validity_timed", np.full(len(time), -2, dtype=int))

    parameters = ET.Element("parameters")
    for key, value in {
        "shot": str(shot),
        "source_csv_sha256": checksum,
        "data_representation": "uncalibrated_event_count_histogram",
        "stored_units": HXR_DISPLAY_UNITS,
        "calibration_status": "uncalibrated; no eV conversion or radiance normalization",
        "axis_order": "display_energy_bin,time_bin",
        "display_energy_bin_edges_au": " ".join(f"{i + 0.5:.1f}" for i in range(HXR_DISPLAY_BANDS + 1)),
        "time_bin_edges_s": " ".join(f"{edge:.12g}" for edge in time_edges),
        "time_reference": "approximate VEST shot time from the historical spectrum plot",
        "archived_entries_per_time_bin": " ".join(map(str, accounting[0])),
        "occupied_zeros_per_time_bin": " ".join(map(str, accounting[1])),
        "positive_events_above_display_per_time_bin": " ".join(map(str, accounting[2])),
    }.items():
        ET.SubElement(parameters, key).text = value
    set_path(ods, "hard_x_rays.code.name", "vaft.machine_mapping.hard_x_rays")
    set_path(ods, "hard_x_rays.code.parameters", ET.tostring(parameters, encoding="unicode"))


def _resolve_hxr_file(shot: int, variant: str, data_root: str | Path | None, explicit: str | Path | None) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"HXR CSV file not found: {path}")
        return path
    candidates = hxr_file_candidates(shot, variant, data_root)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Cannot find an HXR {variant} CSV for shot {shot}. Searched: {searched}")


def load_hxr_flux_csv(path: str | Path) -> np.ndarray:
    """Read one Eflux CSV as a ``(bins, energies)`` array.

    Rejects anything but one 40 x 5 record: an appended file holds several
    records and nothing says which belongs to the shot.
    """
    data = np.loadtxt(Path(path), delimiter=",", ndmin=2)
    expected = (HXR_BINS_PER_RECORD, len(HXR_FLUX_ENERGIES_KEV))
    if data.shape != expected:
        records = data.shape[0] / HXR_BINS_PER_RECORD
        raise ValueError(
            f"{path}: HXR Eflux shape {data.shape}, expected {expected}. "
            + (
                f"It holds {records:g} appended records; the legacy writer opened the file in "
                "append mode, so which record belongs to the shot is unknown."
                if data.shape[1] == expected[1] and data.shape[0] % HXR_BINS_PER_RECORD == 0
                else "It is not a legacy Eflux record."
            )
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{path}: HXR Eflux contains non-finite values.")
    return data


def load_hxr_raw_csv(path: str | Path, *, sample_rate: float = 125e6 / 128.0) -> dict[str, np.ndarray]:
    """Read a legacy HXR raw CSV (one row per scintillator channel).

    Only shots 40140 (four channels, decimated) and 40142 (one channel, full
    rate -- pass ``sample_rate=125e6``) kept raw traces.  Values are the
    acquisition script's baseline-subtracted, polarity-flipped relative volts.
    Returns ``time`` (s, trigger-relative) and ``data`` shaped
    ``(samples, channels)``.
    """
    rows = np.loadtxt(Path(path), delimiter=",", ndmin=2)
    if rows.shape[0] > HXR_RAW_CHANNELS:
        raise ValueError(f"{path}: {rows.shape[0]} rows; an HXR raw CSV has at most {HXR_RAW_CHANNELS}.")
    data = rows.T
    return {"time": np.arange(data.shape[0]) / float(sample_rate), "data": data}


def hard_x_rays(
    ods: Any,
    shot: int,
    *,
    data_root: str | Path | None = None,
    flux_file: str | Path | None = None,
    historical_file: str | Path | None = None,
    provenance_file: str | Path | None = None,
    time_offset: float | None = None,
    time_reference: str = "auto",
    trigger_settings_path: str | Path | None = None,
) -> None:
    """Map archived VEST HXR Eflux or verified historical counts into ``hard_x_rays``.

    Fills a single channel whose ``radiance.data`` is ``(energy, time)``, the
    IDS coordinate order.  ``time_offset`` (s) overrides the trigger settings;
    ``time_reference="archive"`` keeps the axis trigger-relative.

    ``data_root`` is the ``legacy/hard_x_rays`` directory of a FileDB (or its
    parent ``legacy``); the packaged default holds no HXR data.

    When no Eflux is available, the default maps a historical CSV with its
    provenance sidecar. Pass ``historical_file`` to select that format explicitly.
    Its time axis comes from the sidecar without applying digitizer offsets.
    """
    if time_reference not in {"auto", "archive"}:
        raise ValueError("time_reference must be 'auto' or 'archive'.")
    if flux_file is not None and historical_file is not None:
        raise ValueError("Choose either flux_file or historical_file.")
    if historical_file is None and flux_file is None:
        inputs = hxr_archive_inputs(shot, data_root)
        if inputs and inputs[0].name == f"{int(shot)}HXR.csv":
            historical_file = inputs[0]
        elif inputs:
            flux_file = inputs[0]
    if historical_file is not None:
        if time_offset is not None or time_reference != "auto" or trigger_settings_path is not None:
            raise ValueError("Historical HXR time is defined by the provenance sidecar.")
        hard_x_rays_historical(ods, shot, csv_file=historical_file, provenance_file=provenance_file)
        return
    if provenance_file is not None:
        raise ValueError("provenance_file applies to historical HXR CSVs.")
    source = _resolve_hxr_file(int(shot), "Eflux", data_root, flux_file)
    flux = load_hxr_flux_csv(source)

    if time_offset is not None:
        alignment = HXRTimeAlignment(float(time_offset), "explicit", "Caller-provided time_offset.")
    elif time_reference == "auto":
        alignment = resolve_hxr_time_alignment(shot, trigger_settings_path=trigger_settings_path)
    else:
        alignment = HXRTimeAlignment(0.0, "trigger_relative", "Archive trigger-relative time requested.")
    # Row i averages [i, i+1) ms after the trigger; the IDS time is its centre.
    time = alignment.offset_seconds + (np.arange(flux.shape[0]) + 0.5) * HXR_BIN_WIDTH_S
    # Data Dictionary codes, as vaft.validation.validity names them:
    # 0 valid, -1 suspect. A negative unfolded flux is a processing artefact;
    # 0 only says the bin's signed channel sum was non-negative.
    validity = np.where(np.any(flux < 0.0, axis=1), -1, 0).astype(int)

    _prepare_hxr_channel(ods, historical=False)
    set_path(ods, "hard_x_rays.ids_properties.homogeneous_time", 1)
    set_path(ods, "hard_x_rays.ids_properties.name", "VEST hard X-ray spectrum")
    set_path(ods, "hard_x_rays.ids_properties.comment", f"{_COMMENT} time_alignment={alignment.source} ({alignment.detail}).")
    set_path(ods, "hard_x_rays.ids_properties.source", str(source))
    set_path(ods, "hard_x_rays.ids_properties.creation_date", datetime.now(timezone.utc).isoformat())
    set_path(ods, "hard_x_rays.time", time)

    prefix = "hard_x_rays.channel.0"
    set_path(ods, f"{prefix}.name", "HXR unfolded spectrum")
    set_path(ods, f"{prefix}.identifier", _EFLUX_IDENTIFIER)
    for index, energy_kev in enumerate(HXR_FLUX_ENERGIES_KEV):
        set_path(ods, f"{prefix}.energy_band.{index}.energies", np.array([energy_kev * 1e3]))
    set_path(ods, f"{prefix}.radiance.data", flux.T)
    set_path(ods, f"{prefix}.radiance.time", time)
    set_path(ods, f"{prefix}.radiance.validity_timed", validity)
    set_path(ods, f"{prefix}.radiance.validity", int(validity.min()))

    set_path(ods, "hard_x_rays.code.name", "vaft.machine_mapping.hard_x_rays")
    set_path(
        ods,
        "hard_x_rays.code.parameters",
        json.dumps(
            {
                "product": "sample_v4 Eflux",
                "energy_labels_keV": list(HXR_FLUX_ENERGIES_KEV),
                "dropped_energy_keV": [210.0],
                "bin_width_s": HXR_BIN_WIDTH_S,
                "bin_width_note": "nominal; sample_v4 bins 125000 full-rate samples (1 ms), 40140 reproduces "
                "with 976 decimated samples (0.999424 ms)",
                "validity_meaning": "-1 = signed channel sum negative; 0 does not certify channel polarity",
                "time_convention": "bin centre after trigger",
                "time_alignment": alignment.source,
                "unfolding_model": HXR_UNFOLDING_MODEL,
                "units": "relative intensity [a.u.]",
            },
            sort_keys=True,
        ),
    )


def hard_x_rays_from_flux_csv(
    shot: int,
    *,
    consistency_check: bool = True,
    data_root: str | Path | None = None,
    flux_file: str | Path | None = None,
    **kwargs: Any,
):
    """Create a shot-level ODS holding one HXR Eflux record."""
    from omas import ODS

    ods = ODS(consistency_check=consistency_check)
    source = _resolve_hxr_file(int(shot), "Eflux", data_root, flux_file)
    hard_x_rays(ods, shot, flux_file=source, **kwargs)
    return ods


__all__ = [
    "HXR_BIN_WIDTH_S",
    "HXR_DAQ_LABEL",
    "HXR_FLUX_ENERGIES_KEV",
    "HXR_MODEL_ENERGIES_KEV",
    "HXR_SCINTILLATOR_THICKNESS_M",
    "HXR_UNFOLDING_MODEL",
    "HXRTimeAlignment",
    "hard_x_rays",
    "hard_x_rays_from_flux_csv",
    "hard_x_rays_historical",
    "hxr_archive_inputs",
    "hxr_file_candidates",
    "load_hxr_flux_csv",
    "load_hxr_raw_csv",
    "resolve_hxr_time_alignment",
]
