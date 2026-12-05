"""Detector-domain SIF acquisitions and IMAS spectra for VEST IDS and CES."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from vaft.database.filedb import FileDB
from vaft.ods_access import path_count, path_exists, path_value, set_path


Diagnostic = Literal["ids", "ces"]


@dataclass(frozen=True)
class DopplerAcquisition:
    """Native samples in (frame, detector row, dispersion pixel) order.

    The two detector axes are one-based sample indices, independent of fibre
    assignments and physical wavelengths. The optional clock is camera-relative.
    'Electrons' denotes the saved vendor representation, including any camera
    processing. A reader never converts it to a rate.
    """

    samples: NDArray[np.floating]
    signal_unit: str | None
    camera_time_s: NDArray[np.float64] | None
    exposure_s: float | None
    path: Path
    sha256: str
    diagnostic: Diagnostic
    shot: int | None
    sif_header: dict[str, Any]
    additional_sources: tuple[tuple[Path, str], ...] = ()

    @property
    def source_files(self) -> tuple[tuple[Path, str], ...]:
        return ((self.path, self.sha256), *self.additional_sources)

    @property
    def detector_rows(self) -> NDArray[np.int_]:
        return np.arange(1, self.samples.shape[1] + 1)

    @property
    def pixels(self) -> NDArray[np.int_]:
        return np.arange(1, self.samples.shape[2] + 1)


@dataclass(frozen=True)
class DopplerCalibration:
    """Inputs documented for this acquisition and its saved signal unit.

    Dispersion can be shared (pixel,) or distinct for each (row, pixel).
    Bias and effective photoelectrons per sample unit broadcast to (row,
    pixel). Use (row, 1) for a row-dependent value. The effective conversion
    includes documented gain and relative channel response corrections.
    The calibrated time vector is in seconds on the discharge clock.
    """

    signal_unit: str
    wavelength_m: ArrayLike
    discharge_time_s: ArrayLike
    bias: ArrayLike
    photoelectrons_per_sample_unit: ArrayLike
    calibration_reference: str
    timing_reference: str


def _read_sif(
    path: str | Path,
    *,
    diagnostic: Diagnostic,
    shot: int | None = None,
    expected_sha256: str | None = None,
) -> DopplerAcquisition:
    """Decode a SIF while preserving its native unit and camera metadata."""
    path = Path(path)
    digest = sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"SIF SHA-256 mismatch: {path}")

    try:
        from sif_parser import np_open
    except ImportError as exc:
        raise ImportError("Reading SIF requires pip install 'vaft[spectroscopy]'") from exc

    data, info = np_open(path)
    samples = np.asarray(data, dtype=np.float32)
    if samples.ndim != 3 or 0 in samples.shape or not np.isfinite(samples).all():
        raise ValueError(f"Expected a finite (frame, detector row, pixel) SIF array: {path}")
    if info.get("NumberOfSubImages", 1) != 1:
        raise ValueError(f"Multiple detector regions require separate axes: {path}")

    header = {}
    for key in (
        "SifVersion", "SifCalbVersion", "DetectorType", "DetectorDimensions",
        "ExposureTime", "CycleTime", "GainDAC", "FrameAxis", "ImageAxis", "DataType",
        "OriginalFilename", "Calibration_data", "xbin", "ybin",
    ):
        if key in info:
            value = info[key]
            header[key] = value.decode(errors="replace").rstrip("\x00 ") if isinstance(value, bytes) else value
    signal_unit = str(header.get("DataType", "")).strip()
    if not signal_unit:
        raise ValueError(f"SIF is missing its native signal unit: {path}")

    ticks = [info.get(f"timestamp_of_{index}") for index in range(samples.shape[0])]
    header["camera_timestamps_us"] = ticks
    time = None
    if all(isinstance(tick, Integral) and tick >= 0 for tick in ticks) and all(
        later > earlier for earlier, later in zip(ticks, ticks[1:])
    ):
        time = np.asarray(ticks, dtype=float) * 1e-6
    exposure = float(header.get("ExposureTime", np.nan))
    return DopplerAcquisition(
        samples, signal_unit, time, exposure if np.isfinite(exposure) and exposure > 0 else None,
        path, digest, diagnostic, shot, header,
    )


def _read_asc(
    paths: tuple[Path, ...],
    *,
    diagnostic: Diagnostic,
    shot: int | None = None,
    signal_unit: Literal["Counts", "Electrons"] | None = None,
    exposure_s: float | None = None,
) -> DopplerAcquisition:
    """Read one-pixel-axis ASC exports in the caller's explicit frame order.

    These exports carry neither camera timestamps nor a unit or exposure
    declaration. Supply acquisition metadata only when independently known.
    """
    if signal_unit not in (None, "Counts", "Electrons"):
        raise ValueError("ASC signal unit must be Counts, Electrons or unknown")
    if exposure_s is not None and (not np.isfinite(exposure_s) or exposure_s <= 0):
        raise ValueError("An explicit ASC exposure must be finite and positive")

    frames = []
    sources = []
    for path in paths:
        payload = path.read_bytes()
        table = np.loadtxt(BytesIO(payload), ndmin=2)
        if table.shape[0] == 0 or table.shape[1] < 2 or not np.isfinite(table).all():
            raise ValueError(f"Expected a finite pixel and signal table: {path}")
        if not np.array_equal(table[:, 0], np.arange(1, len(table) + 1)):
            raise ValueError(f"Expected one-based pixel numbers in the first column: {path}")
        frame = table[:, 1:].T
        if frames and frame.shape != frames[0].shape:
            raise ValueError(f"ASC detector layout changed across frames: {path}")
        frames.append(frame)
        sources.append((path, sha256(payload).hexdigest()))
    path, digest = sources[0]
    return DopplerAcquisition(
        np.stack(frames), signal_unit, None, exposure_s, path, digest,
        diagnostic, shot, {}, tuple(sources[1:]),
    )


def read_doppler_raw(
    shot: int | None = None,
    *,
    diagnostic: Diagnostic,
    filedb: FileDB | None = None,
    source: str | None = None,
    files: str | Path | Iterable[str | Path] | None = None,
    signal_unit: Literal["Counts", "Electrons"] | None = None,
    exposure_s: float | None = None,
) -> DopplerAcquisition:
    """Read an IDS or CES acquisition from FileDB or explicit files.

    Supply a shot for FileDB lookup. Use source to select an IDS acquisition
    digest or a CES filename within that shot. CES defaults to the shot-named
    SIF. Alternatively, supply files for one SIF or an ordered series of ASC
    frames. A shot is optional for explicit files. Supply signal_unit and
    exposure_s only for ASC when independently established.
    """
    if diagnostic not in ("ids", "ces"):
        raise ValueError("diagnostic must be 'ids' or 'ces'")
    if files is None:
        if shot is None:
            raise ValueError("Supply a shot for FileDB lookup or pass files")
        if signal_unit is not None or exposure_s is not None:
            raise ValueError("Signal unit and exposure overrides apply only to explicit ASC files")
        db = filedb if filedb is not None else FileDB.from_config()
        return _read_filedb(shot, diagnostic, db, source)

    if filedb is not None or source is not None:
        raise ValueError("Use either explicit files or FileDB options")
    paths = (Path(files),) if isinstance(files, (str, Path)) else tuple(Path(path) for path in files)
    suffixes = {path.suffix.lower() for path in paths}
    if suffixes == {".asc"}:
        return _read_asc(
            paths, diagnostic=diagnostic, shot=shot, signal_unit=signal_unit, exposure_s=exposure_s,
        )
    if len(paths) == 1 and suffixes == {".sif"}:
        if signal_unit is not None or exposure_s is not None:
            raise ValueError("SIF signal unit and exposure come from the file header")
        return _read_sif(paths[0], diagnostic=diagnostic, shot=shot)
    raise ValueError("Provide one SIF or an ordered series of ASC files")


def _read_filedb(
    shot: int,
    diagnostic: Diagnostic,
    db: FileDB,
    source: str | None,
) -> DopplerAcquisition:
    if diagnostic == "ids":
        directory = db.legacy("spectroscopy", shot) / "acquisition"
        manifests = sorted(directory.glob("*/provenance.json"))
        if source is not None:
            manifests = [path for path in manifests if path.parent.name == source]
        if not manifests:
            raise FileNotFoundError(f"No IDS SIF acquisition for shot {shot}: {directory}")
        if len(manifests) > 1:
            raise ValueError(f"Multiple IDS acquisitions for shot {shot}; select source by SHA-256")
        manifest = manifests[0]
        provenance = json.loads(manifest.read_text(encoding="utf-8"))
        name = provenance["file"]
        digest = provenance["sha256"]
        if provenance["shot"] != shot or digest != manifest.parent.name:
            raise ValueError(f"IDS acquisition manifest disagrees with its FileDB path: {manifest}")
        if Path(name).name != name or Path(name).suffix.lower() != ".sif":
            raise ValueError(f"Invalid IDS SIF name in {manifest}: {name!r}")
        return _read_sif(manifest.parent / name, diagnostic=diagnostic, shot=shot, expected_sha256=digest)
    name = source if source is not None else f"{shot}.sif"
    if Path(name).name != name or Path(name).suffix.lower() != ".sif":
        raise ValueError("CES source must be a SIF filename in the shot directory")
    return _read_sif(db.legacy("ces", shot) / name, diagnostic=diagnostic, shot=shot)


def map_doppler_spectrum(
    ods: Any,
    acquisition: DopplerAcquisition,
    calibration: DopplerCalibration,
    *,
    channels: tuple[int, ...],
    spectrum_index: int = 0,
) -> None:
    """Write a calibrated photoelectron rate without replacing populated spectra.

    Each detector row maps to the caller's zero-based charge_exchange channel.
    The output uses (wavelength, time) order. No wavelength, compound gain, time
    origin or physical channel is inferred from the detector record.
    """
    if acquisition.shot is None:
        raise ValueError("Establish the acquisition shot before mapping to IMAS")
    frames, rows, pixels = acquisition.samples.shape
    if acquisition.exposure_s is None or not np.isfinite(acquisition.exposure_s) or acquisition.exposure_s <= 0:
        raise ValueError("A positive acquisition exposure is required")
    if calibration.signal_unit != acquisition.signal_unit or acquisition.signal_unit not in ("Counts", "Electrons"):
        raise ValueError("Calibration must match the saved detector signal unit (Counts or Electrons)")
    if not calibration.calibration_reference.strip() or not calibration.timing_reference.strip():
        raise ValueError("Calibration and timing references are required")
    if (
        len(channels) != rows or len(set(channels)) != rows or
        any(isinstance(ch, bool) or not isinstance(ch, Integral) or ch < 0 for ch in channels) or
        isinstance(spectrum_index, bool) or not isinstance(spectrum_index, Integral) or spectrum_index < 0
    ):
        raise ValueError("Provide one distinct nonnegative channel per detector row and a valid spectrum index")

    times = np.asarray(calibration.discharge_time_s, dtype=float)
    if times.shape != (frames,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Provide one finite, increasing discharge time per frame")
    wavelengths = np.asarray(calibration.wavelength_m, dtype=float)
    if wavelengths.shape == (pixels,):
        wavelengths = np.broadcast_to(wavelengths, (rows, pixels))
    if wavelengths.shape != (rows, pixels) or not np.isfinite(wavelengths).all() or np.any(wavelengths <= 0):
        raise ValueError("Supply positive wavelengths in metres for each pixel, shared or per detector row")
    differences = np.diff(wavelengths, axis=1)
    if not np.all(np.all(differences > 0, axis=1) | np.all(differences < 0, axis=1)):
        raise ValueError("Each wavelength axis must be strictly monotonic")

    try:
        bias = np.broadcast_to(np.asarray(calibration.bias, dtype=float), (rows, pixels))
        conversion = np.broadcast_to(
            np.asarray(calibration.photoelectrons_per_sample_unit, dtype=float), (rows, pixels)
        )
    except ValueError as exc:
        raise ValueError("Bias and conversion factor must broadcast to (detector row, pixel)") from exc
    if not np.isfinite(bias).all() or not np.isfinite(conversion).all() or np.any(conversion <= 0):
        raise ValueError("Bias must be finite and the photoelectron conversion factor must be finite and positive")
    rates = (acquisition.samples - bias) * conversion / acquisition.exposure_s
    if not np.isfinite(rates).all():
        raise ValueError("Calibration produced nonfinite rates")

    time_mode = "charge_exchange.ids_properties.homogeneous_time"
    homogeneous = path_value(ods, time_mode)
    if homogeneous == 1 and not np.array_equal(path_value(ods, "charge_exchange.time"), times):
        raise ValueError("Spectrum time must match the existing homogeneous charge_exchange time")
    if homogeneous not in (None, 0, 1):
        raise ValueError("Existing charge_exchange time mode does not support a time-dependent spectrum")
    prefixes = [f"charge_exchange.channel.{ch}.spectrum.{spectrum_index}" for ch in channels]
    for prefix in prefixes:
        if path_exists(ods, prefix):
            raise ValueError(f"Spectrum already populated: {prefix}")

    provenance = "charge_exchange.ids_properties.provenance.node"
    first_source = path_count(ods, provenance)
    sources = [f"{path.resolve().as_uri()}#sha256={digest}" for path, digest in acquisition.source_files]
    sources.extend((calibration.calibration_reference, calibration.timing_reference))
    if homogeneous is None:
        set_path(ods, time_mode, 0)
    for row, prefix in enumerate(prefixes):
        order = np.argsort(wavelengths[row])
        set_path(ods, f"{prefix}.exposure_time", acquisition.exposure_s)
        set_path(ods, f"{prefix}.wavelengths", wavelengths[row, order])
        set_path(ods, f"{prefix}.intensity_spectrum.time", times)
        set_path(ods, f"{prefix}.intensity_spectrum.data", rates[:, row, :].T[order])
        item = f"{provenance}.{first_source + row}"
        set_path(ods, f"{item}.path", f"channel({channels[row] + 1})/spectrum({spectrum_index + 1})")
        set_path(ods, f"{item}.sources", sources)
