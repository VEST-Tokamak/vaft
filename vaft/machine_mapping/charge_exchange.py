"""VEST IDS and CES spectrum readers and charge_exchange mappings."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.io

from vaft.ods_access import path_count, path_exists, path_value

from .registry import port_phi
from .utils import resolve_data_root, set_path

if TYPE_CHECKING:
    from vaft.database.filedb import FileDB

try:
    import uncertainties.unumpy as unumpy
except ImportError:
    unumpy = None


ION_METADATA = {
    "C3+": {"a": 12, "z_ion": 3, "z_n": 6},
    "C2+": {"a": 12, "z_ion": 2, "z_n": 6},
    "O2+": {"a": 16, "z_ion": 2, "z_n": 8},
    "O+": {"a": 16, "z_ion": 1, "z_n": 8},
}
MODE_ALIASES = {
    "ces": "ces",
    "charge_exchange": "ces",
    "profile": "ces",  # backward compatibility
    "single": "ces",  # backward compatibility
    "ids": "ids",
    "ion_doppler": "ids",
    "ids_mat": "ids",  # backward compatibility
}


def _uarray_or_values(values: Any, errors: Any) -> Any:
    if unumpy is None:
        return values
    return unumpy.uarray(values, errors)


#: Ion Doppler spectroscopy looks through 10MR, which the port-status document
#: lists as "Interferometry / IDS" -- IDS being this diagnostic, not the IMAS
#: sense of the acronym.  Its toroidal angle follows from the port name through
#: the clock-to-IMAS-phi convention of :mod:`vaft.machine_mapping.conventions`.
ION_DOPPLER_PORT = "10MR"

#: The two bottom ports the port-status document lists CES at.  Nothing in the
#: data files says which one a given channel belongs to.
CES_CANDIDATE_PORTS = ("3B6", "9B6")

#: PROVISIONAL (Open: #746, no installation record): which of the two CES ports the channels view
#: through.
#:
#: Chosen on beam geometry, not on an installation record.  CES views the
#: neutral beam; the beam enters at 2MR (phi = 300 deg) and runs toward
#: 7 o'clock (phi = 150 deg), so its chord passes closest to the machine axis
#: at phi = 225 deg.  ``3B6`` at 270 deg is 45 deg from that chord while
#: ``9B6`` at 90 deg is 135 deg away, on the far side of the machine.
#:
#: This is an argument about where the beam is, not a record of where the
#: instrument is.  If both ports carry channels at once, one constant is wrong
#: for half of them and this needs to become a per-channel assignment.
CES_PORT = "3B6"


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas and xlrd are required for single-mode charge_exchange imports"
        ) from exc
    return pd


def _set_ion_metadata(ods: Any, prefix: str, label: str) -> None:
    meta = ION_METADATA[label]
    set_path(ods, f"{prefix}.label", label)
    set_path(ods, f"{prefix}.a", meta["a"])
    set_path(ods, f"{prefix}.z_ion", meta["z_ion"])
    set_path(ods, f"{prefix}.z_n", meta["z_n"])


def _resolve_mode(options: str) -> str:
    mode = str(options).strip().lower()
    if mode not in MODE_ALIASES:
        valid = ", ".join(sorted(MODE_ALIASES))
        raise ValueError(f"Unsupported charge_exchange option: {options}. Supported: {valid}")
    return MODE_ALIASES[mode]


def read_doppler_single(ods: Any, shotnumber: int, data_root: str | Path | None = None) -> None:
    pd = _require_pandas()
    filename = resolve_data_root(data_root) / "ion_doppler_spectroscophy" / f"{shotnumber}.csv"
    df = pd.read_excel(filename, engine="xlrd")

    set_path(ods, "charge_exchange.channel.0.name", "Ion Doppler Spectroscopy")
    # The fit tables identify C III and O II in the intensity headers.
    # Other headers retain the historical mapping.
    carbon = "C2+" if str(df.columns[2]).startswith("C III ") else "C3+"
    oxygen = "O+" if str(df.columns[8]).startswith("O II ") else "O2+"
    _set_ion_metadata(ods, "charge_exchange.channel.0.ion.0", carbon)
    _set_ion_metadata(ods, "charge_exchange.channel.0.ion.1", oxygen)
    set_path(ods, "charge_exchange.channel.0.position.r.data", 0.39)
    set_path(ods, "charge_exchange.channel.0.position.phi.data", port_phi(ION_DOPPLER_PORT))

    # Keep charge_exchange.time in seconds for process/plot consistency.
    set_path(ods, "charge_exchange.time", np.array(df["Time [ms]"]) / 1e3)
    set_path(
        ods,
        "charge_exchange.channel.0.ion.0.intensity.data",
        _uarray_or_values(df.iloc[:, 2], df.iloc[:, 3]),
    )
    set_path(
        ods,
        "charge_exchange.channel.0.ion.0.velocity_tor.data",
        _uarray_or_values(df.iloc[:, 4] * 1000, df.iloc[:, 5] * 1000),
    )
    set_path(
        ods,
        "charge_exchange.channel.0.ion.0.t_i.data",
        _uarray_or_values(df.iloc[:, 6], df.iloc[:, 7]),
    )
    set_path(
        ods,
        "charge_exchange.channel.0.ion.1.intensity.data",
        _uarray_or_values(df.iloc[:, 8], df.iloc[:, 9]),
    )
    set_path(
        ods,
        "charge_exchange.channel.0.ion.1.velocity_tor.data",
        _uarray_or_values(df.iloc[:, 10] * 1000, df.iloc[:, 11] * 1000),
    )
    set_path(
        ods,
        "charge_exchange.channel.0.ion.1.t_i.data",
        _uarray_or_values(df.iloc[:, 12], df.iloc[:, 13]),
    )


def read_doppler_profile(
    ods: Any,
    shotnumber: int,
    line: str = "C3+",
    data_root: str | Path | None = None,
) -> None:
    if line not in ION_METADATA:
        raise ValueError(f"Unsupported ion line: {line}")

    shot_dir = resolve_data_root(data_root) / "ion_doppler_spectroscophy" / str(shotnumber)
    mat_files = sorted(
        shot_dir.glob(f"{shotnumber}_*.mat"),
        key=lambda path: float(path.stem.split("_")[1]),
    )

    set_path(
        ods,
        "charge_exchange.time",
        np.array([float(path.stem.split("_")[1]) for path in mat_files]) / 1000.0,
    )

    results = []
    for mat_file in mat_files:
        mat = scipy.io.loadmat(str(mat_file))
        results.append(mat["result"])

    try:
        result_stack = np.stack(results, axis=2)
    except ValueError:
        print(f"Error: {shotnumber} has no data")
        return

    channel_count = len(result_stack[:, 0, 0])
    for channel in range(channel_count):
        channel_prefix = f"charge_exchange.channel.{channel}"
        set_path(ods, f"{channel_prefix}.position.r.data", np.array(result_stack[channel, 0, :]))
        set_path(
            ods,
            f"{channel_prefix}.position.phi.data",
            np.full(result_stack.shape[2], port_phi(ION_DOPPLER_PORT), dtype=float),
        )
        set_path(
            ods,
            f"{channel_prefix}.ion.0.intensity.data",
            _uarray_or_values(result_stack[channel, 1, :], result_stack[channel, 2, :]),
        )
        set_path(
            ods,
            f"{channel_prefix}.ion.0.velocity_tor.data",
            _uarray_or_values(result_stack[channel, 3, :] * 1000, result_stack[channel, 4, :] * 1000),
        )
        set_path(
            ods,
            f"{channel_prefix}.ion.0.t_i.data",
            _uarray_or_values(result_stack[channel, 5, :], result_stack[channel, 6, :]),
        )
        _set_ion_metadata(ods, f"{channel_prefix}.ion.0", line)


def read_doppler_ids_mat(
    ods: Any,
    shotnumber: int | None = None,
    mat_file: str | Path | None = None,
    data_root: str | Path | None = None,
    line: str = "C3+",
) -> None:
    if line not in ION_METADATA:
        raise ValueError(f"Unsupported ion line: {line}")

    if mat_file is None:
        if shotnumber is None:
            raise ValueError("shotnumber is required when mat_file is not provided")
        source_path = resolve_data_root(data_root) / f"IDS_{int(shotnumber)}.mat"
    else:
        source_path = Path(mat_file)
        if not source_path.is_absolute():
            # Prefer caller-relative path when it exists, then fall back to data_root.
            source_path = source_path if source_path.exists() else resolve_data_root(data_root) / source_path

    mat = scipy.io.loadmat(str(source_path))

    required_keys = (
        "Rposition",
        "time_IDS",
        "temperature",
        "temperature_err",
        "velocity",
        "velocity_err",
        "emissivity",
        "emissivity_err",
    )
    missing = [key for key in required_keys if key not in mat]
    if missing:
        raise KeyError(f"Missing required IDS keys in {source_path}: {missing}")

    r_position = np.asarray(mat["Rposition"], dtype=float).reshape(-1)
    times_ms = np.asarray(mat["time_IDS"], dtype=float).reshape(-1)
    # Keep charge_exchange.time in seconds for process/plot consistency.
    set_path(ods, "charge_exchange.time", times_ms / 1000.0)

    intensity = np.asarray(mat["emissivity"], dtype=float)
    intensity_err = np.asarray(mat["emissivity_err"], dtype=float)
    temperature = np.asarray(mat["temperature"], dtype=float)
    temperature_err = np.asarray(mat["temperature_err"], dtype=float)
    # IDS velocity is stored in km/s in this source; convert to m/s.
    velocity = np.asarray(mat["velocity"], dtype=float) * 1000.0
    velocity_err = np.asarray(mat["velocity_err"], dtype=float) * 1000.0

    n_channels = r_position.size
    n_times = times_ms.size
    times_s = times_ms / 1000.0
    arrays_to_validate = (
        ("emissivity", intensity),
        ("emissivity_err", intensity_err),
        ("temperature", temperature),
        ("temperature_err", temperature_err),
        ("velocity", velocity),
        ("velocity_err", velocity_err),
    )
    for name, array in arrays_to_validate:
        if array.shape != (n_channels, n_times):
            raise ValueError(
                f"Unexpected shape for {name}: {array.shape}; expected {(n_channels, n_times)}"
            )

    for channel in range(n_channels):
        channel_prefix = f"charge_exchange.channel.{channel}"
        set_path(ods, f"{channel_prefix}.name", "Ion Doppler Spectroscopy")
        set_path(ods, f"{channel_prefix}.position.r.time", np.asarray(times_s, dtype=float))
        set_path(
            ods,
            f"{channel_prefix}.position.r.data",
            np.full(n_times, float(r_position[channel]), dtype=float),
        )
        # IDS_47518.mat does not contain channel z-position; assume mid-plane.
        set_path(ods, f"{channel_prefix}.position.z.time", np.asarray(times_s, dtype=float))
        set_path(ods, f"{channel_prefix}.position.z.data", np.zeros(n_times, dtype=float))
        set_path(ods, f"{channel_prefix}.position.phi.time", np.asarray(times_s, dtype=float))
        set_path(
            ods,
            f"{channel_prefix}.position.phi.data",
            np.full(n_times, port_phi(ION_DOPPLER_PORT), dtype=float),
        )
        _set_ion_metadata(ods, f"{channel_prefix}.ion.0", line)
        set_path(
            ods,
            f"{channel_prefix}.ion.0.velocity_tor.data",
            _uarray_or_values(velocity[channel, :], velocity_err[channel, :]),
        )
        set_path(
            ods,
            f"{channel_prefix}.ion.0.t_i.data",
            _uarray_or_values(temperature[channel, :], temperature_err[channel, :]),
        )


def read_charge_exchange_ces_mat(
    ods: Any,
    shotnumber: int | None = None,
    mat_file: str | Path | None = None,
    data_root: str | Path | None = None,
    line: str = "C3+",
    default_time_s: float = 0.300,
) -> None:
    if line not in ION_METADATA:
        raise ValueError(f"Unsupported ion line: {line}")

    if mat_file is None:
        if shotnumber is None:
            raise ValueError("shotnumber is required when mat_file is not provided")
        source_path = resolve_data_root(data_root) / f"CES_{int(shotnumber)}.mat"
    else:
        source_path = Path(mat_file)
        if not source_path.is_absolute():
            source_path = source_path if source_path.exists() else resolve_data_root(data_root) / source_path

    mat = scipy.io.loadmat(str(source_path))
    required_keys = ("LOS", "LOS_err", "velocity", "velocity_err", "temperature", "temperature_err")
    missing = [key for key in required_keys if key not in mat]
    if missing:
        raise KeyError(f"Missing required CES keys in {source_path}: {missing}")

    los = np.asarray(mat["LOS"], dtype=float).reshape(-1)
    los_err = np.asarray(mat["LOS_err"], dtype=float).reshape(-1)
    temperature = np.asarray(mat["temperature"], dtype=float).reshape(-1)
    temperature_err = np.asarray(mat["temperature_err"], dtype=float).reshape(-1)
    # CES velocity in this source is km/s; convert to m/s.
    velocity = np.asarray(mat["velocity"], dtype=float).reshape(-1) * 1000.0
    velocity_err = np.asarray(mat["velocity_err"], dtype=float).reshape(-1) * 1000.0

    n_channels = los.size
    lengths = (los_err.size, temperature.size, temperature_err.size, velocity.size, velocity_err.size)
    if any(length != n_channels for length in lengths):
        raise ValueError(
            "CES arrays must have matching channel lengths: "
            f"LOS={n_channels}, LOS_err={los_err.size}, "
            f"T={temperature.size}, T_err={temperature_err.size}, "
            f"V={velocity.size}, V_err={velocity_err.size}"
        )

    times_s = np.array([float(default_time_s)], dtype=float)
    set_path(ods, "charge_exchange.time", times_s)

    for channel in range(n_channels):
        channel_prefix = f"charge_exchange.channel.{channel}"
        set_path(ods, f"{channel_prefix}.name", "Charge Exchange Spectroscopy")
        set_path(ods, f"{channel_prefix}.position.r.time", times_s)
        set_path(
            ods,
            f"{channel_prefix}.position.r.data",
            _uarray_or_values(np.array([los[channel]]), np.array([abs(los_err[channel])])),
        )
        set_path(ods, f"{channel_prefix}.position.z.time", times_s)
        set_path(ods, f"{channel_prefix}.position.z.data", np.array([0.0], dtype=float))
        set_path(ods, f"{channel_prefix}.position.phi.time", times_s)
        set_path(
            ods,
            f"{channel_prefix}.position.phi.data",
            np.full(1, port_phi(CES_PORT), dtype=float),
        )
        _set_ion_metadata(ods, f"{channel_prefix}.ion.0", line)
        set_path(
            ods,
            f"{channel_prefix}.ion.0.velocity_tor.data",
            _uarray_or_values(np.array([velocity[channel]]), np.array([abs(velocity_err[channel])])),
        )
        set_path(
            ods,
            f"{channel_prefix}.ion.0.t_i.data",
            _uarray_or_values(np.array([temperature[channel]]), np.array([abs(temperature_err[channel])])),
        )


def vfit_charge_exchange(
    ods: Any,
    shotnumber: int,
    options: str = "ces",
    data_root: str | Path | None = None,
    mat_file: str | Path | None = None,
) -> None:
    mode = _resolve_mode(options)
    set_path(ods, "charge_exchange.ids_properties.homogeneous_time", 1)
    if mode == "ces":
        if mat_file is not None:
            read_charge_exchange_ces_mat(
                ods,
                shotnumber=shotnumber,
                mat_file=mat_file,
                data_root=data_root,
            )
        else:
            read_doppler_profile(ods, shotnumber, data_root=data_root)
    elif mode == "ids":
        read_doppler_ids_mat(
            ods,
            shotnumber=shotnumber,
            mat_file=mat_file,
            data_root=data_root,
        )


def vfit_ion_doppler_spectroscophy(
    ods: Any,
    shotnumber: int,
    options: str = "ces",
    data_root: str | Path | None = None,
    mat_file: str | Path | None = None,
) -> None:
    vfit_charge_exchange(
        ods,
        shotnumber,
        options=options,
        data_root=data_root,
        mat_file=mat_file,
    )


def charge_exchange(
    ods: Any,
    shotnumber: int,
    options: str = "ces",
    data_root: str | Path | None = None,
    mat_file: str | Path | None = None,
) -> None:
    vfit_charge_exchange(
        ods,
        shotnumber,
        options=options,
        data_root=data_root,
        mat_file=mat_file,
    )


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
        if filedb is None:
            from vaft.database.filedb import FileDB

            filedb = FileDB.from_config()
        return _read_filedb(shot, diagnostic, filedb, source)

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


__all__ = [
    "DopplerAcquisition",
    "DopplerCalibration",
    "map_doppler_spectrum",
    "read_doppler_raw",
    "charge_exchange",
    "read_charge_exchange_ces_mat",
    "read_doppler_ids_mat",
    "read_doppler_profile",
    "read_doppler_single",
    "vfit_charge_exchange",
    "vfit_ion_doppler_spectroscophy",
]
