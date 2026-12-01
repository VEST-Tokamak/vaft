"""Canonical pf_active builders integrated under machine_mapping."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import scipy.io

from vaft.database import raw as raw_db
from vaft.process.signal_processing import pf_current_filter, repair_clipped_interval

from .machine_history import first_shot_of, machine_era_for_shot
from .utils import VestConfigurationError, resolve_vest_diagnostic, set_path

PF_COIL_COUNT = 10
COPPER_RESISTIVITY = 1.68e-8
PF_WIDTH_BY_COIL = [0.0172, 0.04, 0.028, 0.028, 0.042, 0.042, 0.042, 0.042, 0.042, 0.042]
PF_RADIUS_BY_COIL = [0.053, 0.104, 0.29, 0.57, 0.71, 0.71, 0.71, 0.71, 0.93, 0.93]
PF_HEIGHT_BY_COIL_1906 = [2.4, 0.76, 0.029, 0.029, 0.029, 0.029, 0.0648, 0.0648, 0.0648, 0.0648]
PF_HEIGHT_BY_COIL_2507 = [2.4, 0.76, 0.029, 0.029, 0.029, 0.0616, 0.0324, 0.0648, 0.0648, 0.0648]
# The first shot on the rebuilt PF6/PF7 (VFIT DiscretizedCoilGeometry
# ver_2507) is vest.yaml's ``machine_history.machine_eras``;
# ``PF_GEOMETRY_2507_FIRST_SHOT`` is derived from it on access.


def __getattr__(name: str):
    if name == "PF_GEOMETRY_2507_FIRST_SHOT":
        return first_shot_of("pf_geometry", "2507")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _candidate_geometry_roots() -> list[Path]:
    return [
        Path(__file__).resolve().parents[1] / "data" / "geometry",
        Path(__file__).resolve().parents[3] / "vest_database" / "OMAS" / "Geometry",
    ]


def resolve_geometry_asset(filename: str, geometry_root: str | Path | None = None) -> Path:
    candidates = [Path(geometry_root)] if geometry_root is not None else _candidate_geometry_roots()
    for root in candidates:
        candidate = root / filename
        if candidate.exists():
            return candidate
    searched = ", ".join(str(root / filename) for root in candidates)
    raise FileNotFoundError(f"Cannot resolve geometry asset {filename!r}; searched {searched}")


def _safe_vest_load(
    shot: int,
    field: int,
    raw_source: raw_db.RawSource | None = None,
):
    return raw_db.vest_load(
        shot,
        field,
        sample_opt=False if raw_source is None else raw_source,
    )


def _build_time_axis(source_time: np.ndarray, tstart: float, tend: float, dt: float) -> np.ndarray:
    if dt > 0:
        start = max(tstart, float(source_time[0])) if source_time.size > 0 else tstart
        end = min(tend, float(source_time[-1])) if source_time.size > 0 else tend
        if end <= start:
            return np.array([start], dtype=float)
        return np.arange(start, end, dt)
    if source_time.size > 0:
        return source_time
    return np.array([tstart], dtype=float)


def pf_geometry_version_for_shot(shot: int | None) -> str:
    """Return the PF geometry version used for *shot*.

    Keeping this boundary in one public helper ensures that static PF geometry
    and geometry-dependent coupling matrices always select the same version.
    The boundary is the shot's machine era (vest.yaml
    ``machine_history.machine_eras``).
    ``None`` retains the historical geometry for backward compatibility.
    """
    if shot is None:
        return "1906"
    return machine_era_for_shot(int(shot)).pf_geometry


def _geometry_profile_for_shot(shot: int | None) -> tuple[str, list[float]]:
    if pf_geometry_version_for_shot(shot) == "2507":
        return "VEST_DiscretizedCoilGeometry_Full_ver_2507.mat", PF_HEIGHT_BY_COIL_2507
    return "VEST_DiscretizedCoilGeometry_Full_ver_1906.mat", PF_HEIGHT_BY_COIL_1906


def _baseline_mean(values: np.ndarray, count: int) -> float:
    if values.size == 0:
        return 0.0
    return float(np.mean(values[: min(count, values.size)]))


def _baseline_level(time: np.ndarray, values: np.ndarray, processing: dict, *, coil_index: int) -> float:
    """The raw offset removed from one PF channel.

    ``baseline_window: [start, end]`` (seconds, half-open) averages the samples
    just before the PF pulses; without it the legacy ``baseline_samples``
    leading samples are averaged. The window exists because some Rogowski
    integrators drift slowly before the pulse, so a 0-0.2 s mean is not the
    level the pulse starts from. A window that holds no sample raises rather
    than falling back, so a shifted time base cannot silently change the
    baseline.
    """
    window = processing.get("baseline_window")
    if window is None:
        return _baseline_mean(values, int(processing["baseline_samples"]))
    start, end = float(window[0]), float(window[1])
    selected = (time >= start) & (time < end)
    if not np.any(selected):
        raise VestConfigurationError(
            f"pf_active baseline_window [{start}, {end}) s holds no sample of PF coil index {coil_index} "
            f"(record {float(time[0]) if time.size else float('nan')}..{float(time[-1]) if time.size else float('nan')} s)"
        )
    return float(np.mean(values[selected]))


def _drift_baseline(time: np.ndarray, values: np.ndarray, spec: dict, *, coil_index: int) -> np.ndarray:
    """A slow integrator drift under one PF channel, as a curve on *time*.

    The drift is read where the coil carries no current -- before
    ``pre_end`` and from ``post_start`` on -- as ``bin`` -wide medians, and
    joined across the pulse by a monotone cubic (PCHIP), which cannot
    overshoot between the two sides. Subtracting it also removes any real
    current still flowing after ``post_start``; the eras that use it are the
    ones whose records show the drift (vest.yaml ``drift_baseline``).
    """
    from scipy.interpolate import PchipInterpolator

    pre_end, post_start = float(spec["pre_end"]), float(spec["post_start"])
    width = float(spec.get("bin", 0.005))
    if not post_start > pre_end:
        raise VestConfigurationError(f"pf_active drift_baseline post_start {post_start} must follow pre_end {pre_end}")
    centres: list[float] = []
    levels: list[float] = []
    sides = {"pre": 0, "post": 0}
    for start in np.arange(float(time[0]), float(time[-1]), width):
        end = start + width
        if end <= pre_end:
            side = "pre"
        elif start >= post_start:
            side = "post"
        else:
            continue
        selected = (time >= start) & (time < end)
        if np.count_nonzero(selected) < 3:
            continue
        centres.append(0.5 * (start + end))
        levels.append(float(np.median(values[selected])))
        sides[side] += 1
    if sides["pre"] < 2 or sides["post"] < 2:
        raise VestConfigurationError(
            f"pf_active drift_baseline for PF coil index {coil_index}: {sides['pre']} bins before {pre_end} s and "
            f"{sides['post']} after {post_start} s in a record spanning "
            f"{float(time[0])}..{float(time[-1])} s (needs >= 2 on each side)"
        )
    # anti-alias: not a downsample -- a smooth baseline model built from 5 ms medians,
    # evaluated back onto the channel's own sample times (an upsample).
    return PchipInterpolator(centres, levels, extrapolate=True)(time)


def _coerce_signal_to_reference(
    reference_time: np.ndarray,
    signal_time: np.ndarray,
    signal_values: np.ndarray,
) -> np.ndarray:
    if signal_time.size == reference_time.size and np.allclose(signal_time, reference_time):
        return signal_values
    # anti-alias: alignment of one PF channel onto a sibling channel's grid at
    # the same rate; the guard above makes the matching case a no-op.
    return np.interp(reference_time, signal_time, signal_values)


def _coil_gain_by_index(shot: int) -> dict[int, float]:
    gains = resolve_vest_diagnostic(shot, "pf_active")["processing"]["coil_gains"]
    return {int(coil_index): float(gain) for coil_index, gain in gains.items()}


def coil_field_code_by_index(shot: int) -> dict[int, int]:
    """Which acquisition channel each PF circuit's current comes from.

    Configuration, not a checked-in asset: this used to be `Coil_info.mat`,
    whose five entries made "which coils can be read" a property of a binary
    file, so a discharge that energised PF2 was zero-filled with nothing able
    to say otherwise.
    """
    codes = resolve_vest_diagnostic(shot, "pf_active")["processing"].get("coil_field_codes") or {}
    by_index = {int(coil_index): int(code) for coil_index, code in codes.items()}
    # A raw field is one signal. On the shots where the diamagnetic TF
    # Rogowski was recorded on field 4 (vest.yaml ``diamagnetic_flux.revisions``),
    # PF2's channel carried the Rogowski, not a coil current, so no circuit
    # reads the diamagnetic field.
    diamagnetic = resolve_vest_diagnostic(shot, "diamagnetic_flux").get("source") or {}
    if diamagnetic.get("field") is not None:
        by_index = {
            index: code for index, code in by_index.items() if code != int(diamagnetic["field"])
        }
    return by_index


def _optional_coils(shot: int) -> frozenset[int]:
    """Circuits whose acquisition channel may legitimately carry no waveform.

    For these an empty channel is a statement about the discharge -- the coil
    was not energised -- rather than a data defect. For every other declared
    circuit a missing waveform is an error, which keeps the guarantee that an
    acquired coil is never zero-filled.
    """
    processing = resolve_vest_diagnostic(shot, "pf_active")["processing"]
    return frozenset(int(index) for index in (processing.get("optional_coils") or ()))


def _pf_filter(values: np.ndarray, processing: dict) -> np.ndarray:
    """:func:`~vaft.process.signal_processing.pf_current_filter` with this
    shot's vest.yaml ``filter`` values."""
    filter_config = processing["filter"]
    return pf_current_filter(
        values,
        sample_rate=float(filter_config["sample_rate"]),
        cutoff_hz=float(filter_config["cutoff_frequency"]),
        numtaps=int(filter_config["taps"]),
        smoothing_window=int(filter_config["smoothing_window"]),
    )


def vfit_pf(
    shot: int,
    geometry_root: str | Path | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Every PF circuit's current; raises if a required circuit was not acquired.

    The strict reader, for every caller that computes with the currents: a
    required circuit is never zero-filled. The diagnostics stage, which
    only publishes them, uses :func:`vfit_pf_acquired` instead.
    """
    reference_time, pf_data, _ = _read_pf_circuits(shot, raw_source=raw_source, strict=True)
    return reference_time, pf_data


def vfit_pf_acquired(
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict[int, raw_db.RawSignalUnavailableError]]:
    """PF circuit currents, keeping the circuits that were acquired.

    Returns ``(time, currents, unacquired)``. A *required* circuit whose
    channel holds no waveform is returned as an all-NaN series -- never zeros,
    which would claim the coil carried no current -- and listed in
    ``unacquired`` (coil index -> the error :func:`vfit_pf` raises). One
    unrecorded channel used to drop every other circuit with it: PF5 (field 5)
    on 48644-48760 and PF6 (field 62) on 48534-48537 lost PF1, PF2, PF9/10 too.

    Raises if no declared circuit was acquired at all: there is no time base.
    """
    return _read_pf_circuits(shot, raw_source=raw_source, strict=False)


def _read_pf_circuits(
    shot: int,
    *,
    raw_source: raw_db.RawSource | None,
    strict: bool,
) -> tuple[np.ndarray, list[np.ndarray], dict[int, raw_db.RawSignalUnavailableError]]:
    processing = resolve_vest_diagnostic(shot, "pf_active")["processing"]
    coil_codes = coil_field_code_by_index(shot)
    coil_gains = _coil_gain_by_index(shot)

    if not coil_codes:
        raise ValueError(
            f"shot {shot}: vest.yaml declares no pf_active.processing.coil_field_codes, "
            "so no PF circuit has a channel to read"
        )

    # Read each declared channel once. A channel belonging to a circuit listed
    # in `optional_coils` may legitimately be empty -- that says the discharge
    # did not energise the coil. Every other declared channel is required, and
    # a missing waveform there still raises: a zero-filled acquired coil would
    # pass for a real zero current, and adding a sometimes-used circuit must not weaken the
    # guarantee for the ones that are always driven.
    optional_codes = {
        coil_codes[index] for index in _optional_coils(shot) if index in coil_codes
    }
    required_signals: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    unacquired: set[int] = set()
    # Required channels that came back empty: kept, as NaN, never as zero.
    missing_required: dict[int, raw_db.RawSignalUnavailableError] = {}
    for field_code in sorted(set(coil_codes.values())):
        try:
            required_signals[field_code] = raw_db.require_signal(
                _safe_vest_load(shot, field_code, raw_source),
                shot=shot,
                field=field_code,
                signal_name="PF active coil current",
            )
        except raw_db.RawSignalUnavailableError as error:
            if field_code not in optional_codes:
                if strict:
                    # The strict contract: the first (lowest-field) empty
                    # required channel raises before anything else is read.
                    raise
                missing_required[field_code] = error
                continue
            unacquired.add(field_code)
    if not required_signals and missing_required:
        # Nothing to take a time base from: the strict error stands.
        raise next(iter(missing_required.values()))
    # The time base is the first *coil's* channel, not the lowest field code:
    # PF2's code (4) sorts below PF1's (59), and the reference must not move
    # depending on which circuits a discharge happened to energise.
    reference_code = next(
        coil_codes[index]
        for index in sorted(coil_codes)
        if coil_codes[index] in required_signals
    )
    reference_time = required_signals[reference_code][0]

    saturation_repair = {
        int(coil_index): repair
        for coil_index, repair in (processing.get("saturation_repair") or {}).items()
    }

    pf_data: list[np.ndarray] = []
    missing_coils: dict[int, raw_db.RawSignalUnavailableError] = {}
    for coil_index in range(PF_COIL_COUNT):
        field_code = coil_codes.get(coil_index)
        if field_code in missing_required:
            # Acquired-but-unrecorded: the coil may well have been driven.
            pf_data.append(np.full(reference_time.size, np.nan))
            missing_coils[coil_index] = missing_required[field_code]
            continue
        if field_code is None or field_code in unacquired:
            # No channel at all, or a channel this discharge left empty.
            # Unlike a missing *acquired* signal, this zero is meaningful: it
            # says the circuit carried no current, which is what the EFIT
            # coilset reads to weight the coil out of the fit.
            pf_data.append(np.zeros(reference_time.size, dtype=float))
            continue
        waveform_time, raw_values = required_signals[field_code]
        drift = processing.get("drift_baseline")
        if drift is not None and coil_index in {int(c) for c in drift.get("coils", ())}:
            current = raw_values - _drift_baseline(
                np.asarray(waveform_time, dtype=float), raw_values, drift, coil_index=coil_index
            )
        else:
            current = raw_values - _baseline_level(waveform_time, raw_values, processing, coil_index=coil_index)
        current = _pf_filter(current, processing) * coil_gains.get(coil_index, 0.0)
        current = _coerce_signal_to_reference(reference_time, waveform_time, current)
        repair = saturation_repair.get(coil_index)
        if repair is not None:
            # Acquisition clipping (VEST PF6 near -5000 A). A
            # SignalRepairError propagates deliberately: fabricating a
            # waveform would be worse than reporting it is unrecoverable.
            current = repair_clipped_interval(
                reference_time,
                current,
                clip_value=float(repair["value"]),
                tolerance=float(repair["tolerance"]),
            )
        pf_data.append(current)

    return reference_time, pf_data, missing_coils


def vfit_pf_active_static(
    ods: object,
    shot: int | None = None,
    geometry_root: str | Path | None = None,
) -> None:
    geometry_file, height_by_coil = _geometry_profile_for_shot(shot)
    line_data = scipy.io.loadmat(resolve_geometry_asset(geometry_file, geometry_root=geometry_root))[
        "DiscretizedCoilGeometry"
    ]

    set_path(ods, "pf_active.ids_properties.comment", "PF config from vest_pf_active")
    set_path(ods, "pf_active.ids_properties.homogeneous_time", 1)

    # Total series turns per coil, summed from the discretised geometry
    # (column 5 is turns-with-sign, column 7 the 1-based coil index). Needed
    # before the resistance loop below, which runs ahead of the element loop
    # that writes `turns_with_sign` into the ODS.
    turns_by_coil = np.zeros(PF_COIL_COUNT, dtype=float)
    for line in line_data:
        turns_by_coil[int(line[7]) - 1] += abs(float(line[5]))

    for coil_index in range(PF_COIL_COUNT):
        set_path(ods, f"pf_active.coil.{coil_index}.name", f"PF{coil_index + 1}")
        set_path(ods, f"pf_active.coil.{coil_index}.identifier", f"PF{coil_index + 1}")
        area = PF_WIDTH_BY_COIL[coil_index] * height_by_coil[coil_index]
        # Terminal resistance of the whole coil, per the DD ("Coil resistance"):
        # N turns in series, each of cross-section A_pack/N, so
        #     R = N * rho * (2*pi*r) / (A_pack / N) = N^2 * rho * 2*pi*r / A_pack.
        #
        # Without the N^2 factor the expression computes the
        # resistance of a *single* turn occupying the entire winding pack --
        # 1.4e-7 Ohm for PF1's 632 turns, some five orders of magnitude below a
        # physical terminal resistance. The same single-turn expression is left
        # in place in `vaft/code/efit/legacy.py` on purpose: that module exists
        # to reproduce legacy behaviour byte-for-byte, and no EFIT writer reads
        # the field. Do not "fix" the copy there without retiring that contract.
        turns = turns_by_coil[coil_index]
        resistance = turns**2 * 2.0 * math.pi * COPPER_RESISTIVITY * PF_RADIUS_BY_COIL[coil_index] / area
        set_path(ods, f"pf_active.coil.{coil_index}.resistance", resistance)

    element_counts = np.zeros(PF_COIL_COUNT, dtype=int)
    for line in line_data:
        coil_index = int(line[7]) - 1
        element_index = int(element_counts[coil_index])
        width = float(line[2])
        height = float(line[3])
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.turns_with_sign", float(line[5]))
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.geometry.geometry_type", 2)
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.geometry.rectangle.r", float(line[0]))
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.geometry.rectangle.z", float(line[1]))
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.geometry.rectangle.width", width)
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.geometry.rectangle.height", height)
        set_path(ods, f"pf_active.coil.{coil_index}.element.{element_index}.area", width * height)
        element_counts[coil_index] += 1


def vfit_pf_active_dynamic(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
) -> None:
    waveform_time, pf_data, unacquired = vfit_pf_acquired(shot, raw_source=raw_source)
    time_axis = (
        np.asarray(target_time, dtype=float)
        if target_time is not None
        else _build_time_axis(waveform_time, tstart, tend, dt)
    )
    set_path(ods, "pf_active.time", time_axis)

    for coil_index in range(PF_COIL_COUNT):
        # anti-alias: _pf_filter has already run a 2.5 kHz FIR low-pass on the
        # source grid (zero-phase; causal on a record under 3*taps+1 samples),
        # so this projection is band-limited.
        current = np.interp(time_axis, waveform_time, pf_data[coil_index])
        set_path(ods, f"pf_active.coil.{coil_index}.current.time", time_axis)
        # An unrecorded required circuit (e.g. PF5 on 48644-48760, PF6 on
        # 48534-48537) is published as NaN, the only
        # marker that survives IMAS/HSDS: `pf_active.coil.current` has no
        # validity node in the DD, so a flag would be dropped on replication.
        set_path(ods, f"pf_active.coil.{coil_index}.current.data", current)


class UnacquiredPFCircuitError(raw_db.RawSignalUnavailableError):
    """A PF circuit the computation needs was not recorded for this shot.

    Its own type so a caller can tell this -- a property of the shot's data,
    which no rerun changes -- from every other unavailable input.
    """


def unacquired_pf_coils(ods: object) -> list[str]:
    """Names (or ``coil.<i>``) of the PF circuits whose current is not all finite.

    The diagnostics stage publishes a required circuit whose channel was empty
    as NaN. NaN is the marker rather than a flag because it is the one
    that survives the IMAS/HSDS round trip, and because it is what would
    actually corrupt a computation that used it.
    """
    names: list[str] = []
    if "pf_active.coil" not in ods:
        return names
    for index in range(len(ods["pf_active.coil"])):
        data_path = f"pf_active.coil.{index}.current.data"
        if data_path not in ods:
            continue
        if not np.all(np.isfinite(np.asarray(ods[data_path], dtype=float))):
            name_path = f"pf_active.coil.{index}.name"
            names.append(str(ods[name_path]) if name_path in ods else f"coil.{index}")
    return names


def require_acquired_pf_currents(ods: object, shot: int | None, consumer: str) -> None:
    """Refuse to compute with PF currents when a circuit was not acquired.

    A missing drive current makes every induced or fitted current wrong, and a
    zero would hide that. The diagnostics product keeps such a coil as
    NaN instead of dropping the IDS, so each consumer of the currents
    checks here and fails naming the coil. ``shot`` is ``None`` for a caller
    that has no shot to name (a code adapter given an ODS); it then raises
    ``ValueError`` rather than :class:`~vaft.database.raw.RawSignalUnavailableError`.
    """
    missing = unacquired_pf_coils(ods)
    if not missing:
        return
    reason = (
        f"{', '.join(missing)} current was not acquired (NaN in pf_active); "
        f"{consumer} needs every driven PF circuit"
    )
    if shot is None:
        raise ValueError(reason)
    raise UnacquiredPFCircuitError(
        int(shot), "pf_active", reason, signal_name="PF active coil current"
    )


def vfit_pf_active_for_shot(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    geometry_root: str | Path | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    vfit_pf_active_static(ods, shot=shot, geometry_root=geometry_root)
    vfit_pf_active_dynamic(ods, shot=shot, tstart=tstart, tend=tend, dt=dt, raw_source=raw_source)


def pf_active(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    geometry_root: str | Path | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    vfit_pf_active_for_shot(
        ods,
        shot,
        tstart,
        tend,
        dt,
        geometry_root=geometry_root,
        raw_source=raw_source,
    )


def pf_active_from_raw_database(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    options: dict | None = None,
) -> None:
    raw_source = options.get("raw_source") if options else None
    pf_active(ods, shot, tstart, tend, dt, raw_source=raw_source)


__all__ = [
    "PF_GEOMETRY_2507_FIRST_SHOT",  # noqa: F822 - served by module __getattr__
    "coil_field_code_by_index",
    "pf_active",
    "pf_active_from_raw_database",
    "pf_geometry_version_for_shot",
    "resolve_geometry_asset",
    "UnacquiredPFCircuitError",
    "require_acquired_pf_currents",
    "unacquired_pf_coils",
    "vfit_pf",
    "vfit_pf_acquired",
    "vfit_pf_active_dynamic",
    "vfit_pf_active_for_shot",
    "vfit_pf_active_static",
]
