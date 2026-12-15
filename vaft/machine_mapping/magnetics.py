"""Canonical magnetics mapping integrated under machine_mapping."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal

from vaft.compat import cumtrapz_compat
from vaft.database import raw as raw_db
from vaft.process.acquisition import AcquisitionInconsistencyError, check_declared_sample_rate
from vaft.process.magnetics import (
    VestEquilibriumMagneticsResult,
    VestMagneticsProcessingConfig,
    rogowski_coil_leak_inverse,
    rogowski_coil_quench_step_removal,
    vest_equilibrium_magnetics_detailed,
)
from vaft.process.signal_processing import (
    SignalRepairError,
    apply_fir_filter,
    detect_clipped_samples,
    repair_clipped_interval,
    smooth,
    subtract_baseline,
)

from vaft.formula.statistics import median_absolute_deviation

from .conventions import (
    VEST_PORT_CLOCK_DEGREES,
    clock_angle_to_toroidal_angle,
    port_toroidal_angle,
)
from .magnetics_registry import (
    FLUX_LOOP_KIND,
    PROBE_KIND,
    SensorRecord,
    _thaw,
    resolve_equilibrium_magnetics_registry,
    resolve_equilibrium_magnetics_sensors,
    sensor_for_entry,
)
from .utils import (
    AGREEMENT_CONSISTENT,
    onset_agreement,
    CroppedRecord,
    PlasmaTimingPolicy,
    VestConfigurationError,
    _resolve_info_file_path,
    calibrate_vest_signal,
    get_path,
    load_yaml,
    path_count,
    path_exists,
    crop_to_span,
    resolve_plasma_timing_policy,
    resolve_shot_revisions,
    resolve_shot_revisions_with_provenance,
    resolve_vest_diagnostic,
    set_path,
)

logger = logging.getLogger(__name__)

DEFAULT_TSTART = 0.26
DEFAULT_TEND = 0.36
DEFAULT_DT = 4e-5
PROBE_LENGTH = 0.01
#: Orientation of VEST's poloidal probes, in the IMAS DD convention.
#:
#: The DD defines ``poloidal_angle`` as a **clockwise** theta-like angle from the
#: horizontal plane, zero when the sensor normal points toward increasing major
#: radius.  Clockwise from ``+R`` turns toward ``-Z``, so the sensitive axis is
#: ``(cos(poloidal_angle), -sin(poloidal_angle))`` in ``(R, Z)`` and a probe
#: measuring ``+Bz`` must be stored as ``3*pi/2``, not ``pi/2``.
#:
#: That the probes measure ``+Bz`` is established empirically **relative to the
#: PF coil current polarity**, not assumed.  The forward model takes the coil
#: currents and ``turns_with_sign`` as given, and both are VEST-native DAQ
#: signs, so a global inversion of the PF chain would flip every correlation
#: with it.  What the check establishes is the probe orientation *within* that
#: chain, which is what the stored angle describes; the absolute orientation is
#: the open question tracked in :mod:`vaft.machine_mapping.conventions`.
#: Forward-modelling the PF coil response with
#: :func:`vaft.formula.green.green_br_bz_exact` over the packaged
#: ``pf_active`` geometry and correlating it against the mapped probe signals
#: during the pre-plasma vacuum phase gives, on shot 39915, a median correlation
#: of +0.85 with 62 of 63 probes positive; shot 41672 gives +0.84 with 59 of 63.
#: See ``test_probe_orientation_is_established_from_the_coil_forward_model``.
#:
#: Storing ``pi/2`` instead is not a standalone error if the consumer in
#: :mod:`vaft.omas.vacuum_magnetics` projects with ``(cos, +sin)``, the
#: counter-clockwise reading: the two cancel and VAFT's own analysis stays
#: self-consistent.  The IDS value is still wrong, because it tells any
#: DD-conformant reader that the probes measure ``-Bz``.  The stored angle and
#: the projection must move together.
POLOIDAL_ANGLE = 3 * math.pi / 2
#: ``toroidal_angle`` is deliberately **not** written for these probes.
#:
#: The DD defines it as the angle of the sensor normal's *horizontal
#: projection* from grad(R), "modulo pi with values within (-pi/2, pi/2]".  A
#: VEST Mirnov is a Bz coil, which :data:`POLOIDAL_ANGLE` already states by
#: putting the normal vertical -- and a vertical vector has **no** horizontal
#: projection, so there is no angle to write.  ``poloidal_angle`` alone fully
#: specifies the orientation.
#:
#: Writing the probe's toroidal *position* here instead (0.0 for the
#: equilibrium probes, the position angle for the reference and fluctuation
#: arrays) is wrong, and not only by convention.  0.0 says the normal is
#: parallel to grad(R), which declares a *radial* (B_R) sensor, and the
#: position angles fall outside the range the DD allows at all.  It also
#: reaches the analysis: `vaft.plot` prefers this field over ``position.phi``
#: when deciding where a probe sits, so the toroidal mode-number fit would read
#: 0 for all 64 equilibrium probes while they physically sit at three distinct
#: angles.
MIRNOV_TYPE_INDEX = 2
# Poloidal-probe and flux-loop families, by position. These are the boundaries
# the EFIT k-file writer submits constraints by (vaft.code.efit.kfile), kept
# here with the rest of the probe geometry so a validation forward model and the
# reconstruction cannot disagree about what "inboard" means.
INBOARD_PROBE_MAX_R = 0.09
OUTBOARD_PROBE_MIN_R = 0.795
SIDE_PROBE_MIN_ABS_Z = 0.8
INBOARD_FLUX_LOOP_MAX_R = 0.15
OUTBOARD_FLUX_LOOP_MIN_R = 0.5
#: Where each magnetic-probe family sits toroidally, as a VEST clock position.
#:
#: Read off the VEST magnetic diagnostic layout figure, whose top view places
#: the four toroidal probes at 45.6 / 164.8 / 225.0 / 283.8 deg of clock angle
#: -- 1:30, 5:30, 7:30 and 9:30, matching all four channel names below and
#: confirming the clock convention.  Its toroidal/poloidal panel then gives the
#: three poloidal families at clock angles 30, 120 and 165 deg.
#:
#: The 4 o'clock of the side family independently matches the port-status
#: document's ``4ML10 : Magnetic probe 1``.
#:
#: These are **clock positions, not IMAS phi** -- see
#: :func:`vaft.machine_mapping.conventions.port_toroidal_angle` for the
#: negation between the two: the clock numbering runs clockwise, IMAS ``phi``
#: counter-clockwise, so a clock angle used as ``phi`` mirrors the toroidal
#: direction.
EQUILIBRIUM_PROBE_CLOCK = {
    "inboard": 1.0,
    "side": 4.0,
    "outboard": 5.5,
}

#: Flux loops have no toroidal angle: they are continuous loops encircling the
#: machine axis, which is why the layout figure draws them as lines spanning
#: the whole 0-360 deg toroidal axis while every probe family is a point.  The
#: DD agrees -- ``flux_loop.position`` is a contour, not a single point -- so a
#: scalar ``phi`` is not merely unknown for a flux loop, it does not exist.
#: Nothing here writes one.
FLUX_LOOP_IS_AXISYMMETRIC = True

# Database identifiers, rather than older UI labels, define the physical
# limiter segment. The 0.1 ohm-equivalent resistance stores the Pearson Model
# 411 transfer sensitivity (0.1 V/A), not a limiter-ground resistor. Fig. 5
# of Lee et al. (2018) provides only approximate R-Z locations, while IMAS
# 3.41 shunt positions are electrical terminal endpoints, so no position is
# written until authoritative endpoint geometry is available.
LIMITER_SHUNT_CHANNELS = (
    {
        "field_code": 216,
        "identifier": "LimiterCurrentMonitor_LC",
        "name": "Lower-corner limiter current monitor",
    },
    {
        "field_code": 217,
        "identifier": "LimiterCurrentMonitor_UC",
        "name": "Upper-corner limiter current monitor",
    },
    {
        "field_code": 218,
        "identifier": "LimiterCurrentMonitor_MM",
        "name": "Midplane limiter current monitor",
    },
)
LIMITER_SHUNT_RESISTANCE = 0.1
LIMITER_SHUNT_BASELINE_WINDOW = (0.0, 0.2)

#: Scale and sign of the stored diamagnetic flux: the donor's value, positive
#: for a paramagnetic plasma in VEST's positive toroidal field.
DIAMAGNETIC_FLUX_SCALE = 1000.0
#: Written into `magnetics.diamagnetic_flux[0].method_name`, so a product can
#: be told from one mapped under the earlier convention, whose flux carries the
#: opposite sign.
DIAMAGNETIC_FLUX_SIGN_CONVENTION = "sign paramagnetic-positive (#1196)"


@lru_cache(maxsize=1024)
def _safe_vest_load_cached(shot: int, field: int, raw_source: str | None):
    return raw_db.vest_load(
        shot,
        field,
        sample_opt=False if raw_source is None else raw_source,
    )


def _safe_vest_load(
    shot: int,
    field: int,
    raw_source: raw_db.RawSource | None = None,
):
    source_key = None if raw_source is None else os.fspath(raw_source)
    return _safe_vest_load_cached(int(shot), int(field), source_key)


def _channel_definition(record: SensorRecord) -> dict[str, Any]:
    """The ``{field_code, kind, calibration}`` row the channel consumers take.

    The key order and value types are fixed: the public structures built from
    these rows depend on them.
    """
    return {
        "field_code": int(record.field_code),
        "kind": str(record.kind),
        "calibration": float(record.calibration),
    }


def equilibrium_probe_count(source: Any) -> int:
    """How many B-pol probes EFIT's geometry represents.

    ``min(present, defined)``. The magnetics IDS also carries trailing
    toroidal-Mirnov phase-reference channels: useful diagnostics, absent from
    EFIT's ``dprobe.dat``/``mhdin.dat`` geometry, and not constraints. This is
    also the offset the flux-loop indices are counted from, so the k-file
    writer, the channel-decision layer and the EFUND projection must all take
    it from one place -- they each had their own copy, and they did not agree
    in the degenerate case.

    Accepts either a whole ODS or a ``magnetics`` sub-tree, because its callers
    hold one or the other.
    """
    defined = sum(
        1
        for entry in vest_equilibrium_magnetics_channel_definitions()
        if entry.get("kind") == "b_field_pol_probe"
    )
    for path in ("magnetics.b_field_pol_probe", "b_field_pol_probe"):
        if path in source:
            present = len(source[path])
            break
    else:
        present = 0
    return min(present, defined) if defined else present


def equilibrium_sensor_families(
    source: Any, shot: int, *, probe_count: int
) -> dict[str, np.ndarray]:
    """The constraint families of the IDS's equilibrium sensors, placed by the registry.

    Returns ascending zero-based IDS indexes under ``"inboard"``, ``"side"``,
    ``"outboard"`` (B-pol probes, the first *probe_count* only) and
    ``"inboard_flux"``, ``"outboard_flux"`` (flux loops). A channel's family
    is decided by the shot's registry geometry (:func:`~vaft.machine_mapping.
    magnetics_registry.resolve_equilibrium_magnetics_sensors`) of the sensor
    its ``identifier`` names, with the boundaries above -- not by the position
    the product happens to carry, nor by where in the array it sits.
    A probe in several families is in each (the boundaries make them
    disjoint on VEST). A channel the registry cannot name for *shot* raises,
    because a family it cannot place it in would silently drop a constraint
    or weight it as the wrong one.

    The key is the shot-era DAQ label, which a wiring revision can move
    between positions. Two guards cover what that could hide: two
    channels with one label raise, and a channel whose carried position would
    put it in a different family than the registry does warns -- the product
    was mapped with another era's labels, or its geometry is stale -- and the
    registry's family is used.

    Accepts a whole ODS or a ``magnetics`` sub-tree, like
    :func:`equilibrium_probe_count`.
    """
    prefix = "magnetics." if "magnetics" in source else ""

    def probe_family(r: float, z: float) -> tuple[bool, bool, bool]:
        return (r < INBOARD_PROBE_MAX_R, abs(z) > SIDE_PROBE_MIN_ABS_Z, r > OUTBOARD_PROBE_MIN_R)

    def loop_family(r: float, _z: float) -> tuple[bool, bool]:
        return (r < INBOARD_FLUX_LOOP_MAX_R, r > OUTBOARD_FLUX_LOOP_MIN_R)
    records = resolve_equilibrium_magnetics_sensors(int(shot))
    by_kind: dict[str, dict[str, SensorRecord]] = {}
    for record in records:
        by_kind.setdefault(record.kind, {})[record.name] = record

    def placed(
        kind: str, count: int | None, position: str, family: Callable[[float, float], tuple[bool, ...]]
    ) -> list[tuple[int, SensorRecord]]:
        node = f"{prefix}{kind}"
        total = path_count(source, node)
        names = by_kind.get(kind, {})
        result = []
        seen: dict[str, int] = {}
        for index in range(total if count is None else min(int(count), total)):
            identifier_path = f"{node}.{index}.identifier"
            identifier = str(get_path(source, identifier_path)) if path_exists(source, identifier_path) else None
            if identifier not in names:
                raise ValueError(
                    f"shot {int(shot)}: {node}[{index}] is {identifier!r}, which the "
                    f"registry names no {kind} for; its constraint family is unknown"
                )
            if identifier in seen:
                raise ValueError(
                    f"shot {int(shot)}: {node}[{seen[identifier]}] and [{index}] are both "
                    f"{identifier!r}; one sensor cannot be two channels"
                )
            seen[identifier] = index
            record = names[identifier]
            r_path, z_path = f"{node}.{index}.{position}.r", f"{node}.{index}.{position}.z"
            if path_exists(source, r_path) and path_exists(source, z_path):
                carried = family(float(get_path(source, r_path)), float(get_path(source, z_path)))
                if carried != family(record.r, record.z):
                    warnings.warn(
                        f"shot {int(shot)}: {node}[{index}] ({identifier}) carries a position in "
                        "another constraint family than the registry places it in; using the "
                        "registry's (mapped with another era's labels, or stale geometry?)",
                        RuntimeWarning,
                        stacklevel=3,
                    )
            result.append((index, record))
        return result

    probes = placed(PROBE_KIND, probe_count, "position", probe_family)
    loops = placed(FLUX_LOOP_KIND, None, "position.0", loop_family)

    def indexes(rows: list[tuple[int, SensorRecord]], keep: Callable[[SensorRecord], bool]) -> np.ndarray:
        return np.array([index for index, record in rows if keep(record)], dtype=int)

    return {
        "inboard": indexes(probes, lambda record: record.r < INBOARD_PROBE_MAX_R),
        "side": indexes(probes, lambda record: abs(record.z) > SIDE_PROBE_MIN_ABS_Z),
        "outboard": indexes(probes, lambda record: record.r > OUTBOARD_PROBE_MIN_R),
        "inboard_flux": indexes(loops, lambda record: record.r < INBOARD_FLUX_LOOP_MAX_R),
        "outboard_flux": indexes(loops, lambda record: record.r > OUTBOARD_FLUX_LOOP_MIN_R),
    }


def vest_equilibrium_magnetics_channel_definitions(
    shot: int | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return ordered VEST equilibrium-magnetics channel metadata for provenance/preflight.

    With *shot*, the fields and calibrations are that shot's wiring
    (:func:`magnetics_wiring_for_shot`); without, the 2409 base the
    ``vest.yaml`` sensor registry lists. Kinds and order are the same either
    way. Built from :func:`~vaft.machine_mapping.magnetics_registry.
    resolve_equilibrium_magnetics_sensors`.
    """
    records = resolve_equilibrium_magnetics_sensors(None if shot is None else int(shot))
    return tuple(_channel_definition(record) for record in records)


#: Every outboard fluctuation-Mirnov identifier, parsed strictly rather than by
#: substring. ``sub_array`` and ``position`` are *derived* at load time from the
#: identifier -- the configuration deliberately stores no ``L1``/``L2`` layer
#: key, since the identifier already carries it and a second copy could
#: disagree with it.
_FLUCTUATION_IDENTIFIER = re.compile(
    r"^OutMirnov_(?P<angle>45|135|225)_(?P<sub_array>L[12])-(?P<position>0[1-5])$"
)
_FLUCTUATION_ARRAY_DEFAULTS = ("role", "preserve_native_voltage")


@lru_cache(maxsize=1)
def _toroidal_mirnov_reference_config() -> dict[str, Any]:
    """The ``toroidal_mirnov_reference`` block of ``vest.yaml``.

    Shot-independent: the one shot-dependent value is
    ``last_operational_shot``, and that is a gate the caller applies rather
    than a per-channel field -- the same split
    :func:`_fluctuation_mirnov_config` documents for its own boundary.
    """
    config = resolve_vest_diagnostic(0, "toroidal_mirnov_reference")
    # The same guard :func:`_fluctuation_mirnov_config` documents: a revision
    # without an explicit ``from_shot`` is unbounded below, so it would match
    # shot 0 and quietly redefine the inventory that the module-level constants
    # are built from at import.
    for revision in config.get("revisions", ()) or ():
        if "from_shot" not in revision:
            raise VestConfigurationError(
                "toroidal_mirnov_reference: a revision must state from_shot, or it "
                "also matches shot 0 and changes what the inventory means"
            )
    return config


@lru_cache(maxsize=8)
def _fluctuation_mirnov_config(shot: int = 0) -> dict[str, Any]:
    """Return the resolved ``fluctuation_mirnov`` block from ``vest.yaml``.

    ``shot=0`` means the base, un-revised configuration, and this function
    enforces that rather than assuming it. :func:`resolve_vest_diagnostic`
    layers any matching ``revisions`` on top of the base entry, and
    :func:`resolve_shot_revisions` treats a missing ``from_shot`` as
    unbounded below -- so a ``to_shot``-only revision *would* match shot 0 and
    quietly change what "the inventory" means. Several things depend on it not
    doing that: the module-level constants derived at import, and
    :func:`fluctuation_mirnov_gain_by_identifier`, which takes no shot at all.
    So a revision without an explicit ``from_shot`` is rejected here.

    The channel table -- identifiers, geometry and gains alike -- is
    shot-independent today, which is why ``shot=0`` is the right default for
    any caller that only wants the inventory. The one genuinely shot-dependent
    value is ``first_operational_shot``, and that is a gate the caller applies,
    not a per-channel field. The ``shot`` parameter exists so a future
    calibration era can be expressed in ``revisions`` without another API
    change.
    """
    base = load_yaml(_resolve_info_file_path(None)).get(0, {})
    entry = base.get("diagnostics", {}).get("fluctuation_mirnov", {})
    for index, revision in enumerate(entry.get("revisions") or ()):
        if not isinstance(revision, Mapping) or revision.get("from_shot") is None:
            raise VestConfigurationError(
                f"VEST diagnostic 'fluctuation_mirnov' revision {index}: from_shot is "
                "required. Without it the revision also matches shot 0, which is "
                "reserved for the base inventory that the shot-independent channel "
                "and gain lookups read."
            )
    return resolve_vest_diagnostic(int(shot), "fluctuation_mirnov")


@lru_cache(maxsize=8)
def _load_fluctuation_mirnov_channels(shot: int = 0) -> tuple[dict[str, Any], ...]:
    """Validate and materialise the fluctuation-Mirnov channel table.

    Array-level defaults are merged down into freshly built per-channel dicts
    here -- the mapping :func:`resolve_vest_diagnostic` returned is never
    mutated -- so every consumer sees one uniform shape. See
    :func:`_fluctuation_mirnov_config` for what ``shot=0`` means.
    """
    config = _fluctuation_mirnov_config(int(shot))
    defaults = {key: config[key] for key in _FLUCTUATION_ARRAY_DEFAULTS if key in config}
    raw_unit = config.get("source", {}).get("raw_unit")

    channels: list[dict[str, Any]] = []
    seen_identifiers: dict[str, int] = {}
    seen_fields: dict[int, str] = {}
    for entry in config.get("channels", ()):
        identifier = str(entry["identifier"])
        context = f"VEST diagnostic 'fluctuation_mirnov' channel {identifier!r}"
        match = _FLUCTUATION_IDENTIFIER.fullmatch(identifier)
        if match is None:
            raise VestConfigurationError(
                f"{context}: identifier does not match the outboard Mirnov naming schema "
                f"{_FLUCTUATION_IDENTIFIER.pattern}"
            )
        angle = float(entry["toroidal_angle_deg"])
        if angle != float(match.group("angle")):
            raise VestConfigurationError(
                f"{context}: toroidal_angle_deg {angle} disagrees with the "
                f"{match.group('angle')} deg encoded in the identifier"
            )
        if identifier in seen_identifiers:
            raise VestConfigurationError(f"{context}: duplicate identifier")
        field = int(entry["field"])
        if field in seen_fields:
            raise VestConfigurationError(
                f"{context}: raw field {field} is already mapped by {seen_fields[field]!r}"
            )
        seen_identifiers[identifier] = field
        seen_fields[field] = identifier

        channel = dict(defaults)
        channel.update(entry)
        channel["identifier"] = identifier
        channel["field"] = field
        channel["toroidal_angle_deg"] = angle
        channel["z"] = float(entry["z"])
        channel["gain"] = float(entry["gain"])
        channel["sub_array"] = match.group("sub_array")
        channel["position"] = int(match.group("position"))
        if raw_unit is not None:
            channel.setdefault("unit", raw_unit)
        channels.append(channel)
    return tuple(channels)


def fluctuation_mirnov_channel_definitions(shot: int = 0) -> tuple[dict[str, Any], ...]:
    """Return ordered VEST outboard fluctuation-Mirnov channel metadata for provenance.

    Copies are returned so a caller can never corrupt the cached table.
    """
    return tuple(dict(channel) for channel in _load_fluctuation_mirnov_channels(int(shot)))


def select_fluctuation_mirnov_channels(
    *,
    role: str | None = "fluctuation",
    toroidal_angle_deg: float | Sequence[float] | None = None,
    sub_array: str | None = None,
    z_range: tuple[float, float] | None = None,
    shot: int = 0,
) -> tuple[dict[str, Any], ...]:
    """Select fluctuation-Mirnov channels by role and geometry, in canonical order.

    This is the supported way for fluctuation and mode-analysis code to find
    probes: by what they are, not by where they happen to land in
    ``b_field_pol_probe``. Pair it with
    :func:`fluctuation_mirnov_probe_indices` to go from the selected
    identifiers to ODS indices.

    Unknown ``sub_array`` or ``toroidal_angle_deg`` values raise rather than
    quietly returning nothing -- a silent empty result reads like "no probes
    are installed there", which is a different and much more misleading answer
    than "you asked for something that does not exist".
    """
    channels = _load_fluctuation_mirnov_channels(int(shot))

    if sub_array is not None:
        known_sub_arrays = {channel["sub_array"] for channel in channels}
        if sub_array not in known_sub_arrays:
            raise ValueError(
                f"Unknown fluctuation-Mirnov sub-array {sub_array!r}; "
                f"expected one of {sorted(known_sub_arrays)}."
            )

    if z_range is not None and z_range[0] > z_range[1]:
        raise ValueError(
            f"z_range {z_range} is reversed; expected (low, high). The canonical "
            "channel order is z descending, so writing the bounds that way is an "
            "easy slip -- and it would otherwise select nothing at all."
        )

    angles: set[float] | None = None
    if toroidal_angle_deg is not None:
        # np.ndim, not isinstance: NumPy scalars (np.int64, np.float32, an
        # element of an angle array) are not int/float, and mode-analysis code
        # hands us exactly those.
        requested = (
            [float(toroidal_angle_deg)]
            if np.ndim(toroidal_angle_deg) == 0
            else [float(value) for value in np.atleast_1d(toroidal_angle_deg)]
        )
        known_angles = {channel["toroidal_angle_deg"] for channel in channels}
        unknown = sorted(set(requested) - known_angles)
        if unknown:
            raise ValueError(
                f"No fluctuation-Mirnov channels at toroidal angle(s) {unknown}; "
                f"expected one of {sorted(known_angles)}."
            )
        angles = set(requested)

    selected = []
    for channel in channels:
        if role is not None and channel.get("role") != role:
            continue
        if angles is not None and channel["toroidal_angle_deg"] not in angles:
            continue
        if sub_array is not None and channel["sub_array"] != sub_array:
            continue
        if z_range is not None and not (z_range[0] <= channel["z"] <= z_range[1]):
            continue
        selected.append(dict(channel))
    return tuple(selected)


def fluctuation_mirnov_probe_indices(ods: object, *, shot: int = 0) -> dict[str, int]:
    """Map fluctuation-Mirnov identifiers to their ``b_field_pol_probe`` indices.

    Resolves probes semantically, so nothing downstream has to hard-code a
    position such as ``b_field_pol_probe.68``. Probes absent from the ODS are
    simply absent from the result -- shots before
    ``FLUCTUATION_MIRNOV_FIRST_SHOT`` map none of them, which is legitimate --
    so callers that need a full array should check what they got back.
    """
    registered = {channel["identifier"] for channel in _load_fluctuation_mirnov_channels(int(shot))}
    indices: dict[str, int] = {}
    for index in range(path_count(ods, "magnetics.b_field_pol_probe")):
        path = f"magnetics.b_field_pol_probe.{index}.identifier"
        if not path_exists(ods, path):
            continue
        identifier = str(get_path(ods, path))
        if identifier not in registered:
            continue
        if identifier in indices:
            raise VestConfigurationError(
                f"Fluctuation-Mirnov identifier {identifier!r} appears at both "
                f"b_field_pol_probe index {indices[identifier]} and {index}; "
                "identifier-based probe discovery requires unique identifiers."
            )
        indices[identifier] = index
    return indices


@lru_cache(maxsize=1)
def _fluctuation_mirnov_gains() -> dict[str, float]:
    gains: dict[str, float] = {}
    # The whole table, not only the published inventory.  A field the
    # equilibrium probes already read is no longer *published* as a
    # ``:phase_reference`` entry (one acquired channel is one ODS entry), but
    # replicas mapped before that rule still carry ``MagneticFieldProbe_C2-05_Bz:phase_reference``; keeping
    # its gain here as a legacy alias means their raw voltage is still divided
    # by 0.004529, not silently by 1.  A key nobody publishes costs nothing.
    for channel in TOROIDAL_MIRNOV_REFERENCE_CHANNELS:
        gains[f"{channel['name']}:phase_reference"] = float(channel["gain"])
    for channel in _load_fluctuation_mirnov_channels():
        gains[str(channel["identifier"])] = float(channel["gain"])
    return gains


def fluctuation_mirnov_gain_by_identifier() -> dict[str, float]:
    """Per-channel voltage gains for raw-Mirnov probes, keyed by ODS identifier.

    IMAS ``b_field_pol_probe`` has no calibration-factor node, so this gain
    metadata can only live in the channel registries, not in the ODS itself.
    Covers the toroidal phase-reference probes as well as the 30-channel
    outboard fluctuation array. Takes no ``shot``: these gains are not
    shot-dependent.

    A fresh dict is returned each call, for the same reason
    :func:`fluctuation_mirnov_channel_definitions` returns copies -- a caller
    that mutates the result must not be able to corrupt the table every later
    lookup reads, plot-layer gain resolution included.
    """
    return dict(_fluctuation_mirnov_gains())


#: Derived from the ``fluctuation_mirnov`` block in ``vest.yaml`` rather than
#: duplicated here, so the configuration stays the single source of truth.
FLUCTUATION_MIRNOV_FIRST_SHOT = int(_fluctuation_mirnov_config()["first_operational_shot"])
OUTBOARD_MIRNOV_MAJOR_RADIUS = float(_fluctuation_mirnov_config()["geometry"]["major_radius"])

#: The phase-reference outboard Mirnov channels, derived from ``vest.yaml``.
#:
#: Their names encode their positions: ``OutMirnov_130`` is at 1:30.  The
#: clock position is the source datum and ``phi`` is derived from it.  The
#: hardcoded ``phi`` of 0, 2pi/3, pi and 4pi/3 that earlier versions stored is
#: a *relative* frame anchored on the first channel, a uniform -45 deg from the
#: clock angles the names themselves state, and clockwise-positive besides.
#:
#: This is the **inventory**, un-gated.  These probes stop existing after
#: :data:`TOROIDAL_MIRNOV_REFERENCE_LAST_SHOT`; use
#: :func:`toroidal_mirnov_reference_channels` to get the set a given shot
#: actually has.  Field 171 is disputed -- see the ``toroidal_mirnov_reference``
#: block in ``vest.yaml``, whose ``disputed`` entry records the evidence -- and is never *published* from this
#: table, because the equilibrium probes already read it; the accessor applies
#: that rule, this table only records the claim.
TOROIDAL_MIRNOV_REFERENCE_CHANNELS = tuple(
    {
        "field_code": int(channel["field"]),
        "name": str(channel["identifier"]),
        "r": float(_toroidal_mirnov_reference_config()["geometry"]["major_radius"]),
        "z": float(_toroidal_mirnov_reference_config()["geometry"]["z"]),
        "clock": float(channel["clock"]),
        "gain": float(channel["gain"]),
        **({"disputed": str(channel["disputed"])} if "disputed" in channel else {}),
    }
    for channel in _toroidal_mirnov_reference_config()["channels"]
)

#: The last shot each phase-reference channel's archive carries it, by field
#: code.  A field absent from this map is never dropped.
#:
#: Per channel, not per array, because the evidence is per channel: the
#: magnetics log bounds 207 at 35520 and the archives for 44740 and 45531 carry
#: none of 207/209/241 -- but they *do* carry 171, which the same logs class as
#: outboard equilibrium probe ``Bz C2 05``.  Bounding 171 with the others would
#: drop a channel whose data exists, and would settle the field-171 dispute by
#: side effect.
TOROIDAL_MIRNOV_REFERENCE_LAST_SHOT: dict[int, int] = {
    int(channel["field"]): int(channel["last_operational_shot"])
    for channel in _toroidal_mirnov_reference_config()["channels"]
    if "last_operational_shot" in channel
}


#: Only the toroidal arrays are gated by shot, and only because their history
#: is recorded.  The 64 equilibrium probes and the 11 flux loops are mapped for
#: every shot, which is not a claim that every one of them existed throughout.
#:
#: No source states when they did.  The sensor registry carries no
#: existence-by-shot field; ``vest.yaml`` carries shot ``revisions`` for *processing* eras
#: (baseline windows, FL10 compensation) but none for channel existence; and
#: the VEST magnetics logs give per-channel DAQ wiring and positions without
#: dates, their only shot note being the one behind
#: :data:`TOROIDAL_MIRNOV_REFERENCE_LAST_SHOT`.
#:
#: So a channel that did not record is published as an empty entry with
#: ``validity = -2`` -- "no datum here" -- rather than omitted.  That is the
#: honest statement when the alternative is a boundary nobody wrote down:
#: inventing one would silently drop real channels.  Acting on an unverified
#: probe table has cost VAFT before: a stale geometry file that disagreed with
#: the machine logs once published five probes at the wrong height.
EQUILIBRIUM_PROBE_SHOT_HISTORY_IS_UNRECORDED = True


def toroidal_array_for_shot(shot: int) -> dict[str, Any]:
    """Which toroidal Mirnov array ``shot`` has, and what it can resolve.

    VEST has had two, and a gap between them.  Up to shot 35520 the
    phase-reference channels at clock 1:30, 5:30 and 7:30 (the disputed 9:30
    entry is field 171, which the equilibrium probes already
    read, so it is not a phase reference here); from shot 44156 the 30-channel
    outboard fluctuation array at clock 45, 135 and 225 degrees.  Between those
    boundaries nothing recorded at more than one toroidal position, so no
    toroidal mode number can be measured at all -- a fact about the machine
    rather than about the analysis, which is why this is answerable without
    opening a shot.

    ``shot`` must be a real shot number.  Unlike the inventory accessors, 0 is
    not a sentinel here: there is no "the machine in general" answer to which
    array a discharge had.

    Returns ``name``, the ``clock`` positions, the distinct IMAS ``angles_deg``
    and the ``alias_step`` those angles impose -- ``n`` is resolved only modulo
    that step.  ``name`` is ``None`` when the shot has no array.
    """
    import numpy as _np

    from .conventions import port_toroidal_angle

    shot = int(shot)
    if shot <= 0:
        raise ValueError(
            f"shot must be a real shot number, not {shot}: which toroidal array a "
            "discharge had is a per-shot fact with no un-gated reading"
        )
    # A set spanning one toroidal position resolves nothing, so it does not
    # count as "the array this shot has": past 35520 no reference channel
    # survives the gate (field 171 is published as equilibrium probe C2-05, not
    # as a reference), and a modern shot's array is the fluctuation one
    # regardless.
    reference = toroidal_mirnov_reference_channels(shot)
    if len({float(c["clock"]) for c in reference}) > 1:
        name = "phase_reference"
        clocks = [float(c["clock"]) for c in reference]
    elif shot >= FLUCTUATION_MIRNOV_FIRST_SHOT:
        name = "fluctuation"
        clocks = sorted(
            {float(c["toroidal_angle_deg"]) / VEST_PORT_CLOCK_DEGREES
             for c in _load_fluctuation_mirnov_channels(shot)}
        )
    else:
        return {"name": None, "clocks": (), "angles_deg": (), "alias_step": None}

    angles = sorted({round(float(_np.rad2deg(port_toroidal_angle(c))), 6) for c in clocks})
    # The modulus is 360/gcd(spacings), not 360/min(spacing): a set spaced
    # 0/100/200 aliases modulo 18, not modulo 4.  They coincide only when the
    # array is uniform, which both VEST arrays happen to be.
    spacing = _np.diff(_np.asarray(angles + [angles[0] + 360.0]))
    if len(angles) > 1:
        scaled = _np.rint(spacing * 1000.0).astype(int)
        step = int(round(360.0 / (_np.gcd.reduce(scaled) / 1000.0)))
    else:
        step = None
    return {
        "name": name,
        "clocks": tuple(sorted(clocks)),
        "angles_deg": tuple(angles),
        "alias_step": step,
    }


def _equilibrium_probe_field_codes(shot: int = 0) -> frozenset[int]:
    """The raw fields the 64 equilibrium probes read for ``shot``.

    ``shot=0`` is the inventory: the registry's own 2409 fields.  A discharge
    reads its era's wiring, which can move a field between
    positions -- so the set is resolved per shot rather than assumed.
    """
    records = resolve_equilibrium_magnetics_sensors(int(shot) if shot else None)
    return frozenset(record.field_code for record in records if record.kind == PROBE_KIND)


def toroidal_mirnov_reference_channels(shot: int = 0) -> tuple[dict[str, Any], ...]:
    """The phase-reference channels published for ``shot``.

    Each channel is dropped past its own ``last_operational_shot``; a channel
    without one is never dropped by shot.  ``shot=0`` means the inventory,
    un-gated by shot, matching :func:`_fluctuation_mirnov_config`'s reading of
    the same argument.

    A channel whose raw field the equilibrium probes already read is **not**
    published again as a phase reference, for any shot including the
    inventory.  One acquired channel is one ODS entry: publishing it twice put
    one waveform at two toroidal angles, and a toroidal mode fit across the two
    copies measured a signal against itself.  That is what
    happens to field 171 -- ``MagneticFieldProbe_C2-05_Bz`` -- which the
    magnetics logs class as outboard equilibrium probe ``Bz C2 05`` at 5:30 and
    which TOROIDAL_MIRNOV_REFERENCE_CHANNELS still lists at 9:30, disputed.  The
    rule is on the field, not on 171, so a future wiring revision that frees or
    claims a field is followed automatically.

    Copies are returned so a caller cannot corrupt the table.
    """
    equilibrium_fields = _equilibrium_probe_field_codes(int(shot))
    return tuple(
        dict(channel)
        for channel in TOROIDAL_MIRNOV_REFERENCE_CHANNELS
        if int(channel["field_code"]) not in equilibrium_fields
        and (
            not shot
            or int(shot) <= TOROIDAL_MIRNOV_REFERENCE_LAST_SHOT.get(
                int(channel["field_code"]), int(shot)
            )
        )
    )


class UnsupportedMagneticsGeometryError(NotImplementedError):
    """Raised when a shot needs a magnetics geometry this repository lacks."""


# Shots that need a probe layout this repository has no record of. 39204 was
# once listed here because the archived VFIT source switches it alone to
# `ver_2310`; tested against the raw signals, that switch does not hold -- 39204 follows the pre-39438 layout like every shot around
# it, which the `wiring` revision in vest.yaml now applies. The guard stays
# for a future shot whose layout is genuinely unknown.
UNSUPPORTED_MAGNETICS_GEOMETRY_SHOTS: dict[int, str] = {}


def require_supported_magnetics_geometry(shot: int | None) -> None:
    """Raise if *shot* requires a magnetics layout VAFT has no record of."""
    if shot is None:
        return
    required = UNSUPPORTED_MAGNETICS_GEOMETRY_SHOTS.get(int(shot))
    if required is None:
        return
    raise UnsupportedMagneticsGeometryError(
        f"Shot {int(shot)} requires VEST magnetics layout {required}, which "
        "vest.yaml's equilibrium_magnetics wiring does not describe; processing "
        "it with another layout would assign knowingly-incorrect channels to "
        "probe positions (issues #195, #956)."
    )


@dataclass(frozen=True)
class MagneticsWiring:
    """Which raw field and calibration feed each equilibrium probe for a shot.

    ``channels`` is the ``vest.yaml`` sensor registry with the shot's
    ``probe_overrides`` applied, in canonical order: entry ``i`` is sensor
    ``i``. The probe *positions* do not move; their signal source does, and so
    does the DAQ label the ODS ``name``/``identifier`` carries, because a label
    names the field a position reads.
    """

    layout: str
    channels: tuple[Mapping[str, Any], ...]
    overrides: tuple[Mapping[str, Any], ...]
    provenance: Mapping[str, Any]


def _equilibrium_magnetics_revision(shot: int, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = resolve_vest_diagnostic(int(shot), "equilibrium_magnetics")
    item = config["processing"][name]
    return resolve_shot_revisions_with_provenance(
        {key: value for key, value in item.items() if key != "revisions"},
        item.get("revisions"),
        int(shot),
        context=f"VEST equilibrium_magnetics {name}",
    )


def _pinned_channel_index(entry: Mapping[str, Any], kind: str, *, context: str) -> int:
    """The IDS index of the *kind* channel *entry* names, checked against its position.

    ``{id: ...}`` names the sensor. The legacy ``{index, r, z}`` form
    is the validated adapter: ``index`` counts within *kind*
    (``flux_loop[3]`` is the fourth loop), the way the IDS and the validation
    layer address channels, and ``r``/``z`` pin it, so an entry cannot silently
    move to another sensor.
    """
    return sensor_for_entry(entry, kind=kind, context=context, index_scope="kind").kind_index


def _pinned_probe_index(entry: Mapping[str, Any], *, context: str) -> int:
    """The probe index *entry* names (by ``id``, or a legacy ``index`` pinned by r/z)."""
    return sensor_for_entry(entry, kind=PROBE_KIND, context=context, index_scope="canonical").index


def magnetics_wiring_for_shot(shot: int) -> MagneticsWiring:
    """Resolve the shot's probe wiring from vest.yaml.

    A view of :func:`~vaft.machine_mapping.magnetics_registry.
    resolve_equilibrium_magnetics_registry`; the registry validates that no
    raw field feeds two positions and that a rewired position only ever reads
    a label it lists as its name or alias.
    """
    registry = resolve_equilibrium_magnetics_registry(int(shot))
    return MagneticsWiring(
        layout=registry.layout,
        channels=tuple(_channel_definition(record) for record in registry.records),
        overrides=tuple(dict(entry) for entry in registry.overrides),
        provenance=_thaw(registry.wiring_provenance),
    )


def known_magnetics_faults(shot: int) -> dict[tuple[str, int], str]:
    """``{(kind, index): reason}`` for channels vest.yaml records as broken on *shot*.

    Entries name the sensor by ``id``; the returned key is still the
    ``(kind, index within that kind's IDS array)`` the validation layer
    addresses channels by. ``probes`` and ``flux_loops`` are separate lists.
    """
    resolved, _provenance = _equilibrium_magnetics_revision(shot, "known_faults")
    context = "equilibrium_magnetics known_faults"
    # Probes precede every flux loop, so a probe's canonical index (what a
    # legacy probe entry's `index` counts) is also its kind index.
    faults = {
        (PROBE_KIND, _pinned_probe_index(entry, context=context)): str(entry["reason"])
        for entry in resolved.get("probes") or ()
    }
    for entry in resolved.get("flux_loops") or ():
        faults[(FLUX_LOOP_KIND, _pinned_channel_index(entry, FLUX_LOOP_KIND, context=context))] = str(
            entry["reason"]
        )
    return faults


def _fallback_window(tstart: float, tend: float, dt: float) -> np.ndarray:
    if dt > 0:
        if tend <= tstart:
            return np.array([tstart], dtype=float)
        return np.arange(tstart, tend, dt)
    return np.linspace(0.0, 0.99996, 25_000)[6000:8501]


def _build_target_time(source_time: np.ndarray, tstart: float, tend: float, dt: float) -> np.ndarray:
    source_time = np.asarray(source_time, dtype=float)
    if dt > 0 and source_time.size > 0:
        start = max(tstart, float(source_time[0]))
        end = min(tend, float(source_time[-1]))
        if end > start:
            return np.arange(start, end, dt)
    if dt <= 0 and source_time.size > 0:
        return source_time
    return _fallback_window(tstart, tend, dt)


@dataclass(frozen=True)
class _MagneticsContext:
    source_time: np.ndarray
    target_time: np.ndarray
    flux_loops: list[np.ndarray]
    probes: list[np.ndarray]
    # Native-rate calibrated flux-loop terminal voltages, index-aligned with
    # `flux_loops` (empty arrays for unavailable channels).
    flux_loop_voltage_time: list[np.ndarray] = dataclass_field(default_factory=list)
    flux_loop_voltage: list[np.ndarray] = dataclass_field(default_factory=list)


def _prepare_magnetics_context(
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    processing_config: VestMagneticsProcessingConfig | None,
    raw_source: raw_db.RawSource | None = None,
    allow_missing_channels: bool = False,
    acquisition_report: dict | None = None,
) -> _MagneticsContext:
    result = vfit_equilibrium_magnetics_detailed(
        shot,
        processing_config=processing_config,
        raw_source=raw_source,
        allow_missing_channels=allow_missing_channels,
        acquisition_report=acquisition_report,
    )
    source_time = np.asarray(result.time, dtype=float)
    return _MagneticsContext(
        source_time=source_time,
        target_time=_build_target_time(source_time, tstart, tend, dt),
        flux_loops=result.flux_loops,
        probes=result.probes,
        flux_loop_voltage_time=result.flux_loop_voltage_time,
        flux_loop_voltage=result.flux_loop_voltage,
    )


def _interpolate_signal(
    target_time: np.ndarray, source_time: np.ndarray, values: np.ndarray, *, clip_to_source: bool = False
) -> np.ndarray:
    if source_time.size <= 1 or values.size <= 1:
        raise ValueError("Cannot interpolate a signal with fewer than two samples")
    # Not anti-aliased for every caller. The probes and flux loops
    # arrive already on magnetics_time: vfit_equilibrium_magnetics_detailed
    # resampled them there, and whatever filtering they had happened upstream
    # (B-pol probes low-passed at 2.5 kHz zero-phase; flux loops integrated but
    # never filtered -- see the comment at that np.interp in
    # vaft/process/magnetics.py). Ip and the diamagnetic flux arrive on their
    # native grid and reach this bare np.interp unfiltered (Ip on the default
    # ref = -1 path; a reference shot adds an FIR low pass): integration
    # attenuates high frequencies as 1/f but does not band-limit, so a source
    # faster than the target can fold. Whether that matters is unverified
    # (Open: #2166, independent validation of the consolidated preprocessing);
    # no filter is added without it.
    # anti-alias: same-grid for probes/loops; unverified for Ip/diamagnetic (above).
    outside = np.nan if clip_to_source else None
    return np.interp(target_time, source_time, values, left=outside, right=outside)


def _raw_time_data_with_validity(
    shot: int,
    field_code: int,
    raw_source: raw_db.RawSource | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    try:
        time, data = raw_db.require_signal(
            _safe_vest_load(shot, field_code, raw_source),
            shot=shot,
            field=field_code,
            signal_name="raw Mirnov voltage",
        )
    except raw_db.RawSignalUnavailableError:
        return np.array([], dtype=float), np.array([], dtype=float), -2
    return time, data, 0


def _crop_native_window(
    time: np.ndarray,
    data: np.ndarray,
    *,
    tstart: float | None,
    tend: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Restrict a native-rate waveform to the half-open analysis window."""
    if tstart is None or tend is None:
        return np.asarray(time, dtype=float), np.asarray(data, dtype=float)
    time_array = np.asarray(time, dtype=float)
    data_array = np.asarray(data, dtype=float)
    if time_array.shape != data_array.shape:
        raise ValueError("Raw voltage time and data arrays must have identical shapes")
    keep = (time_array >= tstart) & (time_array < tend)
    return time_array[keep], data_array[keep]


def _set_voltage_signal(
    ods: object,
    base_path: str,
    time: np.ndarray,
    data: np.ndarray,
    validity: int,
) -> None:
    set_path(ods, f"{base_path}.voltage.time", np.asarray(time, dtype=float))
    set_path(ods, f"{base_path}.voltage.data", np.asarray(data, dtype=float))
    set_path(ods, f"{base_path}.voltage.validity", int(validity))


def _set_current_signal(
    ods: object,
    base_path: str,
    time: np.ndarray,
    data: np.ndarray,
    validity: int,
) -> None:
    set_path(ods, f"{base_path}.current.time", np.asarray(time, dtype=float))
    set_path(ods, f"{base_path}.current.data", np.asarray(data, dtype=float))
    set_path(ods, f"{base_path}.current.validity", int(validity))


def _plasma_processing_for_shot(shot: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve nested plasma-current processing eras declared in vest.yaml."""
    config = resolve_vest_diagnostic(shot, "plasma_current")
    processing = config["processing"]

    def nested(name: str) -> dict[str, Any]:
        item = processing[name]
        return resolve_shot_revisions(
            {key: value for key, value in item.items() if key != "revisions"},
            item.get("revisions"),
            shot,
            context=f"VEST plasma_current {name}",
        )

    return config, nested("reference"), nested("baseline"), nested("sign")


#: ``plasma_current.processing.integrator.correction`` values this chain knows.
_INTEGRATOR_CORRECTIONS = ("none", "leak_and_quench_step")


def _plasma_integrator_for_shot(shot: int) -> dict[str, Any] | None:
    """The shot-era analog-integrator correction from vest.yaml, or ``None`` when off.

    The inner-Rogowski analog integrator (field 109) leaks with one time
    constant and leaves a near-constant offset across a fast current quench
    (#2516). Both are removed here only for the shots vest.yaml enables.
    """
    config = resolve_vest_diagnostic(shot, "plasma_current")
    item = config["processing"].get("integrator")
    if not item:
        return None
    resolved = resolve_shot_revisions(
        {key: value for key, value in item.items() if key != "revisions"},
        item.get("revisions"),
        shot,
        context="VEST plasma_current integrator",
    )
    correction = str(resolved.get("correction", "none"))
    if correction not in _INTEGRATOR_CORRECTIONS:
        raise ValueError(
            f"shot {shot}: unknown plasma_current integrator correction {correction!r}; "
            f"expected one of {_INTEGRATOR_CORRECTIONS}"
        )
    return None if correction == "none" else resolved


def _integrator_record(
    integrator: dict | None,
    *,
    applied: bool,
    reason: str,
    step_a: float | None = None,
    t_peak_s: float | None = None,
    t_quench_s: float | None = None,
    t_end_s: float | None = None,
) -> dict:
    """One schema for the per-record integrator-correction report (#2516).

    Every path writes the same keys; quantities that were not measured are
    ``None``. ``integrator`` is ``None`` when the shot's era has no correction.
    """
    return {
        "correction": "none" if integrator is None else str(integrator["correction"]),
        "leak_tau_s": None if integrator is None else float(integrator["leak_tau_s"]),
        "leak_applied": applied,
        "step_applied": applied,
        "step_reason": reason,
        "step_a": step_a,
        "t_peak_s": t_peak_s,
        "t_quench_s": t_quench_s,
        "t_end_s": t_end_s,
    }


def _remove_quench_step(
    time: np.ndarray,
    ip: np.ndarray,
    ip_leak_free: np.ndarray,
    integrator: dict[str, Any],
    acquisition_report: dict | None,
) -> np.ndarray:
    """Final stage of :func:`vfit_plasma_current`: the post-quench offset, on the plasma current.

    The leak inversion and the step removal are one correction: the leak model
    is only supported where the record keeps the negative offset it predicts.
    Applied alone, it turns a non-decaying post-discharge offset into a ramp
    (#2516: 73 of 439 held-out shots with a non-negative step got worse by more
    than 1 kA, 3 better), so a declined step returns the uncorrected trace.
    """
    result = rogowski_coil_quench_step_removal(
        time,
        ip_leak_free,
        end_fraction=float(integrator["end_fraction"]),
        quench_start_fraction=float(integrator["quench_start_fraction"]),
        step_window=tuple(float(bound) for bound in integrator["step_window_s"]),
        record_end_margin=float(integrator["record_end_margin_s"]),
        min_peak=float(integrator["min_peak_a"]),
        max_step_fraction=float(integrator["max_step_fraction"]),
        max_fall_duration=float(integrator["max_fall_s"]),
        detection_median_window=float(integrator["detection_median_window_s"]),
    )
    if acquisition_report is not None:
        acquisition_report["plasma_current_integrator_correction"] = _integrator_record(
            integrator,
            applied=result.applied,
            reason=result.reason,
            step_a=result.step,
            t_peak_s=result.t_peak,
            t_quench_s=result.t_quench,
            t_end_s=result.t_end,
        )
    return result.current if result.applied else ip


def _plasma_current_baseline_indices(
    time: np.ndarray, baseline_config: dict[str, Any]
) -> np.ndarray:
    x_time = np.arange(
        int(baseline_config["analysis_start"]), int(baseline_config["analysis_end"])
    )
    x_window = int(baseline_config["lookback"])
    x_base = np.arange(x_time[0] - x_window, x_time[0] + 1, dtype=int)
    x_base = x_base[(x_base >= 0) & (x_base < time.size)]
    if x_base.size < 2:
        x_base = np.arange(min(500, time.size), dtype=int)
    return x_base


def _linear_baseline_subtract(time: np.ndarray, values: np.ndarray, x_base: np.ndarray) -> np.ndarray:
    """Remove the plasma-current baseline with the canonical polyfit line.

    ``nan_policy="propagate"`` keeps this chain's historical behaviour: a NaN
    inside the window makes the whole corrected trace NaN rather than being
    skipped, as the probe and flux-loop chains do.
    """
    corrected, _ = subtract_baseline(time, values, x_base, fitting_opt="polyfit", nan_policy="propagate")
    return corrected


def _apply_fl10_windowed_compensation(
    shot: int,
    time: np.ndarray,
    ip_shot: np.ndarray,
    reference_config: dict[str, Any],
    raw_source: raw_db.RawSource | None,
) -> np.ndarray:
    """Apply the later-era (46403-47116) FL10 compensation used in place of
    the legacy full-trace subtraction: decimate/gain/offset/smooth the FL10
    reference, interpolate onto the RC03 time grid, and subtract it from
    `ip_shot` only inside the documented compensation window.
    """
    fl10_config = reference_config["fl10"]
    fl10_field = int(fl10_config["field"])
    effective_resistance = float(reference_config["effective_resistance_ohm"])

    fl10_time, raw_fl10 = raw_db.require_signal(
        _safe_vest_load(shot, fl10_field, raw_source),
        shot=shot,
        field=fl10_field,
        signal_name="plasma-current FL10 reference (windowed compensation)",
    )

    shifted_time = fl10_time + float(fl10_config["time_offset_s"])
    decimate_factor = int(fl10_config["decimate_factor"])
    # MATLAB `decimate(temp2, 10)` defaults to an order-8 Chebyshev type I
    # filter, which is exactly what scipy's default `ftype="iir"` builds.
    decimated_flux = (
        signal.decimate(raw_fl10, decimate_factor) if decimate_factor > 1 else raw_fl10
    )
    decimated_time = shifted_time[::decimate_factor][: decimated_flux.size]

    # FL10 raw signal is a loop VOLTAGE here (never integrated), so the
    # divisor must be in ohms for the result to be a current -- see
    # `vest_flux_loop_voltage` for the integrated flux path.
    ip_ref = decimated_flux * float(fl10_config["gain_numerator"]) / effective_resistance

    # Donor: `ipRef = ipRef - polyval(polyfit(time2(1), ipRef(175), 1), time2)`
    # (`vest_ip.m`). That is a degree-1 fit through a single (x, y) point, so
    # it is rank deficient. MATLAB solves it as V\y on the 1x2 Vandermonde
    # [x 1] via QR with column pivoting, which selects the larger-magnitude
    # column -- the constant column, since x = time2(1) ~ 0.26 < 1. The fit
    # therefore has zero slope and evaluates to the constant ipRef(175), so
    # this reduces to subtracting that single sample. Both the mechanism and
    # the evident intent agree, but this was reasoned from the source rather
    # than executed in MATLAB; the pinning test guards the convention.
    # `reference_offset_index` indexes the *decimated* array, as in the donor.
    offset_index = int(fl10_config["reference_offset_index"]) - 1  # 1-based -> 0-based
    offset_index = min(max(offset_index, 0), ip_ref.size - 1)
    ip_ref = ip_ref - ip_ref[offset_index]

    # Donor: `ipRef = smoothdata(ipRef, 10)`. Read strictly, smoothdata's
    # two-argument form takes a *dimension*, not a window length, so passing
    # 10 for a vector smooths along a singleton dimension and returns the
    # input unchanged -- i.e. the donor line is a no-op, and VAFT's legacy
    # `mode: subtract` path likewise applies no smoothing. The issue text
    # reads it as an intended 10-sample moving average, so the span stays
    # configurable: set `smooth_span: 1` to reproduce the donor literally.
    smooth_span = int(fl10_config["smooth_span"])
    ip_ref = smooth(ip_ref, smooth_span)

    # Donor uses `interp1(..., 'linear', 0)`: zero outside the FL10 record,
    # not edge-clamped as numpy would default to.
    # anti-alias: ip_ref is already on the decimated grid -- signal.decimate
    # above applied the Chebyshev low-pass -- so this only re-times it.
    ip_ref_interp = np.interp(time, decimated_time, ip_ref, left=0.0, right=0.0)

    window_start, window_end = (float(bound) for bound in fl10_config["subtract_window"])
    mask = (time >= window_start) & (time <= window_end)

    compensated = ip_shot.copy()
    compensated[mask] = ip_shot[mask] - ip_ref_interp[mask]
    return compensated


def _compensate_and_sign(
    shot: int,
    time: np.ndarray,
    x_base: np.ndarray,
    reference_config: dict[str, Any],
    sign_config: dict[str, Any],
    raw_source: raw_db.RawSource | None,
    *ip_shots: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """The shot-era FL10 compensation and sign, applied to each baseline-subtracted trace.

    The first trace is processed exactly as the single-trace chain always has;
    the FL10 record is loaded once and its term reused for the rest.
    """
    mode = reference_config.get("mode", "subtract")
    if mode == "disabled":
        # Shot >= 47117: the inboard limiter is carbon, so FL10 no longer
        # tracks an induced limiter current (see the `reference` revisions
        # in vest.yaml) and must not affect the resulting plasma current.
        return tuple(trace * float(sign_config["multiply"]) for trace in ip_shots)

    if mode == "subtract_fl10_windowed":
        # Shots 46403-47116: later-era FL10 acquisition path,
        # subtracted only inside the documented compensation window.
        compensated = _apply_fl10_windowed_compensation(
            shot, time, ip_shots[0], reference_config, raw_source
        )
        # The windowed compensation is a subtraction, so the same term
        # applies to every candidate trace without reloading FL10.
        term = ip_shots[0] - compensated
        ip_shots = (compensated,) + tuple(trace - term for trace in ip_shots[1:])
        return tuple(trace * float(sign_config["multiply"]) for trace in ip_shots)

    # Legacy full-trace baseline-matched subtraction (the default mode).
    x_flux_loop = int(reference_config["field"])
    effective_resistance = float(reference_config["effective_resistance_ohm"])
    flux_time, raw_flux = raw_db.require_signal(
        _safe_vest_load(shot, x_flux_loop, raw_source),
        shot=shot,
        field=x_flux_loop,
        signal_name="plasma-current flux compensation",
    )
    if flux_time.size != time.size or not np.allclose(flux_time, time):
        # anti-alias: cross-channel alignment between two Rogowski/flux-loop
        # records on the same DAQ; no rate change, and the guard above makes
        # the matching case a no-op.
        raw_flux = np.interp(time, flux_time, raw_flux)

    # `raw_flux` is FL10's loop VOLTAGE, deliberately not integrated:
    # V / R gives the current-equivalent reference subtracted from the
    # Rogowski measurement.  Dividing by an inductance instead would give
    # A/s, which is not subtractable from a current.
    #
    # The subtracted quantity is a proxy for the induced current in the
    # tungsten limiter surrounding the CS wall -- not a general vessel
    # eddy current: the plasma-current channel is the INNER Rogowski coil.
    # See vest.yaml; the method for computing that effective current is
    # under revision as of 2026-09-01.
    ip_ref = raw_flux * float(reference_config["flux_gain"]) / effective_resistance
    ip_ref = _linear_baseline_subtract(time, ip_ref, x_base)
    return tuple((trace - ip_ref) * float(sign_config["multiply"]) for trace in ip_shots)


def vest_plasma_rogowski_current(
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the calibration-only plasma-current Rogowski sensor current [A].

    This is the sensor-level physical quantity: the channel calibration and
    shot-era gain have been applied, but not the baseline removal, the FL10
    compensation, or the shot-era sign convention that together turn it into
    the plasma-current estimate.  It is the single definition of the Rogowski
    calibration used by both :func:`vfit_plasma_current` and the
    ``magnetics.rogowski_coil[0].current`` mapping.
    """
    config, _, _, _ = _plasma_processing_for_shot(shot)
    plasma_field = int(config["source"]["field"])
    time, raw_ip = raw_db.require_signal(
        _safe_vest_load(shot, plasma_field, raw_source),
        shot=shot,
        field=plasma_field,
        signal_name="plasma-current Rogowski coil",
    )
    return time, calibrate_vest_signal(raw_ip, config["calibration"])


def vfit_plasma_current(
    shot: int,
    ref: int = -1,
    *,
    raw_source: raw_db.RawSource | None = None,
    acquisition_report: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the processed plasma-current waveform.

    Composition of :func:`vest_plasma_rogowski_current` with the shot-era
    baseline, FL10 compensation, and sign convention.  Where vest.yaml enables
    the analog-integrator correction (#2516), the integrator leak is undone on
    the baseline-subtracted sensor signal and the post-quench offset is removed
    from the final plasma current, both or neither: when the step is declined
    the uncorrected trace is returned. What was done is recorded in
    ``acquisition_report["plasma_current_integrator_correction"]``.  The
    reference-shot comparison (``ref``) and records with non-finite samples
    are left uncorrected, and the report says so. With a reference shot
    (``ref``), the comparison filter's declared rate is checked against the
    record and the result put in ``acquisition_report``.
    """
    config, reference_config, baseline_config, sign_config = _plasma_processing_for_shot(shot)
    plasma_field = int(config["source"]["field"])
    if ref == -1:
        time, calibrated_ip = vest_plasma_rogowski_current(shot, raw_source=raw_source)
        x_base = _plasma_current_baseline_indices(time, baseline_config)
        ip_shot = _linear_baseline_subtract(time, calibrated_ip, x_base)
        integrator = _plasma_integrator_for_shot(shot)
        if integrator is not None and not np.all(np.isfinite(ip_shot)):
            # The leak integral would carry one bad sample to the end of the
            # record, so a record with non-finite samples is left uncorrected.
            if acquisition_report is not None:
                acquisition_report["plasma_current_integrator_correction"] = (
                    _integrator_record(
                        integrator,
                        applied=False,
                        reason="non-finite samples in the record; not corrected",
                    )
                )
            integrator = None
        if integrator is None:
            if acquisition_report is not None:
                # Off for this shot's era: say so, so a record always exists.
                acquisition_report.setdefault(
                    "plasma_current_integrator_correction",
                    _integrator_record(
                        None, applied=False, reason="correction not enabled for this shot"
                    ),
                )
            (ip,) = _compensate_and_sign(
                shot, time, x_base, reference_config, sign_config, raw_source, ip_shot
            )
            return time, ip
        # The leak is a property of the analog integrator, so it is undone on
        # the sensor signal, from the start of the baseline window where the
        # offset-free output is zero, before any compensation.
        leak_free = rogowski_coil_leak_inverse(
            time, ip_shot, float(integrator["leak_tau_s"]), float(time[x_base[0]])
        )
        ip, ip_leak_free = _compensate_and_sign(
            shot, time, x_base, reference_config, sign_config, raw_source, ip_shot, leak_free
        )
        return time, _remove_quench_step(time, ip, ip_leak_free, integrator, acquisition_report)

    if acquisition_report is not None and _plasma_integrator_for_shot(shot) is not None:
        # The reference-shot comparison subtracts two raw records; the
        # integrator correction is defined on one processed record and is not
        # applied here.
        acquisition_report["plasma_current_integrator_correction"] = _integrator_record(
            _plasma_integrator_for_shot(shot),
            applied=False,
            reason="reference-shot comparison; not corrected",
        )
    reference_source = resolve_vest_diagnostic(ref, "plasma_current")
    reference_time, reference_values = raw_db.require_signal(
        _safe_vest_load(ref, int(reference_source["source"]["field"]), raw_source),
        shot=ref,
        field=int(reference_source["source"]["field"]),
        signal_name="reference plasma-current Rogowski coil",
    )
    time, shot_values = raw_db.require_signal(
        _safe_vest_load(shot, plasma_field, raw_source),
        shot=shot,
        field=plasma_field,
        signal_name="plasma-current Rogowski coil",
    )
    if reference_time.size != time.size or not np.allclose(reference_time, time):
        # anti-alias: alignment of the reference shot's Rogowski onto this
        # shot's grid, same DAQ and rate.
        reference_values = np.interp(time, reference_time, reference_values)

    comparison = config["processing"]["reference_comparison"]
    # The comparison filter is designed at the declared rate, so check it.
    acquisition = check_declared_sample_rate(
        time, comparison["sample_rate"], cutoff_hz=comparison["cutoff_frequency"]
    )
    if acquisition_report is not None:
        acquisition_report["plasma_current_reference_comparison"] = acquisition
    if acquisition.fatal:
        raise AcquisitionInconsistencyError(
            f"shot {shot}: Ip reference comparison filter cannot be applied: {acquisition.reason}"
        )
    taps = signal.firwin(
        int(comparison["taps"]), float(comparison["cutoff_frequency"]),
        pass_zero="lowpass", fs=float(comparison["sample_rate"]),
    )
    plasma_current = -(
        calibrate_vest_signal(shot_values, config["calibration"])
        - calibrate_vest_signal(reference_values, reference_source["calibration"])
    )
    baseline_index = min(int(comparison["baseline_index"]), plasma_current.size - 1)
    plasma_current = plasma_current - plasma_current[baseline_index]
    # Zero-phase, as the donor's vest_ip_with_ref.m filtfilt.
    return time, apply_fir_filter(taps, plasma_current)


def _diamagnetic_config(shot: int) -> dict[str, Any]:
    """Resolve the shot-era diamagnetic-Rogowski configuration from `vest.yaml`."""
    return resolve_vest_diagnostic(shot, "diamagnetic_flux")


def diamagnetic_field_for_shot(shot: int) -> int | None:
    """The raw field carrying the diamagnetic (TF Rogowski) signal, or ``None``.

    ``None`` when `vest.yaml` records no usable sensor for the shot -- none
    installed yet, or a known fault period (the channel history was re-derived
    from the raw archive; record: #993).
    """
    source = _diamagnetic_config(shot).get("source")
    if not source or source.get("field") is None:
        return None
    return int(source["field"])


def _diamagnetic_field(shot: int, signal_name: str) -> int:
    """Like :func:`diamagnetic_field_for_shot`, raising where there is none."""
    field_code = diamagnetic_field_for_shot(shot)
    if field_code is None:
        reason = _diamagnetic_config(shot).get("unavailable_reason") or (
            "vest.yaml records no diamagnetic sensor for this shot"
        )
        raise raw_db.RawSignalUnavailableError(
            shot, "diamagnetic", str(reason), signal_name=signal_name
        )
    return field_code


def _saturation_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(start, stop)`` index pairs for each saturated run."""
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.concatenate(([indices[0]], indices[breaks + 1]))
    stops = np.concatenate((indices[breaks], [indices[-1]]))
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def _diamagnetic_saturation_report(
    shot: int,
    field_code: int,
    time: np.ndarray,
    mask: np.ndarray,
    limits: Mapping[str, Any],
    *,
    plasma_start: float | None = None,
    plasma_end: float | None = None,
    repaired: bool = False,
) -> dict[str, Any]:
    """Summarise which samples sat at the acquisition rail, and where."""
    runs = _saturation_runs(mask)
    n_saturated = int(mask.sum())
    in_window = 0
    if plasma_start is not None and plasma_end is not None and n_saturated:
        window = (time >= float(plasma_start)) & (time <= float(plasma_end))
        in_window = int(np.count_nonzero(mask & window))

    if n_saturated == 0:
        reason = "no sample reached the acquisition limit"
    elif not repaired:
        reason = f"{n_saturated} samples at the acquisition limit, not repaired"
    elif in_window:
        reason = (
            f"{n_saturated} samples reconstructed at the acquisition limit, "
            f"{in_window} of them inside the plasma window"
        )
    else:
        reason = (
            f"{n_saturated} samples reconstructed at the acquisition limit, "
            "none inside the plasma window"
        )

    return {
        "shot": int(shot),
        "field": int(field_code),
        "clip_values": [float(v) for v in limits.get("values", ())],
        "tolerance": float(limits["tolerance"]) if "tolerance" in limits else None,
        "n_samples": int(time.size),
        "n_saturated": n_saturated,
        "n_intervals": len(runs),
        "longest_run": max((b - a + 1 for a, b in runs), default=0),
        "first_time": float(time[runs[0][0]]) if runs else None,
        "last_time": float(time[runs[-1][1]]) if runs else None,
        "n_saturated_in_window": in_window,
        "plasma_start": None if plasma_start is None else float(plasma_start),
        "plasma_end": None if plasma_end is None else float(plasma_end),
        "repaired": bool(repaired and n_saturated),
        "reason": reason,
    }


def diamagnetic_saturation_report(
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
    plasma_start: float | None = None,
    plasma_end: float | None = None,
) -> dict[str, Any]:
    """Report acquisition-limit saturation on the diamagnetic Rogowski channel.

    Detection only -- no integration, no repair. This is the seam a validity
    mapper should call (`magnetics.rogowski_coil[:].current.validity`) so
    that saturation is detected in exactly one place.
    """
    config = _diamagnetic_config(shot)
    field_code = _diamagnetic_field(shot, "diamagnetic flux")
    limits = config["processing"]["saturation_repair"]
    temp_time, raw_values = raw_db.require_signal(
        _safe_vest_load(shot, field_code, raw_source),
        shot=shot,
        field=field_code,
        signal_name="diamagnetic flux",
    )
    mask = detect_clipped_samples(
        raw_values, clip_values=limits["values"], tolerance=float(limits["tolerance"])
    )
    return _diamagnetic_saturation_report(
        shot,
        field_code,
        temp_time,
        mask,
        limits,
        plasma_start=plasma_start,
        plasma_end=plasma_end,
        repaired=False,
    )


def vest_diamagnetic_rogowski_current(
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the calibrated hi-sensitivity TF-current Rogowski signal [A].

    This is the sensor-level quantity feeding the diamagnetic-flux
    calculation, before the reference-waveform subtraction that produces
    ``delta_i_tf``. ``delta_i_tf`` depends on the chosen plasma interval, so it
    is this signal that is stored as ``magnetics.rogowski_coil[1].current``.

    It reads the same `diamagnetic_flux` configuration and applies the same
    `repair_clipped_interval` primitive as
    :func:`vest_diamagnetic_flux_detailed`, so the stored sensor current is the
    waveform the flux is actually derived from -- repair of the +-5 V
    acquisition clipping included. It stops at the first integration rather than running the
    full triple-integration chain, and `test_rogowski_coil_mapping` pins the
    two against each other so the shared expression cannot drift.
    """
    config = _diamagnetic_config(shot)
    processing = config["processing"]
    limits = processing["saturation_repair"]
    field_code = _diamagnetic_field(shot, "diamagnetic hi-sensitivity TF Rogowski coil")

    time, raw_values = raw_db.require_signal(
        _safe_vest_load(shot, field_code, raw_source),
        shot=shot,
        field=field_code,
        signal_name="diamagnetic hi-sensitivity TF Rogowski coil",
    )
    repaired, _ = repair_clipped_interval(
        time,
        raw_values,
        clip_value=limits["values"],
        tolerance=float(limits["tolerance"]),
        return_mask=True,
    )
    rogo_gain = -1 / float(processing["rogowski_shunt"])
    integrated = cumtrapz_compat(repaired, x=time, initial=0.0) * rogo_gain
    return np.asarray(time, dtype=float), np.asarray(integrated, dtype=float)


def vest_diamagnetic_flux_detailed(
    shot: int,
    plasma_start: float,
    plasma_end: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    with_stages: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute the diamagnetic flux waveform and report input saturation.

    The raw Rogowski voltage is integrated three times on the way to
    `magnetics.diamagnetic_flux`, so a sample pinned at the acquisition rail is
    a known underestimate whose error does not average out. Saturated samples
    are reconstructed with the shared `repair_clipped_interval` primitive
    before any integration, and the outcome is returned rather than discarded.

    With ``with_stages=True`` the report also carries a ``"stages"`` mapping of
    the measured and intermediate waveforms, so the effect of the repair can be
    inspected at each integration without reimplementing the chain elsewhere.
    """
    config = _diamagnetic_config(shot)
    field_code = _diamagnetic_field(shot, "diamagnetic flux")
    processing = config["processing"]
    limits = processing["saturation_repair"]
    temp_time, raw_values = raw_db.require_signal(
        _safe_vest_load(shot, field_code, raw_source),
        shot=shot,
        field=field_code,
        signal_name="diamagnetic flux",
    )

    measured_values = np.asarray(raw_values, dtype=float).copy()
    # A SignalRepairError propagates deliberately: fabricating a waveform
    # would be worse than reporting that it is unrecoverable (cf. PF6 in
    # `vaft/machine_mapping/pf_active.py`).
    raw_values, saturated = repair_clipped_interval(
        temp_time,
        raw_values,
        clip_value=limits["values"],
        tolerance=float(limits["tolerance"]),
        return_mask=True,
    )
    report = _diamagnetic_saturation_report(
        shot,
        field_code,
        temp_time,
        saturated,
        limits,
        plasma_start=plasma_start,
        plasma_end=plasma_end,
        repaired=True,
    )
    if report["n_saturated_in_window"]:
        warnings.warn(
            f"Shot {shot}: the diamagnetic Rogowski channel (field {field_code}) "
            f"saturated at its acquisition limit on {report['n_saturated_in_window']} "
            "samples inside the plasma window; the reconstructed waveform there is "
            "an interpolation, not a measurement.",
            RuntimeWarning,
            stacklevel=2,
        )

    tf_circuit = processing["tf_circuit"]
    turn_tf = float(tf_circuit["turns"])
    ind_tf = float(tf_circuit["inductance"])
    res_tf = float(tf_circuit["resistance"])
    cap_tf = float(tf_circuit["capacitance"])
    rogo_gain = -1 / float(processing["rogowski_shunt"])

    integrated = cumtrapz_compat(raw_values, x=temp_time, initial=0.0) * rogo_gain
    start_index = int(np.argmin(np.abs(temp_time - plasma_start)))
    end_index = int(np.argmin(np.abs(temp_time - plasma_end)))
    # A window past the record is anchored at the record's end: said in the
    # report and the method_name rather than left to look like the light's offset.
    report["window_clipped_to_record"] = bool(
        float(plasma_start) < float(temp_time[0]) or float(plasma_end) > float(temp_time[-1])
    )
    if end_index <= start_index:
        empty = np.zeros(temp_time.size, dtype=float)
        if with_stages:
            report["stages"] = {
                "time": temp_time,
                "raw": measured_values,
                "raw_repaired": raw_values,
                "saturated": saturated,
                "integrated": integrated,
                "delta_i_tf": empty,
                "flux": empty,
            }
        return temp_time, empty, report

    # anti-alias: gap-bridging on the record's own timebase -- the target grid
    # IS temp_time, so there is no rate change.
    ref_signal = np.interp(
        temp_time,
        np.concatenate((temp_time[: start_index + 1], temp_time[end_index:])),
        np.concatenate((integrated[: start_index + 1], integrated[end_index:])),
    )
    delta_i_tf = integrated - ref_signal

    cum1 = cumtrapz_compat(delta_i_tf, x=temp_time, initial=0.0)
    cum2 = cumtrapz_compat(cum1, x=temp_time, initial=0.0)
    dia_flux = ind_tf / turn_tf * delta_i_tf + res_tf / turn_tf * cum1 + 1 / cap_tf / turn_tf * cum2

    # The straight line through the flux at the window's two ends, written out:
    # `np.polyfit` on two points solves it by LAPACK least squares, whose last
    # bits differ between BLAS builds -- and `dia_flux - baseline` cancels to
    # the 1e-18 Wb level at the window edges, so the packaged samples stopped
    # reproducing on CI (Linux/Windows) what macOS had written.
    t0, t1 = temp_time[start_index], temp_time[end_index]
    f0, f1 = dia_flux[start_index], dia_flux[end_index]
    baseline = f0 + (f1 - f0) * ((temp_time - t0) / (t1 - t0))
    baseline[: start_index + 1] = 0.0

    # Signed as the donor's `DiaFlux - Baseline2` (VEST_DiamagneticFlux.m) and
    # as EFIT's cdflux = integral (B_t - B_tv) dA: positive for a paramagnetic
    # plasma.  The factor 1000 reproduces the donor's scale, which
    # integrates per sample in milliseconds; the port once also negated it,
    # which the donor never did.
    dia_flux_final = DIAMAGNETIC_FLUX_SCALE * (dia_flux - baseline)
    dia_flux_final[end_index:] = 0.0
    if with_stages:
        report["stages"] = {
            "time": temp_time,
            "raw": measured_values,
            "raw_repaired": raw_values,
            "saturated": saturated,
            "integrated": integrated,
            "delta_i_tf": delta_i_tf,
            "flux": dia_flux_final,
        }
    return temp_time, dia_flux_final, report


def vest_diamagnetic_flux(
    shot: int,
    plasma_start: float,
    plasma_end: float,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the corrected diamagnetic flux waveform.

    Thin wrapper over `vest_diamagnetic_flux_detailed` for callers that do not
    need the saturation report.
    """
    time, flux, _ = vest_diamagnetic_flux_detailed(
        shot, plasma_start, plasma_end, raw_source=raw_source
    )
    return time, flux


def _equilibrium_magnetics_window_for_shot(shot: int) -> dict[str, Any]:
    """Resolve the shot-era equilibrium-magnetics acquisition policy from vest.yaml."""
    config = resolve_vest_diagnostic(shot, "equilibrium_magnetics")
    window = config["processing"]["window"]
    return resolve_shot_revisions(
        {key: value for key, value in window.items() if key != "revisions"},
        window.get("revisions"),
        shot,
        context="VEST equilibrium_magnetics window",
    )


def equilibrium_magnetics_processing_config(shot: int) -> VestMagneticsProcessingConfig:
    """Build the processing config for *shot* from its resolved vest.yaml era."""
    window = _equilibrium_magnetics_window_for_shot(shot)
    flux_window = window.get("flux_baseline_window")
    flux_samples = window.get("flux_baseline_samples")
    allow_zero_fallback = window.get("allow_zero_fallback", False)
    return VestMagneticsProcessingConfig(
        window_override=(
            int(window["index_start"]),
            int(window["index_end"]),
            int(window["probe_baseline_end"]),
        ),
        flux_baseline_window=(
            None if flux_window is None else (float(flux_window[0]), float(flux_window[1]))
        ),
        flux_baseline_samples=None if flux_samples is None else int(flux_samples),
        daq_mode=str(window["daq_mode"]),
        allow_zero_fallback=bool(allow_zero_fallback),
    )


def vfit_equilibrium_magnetics_detailed(
    shot: int,
    indices: list[int] | np.ndarray | None = None,
    processing_config: VestMagneticsProcessingConfig | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
    allow_missing_channels: bool = False,
    allow_zero_fallback: bool | None = None,
    acquisition_report: dict | None = None,
) -> VestEquilibriumMagneticsResult:
    """Process magnetics channels, keeping native flux-loop terminal voltages.

    Shot-era resolution is identical to `vfit_equilibrium_magnetics`: an
    explicit ``processing_config`` wins, otherwise the era policy comes from
    ``vest.yaml``. ``acquisition_report`` collects each probe's
    declared-versus-observed sample-rate check.
    """
    require_supported_magnetics_geometry(int(shot))
    config = (
        processing_config
        if processing_config is not None
        else equilibrium_magnetics_processing_config(int(shot))
    )
    return vest_equilibrium_magnetics_detailed(
        int(shot),
        [dict(channel) for channel in magnetics_wiring_for_shot(int(shot)).channels],
        lambda source_shot, field: _safe_vest_load(source_shot, field, raw_source),
        indices=indices,
        config=config,
        allow_missing=allow_missing_channels,
        allow_zero_fallback=allow_zero_fallback,
        acquisition_report=acquisition_report,
    )


def vfit_equilibrium_magnetics(
    shot: int,
    indices: list[int] | np.ndarray | None = None,
    processing_config: VestMagneticsProcessingConfig | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
    allow_missing_channels: bool = False,
    allow_zero_fallback: bool | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Process magnetic probe and flux-loop data using VAFT process helpers.

    An explicitly supplied ``processing_config`` still wins, preserving the
    existing override path used for parameter scans; otherwise the shot-era
    policy is resolved from ``vest.yaml``.
    """
    result = vfit_equilibrium_magnetics_detailed(
        shot,
        indices,
        processing_config,
        raw_source=raw_source,
        allow_missing_channels=allow_missing_channels,
        allow_zero_fallback=allow_zero_fallback,
    )
    return result.time, result.flux_loops, result.probes


def _set_magnetics_properties(ods: object) -> None:
    set_path(ods, "magnetics.ids_properties.comment", "magnetics config from vest_magnetics")
    set_path(ods, "magnetics.ids_properties.homogeneous_time", 1)


def _set_magnetics_time(ods: object, target_time: np.ndarray) -> None:
    target = np.asarray(target_time, dtype=float)
    if path_exists(ods, "magnetics.time"):
        existing = np.asarray(get_path(ods, "magnetics.time"), dtype=float)
        if existing.shape != target.shape or not np.array_equal(existing, target):
            raise ValueError(
                "magnetics.time already exists with a different timebase; "
                "map signals together or use matching tstart/tend/dt settings"
            )
        return
    set_path(ods, "magnetics.time", target)


def _populate_flux_loop_static(ods: object) -> None:
    for record in resolve_equilibrium_magnetics_sensors(None):
        if record.kind != FLUX_LOOP_KIND:
            continue
        path = f"magnetics.flux_loop.{record.kind_index}"
        set_path(ods, f"{path}.name", record.name)
        set_path(ods, f"{path}.identifier", record.name)
        set_path(ods, f"{path}.position.0.r", record.r)
        set_path(ods, f"{path}.position.0.z", record.z)


def _equilibrium_probe_phi(r: float, z: float, name: str) -> float | None:
    """The IMAS toroidal angle of an equilibrium poloidal probe, or ``None``.

    The three families the layout figure distinguishes -- inboard, side and
    outboard -- are the same three the EFIT k-file writer already submits
    constraints by, so the existing ``INBOARD_PROBE_MAX_R`` /
    ``SIDE_PROBE_MIN_ABS_Z`` / ``OUTBOARD_PROBE_MIN_R`` boundaries classify a
    probe and :data:`EQUILIBRIUM_PROBE_CLOCK` places it.

    A probe matching no family gets **no** ``phi`` at all.  Writing 0.0 there
    would state a toroidal position the machine
    description does not have -- and 0.0 is a real place (12 o'clock), so a
    reader cannot tell the placeholder from a measurement.
    """
    if abs(z) > SIDE_PROBE_MIN_ABS_Z:
        family = "side"
    elif r < INBOARD_PROBE_MAX_R:
        family = "inboard"
    elif r > OUTBOARD_PROBE_MIN_R:
        family = "outboard"
    else:
        logger.warning(
            "b_field_pol_probe %s at (r=%.4f, z=%.4f) matches no known toroidal "
            "family; leaving position.phi unwritten", name, r, z,
        )
        return None
    return port_toroidal_angle(EQUILIBRIUM_PROBE_CLOCK[family])


def _populate_probe_static(ods: object, shot: int = 0) -> None:
    # A record's name is the DAQ label of the raw field it reads, so it labels
    # the channel a position reads. For a discharge that is the shot's wiring;
    # the era inventory (shot 0) keeps the 2409 labels the registry
    # lists.
    probe_index = 0
    for record in resolve_equilibrium_magnetics_sensors(int(shot) if shot else None):
        if record.kind != PROBE_KIND:
            continue
        name = record.name
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.name", name)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.identifier", name)
        r = record.r
        z = record.z
        phi = _equilibrium_probe_phi(r, z, name)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.r", r)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.z", z)
        if phi is not None:
            set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.phi", phi)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.length", PROBE_LENGTH)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.poloidal_angle", POLOIDAL_ANGLE)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.type.index", MIRNOV_TYPE_INDEX)
        probe_index += 1

    for channel in toroidal_mirnov_reference_channels(shot):
        name = str(channel["name"])
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.name", name)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.identifier", f"{name}:phase_reference")
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.r", float(channel["r"]))
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.z", float(channel["z"]))
        phi = port_toroidal_angle(float(channel["clock"]))
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.phi", phi)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.length", PROBE_LENGTH)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.poloidal_angle", POLOIDAL_ANGLE)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.type.index", MIRNOV_TYPE_INDEX)
        probe_index += 1


def _populate_fluctuation_mirnov_static(ods: object, shot: int = 0) -> None:
    """Append the 45/135/225 deg outboard fluctuation-Mirnov array.

    Continues the existing ``b_field_pol_probe`` index sequence so equilibrium
    probe ordering/indices are never shifted. Only called for shots at or
    after ``FLUCTUATION_MIRNOV_FIRST_SHOT``, since these probes are not
    physically wired before that shot.
    """
    probe_index = path_count(ods, "magnetics.b_field_pol_probe")
    for channel in _load_fluctuation_mirnov_channels(int(shot)):
        identifier = str(channel["identifier"])
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.name", identifier)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.identifier", identifier)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.r", OUTBOARD_MIRNOV_MAJOR_RADIUS)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.z", float(channel["z"]))
        # ``toroidal_angle_deg`` is the VEST *clock* angle the identifier
        # carries (``OutMirnov_45_L1-01`` is at 45 deg of clock angle, i.e.
        # 1:30).  It is clockwise-positive, so it is negated on the way into
        # the IDS rather than written through as if it were phi.
        phi = clock_angle_to_toroidal_angle(float(channel["toroidal_angle_deg"]))
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.position.phi", phi)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.length", PROBE_LENGTH)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.poloidal_angle", POLOIDAL_ANGLE)
        set_path(ods, f"magnetics.b_field_pol_probe.{probe_index}.type.index", MIRNOV_TYPE_INDEX)
        probe_index += 1


def _map_fluctuation_mirnov_voltage(
    ods: object,
    shot: int,
    *,
    start_index: int,
    raw_source: raw_db.RawSource | None = None,
    tstart: float | None = None,
    tend: float | None = None,
) -> None:
    """Populate native-rate raw voltage for the fluctuation-Mirnov array.

    ``start_index`` must match the first index written by
    :func:`_populate_fluctuation_mirnov_static`. Mirrors
    :func:`vfit_mirnov_raw_dynamic`'s crop-without-resample policy. Only
    called for shot >= ``FLUCTUATION_MIRNOV_FIRST_SHOT``.
    """
    probe_index = start_index
    for channel in _load_fluctuation_mirnov_channels(int(shot)):
        time, data, validity = _raw_time_data_with_validity(shot, int(channel["field"]), raw_source)
        if validity == 0:
            time, data = _crop_native_window(time, data, tstart=tstart, tend=tend)
        _set_voltage_signal(ods, f"magnetics.b_field_pol_probe.{probe_index}", time, data, validity)
        probe_index += 1


def _populate_limiter_shunt_static(ods: object) -> None:
    """Populate electrical limiter monitors without inventing endpoint geometry."""
    for index, channel in enumerate(LIMITER_SHUNT_CHANNELS):
        base_path = f"magnetics.shunt.{index}"
        set_path(ods, f"{base_path}.name", str(channel["name"]))
        set_path(ods, f"{base_path}.identifier", str(channel["identifier"]))
        set_path(ods, f"{base_path}.resistance", LIMITER_SHUNT_RESISTANCE)


def vfit_magnetics_static(ods: object, shot: int = 0) -> None:
    """Populate static magnetics metadata from the ``vest.yaml`` sensor registry.

    Probe and flux-loop names, positions and order come from
    :func:`~vaft.machine_mapping.magnetics_registry.resolve_equilibrium_magnetics_sensors`;
    the phase-reference Mirnovs from the ``toroidal_mirnov_reference`` block,
    and the limiter shunts from :data:`LIMITER_SHUNT_CHANNELS`. The
    fluctuation-Mirnov array is not part of this static set: the dynamic
    mapper appends it for shots that have it.

    ``shot`` gates the hardware that did not exist for the whole campaign: the
    phase-reference Mirnov channels stop after
    :data:`TOROIDAL_MIRNOV_REFERENCE_LAST_SHOT`.  ``shot=0`` means the
    inventory, un-gated, which is what a caller describing the machine rather
    than a discharge wants.
    """
    _set_magnetics_properties(ods)
    _populate_flux_loop_static(ods)
    _populate_probe_static(ods, shot)
    _populate_limiter_shunt_static(ods)


def vfit_mirnov_raw_dynamic(
    ods: object,
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
    tstart: float | None = None,
    tend: float | None = None,
) -> None:
    """Populate raw Mirnov voltage traces at their native acquisition timebase.

    When an analysis window is supplied, samples are cropped to
    ``tstart <= time < tend`` without interpolation or downsampling.
    """
    probe_index = 0
    for record in resolve_equilibrium_magnetics_sensors(int(shot)):
        if record.kind != PROBE_KIND:
            continue
        time, data, validity = _raw_time_data_with_validity(shot, record.field_code, raw_source)
        if validity == 0:
            time, data = _crop_native_window(time, data, tstart=tstart, tend=tend)
        _set_voltage_signal(ods, f"magnetics.b_field_pol_probe.{probe_index}", time, data, validity)
        probe_index += 1

    for channel in toroidal_mirnov_reference_channels(shot):
        time, data, validity = _raw_time_data_with_validity(shot, int(channel["field_code"]), raw_source)
        if validity == 0:
            time, data = _crop_native_window(time, data, tstart=tstart, tend=tend)
        _set_voltage_signal(ods, f"magnetics.b_field_pol_probe.{probe_index}", time, data, validity)
        probe_index += 1


def _baseline_correct_limiter_voltage(
    time: np.ndarray, data: np.ndarray
) -> np.ndarray | None:
    """Remove the robust 0.0--0.2 s pre-plasma baseline from a shunt voltage."""
    start, end = LIMITER_SHUNT_BASELINE_WINDOW
    time_array = np.asarray(time, dtype=float)
    data_array = np.asarray(data, dtype=float)
    samples = data_array[(time_array >= start) & (time_array < end)]
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return None
    return data_array - np.median(samples)


def vfit_limiter_shunts_dynamic(
    ods: object,
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Map baseline-corrected limiter-monitor voltages at their native timebase.

    Stored voltage divided by ``magnetics.shunt[].resistance`` reconstructs
    Pearson Model 411 monitor current under VAFT's effective-V/I convention.
    """
    for index, channel in enumerate(LIMITER_SHUNT_CHANNELS):
        time, data, validity = _raw_time_data_with_validity(
            shot, int(channel["field_code"]), raw_source
        )
        if validity == 0:
            corrected = _baseline_correct_limiter_voltage(time, data)
            if corrected is None:
                time = np.array([], dtype=float)
                data = np.array([], dtype=float)
                validity = -2
            else:
                data = corrected
        _set_voltage_signal(ods, f"magnetics.shunt.{index}", time, data, validity)


def _map_flux_loops(
    ods: object,
    context: _MagneticsContext,
    *,
    tstart: float | None = None,
    tend: float | None = None,
    clip_to_source: bool = False,
) -> None:
    """Map flux-loop terminal voltage and integrated flux.

    The processing chain is kept explicit and quantity-specific::

        raw DAQ waveform
            -> channel calibration / sign convention
            -> magnetics.flux_loop[i].voltage   (native acquisition timebase,
                                                 cropped to [tstart, tend))
            -> time integration + linear baseline removal
            -> magnetics.flux_loop[i].flux      (canonical magnetics.time grid)

    So ``flux.data = -integral(voltage dt) - 2*pi*baseline``: integrating the
    stored voltage reproduces the stored flux up to the removed linear
    baseline term. Voltage is never reconstructed by differentiating flux, and
    voltage validity is independent of the presence of processed flux.
    """
    _set_magnetics_time(ods, context.target_time)
    for index, values in enumerate(context.flux_loops):
        _map_flux_loop_voltage(ods, context, index, tstart=tstart, tend=tend)
        if np.asarray(values).size < 2:
            continue
        data = _interpolate_signal(
            context.target_time, context.source_time, values, clip_to_source=clip_to_source
        ) * 2 * math.pi
        set_path(ods, f"magnetics.flux_loop.{index}.flux.time", context.target_time)
        set_path(ods, f"magnetics.flux_loop.{index}.flux.data", data)


def _map_flux_loop_voltage(
    ods: object,
    context: _MagneticsContext,
    index: int,
    *,
    tstart: float | None = None,
    tend: float | None = None,
) -> None:
    """Store one calibrated pre-integration flux-loop voltage at native rate."""
    if index < len(context.flux_loop_voltage):
        native_time = np.asarray(context.flux_loop_voltage_time[index], dtype=float)
        native_data = np.asarray(context.flux_loop_voltage[index], dtype=float)
    else:
        native_time = np.array([], dtype=float)
        native_data = np.array([], dtype=float)

    if native_time.size < 2 or native_time.shape != native_data.shape:
        _set_voltage_signal(
            ods,
            f"magnetics.flux_loop.{index}",
            np.array([], dtype=float),
            np.array([], dtype=float),
            -2,
        )
        return

    time, data = _crop_native_window(native_time, native_data, tstart=tstart, tend=tend)
    validity = 0 if data.size else -2
    _set_voltage_signal(ods, f"magnetics.flux_loop.{index}", time, data, validity)


# Sensor slots in `magnetics.rogowski_coil`.  Fixed so a shot missing one
# sensor never shifts the other's index.
_ROGOWSKI_PLASMA_CURRENT = 0
_ROGOWSKI_DIAMAGNETIC_TF = 1

# The DD enumerates only plasma(1), plasma_eddy(2), eddy(3), halo(4) and
# compound(5) for `measured_quantity`, and requires private identifiers to use
# a negative index.  The hi-sensitivity TF-current sensor is none of the five,
# so it takes a private index rather than being misfiled as one of them.
_ROGOWSKI_TF_CURRENT_INDEX = -1


def _map_rogowski_coils(
    ods: object,
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
    tstart: float | None = None,
    tend: float | None = None,
) -> None:
    """Map the two physical VEST Rogowski sensors.

    VEST processes two Rogowski coils but previously stored only what they were
    processed *into*.  Both are now represented as measurements in their own
    right, at the sensor level, with the derived quantities left untouched::

        plasma-current Rogowski
            -> magnetics.rogowski_coil[0].current   (calibration only)
            -> baseline removal, FL10 compensation, shot-era sign
            -> magnetics.ip[0]

        hi-sensitivity TF-current Rogowski
            -> magnetics.rogowski_coil[1].current   (integration + calibration)
            -> reference-waveform subtraction (delta_i_tf)
            -> magnetics.diamagnetic_flux[0]

    The stored current is the sensor-level quantity in both cases, never the
    processing intermediate and never reconstructed from the derived product.
    Currents keep their native acquisition timebase, cropped to the analysis
    window, exactly as the flux-loop and Mirnov voltages do.
    """
    # The quality verdict needs the full record (the quiet stretches lie outside
    # the analysis window the stored current is cropped to), so the loader keeps
    # what it read for the validity callable instead of reading it twice.
    plasma_record: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def load_plasma_rogowski() -> tuple[np.ndarray, np.ndarray]:
        plasma_record["native"] = vest_plasma_rogowski_current(shot, raw_source=raw_source)
        return plasma_record["native"]

    _map_one_rogowski_coil(
        ods,
        _ROGOWSKI_PLASMA_CURRENT,
        name="Plasma-current Rogowski coil",
        identifier="rogowski_coil:plasma_current",
        measured_name="plasma_eddy",
        measured_index=2,
        measured_description=(
            "Currents linked by the inner plasma-current Rogowski contour, "
            "before the FL10 compensation that subtracts a proxy for the "
            "induced current in the tungsten limiter around the CS wall"
        ),
        loader=load_plasma_rogowski,
        # Calibration only, no reconstruction. What can be asserted is whether
        # the sensor records a current at all: hundreds of kA outside the
        # discharge window cannot be one, and is the only evidence
        # categorical enough to fail the channel.
        validity=lambda _n: _plasma_rogowski_validity(plasma_record["native"]),
        tstart=tstart,
        tend=tend,
    )
    _map_one_rogowski_coil(
        ods,
        _ROGOWSKI_DIAMAGNETIC_TF,
        name="Diamagnetic hi-sensitivity TF-current Rogowski coil",
        identifier="rogowski_coil:diamagnetic_tf_current",
        measured_name="tf_coil_current",
        measured_index=_ROGOWSKI_TF_CURRENT_INDEX,
        measured_description=(
            "Toroidal-field coil current measured by the high-sensitivity "
            "Rogowski coil used as the input to the diamagnetic-flux "
            "diagnostic; a private identifier because the DD enumeration "
            "covers only plasma, plasma_eddy, eddy, halo and compound sensors"
        ),
        loader=lambda: vest_diamagnetic_rogowski_current(shot, raw_source=raw_source),
        validity=lambda _n: _diamagnetic_current_validity(shot, raw_source),
        tstart=tstart,
        tend=tend,
    )


def _plasma_rogowski_validity(native: tuple[np.ndarray, np.ndarray]) -> int:
    """Whole-record validity of the plasma-current Rogowski.

    Imported here rather than at module scope: the mapping layer otherwise has
    no dependency on ``vaft.validation``, and this keeps it that way at import.
    """
    from vaft.validation.plasma_current import assess_plasma_rogowski

    return assess_plasma_rogowski(*native).validity


def _diamagnetic_current_validity(
    shot: int, raw_source: raw_db.RawSource | None
) -> int:
    """Validity for the diamagnetic sensor current, honest about repair.

    ``0`` only when no sample sat at the acquisition rail. Otherwise ``1``
    ("valid from manual/automated processing but with a caveat" in DD terms is
    not available, so the non-zero code marks the waveform as carrying
    reconstructed samples) -- the count and extent live in
    :func:`diamagnetic_saturation_report`.
    """
    try:
        report = diamagnetic_saturation_report(shot, raw_source=raw_source)
    except (raw_db.RawSignalUnavailableError, SignalRepairError, KeyError):
        return -2
    return 0 if not report["n_saturated"] else 1


def _map_one_rogowski_coil(
    ods: object,
    index: int,
    *,
    name: str,
    identifier: str,
    measured_name: str,
    measured_index: int,
    measured_description: str,
    loader: Callable[[], tuple[np.ndarray, np.ndarray]],
    validity: Callable[[int], int],
    tstart: float | None,
    tend: float | None,
) -> None:
    """Write one Rogowski sensor, keeping its slot even when unavailable.

    Geometry (`position`, `turns_per_metre`, `area`) is deliberately left
    unset: VEST has no authoritative winding contour or turn density recorded,
    and inventing one to satisfy the schema would be worse than omitting it.
    """
    base = f"magnetics.rogowski_coil.{index}"
    set_path(ods, f"{base}.name", name)
    set_path(ods, f"{base}.identifier", identifier)
    set_path(ods, f"{base}.measured_quantity.name", measured_name)
    set_path(ods, f"{base}.measured_quantity.index", int(measured_index))
    set_path(ods, f"{base}.measured_quantity.description", measured_description)

    try:
        native_time, native_data = loader()
    except (raw_db.RawSignalUnavailableError, SignalRepairError):
        # Keep the slot so the other sensor's index never moves.
        #
        # SignalRepairError is caught here, unlike in the flux path where it
        # deliberately propagates: a caller asking for plasma current has not
        # asked for the diamagnetic channel, so an unrecoverable waveform on
        # one sensor must degrade that sensor rather than fail the whole
        # magnetics component (the clipping repair can fail on this channel).
        _set_current_signal(ods, base, np.array([], dtype=float), np.array([], dtype=float), -2)
        return

    time, data = _crop_native_window(native_time, native_data, tstart=tstart, tend=tend)
    if not data.size:
        _set_current_signal(ods, base, time, data, -2)
        return
    # A repaired sample is an interpolation, not a measurement, so a waveform
    # containing any must not be published as `validity = 0` ("valid from
    # automated processing"). This is the structured home for the
    # clipping-saturation outcome that `_map_diamagnetic_flux` points at.
    _set_current_signal(ods, base, time, data, validity(len(data)))


def _map_probes(
    ods: object,
    shot: int,
    context: _MagneticsContext,
    raw_source: raw_db.RawSource | None = None,
    tstart: float | None = None,
    tend: float | None = None,
    clip_to_source: bool = False,
) -> None:
    _set_magnetics_time(ods, context.target_time)
    # Static geometry assets may carry scalar NaN placeholders for probes that
    # have no mapped processed field. In heterogeneous mode they are treated
    # as malformed dynamic signals, so omit them rather than assigning a time
    # coordinate to a non-waveform.
    probe_count = path_count(ods, "magnetics.b_field_pol_probe")
    for index in range(probe_count):
        data_path = f"magnetics.b_field_pol_probe.{index}.field.data"
        if not path_exists(ods, data_path):
            continue
        data = np.asarray(get_path(ods, data_path))
        if data.ndim == 0:
            set_path(ods, data_path, np.array([], dtype=float))
            set_path(
                ods,
                f"magnetics.b_field_pol_probe.{index}.field.time",
                np.array([], dtype=float),
            )
    mapped_probe_count = len(context.probes)
    for index, values in enumerate(context.probes):
        if np.asarray(values).size < 2:
            set_path(
                ods,
                f"magnetics.b_field_pol_probe.{index}.field.time",
                np.array([], dtype=float),
            )
            set_path(
                ods,
                f"magnetics.b_field_pol_probe.{index}.field.data",
                np.array([], dtype=float),
            )
            continue
        data = _interpolate_signal(
            context.target_time, context.source_time, values, clip_to_source=clip_to_source
        )
        set_path(ods, f"magnetics.b_field_pol_probe.{index}.field.time", context.target_time)
        set_path(ods, f"magnetics.b_field_pol_probe.{index}.field.data", data)
    vfit_mirnov_raw_dynamic(
        ods, shot, raw_source=raw_source, tstart=tstart, tend=tend
    )
    # Captured before the fluctuation-Mirnov array (if any) is appended below,
    # so the toroidal-reference "explicitly empty field" loop never reaches
    # into the fluctuation probes -- those carry no `field` node at all.
    toroidal_reference_end = path_count(ods, "magnetics.b_field_pol_probe")
    if int(shot) >= FLUCTUATION_MIRNOV_FIRST_SHOT:
        fluctuation_start_index = toroidal_reference_end
        _populate_fluctuation_mirnov_static(ods, shot)
        _map_fluctuation_mirnov_voltage(
            ods,
            shot,
            start_index=fluctuation_start_index,
            raw_source=raw_source,
            tstart=tstart,
            tend=tend,
        )
    # Toroidal reference probes are raw-voltage-only channels; their processed
    # field signal is explicitly empty, not an IMAS scalar NaN placeholder.
    for index in range(mapped_probe_count, toroidal_reference_end):
        set_path(
            ods,
            f"magnetics.b_field_pol_probe.{index}.field.time",
            np.array([], dtype=float),
        )
        set_path(
            ods,
            f"magnetics.b_field_pol_probe.{index}.field.data",
            np.array([], dtype=float),
        )


_IP_METHOD_NAME = (
    "VEST inner plasma-current Rogowski: shot-era channel calibration, "
    "linear baseline removal, FL10 compensation for the induced current in "
    "the tungsten limiter around the CS wall (disabled from shot 47117, when "
    "the inboard was changed to carbon), shot-era sign convention. The "
    "pre-compensation sensor current is retained in "
    "magnetics.rogowski_coil[0].current."
)

_DIAMAGNETIC_METHOD_NAME = (
    "VEST TF-current-change diamagnetic flux: hi-sensitivity TF Rogowski "
    "current, reference-waveform subtraction over the plasma interval, then "
    "the TF-circuit L/R/C response. The sensor current is retained in "
    "magnetics.rogowski_coil[1].current."
)


def _map_ip(
    ods: object,
    target_time: np.ndarray,
    ip_time: np.ndarray,
    ip: np.ndarray,
    *,
    integrator_correction: dict[str, Any] | None = None,
) -> None:
    _set_magnetics_time(ods, target_time)
    set_path(ods, "magnetics.ip.0.data", _interpolate_signal(target_time, ip_time, ip))
    set_path(ods, "magnetics.ip.0.time", target_time)
    set_path(ods, "magnetics.ip.0.method_name", _IP_METHOD_NAME)
    if integrator_correction is not None:
        _record_ip_integrator_correction(ods, integrator_correction)


#: Key of the per-record integrator-correction outcome in the JSON string on
#: ``magnetics.code.parameters`` (#2516).
IP_INTEGRATOR_CORRECTION_KEY = "plasma_current_integrator_correction"


def _json_safe(value: Any) -> Any:
    """Plain JSON: a non-finite float (an unmeasured quantity) becomes ``None``."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _record_ip_integrator_correction(ods: object, record: dict[str, Any]) -> None:
    """Store whether THIS record's plasma current was corrected, in the IDS itself.

    The era policy is configuration (provenance); whether a given record was
    corrected is decided per record by the step removal, which declines more
    than half of all shots. That outcome travels with ``magnetics.ip`` as one
    JSON string on ``magnetics.code.parameters`` -- a string survives the IMAS
    Access Layer verbatim, a nested ``code.parameters`` block does not. Other
    keys already in that JSON object are kept.
    """
    path = "magnetics.code.parameters"
    payload: dict[str, Any] = {}
    if path_exists(ods, path):
        existing = get_path(ods, path)
        if isinstance(existing, (bytes, bytearray)):
            existing = bytes(existing).decode("utf-8", errors="replace")
        try:
            payload = json.loads(str(existing))
        except json.JSONDecodeError as error:
            raise ValueError(
                f"{path} holds non-JSON text; refusing to overwrite it with the "
                "plasma-current integrator record"
            ) from error
        if not isinstance(payload, dict):
            raise ValueError(f"{path} holds JSON that is not an object")
    payload[IP_INTEGRATOR_CORRECTION_KEY] = {
        key: _json_safe(value) for key, value in record.items()
    }
    set_path(ods, path, json.dumps(payload, sort_keys=True, allow_nan=False))


def ip_integrator_correction_record(ods: object) -> dict[str, Any] | None:
    """The per-record integrator-correction outcome stored with ``magnetics.ip``.

    ``None`` when the product carries none (built before #2516's record, or by
    a path that does not map ``magnetics.ip``).
    """
    path = "magnetics.code.parameters"
    if not path_exists(ods, path):
        return None
    value = get_path(ods, path)
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", errors="replace")  # HSDS string leaves
    try:
        payload = json.loads(str(value))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    record = payload.get(IP_INTEGRATOR_CORRECTION_KEY)
    return dict(record) if isinstance(record, dict) else None


#: Sources a diamagnetic plasma window can come from, in hierarchy order.
PLASMA_WINDOW_H_ALPHA_RAW = "h_alpha_raw"
PLASMA_WINDOW_IP = "ip"
PLASMA_WINDOW_ANALYSIS_RANGE = "analysis_range"
PLASMA_WINDOW_FALLBACK_FLAG = "analysis_range_fallback"
#: The slow-DAQ H-alpha filterscope, ``spectrometer_uv.SIGNALS[0]``; the raw
#: record is negative-going (the spectrometer mapper stores its negation).
HALPHA_RAW_FIELD = 101


@dataclass(frozen=True)
class PlasmaWindowChoice:
    """The plasma window a raw-side consumer uses, and where it came from.

    A found window lies inside the shared ``plasma_analysis`` range (a plasma
    current record that does not cover it is flagged ``ip_record_short``);
    the range fallback lies inside the current record.  ``source`` names the
    record that produced them (the raw H-alpha field, the plasma current, or
    the range itself when neither showed a plasma, in which case ``flags``
    carries ``analysis_range_fallback``); when both records show a plasma the
    flags also carry their agreement (``ip_before_halpha``,
    ``halpha_leads_ip_large``) in the same vocabulary as
    ``vaft.omas.plasma_timing``.  ``evidence`` keeps both detector records so
    a consumer can say why.
    """

    start: float
    end: float
    source: str
    flags: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = dataclass_field(default_factory=dict)

    @property
    def fallback(self) -> bool:
        return PLASMA_WINDOW_FALLBACK_FLAG in self.flags

    def as_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "flags": list(self.flags),
            "evidence": dict(self.evidence),
        }


def _raw_halpha_unusable(record: CroppedRecord, limits: Mapping[str, float]) -> str | None:
    """The first usability floor a raw H-alpha record fails, or ``None``.

    The raw-side counterpart of the ODS-side channel checks: the same
    ``usability`` block of the policy, applied to the cropped raw record --
    finite samples, a digitizer not at its rail on the search stretch, a
    baseline whose noise is alive (a quantized baseline cannot carry a
    noise-relative threshold).  Label and validity are ODS-side notions.
    """
    y = record.y
    if y.size < int(limits["min_samples"]):
        return "present"
    finite = np.isfinite(y)
    if float(finite.mean()) < float(limits["min_finite_fraction"]):
        return "finite"
    rail = float(limits["rail_fraction"]) * float(limits["rail_level"])
    lit = record.search & finite
    if lit.any() and float(np.mean(np.abs(y[lit]) >= rail)) >= float(limits["max_railed_fraction"]):
        return "not_railed"
    if record.baseline_mask is not None:
        baseline = y[record.baseline_mask & finite]
    else:
        baseline = y[(np.arange(y.size) < max(2, y.size // 5)) & finite]
    if baseline.size < 2 or baseline.min() == baseline.max():
        return "baseline_live"
    if float(median_absolute_deviation(baseline)) < float(limits["min_baseline_mad"]):
        return "baseline_live"
    return None


def detect_plasma_window(
    shot: int,
    ip_time: np.ndarray,
    ip: np.ndarray,
    raw_source: raw_db.RawSource | None = None,
    *,
    policy: PlasmaTimingPolicy | None = None,
) -> PlasmaWindowChoice:
    """The plasma window for raw-side consumers, from the shared timing policy.

    The hierarchy mirrors ``vaft.omas.plasma_timing`` on the raw records this
    layer already reads: the slow H-alpha field (negated, checked against the
    policy's usability floors, then the ``h_alpha`` rule), else the plasma
    current with the ``ip`` rule, else the ``plasma_analysis`` range clipped
    to the current record and flagged ``analysis_range_fallback``.  Whatever
    is found is intersected with the range.  This module does not import
    ``vaft.omas``; the rules, the range and the crop come from
    :mod:`vaft.machine_mapping.utils`.
    """
    if policy is None:
        policy = resolve_plasma_timing_policy()
    ip_t = np.asarray(ip_time, dtype=float).reshape(-1)
    ip_y = np.asarray(ip, dtype=float).reshape(-1)
    if ip_t.size == 0 or ip_t.size != ip_y.size:
        raise ValueError(f"plasma current: {ip_y.size} samples against {ip_t.size} time instants")
    tstart = max(float(policy.window.tstart), float(ip_t[0]))
    tend = min(float(policy.window.tend), float(ip_t[-1]))
    if tend <= tstart:
        raise ValueError(
            f"the plasma current record {ip_t[0]:.4f}-{ip_t[-1]:.4f} s does not overlap the "
            f"{policy.window.name} range {policy.window.tstart}-{policy.window.tend} s"
        )
    span = dict(baseline_start=policy.baseline_start, tstart=policy.window.tstart, tend=policy.window.tend)
    evidence: dict[str, Any] = {
        "window": policy.window.as_dict(),
        "baseline_start": policy.baseline_start,
        "h_alpha_field": HALPHA_RAW_FIELD,
    }

    def choose(window, source: str, crop_flags: tuple[str, ...]) -> PlasmaWindowChoice:
        # A found window is intersected with the policy range, not with the
        # current record: a light window past a short current record is a real
        # window the current simply does not cover, said with ip_record_short.
        start = max(float(window.start), float(policy.window.tstart))
        end = min(float(window.end), float(policy.window.tend))
        flags = list(dict.fromkeys((*crop_flags, *window.flags)))
        if float(ip_t[0]) > start or float(ip_t[-1]) < end:
            flags.append("ip_record_short")
        return PlasmaWindowChoice(start, end, source, tuple(flags), evidence)

    # The current is always examined: it is the fallback and the cross-check.
    ip_record = crop_to_span(ip_t, ip_y, **span)
    ip_window = ip_record.detect(policy.ip)
    evidence["ip"] = ip_window.as_dict()

    halpha = _safe_vest_load(shot, HALPHA_RAW_FIELD, raw_source)
    if halpha is not None and len(halpha[1]) > 1:
        # The raw record is negative-going; the spectrometer mapper stores its negation.
        record = crop_to_span(halpha[0], -np.asarray(halpha[1], dtype=float), **span)
        reason = _raw_halpha_unusable(record, policy.usability)
        if reason is None:
            window = record.detect(policy.h_alpha)
            evidence["h_alpha"] = window.as_dict()
            if window.found:
                flags = record.flags
                if ip_window.found:
                    agreement = onset_agreement(float(ip_window.start - window.start), policy.agreement)
                    evidence["agreement"] = agreement
                    if agreement != AGREEMENT_CONSISTENT:
                        flags = (*flags, agreement)
                return choose(window, PLASMA_WINDOW_H_ALPHA_RAW, flags)
        else:
            evidence["h_alpha_unusable"] = reason

    if ip_window.found:
        return choose(ip_window, PLASMA_WINDOW_IP, ip_record.flags)
    record = ip_record

    flags = tuple(dict.fromkeys((*record.flags, PLASMA_WINDOW_FALLBACK_FLAG)))
    return PlasmaWindowChoice(tstart, tend, PLASMA_WINDOW_ANALYSIS_RANGE, flags, evidence)


def _diamagnetic_method_name(
    report: Mapping[str, Any], window: PlasmaWindowChoice | None = None
) -> str:
    """One-line provenance string for `magnetics.diamagnetic_flux[0].method_name`.

    The saturation outcome first, then -- when the window is given -- which
    plasma window the reconstruction was anchored to and where it came from,
    so a window that fell back to the analysis range is visible in the product.
    """
    base = (
        "Rogowski triple-integration of VEST raw field "
        f"{report['field']}; {DIAMAGNETIC_FLUX_SIGN_CONVENTION}"
    )
    if not report["n_saturated"]:
        text = f"{base}; no acquisition-limit saturation detected"
    else:
        text = (
            f"{base}; {report['n_saturated']}/{report['n_samples']} samples "
            f"reconstructed at the acquisition limit in {report['n_intervals']} intervals, "
            f"{report['n_saturated_in_window']} inside the plasma window"
        )
    if window is not None:
        text += f"; plasma window {window.start:.4f}-{window.end:.4f} s from {window.source}"
        noted = [f for f in window.flags if f in ("ip_record_short", "ip_before_halpha", "halpha_leads_ip_large")]
        if noted:
            text += f" ({', '.join(noted)})"
        if window.fallback:
            text += "; analysis-range fallback"
    if report.get("window_clipped_to_record"):
        text += "; window clipped to the Rogowski record"
    return text


_BASELINE_WINDOW = re.compile(r"; plasma window (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) s from ")


def diamagnetic_baseline_window(method_name: str | None) -> tuple[float, float] | None:
    """The plasma window a stored diamagnetic flux was baselined over, read back from its ``method_name``.

    :func:`vest_diamagnetic_flux_detailed` subtracts the straight line through
    the flux at the window's two ends and sets everything from the end onwards
    to zero, so the stored flux is zero *by construction* at both anchors and
    after the end: those samples carry no measurement. The IMAS DD has no
    validity under ``magnetics.diamagnetic_flux``; :func:`_diamagnetic_method_name`
    writes the window into the one string field it offers, and this reads it
    back. ``None`` for a product without it (written before the window was
    recorded, or without a detected window).
    """
    if not method_name:
        return None
    match = _BASELINE_WINDOW.search(str(method_name))
    if match is None:
        return None
    return float(match.group(1)), float(match.group(2))


def _map_diamagnetic_flux(
    ods: object,
    shot: int,
    target_time: np.ndarray,
    ip_time: np.ndarray,
    ip: np.ndarray,
    raw_source: raw_db.RawSource | None = None,
    *,
    clip_to_source: bool = False,
) -> None:
    # A shot with no sensor raises here, before H-alpha is read for a window
    # nothing will use -- the same error vest_diamagnetic_flux_detailed raises,
    # and what raw_sources("magnetics.diamagnetic_flux") reports.
    _diamagnetic_field(shot, "diamagnetic flux")
    window = detect_plasma_window(shot, ip_time, ip, raw_source)

    time_dia, dia_flux, report = vest_diamagnetic_flux_detailed(
        shot, window.start, window.end, raw_source=raw_source
    )
    data = _interpolate_signal(target_time, time_dia, dia_flux, clip_to_source=clip_to_source)
    set_path(ods, "magnetics.diamagnetic_flux.0.data", data)
    set_path(ods, "magnetics.diamagnetic_flux.0.time", target_time)
    # The IMAS DD has no `validity` under `magnetics.diamagnetic_flux`, so the
    # saturation outcome is recorded in the one string field it does offer.
    # `magnetics.rogowski_coil[:].current.validity` is the structured home; it
    # is set through `diamagnetic_saturation_report`.
    set_path(ods, "magnetics.diamagnetic_flux.0.method_name", _diamagnetic_method_name(report, window))


def vfit_magnetics_dynamic(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    processing_config: VestMagneticsProcessingConfig | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
    acquisition_report: dict | None = None,
    clip_to_source: bool = False,
) -> dict[str, str]:
    """Populate dynamic magnetics nodes from required raw waveforms.

    ``acquisition_report`` collects each probe's declared-versus-observed
    sample-rate check; it does not change what is mapped.

    Returns ``{signal: reason}`` for the signals left out because they could
    not be reconstructed -- today only ``"diamagnetic_flux"``. The diamagnetic
    loop is one channel with its own acquisition history (vest.yaml
    ``diamagnetic_flux.revisions``): when it
    carries nothing usable (pinned at the ADC rail for the whole record, or
    not archived) its node is simply not written, rather than the probes,
    flux loops and Ip going down with it. Nothing is fabricated; the caller
    records the reason.
    """
    context = _prepare_magnetics_context(
        shot,
        tstart,
        tend,
        dt,
        processing_config,
        raw_source,
        allow_missing_channels=True,
        acquisition_report=acquisition_report,
    )
    ip_report: dict[str, Any] = {}
    ip_time, ip = vfit_plasma_current(shot, raw_source=raw_source, acquisition_report=ip_report)
    if clip_to_source:
        grid = context.target_time if target_time is None else np.asarray(target_time, dtype=float)
        # Ip and terminal voltages cover the discharge. The processed
        # equilibrium probes/loops can have a much shorter analysis record;
        # keep that gap on the shared grid without extending endpoint values.
        target_time = grid[(grid >= ip_time[0] - 1e-12) & (grid <= ip_time[-1] + 1e-12)]
        if target_time.size == 0:
            raise raw_db.RawSignalUnavailableError(
                shot, "magnetics", "No Ip samples in the requested window"
            )
    if target_time is not None:
        context = _MagneticsContext(
            source_time=context.source_time,
            target_time=np.asarray(target_time, dtype=float),
            flux_loops=context.flux_loops,
            probes=context.probes,
            flux_loop_voltage_time=context.flux_loop_voltage_time,
            flux_loop_voltage=context.flux_loop_voltage,
        )
    _map_flux_loops(ods, context, tstart=tstart, tend=tend, clip_to_source=clip_to_source)
    _map_probes(ods, shot, context, raw_source, tstart=tstart, tend=tend, clip_to_source=clip_to_source)
    vfit_limiter_shunts_dynamic(ods, shot, raw_source=raw_source)
    _map_rogowski_coils(ods, shot, raw_source=raw_source, tstart=tstart, tend=tend)
    _map_ip(
        ods,
        context.target_time,
        ip_time,
        ip,
        integrator_correction=ip_report.get(IP_INTEGRATOR_CORRECTION_KEY),
    )
    left_out: dict[str, str] = {}
    try:
        _map_diamagnetic_flux(
            ods, shot, context.target_time, ip_time, ip, raw_source, clip_to_source=clip_to_source
        )
    except (raw_db.RawSignalUnavailableError, SignalRepairError) as error:
        # _map_diamagnetic_flux writes nothing before its last step, so there
        # is no partial node to remove. Only the loop's own field (and its
        # clip repair) raise these two types here; an Ip failure happened
        # above and still fails the IDS. Reading live SQL without a raw
        # archive, a failed query also reaches here as "unavailable": the
        # pipeline reads archived dumps, where absent means absent.
        left_out["diamagnetic_flux"] = str(error)
        warnings.warn(f"shot {shot}: diamagnetic flux left out: {error}", RuntimeWarning, stacklevel=2)
    return left_out


def vfit_magnetics_for_shot(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    processing_config: VestMagneticsProcessingConfig | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Populate canonical static and dynamic magnetics nodes for one shot."""
    # Create the full ordered channel structures first so a missing early
    # channel can remain empty without shifting or invalidating later channels.
    # The shot is passed because it selects which hardware existed, not which
    # of it recorded: a channel the machine had but that stayed silent is an
    # empty entry, while one it did not have yet is no entry at all.
    vfit_magnetics_static(ods, shot)
    vfit_magnetics_dynamic(
        ods,
        shot,
        tstart,
        tend,
        dt,
        processing_config=processing_config,
        raw_source=raw_source,
    )


def magnetics(
    ods: object,
    shot: int,
    tstart: float = DEFAULT_TSTART,
    tend: float = DEFAULT_TEND,
    dt: float = DEFAULT_DT,
    processing_config: VestMagneticsProcessingConfig | None = None,
    *,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Canonical machine_mapping entry point for the magnetics IDS."""
    vfit_magnetics_for_shot(
        ods,
        shot,
        tstart,
        tend,
        dt,
        processing_config=processing_config,
        raw_source=raw_source,
    )


def flux_loop_from_raw_database(
    ods: object,
    shot: int,
    *,
    tstart: float = DEFAULT_TSTART,
    tend: float = DEFAULT_TEND,
    dt: float = DEFAULT_DT,
    processing_config: VestMagneticsProcessingConfig | None = None,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Map calibrated flux-loop signals and metadata from the VEST archive."""
    context = _prepare_magnetics_context(shot, tstart, tend, dt, processing_config, raw_source)
    _set_magnetics_properties(ods)
    _populate_flux_loop_static(ods)
    _map_flux_loops(ods, context, tstart=tstart, tend=tend)


def b_field_pol_probe_from_raw_database(
    ods: object,
    shot: int,
    *,
    tstart: float = DEFAULT_TSTART,
    tend: float = DEFAULT_TEND,
    dt: float = DEFAULT_DT,
    processing_config: VestMagneticsProcessingConfig | None = None,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Map calibrated and raw poloidal-field probe signals and metadata."""
    context = _prepare_magnetics_context(shot, tstart, tend, dt, processing_config, raw_source)
    _set_magnetics_properties(ods)
    _populate_probe_static(ods, shot)
    _map_probes(ods, shot, context, raw_source)


def ip_rogowski_coil_from_raw_database(
    ods: object,
    shot: int,
    *,
    tstart: float = DEFAULT_TSTART,
    tend: float = DEFAULT_TEND,
    dt: float = DEFAULT_DT,
    processing_config: VestMagneticsProcessingConfig | None = None,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Map the plasma-current Rogowski sensor and its derived plasma current."""
    del processing_config
    ip_report: dict[str, Any] = {}
    ip_time, ip = vfit_plasma_current(shot, raw_source=raw_source, acquisition_report=ip_report)
    target_time = _build_target_time(ip_time, tstart, tend, dt)
    _set_magnetics_properties(ods)
    # The sensor itself, not only what it was processed into:
    # which entry point a caller reaches for must not decide whether the
    # physical coil appears.
    _map_rogowski_coils(ods, shot, raw_source=raw_source, tstart=tstart, tend=tend)
    _map_ip(
        ods,
        target_time,
        ip_time,
        ip,
        integrator_correction=ip_report.get(IP_INTEGRATOR_CORRECTION_KEY),
    )


def diamagnetic_flux_rogowski_coil_from_raw_database(
    ods: object,
    shot: int,
    *,
    tstart: float = DEFAULT_TSTART,
    tend: float = DEFAULT_TEND,
    dt: float = DEFAULT_DT,
    processing_config: VestMagneticsProcessingConfig | None = None,
    raw_source: raw_db.RawSource | None = None,
) -> None:
    """Map the diamagnetic Rogowski sensor and flux, without plasma current."""
    del processing_config
    ip_time, ip = vfit_plasma_current(shot, raw_source=raw_source)
    target_time = _build_target_time(ip_time, tstart, tend, dt)
    _set_magnetics_properties(ods)
    _set_magnetics_time(ods, target_time)
    # See ip_rogowski_coil_from_raw_database: the sensor travels with its
    # derived quantity regardless of entry point.
    _map_rogowski_coils(ods, shot, raw_source=raw_source, tstart=tstart, tend=tend)
    _map_diamagnetic_flux(ods, shot, target_time, ip_time, ip, raw_source)


def magnetics_from_raw_database(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    options: dict | None = None,
) -> None:
    processing_config = None
    raw_source = None
    if options and "processing_config" in options:
        processing_config = options["processing_config"]
    if options and "raw_source" in options:
        raw_source = options["raw_source"]
    magnetics(
        ods,
        shot,
        tstart,
        tend,
        dt,
        processing_config=processing_config,
        raw_source=raw_source,
    )


__all__ = [
    "LIMITER_SHUNT_CHANNELS",
    "LIMITER_SHUNT_BASELINE_WINDOW",
    "LIMITER_SHUNT_RESISTANCE",
    "UNSUPPORTED_MAGNETICS_GEOMETRY_SHOTS",
    "MagneticsWiring",
    "UnsupportedMagneticsGeometryError",
    "equilibrium_magnetics_processing_config",
    "known_magnetics_faults",
    "magnetics_wiring_for_shot",
    "require_supported_magnetics_geometry",
    "b_field_pol_probe_from_raw_database",
    "diamagnetic_flux_rogowski_coil_from_raw_database",
    "flux_loop_from_raw_database",
    "ip_rogowski_coil_from_raw_database",
    "IP_INTEGRATOR_CORRECTION_KEY",
    "ip_integrator_correction_record",
    "magnetics_from_raw_database",
    "diamagnetic_saturation_report",
    "vest_diamagnetic_flux",
    "vest_diamagnetic_flux_detailed",
    "diamagnetic_baseline_window",
    "vest_equilibrium_magnetics_channel_definitions",
    "diamagnetic_field_for_shot",
    "fluctuation_mirnov_channel_definitions",
    "fluctuation_mirnov_gain_by_identifier",
    "fluctuation_mirnov_probe_indices",
    "select_fluctuation_mirnov_channels",
    "magnetics",
    "vfit_plasma_current",
    "vfit_equilibrium_magnetics",
    "vfit_equilibrium_magnetics_detailed",
    "vfit_magnetics_dynamic",
    "vfit_magnetics_for_shot",
    "toroidal_array_for_shot",
    "toroidal_mirnov_reference_channels",
    "vfit_magnetics_static",
    "vfit_limiter_shunts_dynamic",
    "vfit_mirnov_raw_dynamic",
    "PlasmaWindowChoice",
    "detect_plasma_window",
]


VEST_DiamagneticFlux = vest_diamagnetic_flux
vfit_PlasmaCurrent = vfit_plasma_current
#: Pre-rename names (retirement register rows L5, L6, #2168): deprecated
#: aliases of the canonical functions, resolved by the module ``__getattr__``
#: so that reading one -- ``from vaft.machine_mapping.magnetics import
#: vfit_md`` included -- emits a DeprecationWarning. They are the same objects
#: as the canonical names, with no behaviour of their own. The package-level
#: path (``vaft.machine_mapping.vfit_md``) warns through
#: vaft/machine_mapping/__init__.py's _LEGACY_REPLACEMENTS.
#: Both are removed in vaft 0.11.0.
_DEPRECATED_ALIASES = {
    "vfit_md": ("vfit_equilibrium_magnetics", "0.11.0"),
    "vest_md_channel_definitions": ("vest_equilibrium_magnetics_channel_definitions", "0.11.0"),
}


def __getattr__(name: str):
    if name in _DEPRECATED_ALIASES:
        replacement, removal = _DEPRECATED_ALIASES[name]
        warnings.warn(
            f"vaft.machine_mapping.magnetics.{name} is deprecated and will be removed in vaft "
            f"{removal}; use vaft.machine_mapping.magnetics.{replacement}",
            DeprecationWarning,
            stacklevel=2,
        )
        return globals()[replacement]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
