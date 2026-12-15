"""EFUND adapter: canonical geometry -> ``mhdin.dat`` -> ``efund`` -> Green tables.

EFUND is the Green-function table generator of the EFIT toolchain.  It reads
``mhdin.dat`` from its working directory, takes the grid size on the command
line, and writes sequential unformatted tables (``ec<nw><nh>.ddd``,
``ep<nw><nh>.ddd``, ``rfcoil.ddd``, ``rv<nw><nh>.ddd``, ...) that EFIT later
reads from ``TABLE_DIR`` with no consistency check of its own.  Everything an
equilibrium's provenance needs to say about its table is therefore recorded
here, at generation time:

* the geometry (:class:`~vaft.machine_mapping.efund_geometry.EFUNDGeometry`)
  and the era and asset hashes it came from,
* the EFUND-only quantities (:class:`EFUNDConfig`: grid, flags, quadrature),
* the executable that ran (:func:`~vaft.code.efit.toolchain.executable_identity`),
* the sha256 of the input and of every output file, checked against the
  record layout EFUND's source implies.

The generated directory is self-describing through
:data:`TABLE_MANIFEST_NAME`; :func:`table_identity` is what an EFIT run
manifest records for the table it consumed.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional, Sequence

import f90nml
import numpy as np

from vaft.compat import is_executable
from vaft.machine_mapping.efund_geometry import EFUNDGeometry, efund_geometry_from_static

from .._launch import with_stack_limit
from ..execution import ExecutionRequest, ResourceRequest, configured_resources, resolve_backend
from .toolchain import executable_identity, resolve_role, unconfigured_reason

if TYPE_CHECKING:
    from ..execution import ExecutionBackend, ResourceRequest

__all__ = [
    "CALCULATION_IDENTITY_SCHEMA",
    "EFIT_ONLY_GROUPS",
    "EFUNDConfig",
    "EFUNDInputs",
    "EFUNDResult",
    "LIMITER_NAME",
    "MHDIN_NAME",
    "TABLE_DIR_MAX_CHARS",
    "TableExistsError",
    "TABLE_MANIFEST_NAME",
    "calculation_identity",
    "calculation_identity_payload",
    "collect_efund_outputs",
    "efund_config_from_manifest",
    "expected_table_files",
    "generate_era_table",
    "geometry_calculation_identity",
    "prepare_efund_inputs",
    "fortran_byte_order",
    "read_fortran_arrays",
    "read_fortran_records",
    "read_table_manifest",
    "run_efund",
    "IDENTITY_EXCLUDED_FILES",
    "table_calculation_identity",
    "table_dir_text",
    "table_identity",
    "table_machine_era",
    "write_limiter_file",
    "write_mhdin",
    "write_table_manifest",
]

MHDIN_NAME = "mhdin.dat"
TABLE_MANIFEST_NAME = "efund_table_manifest.json"
EFUND_STDOUT_NAME = "run_efund.out"
EFUND_STDERR_NAME = "run_efund.err"

#: EFUND declares its name arrays ``character*10``; longer names are cut.
_NAME_LENGTH = 10
#: gfortran sequential unformatted files frame every record with a 4-byte
#: length before and after it.
_RECORD_MARKER = 4
_FLAG_FIELDS = ("igrid", "ifcoil", "ivesel", "iecoil", "iacoil", "islpfc")


@dataclass(frozen=True)
class EFUNDConfig:
    """The EFUND-only quantities, explicit and typed.

    The defaults are the bundled legacy VEST table's, read back from its
    ``mhdin.dat``, with two corrections where that file's own echo disagreed
    with the table beside it: ``ivesel = 1`` (the file says 0, yet
    ``rv129129.ddd`` exists and the k-file needs it) and ``iecoil = 0`` (the
    file says 1 with no E-coil defined).
    """

    workdir: Path | str = Path(".")
    nw: int = 129
    nh: int = 129
    rleft: float = 0.05
    rright: float = 1.2
    zbotto: float = -1.5
    ztop: float = 1.5
    igrid: int = 1
    ifcoil: int = 1
    ivesel: int = 1
    iecoil: int = 0
    iacoil: int = 0
    islpfc: int = 0
    isize: int = 0
    nsmp2: int = 1
    mgaus1: int = 8
    mgaus2: int = 10
    device: str = "VEST"
    executable: Optional[str] = None
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: Optional[float] = None
    stack_size_kb: int | str | None = "hard"
    backend: Optional["ExecutionBackend"] = None  # None -> LocalBackend (vaft.code.execution)
    #: Compute resources for each launch. ``None`` keeps the adapter's
    #: own declaration; a value replaces it, and its ``threads_per_task`` is
    #: set in the launch environment over ``env`` and the inherited one.
    resources: Optional["ResourceRequest"] = None

    def __post_init__(self) -> None:
        for name in ("nw", "nh", "nsmp2", "mgaus1", "mgaus2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        if self.nw > 9999 or self.nh > 9999:
            raise ValueError("EFUND reads the grid size with an i4 format; nw and nh must be below 10000")
        for name in (*_FLAG_FIELDS, "isize"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            if name in _FLAG_FIELDS and value not in (0, 1):
                raise ValueError(f"{name} must be 0 or 1")
            object.__setattr__(self, name, int(value))
        for name in ("rleft", "rright", "zbotto", "ztop"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if not self.rleft < self.rright:
            raise ValueError("rleft must be below rright")
        if self.rleft <= 0.0:
            raise ValueError("rleft must be positive: the grid cannot touch the axis")
        if not self.zbotto < self.ztop:
            raise ValueError("zbotto must be below ztop")
        if not str(self.device).strip():
            raise ValueError("device must not be empty")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if isinstance(self.stack_size_kb, str):
            if self.stack_size_kb != "hard":
                raise ValueError('stack_size_kb must be a positive integer, "hard", or None')
        elif self.stack_size_kb is not None and (
            isinstance(self.stack_size_kb, bool) or self.stack_size_kb <= 0
        ):
            raise ValueError("stack_size_kb must be greater than zero")

    @property
    def table_suffix(self) -> str:
        """The ``<nw><nh>`` EFUND appends to grid-sized table names."""
        return f"{self.nw}{self.nh}"

    @property
    def argv(self) -> list[str]:
        """EFUND's command-line arguments: ``nw`` and, when different, ``nh``."""
        return [str(self.nw)] + ([str(self.nh)] if self.nh != self.nw else [])

    def in5(self) -> dict[str, Any]:
        """The ``&in5`` namelist values.

        ``islpfc`` is deliberately not here: EFUND declares it in ``&in3``.
        The bundled legacy ``mhdin.dat`` lists it under ``&in5`` as well, and
        this EFUND revision rejects that group on the unknown name, returns
        before allocating its grid and then crashes -- so that file cannot
        have been consumed by this revision as it stands.
        """
        return {
            "rleft": self.rleft,
            "rright": self.rright,
            "zbotto": self.zbotto,
            "ztop": self.ztop,
            "mgaus1": self.mgaus1,
            "mgaus2": self.mgaus2,
            "nsmp2": self.nsmp2,
            "igrid": self.igrid,
            "ifcoil": self.ifcoil,
            "iecoil": self.iecoil,
            "ivesel": self.ivesel,
            "iacoil": self.iacoil,
            "isize": self.isize,
        }

    def to_dict(self) -> dict[str, Any]:
        """The scientific content only: no paths, executable, or timeouts."""
        return {
            "schema_version": 1,
            "device": str(self.device),
            "grid": {
                "nw": self.nw,
                "nh": self.nh,
                "rleft": self.rleft,
                "rright": self.rright,
                "zbotto": self.zbotto,
                "ztop": self.ztop,
            },
            "flags": {
                "igrid": self.igrid,
                "ifcoil": self.ifcoil,
                "ivesel": self.ivesel,
                "iecoil": self.iecoil,
                "iacoil": self.iacoil,
                "islpfc": self.islpfc,
                "isize": self.isize,
                "nsmp2": self.nsmp2,
            },
            "quadrature": {"mgaus1": self.mgaus1, "mgaus2": self.mgaus2},
        }

    @property
    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class EFUNDInputs:
    """What :func:`run_efund` needs: a working directory holding ``mhdin.dat``."""

    workdir: Path
    mhdin: Path
    mhdin_sha256: str
    geometry: EFUNDGeometry
    counts: dict[str, int]
    header: tuple[str, ...] = ()


@dataclass
class EFUNDResult:
    """Outcome of an EFUND run or of collecting an existing table directory."""

    returncode: Optional[int]
    workdir: Path
    status: str
    reason: str = ""
    files: dict[str, Path] = field(default_factory=dict)
    expected: dict[str, Optional[int]] = field(default_factory=dict)
    problems: tuple[str, ...] = ()
    executable: Optional[Path] = None
    logs: tuple[Path, ...] = ()
    stdout: str = ""
    stderr: str = ""
    manifest: Optional[Path] = None

    @property
    def ok(self) -> bool:
        return self.status == "success"


# --- input -----------------------------------------------------------------


def _names(values: Sequence[str]) -> list[str]:
    return [str(value)[:_NAME_LENGTH] for value in values]


def _floats(values: Any) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=float).reshape(-1)]


def _ints(values: Any) -> list[int]:
    return [int(value) for value in np.asarray(values).reshape(-1)]


def efund_namelist(
    geometry: EFUNDGeometry,
    config: EFUNDConfig,
    *,
    envelope: Any | None = None,
) -> f90nml.Namelist:
    """The namelists EFUND reads, plus the ``&incheck`` block EFIT reads.

    EFUND ignores ``&incheck``; EFIT reads it from the same file in the table
    directory (``read_namelist.F90``) and ``chkerr`` accepts or rejects every
    reconstruction against it.  Passing an ``envelope`` therefore decides what
    counts as an acceptable equilibrium for every run against this table, and
    omitting it leaves EFIT's own defaults -- which are DIII-D's -- in force.
    """
    counts = geometry.counts()
    namelist = f90nml.Namelist()
    namelist["machinein"] = {"device": str(config.device), **counts}
    if envelope is not None:
        namelist["incheck"] = dict(envelope.to_namelist())
    namelist["in5"] = config.in5()
    namelist["in3"] = {
        "islpfc": config.islpfc,
        "rf": _floats(geometry.fcoil_r),
        "zf": _floats(geometry.fcoil_z),
        "wf": _floats(geometry.fcoil_w),
        "hf": _floats(geometry.fcoil_h),
        "af": _floats(geometry.fcoil_a),
        "af2": _floats(geometry.fcoil_a2),
        "fcid": _ints(geometry.fcoil_group),
        "fcturn": _floats(geometry.fcoil_turns),
        "turnfc": _floats(geometry.group_turns),
        "fcname": _names(geometry.group_names),
        "rvs": _floats(geometry.vessel_r),
        "zvs": _floats(geometry.vessel_z),
        "wvs": _floats(geometry.vessel_w),
        "hvs": _floats(geometry.vessel_h),
        "avs": _floats(geometry.vessel_a),
        "avs2": _floats(geometry.vessel_a2),
        "vsid": _ints(geometry.vessel_group),
        "rsisvs": _floats(geometry.vessel_resistance),
        "vsname": _names(geometry.vessel_names),
        "rsi": _floats(geometry.loop_r),
        "zsi": _floats(geometry.loop_z),
        "lpname": _names(geometry.loop_names),
        "xmp2": _floats(geometry.probe_r),
        "ymp2": _floats(geometry.probe_z),
        "amp2": _floats(geometry.probe_angle_deg),
        "smp2": _floats(geometry.probe_length),
        "mpnam2": _names(geometry.probe_names),
    }
    namelist.column_width = 100
    namelist.float_format = ".17g"
    return namelist


def _header_lines(geometry: EFUNDGeometry, config: EFUNDConfig, extra: Sequence[str] = ()) -> list[str]:
    machine = geometry.machine
    lines = [
        "EFUND input generated by vaft.code.efit.efund from canonical VAFT static geometry",
        f"device {config.device}; machine era {machine.get('era')}; PF geometry {machine.get('pf_geometry')}",
        f"efund configuration sha256 {config.sha256}",
    ]
    for name, record in (machine.get("static_inputs") or {}).items():
        lines.append(f"static input {name}: {record.get('name')} sha256 {record.get('sha256')}")
    lines.append(
        "F-coil groups: " + ", ".join(geometry.group_names)
        + f" ({geometry.nfcoil} elements); vessel {geometry.nvesel} segments in em_coupling order;"
        f" {geometry.nsilop} flux loops; {geometry.magpri} probes"
    )
    lines.extend(str(item) for item in extra)
    return lines


def write_mhdin(
    geometry: EFUNDGeometry,
    config: EFUNDConfig,
    path: str | os.PathLike[str],
    *,
    header: Sequence[str] = (),
    envelope: Any | None = None,
) -> Path:
    """Write ``mhdin.dat`` for ``geometry`` and ``config``; returns the path."""
    destination = Path(path)
    buffer = io.StringIO()
    extra = list(header)
    if envelope is not None:
        extra.append(f"acceptance envelope sha256 {envelope.sha256}")
    for line in _header_lines(geometry, config, extra):
        buffer.write(f"! {line}\n")
    efund_namelist(geometry, config, envelope=envelope).write(buffer)
    # newline="\n": text mode would write os.linesep, and a CRLF mhdin.dat on
    # Windows would hash differently from the same input written on Linux.
    destination.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")
    return destination


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_efund_inputs(
    static_ods: Any,
    config: EFUNDConfig,
    *,
    manifest: Mapping[str, Any] | None = None,
    geometry: EFUNDGeometry | None = None,
    header: Sequence[str] = (),
    envelope: Any | None = None,
) -> EFUNDInputs:
    """Project ``static_ods`` and write ``mhdin.dat`` into ``config.workdir``.

    ``manifest`` is the record returned beside the ODS by
    :func:`vaft.omas.vest_upstream.build_static_ods`; it is how the era and
    asset hashes reach the table manifest.  Pass ``geometry`` to reuse a
    projection already made.
    """
    workdir = Path(config.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    if geometry is None:
        geometry = efund_geometry_from_static(static_ods, manifest=manifest)
    lines = _header_lines(geometry, config, header)
    mhdin = write_mhdin(geometry, config, workdir / MHDIN_NAME, header=header, envelope=envelope)
    return EFUNDInputs(
        workdir=workdir,
        mhdin=mhdin,
        mhdin_sha256=_sha256(mhdin),
        geometry=geometry,
        counts=geometry.counts(),
        header=tuple(lines),
    )


# --- calculation identity --------------------------------------------------

#: Version tag of :func:`calculation_identity_payload`. Changing the payload
#: changes every identity, so it needs a new tag.
CALCULATION_IDENTITY_SCHEMA = "vaft.efund.calculation-identity/1"

#: ``mhdin.dat`` groups that EFIT reads from the table directory and EFUND does
#: not. ``&incheck`` (the acceptance envelope, #649) is read in exactly one
#: place, EFIT's ``read_namelist.F90``, so it cannot change a Green table.
EFIT_ONLY_GROUPS = frozenset({"incheck"})


def _canonical_scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.rstrip()
    if isinstance(value, (Integral, float, np.floating)):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"a non-finite namelist value ({value!r}) has no calculation identity")
        # -0.0 and 0.0 are the same input; ints and floats are numbers alike
        # (``nesum = 0`` and ``nesum = 0.0`` describe one geometry).
        return number + 0.0
    raise TypeError(f"unsupported namelist value {value!r} ({type(value).__name__})")


def _canonical_value(value: Any) -> list[Any]:
    # f90nml reads a one-element array back as a scalar, so every value is a
    # list here: a written-then-read namelist hashes like the in-memory one.
    values = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
    return [_canonical_scalar(item) for item in values]


def calculation_identity_payload(namelist: Mapping[str, Any], nw: int, nh: int) -> dict[str, Any]:
    """What a Green-table calculation identity is a hash of.

    The inputs that decide EFUND's numbers, and nothing else:

    * the grid size, which EFUND takes on its command line (``nw``, ``nh``);
    * every ``mhdin.dat`` namelist group EFUND reads -- ``&machinein`` (counts),
      ``&in5`` (box, flags, quadrature) and ``&in3`` (PF coil, vessel, flux
      loop and probe geometry) -- with each value normalised (numbers as
      floats, arrays as lists, trailing blanks stripped).

    Left out: the :data:`EFIT_ONLY_GROUPS`, the comment header, the generator
    executable, the machine-input file hashes and the build environment. The
    last three are *provenance* (recorded in the table manifest), not identity:
    a whole-file hash of ``VEST_static_geometry.json.gz`` changed when only the
    wall moved (#965), which EFUND never reads. Unknown groups are kept, so an
    input this module does not know about can only make two tables differ.
    Element names (``fcname``, ``vsname``, ...) are kept as well: renaming a
    coil forces a regeneration it may not need, but never lets two different
    calculations share a key.
    """
    for name, value in (("nw", nw), ("nh", nh)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    groups: dict[str, dict[str, Any]] = {}
    for group, values in namelist.items():
        key = str(group).lower()
        if key in EFIT_ONLY_GROUPS:
            continue
        if key in groups or isinstance(values, list):
            raise ValueError(f"namelist group &{key} appears more than once; its identity would be ambiguous")
        canonical: dict[str, Any] = {str(name).lower(): _canonical_value(item) for name, item in dict(values).items()}
        # `rf(3:4) = ...` puts values at an offset f90nml keeps aside; without
        # it two different arrays would hash alike.
        offsets = {
            str(name).lower(): [None if index is None else int(index) for index in indices]
            for name, indices in (getattr(values, "start_index", None) or {}).items()
            if any(index not in (None, 1) for index in indices)
        }
        if offsets:
            canonical["__start_index__"] = dict(sorted(offsets.items()))
        groups[key] = canonical
    if not groups:
        raise ValueError("the namelist has no group EFUND reads")
    return {
        "schema": CALCULATION_IDENTITY_SCHEMA,
        "grid": {"nw": int(nw), "nh": int(nh)},
        "namelist": {group: dict(sorted(groups[group].items())) for group in sorted(groups)},
    }


def calculation_identity(
    namelist: Mapping[str, Any] | str | os.PathLike[str], nw: int, nh: int
) -> str:
    """SHA-256 of :func:`calculation_identity_payload`: the key of a Green table.

    ``namelist`` is a parsed namelist (for example :func:`efund_namelist`'s) or
    the path of an ``mhdin.dat``. Two tables with the same key were computed
    from the same EFUND inputs; which executable computed them is provenance,
    and whether two generations agree numerically is a separate, measured
    question (:mod:`vaft.code.efit.tables`, #695).
    """
    if isinstance(namelist, (str, os.PathLike)):
        namelist = f90nml.read(os.fspath(namelist))
    payload = calculation_identity_payload(namelist, nw, nh)
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def geometry_calculation_identity(geometry: EFUNDGeometry, config: EFUNDConfig) -> str:
    """The identity of the table :func:`run_efund` would build for ``geometry`` and ``config``."""
    return calculation_identity(efund_namelist(geometry, config), config.nw, config.nh)


def table_calculation_identity(directory: str | os.PathLike[str]) -> str | None:
    """The calculation identity of a table directory, from its ``mhdin.dat``.

    The grid comes from the manifest's EFUND configuration or, for a directory
    without one, from the single ``ec<nw><nh>.ddd`` suffix that splits evenly
    (``129129``). ``None`` when the directory has no ``mhdin.dat`` or its grid
    cannot be told.
    """
    root = Path(directory).expanduser()
    mhdin = root / MHDIN_NAME
    if not mhdin.is_file():
        return None
    grid = (((read_table_manifest(root) or {}).get("efund") or {}).get("config") or {}).get("grid") or {}
    nw, nh = grid.get("nw"), grid.get("nh")
    if nw is None or nh is None:
        suffixes = {path.name[2:-4] for path in root.glob("ec*.ddd")}
        if len(suffixes) != 1:
            return None
        (suffix,) = suffixes
        if not suffix.isdigit() or len(suffix) % 2:
            return None
        half = len(suffix) // 2
        nw, nh = int(suffix[:half]), int(suffix[half:])
    return calculation_identity(mhdin, int(nw), int(nh))


# --- outputs ---------------------------------------------------------------


def expected_table_files(config: EFUNDConfig, counts: Mapping[str, int]) -> dict[str, Optional[int]]:
    """File names EFUND writes for ``config``, with exact sizes where the layout is fixed.

    Sizes follow the ``write`` statements in ``green/efund.f90``: one array
    per record, ``real*8`` values, a 4-byte marker either side of each record.
    ``None`` marks a file whose size depends on things not in the counts.
    """
    nsilop = int(counts["nsilop"])
    magpri = int(counts["magpri"])
    nfsum = int(counts["nfsum"])
    nfcoil = int(counts["nfcoil"])
    nesum = int(counts.get("nesum", 0))
    nvsum = int(counts["nvsum"])
    nw, nh = config.nw, config.nh
    nwnh = nw * nh
    suffix = config.table_suffix
    marker = 2 * _RECORD_MARKER

    def record(elements: int) -> int:
        return elements * 8 + marker

    expected: dict[str, Optional[int]] = {}
    if config.ifcoil == 1:
        expected["rfcoil.ddd"] = record(nsilop * nfsum) + record(magpri * nfsum)
        expected["brzgfc.dat"] = record(nwnh * nfsum) + record(nwnh * nfsum)
        if config.islpfc == 1:
            expected[f"fc{suffix}.ddd"] = record(nfcoil * nfcoil) + record(nwnh * nfcoil)
    if config.igrid == 1:
        expected[f"ec{suffix}.ddd"] = (
            (2 * 4 + marker) + record(nw + nh) + record(nwnh * nfsum) + record(nwnh * nw)
        )
        expected[f"ep{suffix}.ddd"] = record(nsilop * nwnh) + record(magpri * nwnh)
    if config.iecoil == 1:
        expected[f"re{suffix}.ddd"] = record(nsilop * nesum) + record(magpri * nesum) + record(nwnh * nesum)
    if config.ivesel == 1:
        expected[f"rv{suffix}.ddd"] = (
            record(nsilop * nvsum)
            + record(magpri * nvsum)
            + record(nwnh * nvsum)
            + record(nfsum * nvsum)
            + record(nesum * nvsum)
            + record(nvsum * nvsum)
        )
    if config.iacoil == 1:
        expected[f"ra{suffix}.ddd"] = None
    expected["mhdout.dat"] = None
    return expected


def fortran_byte_order(path: str | os.PathLike[str]) -> str:
    """``">"`` or ``"<"``: the byte order of a sequential unformatted file.

    The EFIT build writes its tables big-endian (``-fconvert=big-endian``,
    for compatibility with the tables machines have accumulated), so the
    order cannot be assumed from the host.  It is inferred from the first
    record: the order under which its leading and trailing markers agree.
    """
    data = Path(path).read_bytes()
    for order in (">", "<"):
        if len(data) < 2 * _RECORD_MARKER:
            break
        (length,) = struct.unpack(order + "i", data[:_RECORD_MARKER])
        end = _RECORD_MARKER + length
        if 0 <= length and end + _RECORD_MARKER <= len(data):
            (trailer,) = struct.unpack(order + "i", data[end : end + _RECORD_MARKER])
            if trailer == length:
                return order
    raise ValueError(f"{path}: not a sequential unformatted file with 4-byte record markers")


def read_fortran_records(path: str | os.PathLike[str]) -> list[bytes]:
    """The raw records of a gfortran sequential unformatted file."""
    order = fortran_byte_order(path)
    data = Path(path).read_bytes()
    records: list[bytes] = []
    offset = 0
    while offset < len(data):
        if offset + _RECORD_MARKER > len(data):
            raise ValueError(f"{path}: truncated record marker at byte {offset}")
        (length,) = struct.unpack(order + "i", data[offset : offset + _RECORD_MARKER])
        start = offset + _RECORD_MARKER
        end = start + length
        if length < 0 or end + _RECORD_MARKER > len(data):
            raise ValueError(f"{path}: record at byte {offset} runs past the end of the file")
        (trailer,) = struct.unpack(order + "i", data[end : end + _RECORD_MARKER])
        if trailer != length:
            raise ValueError(f"{path}: record markers disagree at byte {offset} ({length} vs {trailer})")
        records.append(data[start:end])
        offset = end + _RECORD_MARKER
    return records


def read_fortran_arrays(
    path: str | os.PathLike[str], *, int32_records: Sequence[int] = ()
) -> list[np.ndarray]:
    """Every record of a table file as a flat array, in file order.

    Records are Fortran arrays written whole, so a record of ``n*m`` doubles
    reshapes as ``(n, m)`` with ``order="F"``.  Records are ``float64``
    except those listed in ``int32_records``: the first record of an ``ec``
    file holds two ``integer*4`` (``mw, mh``), so read it with
    ``int32_records=(0,)``.
    """
    order = fortran_byte_order(path)
    arrays = []
    for index, record in enumerate(read_fortran_records(path)):
        if index in int32_records or len(record) % 8:
            arrays.append(np.frombuffer(record, dtype=order + "i4"))
        else:
            arrays.append(np.frombuffer(record, dtype=order + "f8"))
    return arrays


def collect_efund_outputs(
    workdir: str | os.PathLike[str],
    config: EFUNDConfig,
    counts: Mapping[str, int],
    *,
    returncode: Optional[int] = None,
    executable: Optional[Path] = None,
    stdout: str = "",
    stderr: str = "",
    reason: str = "",
) -> EFUNDResult:
    """Check an EFUND working directory against the files ``config`` implies."""
    directory = Path(workdir).expanduser()
    expected = expected_table_files(config, counts)
    files: dict[str, Path] = {}
    problems: list[str] = []
    for name, size in expected.items():
        path = directory / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        files[name] = path
        actual = path.stat().st_size
        if size is not None and actual != size:
            problems.append(f"{name} is {actual} bytes, expected {size}")
    logs = tuple(
        path for path in (directory / EFUND_STDOUT_NAME, directory / EFUND_STDERR_NAME) if path.is_file()
    )
    if returncode not in (None, 0):
        problems.insert(0, f"efund exited {returncode}")
    status = "success" if not problems else "failed"
    if not reason and problems:
        reason = "; ".join(problems)
    return EFUNDResult(
        returncode=returncode,
        workdir=directory,
        status=status,
        reason=reason,
        files=files,
        expected=expected,
        problems=tuple(problems),
        executable=executable,
        logs=logs,
        stdout=stdout,
        stderr=stderr,
    )


# --- running ---------------------------------------------------------------


def _resolve_executable(config: EFUNDConfig) -> Optional[Path]:
    environment = {**os.environ, **dict(config.env)}
    return resolve_role("efund", explicit=config.executable or None, env=environment)


def _efund_command(config: EFUNDConfig, executable: Path) -> list[str]:
    # EFUND keeps several nvsum-by-nvsum work arrays on the stack; at 950
    # vessel segments that is four times 7 MB, far beyond the 8 MB default
    # soft limit, hence the "hard" default.
    return with_stack_limit(
        [str(executable), *config.argv], config.stack_size_kb, runner_name="efund-runner"
    )


def run_efund(inputs: EFUNDInputs, config: EFUNDConfig) -> EFUNDResult:
    """Run EFUND in ``inputs.workdir`` and collect the tables it wrote.

    The executable comes from ``config.executable`` or ``$EFITHOME`` (the
    same root as ``efit``; see :mod:`vaft.code.efit.toolchain`).  Without one
    the result is ``skipped`` and says how to configure it.  A binary the
    operating system refuses to start raises
    :class:`~vaft.code._executables.ExecutableNotLaunchable`; a timeout is a
    ``failed`` result with ``returncode=None``.
    """
    workdir = Path(inputs.workdir)
    executable = _resolve_executable(config)
    if executable is None:
        return EFUNDResult(
            returncode=None,
            workdir=workdir,
            status="skipped",
            reason=unconfigured_reason("efund"),
            expected=expected_table_files(config, inputs.counts),
        )
    # is_executable, not os.access(X_OK): on Windows os.access accepts any
    # readable file, so a POSIX efund copied into the prefix would pass here
    # and then fail inside CreateProcess as WinError 193. magnetic.py already
    # resolves its half of this adapter that way.
    if not is_executable(executable):
        return EFUNDResult(
            returncode=None,
            workdir=workdir,
            status="skipped",
            reason=f"missing executable: {executable}",
            executable=executable,
            expected=expected_table_files(config, inputs.counts),
        )
    if not (workdir / MHDIN_NAME).is_file():
        raise FileNotFoundError(f"{workdir / MHDIN_NAME} does not exist; call prepare_efund_inputs first")
    command = _efund_command(config, executable)
    resources, env = configured_resources(config, ResourceRequest(threads_per_task=1), config.env)
    execution = resolve_backend(config).run(
        ExecutionRequest(
            command=tuple(command),
            workdir=workdir,
            env=env,
            timeout=config.timeout,
            resources=resources,
            label="efund",
        )
    )
    returncode: Optional[int] = execution.returncode
    stdout = execution.stdout
    stderr = execution.stderr
    reason = f"efund timed out after {config.timeout} seconds" if execution.timed_out else ""
    (workdir / EFUND_STDOUT_NAME).write_text(stdout, encoding="utf-8")
    (workdir / EFUND_STDERR_NAME).write_text(stderr, encoding="utf-8")
    result = collect_efund_outputs(
        workdir,
        config,
        inputs.counts,
        returncode=returncode,
        executable=executable,
        stdout=stdout,
        stderr=stderr,
        reason=reason,
    )
    if reason:
        result.status = "failed"
    return result


# --- manifest --------------------------------------------------------------


def _vaft_identity() -> dict[str, Any]:
    from vaft.version import __version__

    revision = None
    repository = Path(__file__).resolve().parents[3]
    try:
        completed = subprocess.run(
            ["git", "-C", str(repository), "describe", "--always", "--dirty"],
            text=True,
            capture_output=True,
            timeout=2.0,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            revision = completed.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"version": __version__, "revision": revision}


#: Files EFUND writes into the table directory that are **not** part of the
#: table's identity.
#:
#: ``mhdout.dat`` is EFUND's echo of the namelist it was given, not a Green
#: table -- nothing in the pipeline reads it, which is why it is the one entry
#: in ``expected`` with no predicted size. It also carries at least one
#: uninitialised Fortran value: ``KUBICS`` is 4 in the input and came back as
#: 83664424 from one run and 4890152 from the next, differing by an order of
#: magnitude between two runs of the *same* input.
#:
#: Hashing it therefore made ``table.identity`` answer "which invocation
#: produced this" instead of "which table is this", and any check of the form
#: "regenerate and confirm the identity is unchanged" would fail for a reason
#: with nothing to do with the table. Its hash is still recorded under
#: ``table.files``; it just does not decide identity.
IDENTITY_EXCLUDED_FILES = frozenset({"mhdout.dat"})


def _table_digest(files: Mapping[str, str]) -> str:
    """The identity of a set of produced files, over the ones that are the table."""
    considered = {
        name: digest
        for name, digest in files.items()
        if name not in IDENTITY_EXCLUDED_FILES
    }
    payload = json.dumps(dict(sorted(considered.items())), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_table_manifest(
    result: EFUNDResult,
    inputs: EFUNDInputs,
    config: EFUNDConfig,
    *,
    label: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write :data:`TABLE_MANIFEST_NAME` beside the tables and return its path.

    Refuses a result that is not a success: a manifest must describe a
    complete table, not a partial directory.
    """
    if not result.ok:
        raise ValueError(f"cannot write a table manifest for a {result.status} run: {result.reason}")
    hashes = {name: _sha256(path) for name, path in sorted(result.files.items())}
    sizes = {name: path.stat().st_size for name, path in sorted(result.files.items())}
    identity = executable_identity(result.executable, "efund") if result.executable else None
    payload = {
        "schema_version": 1,
        "code": "efund",
        "label": label,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {**inputs.geometry.machine, "counts": dict(inputs.counts)},
        "geometry_groups": inputs.geometry.group_summary(),
        "efund": {
            "executable": asdict(identity) if identity else None,
            "argv": config.argv,
            "stack_size_kb": config.stack_size_kb,
            "input": {"name": MHDIN_NAME, "sha256": inputs.mhdin_sha256},
            "calculation_identity": geometry_calculation_identity(inputs.geometry, config),
            "config": config.to_dict(),
            "config_sha256": config.sha256,
        },
        "table": {
            "suffix": config.table_suffix,
            "identity": _table_digest(hashes),
            "files": {
                name: {"sha256": hashes[name], "size": sizes[name], "expected_size": result.expected.get(name)}
                for name in hashes
            },
        },
        "vaft": _vaft_identity(),
    }
    if extra:
        payload["extra"] = dict(extra)
    destination = Path(result.workdir) / TABLE_MANIFEST_NAME
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    result.manifest = destination
    return destination


def read_table_manifest(directory: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The manifest of a table directory, or ``None`` when it has none."""
    path = Path(directory).expanduser() / TABLE_MANIFEST_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def table_machine_era(directory: str | os.PathLike[str]) -> str | None:
    """The machine era a table directory was built for, if it records one.

    A Green table is a projection of one machine's conductors, so it is only
    valid for the era whose geometry it was built from. The name is read back
    verbatim and compared as an opaque string: which eras a machine has, and
    which one a shot belongs to, are facts about that machine and are resolved
    by the caller.

    ``None`` means the directory makes no claim -- a legacy table with no
    manifest -- and cannot be checked rather than being known to match.
    """
    manifest = read_table_manifest(directory)
    if manifest is None:
        return None
    era = (manifest.get("machine") or {}).get("era")
    return str(era) if era else None


def table_identity(directory: str | os.PathLike[str]) -> dict[str, Any]:
    """What an EFIT run records about the table directory it consumed.

    A manifested directory is identified by its manifest's table digest; a
    legacy directory only by the hash of its ``mhdin.dat``, and is marked as
    having no recorded provenance.
    """
    root = Path(directory).expanduser()
    mhdin = root / MHDIN_NAME
    record: dict[str, Any] = {
        "dir": str(root),
        "mhdin_sha256": _sha256(mhdin) if mhdin.is_file() else None,
        "manifest": None,
        "identity": None,
        "provenance": "unrecorded",
    }
    manifest = read_table_manifest(root)
    if manifest is not None:
        record["manifest"] = str(root / TABLE_MANIFEST_NAME)
        record["identity"] = (manifest.get("table") or {}).get("identity")
        record["label"] = manifest.get("label")
        record["era"] = (manifest.get("machine") or {}).get("era")
        record["provenance"] = "manifest"
    return record


# --- per-era tables --------------------------------------------------------

#: EFIT holds ``TABLE_DIR`` and ``INPUT_DIR`` in 100-character fields and
#: truncates a longer path without a word, so the tables it then fails to
#: open are named after a directory that does not exist.
TABLE_DIR_MAX_CHARS = 100

#: The limiter contour EFIT reads from ``INPUT_DIR``.
LIMITER_NAME = "lim.dat"

#: Files EFIT does not read but the packaged directory carries; copied beside
#: a generated table so the two directories list the same inputs.
REFERENCE_COMPANIONS = ("dprobe.dat",)


def table_dir_text(directory: str | os.PathLike[str]) -> str:
    """``directory`` as EFIT must be given it: with a trailing separator, and short enough.

    Raises :class:`ValueError` past :data:`TABLE_DIR_MAX_CHARS`, naming the
    limit, rather than letting EFIT cut the path and fail on a table that is
    in fact present.
    """
    text = os.fspath(directory)
    if not text.endswith(("/", os.sep)):
        text += "/"
    if len(text) > TABLE_DIR_MAX_CHARS:
        raise ValueError(
            f"EFIT truncates TABLE_DIR at {TABLE_DIR_MAX_CHARS} characters and this one has "
            f"{len(text)}: {text}. Place the tables under a shorter root, or link to them."
        )
    return text


def efund_config_from_manifest(manifest: Mapping[str, Any], **overrides: Any) -> EFUNDConfig:
    """The :class:`EFUNDConfig` a table manifest records, with ``overrides`` applied.

    How a table for another era is made comparable to an existing one: the
    grid, flags and quadrature are the recorded table's, so the machine
    geometry is the only thing that differs between the two.
    """
    recorded = (manifest.get("efund") or {}).get("config")
    if not recorded:
        raise ValueError("the table manifest records no EFUND configuration")
    values: dict[str, Any] = {}
    for section in ("grid", "flags", "quadrature"):
        values.update(recorded.get(section) or {})
    if recorded.get("device"):
        values["device"] = recorded["device"]
    values.update(overrides)
    return EFUNDConfig(**values)


def _fortran_e(value: float, width: int = 14, digits: int = 6) -> str:
    """Fortran ``Ew.d``: a mantissa in [0.1, 1), as EFIT's own files carry it."""
    value = float(value)
    if value == 0.0:
        mantissa, exponent = 0.0, 0
    else:
        exponent = int(np.floor(np.log10(abs(value)))) + 1
        mantissa = value / 10.0**exponent
        if abs(round(mantissa, digits)) >= 1.0:
            mantissa /= 10.0
            exponent += 1
        elif abs(round(mantissa, digits)) < 0.1:
            mantissa *= 10.0
            exponent -= 1
    return f"{mantissa:.{digits}f}E{exponent:+03d}".rjust(width)


def write_limiter_file(static_ods: Any, path: str | os.PathLike[str]) -> Path:
    """Write EFIT's ``lim.dat`` from the static ODS's limiter outline.

    The outline is the wall IDS limiter, which is the one every other code
    limits against too; writing it from the era's own static ODS keeps the two
    from drifting apart when an era changes the wall.
    """
    r = np.asarray(static_ods["wall.description_2d.0.limiter.unit.0.outline.r"], dtype=float)
    z = np.asarray(static_ods["wall.description_2d.0.limiter.unit.0.outline.z"], dtype=float)
    if r.shape != z.shape or r.ndim != 1 or r.size < 3:
        raise ValueError(f"the limiter outline must be matching R and Z of three or more points, got {r.shape} and {z.shape}")
    lines = [f"{0:7d}{r.size:13d}"]
    lines += [_fortran_e(ri) + _fortran_e(zi) for ri, zi in zip(r, z)]
    target = Path(path)
    target.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return target


class TableExistsError(FileExistsError):
    """The destination already holds a complete table (it has a manifest)."""


@contextmanager
def _exclusive(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``lock_path`` for the duration.

    Two pipeline processes that share a FileDB may both find an era's table
    missing; without it the second to finish would delete the first one's
    complete table -- possibly while a constraint job reads it -- and replace
    it with a new mtime.  POSIX only: on Windows the build is unlocked.
    """
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def generate_era_table(
    era: str,
    output: str | os.PathLike[str],
    *,
    config: EFUNDConfig | None = None,
    base_table_dir: str | os.PathLike[str] | None = None,
    acceptance_envelope: bool = True,
    label: str | None = None,
    extra: Mapping[str, Any] | None = None,
    replace_incomplete: bool = False,
) -> EFUNDResult:
    """Build a complete, runnable EFIT table directory for one machine era.

    The chain is ``build_static_ods(era) -> mhdin.dat -> efund -> tables +
    manifest``, plus the ``lim.dat`` EFIT limits against, written from the
    same static ODS.  ``config`` defaults to the EFUND configuration of
    ``base_table_dir``'s manifest (see :func:`efund_config_from_manifest`), so
    a generated table differs from the base only in geometry.

    The directory is built beside ``output`` and renamed into place once it
    holds a manifest, so ``output`` is either absent or a complete table --
    never a half-written one an interrupted run left behind.  The build holds
    a lock beside ``output``, so a second builder waits and then finds the
    table present (:class:`TableExistsError`).  A failed EFUND run leaves
    ``output`` untouched and its logs in ``<output>.failed-logs``; the staging
    directory, some 170 MB at 129x129, is removed either way, so a result
    that is not ok names ``output`` as its ``workdir`` (the directory that
    would have been built, absent) and lists no files.

    ``lim.dat`` is written before the manifest and recorded under
    ``table.files`` with its hash, so it is part of ``table.identity``: two
    tables that differ only in the limiter are different tables to EFIT.

    An ``output`` that exists without a manifest is refused unless it is empty
    or ``replace_incomplete`` is set -- by a caller that owns the directory,
    such as the pipeline rule, whose cleanup removes only the manifest.
    """
    import shutil

    from vaft.machine_mapping.efund_geometry import vest_acceptance_envelope
    from vaft.omas.vest_upstream import build_static_ods

    final = Path(output).expanduser()
    table_dir_text(final)
    if config is None:
        if base_table_dir is None:
            config = EFUNDConfig()
        else:
            base = read_table_manifest(base_table_dir)
            if base is None:
                raise ValueError(f"{base_table_dir} has no {TABLE_MANIFEST_NAME} to take the EFUND configuration from")
            config = efund_config_from_manifest(base)

    with _exclusive(final.with_name(f".{final.name}.lock")):
        if (final / TABLE_MANIFEST_NAME).is_file():
            raise TableExistsError(f"{final} already holds a table; remove it to regenerate")
        if final.is_dir() and any(final.iterdir()) and not replace_incomplete:
            raise FileExistsError(f"{final} is not empty and holds no table manifest; refusing to replace it")

        staging = final.with_name(f".{final.name}.partial-{os.getpid()}")
        if staging.exists():
            shutil.rmtree(staging)
        config = EFUNDConfig(**{**_config_fields(config), "workdir": staging})
        try:
            started = time.perf_counter()
            ods, static_manifest = build_static_ods(era)
            envelope = (
                vest_acceptance_envelope(ods, nw=config.nw, rleft=config.rleft, rright=config.rright)
                if acceptance_envelope
                else None
            )
            inputs = prepare_efund_inputs(ods, config, manifest=static_manifest, envelope=envelope)
            result = run_efund(inputs, config)
            if not result.ok:
                result.logs = _keep_failure_logs(result.logs, final.with_name(f"{final.name}.failed-logs"))
                # The staging directory is about to go: point at the table
                # that was not built rather than at paths that no longer exist.
                result.workdir = final
                result.files = {}
                return result
            # The limiter is an input EFIT reads from the table directory, so
            # it is part of the table: written before the manifest and hashed
            # into it (`expected` has no size for it; EFUND did not write it).
            result.files[LIMITER_NAME] = write_limiter_file(ods, staging / LIMITER_NAME)
            if base_table_dir is not None:
                for name in REFERENCE_COMPANIONS:
                    origin = Path(base_table_dir).expanduser() / name
                    if origin.is_file():
                        shutil.copy2(origin, staging / name)
            write_table_manifest(
                result,
                inputs,
                config,
                label=label or f"{era}-{config.table_suffix}",
                extra={
                    **(dict(extra) if extra else {}),
                    "limiter": "lim.dat written from the era's static ODS wall limiter",
                    "seconds": time.perf_counter() - started,
                },
            )

            if final.exists():
                # Empty, or incomplete and the caller owns it (checked above).
                shutil.rmtree(final)
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging, final)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
    result.workdir = final
    result.manifest = final / TABLE_MANIFEST_NAME
    result.files = {name: final / Path(path).name for name, path in result.files.items()}
    result.logs = tuple(final / Path(path).name for path in result.logs)
    return result


def _keep_failure_logs(logs: Sequence[Path], destination: Path) -> tuple[Path, ...]:
    """Copy a failed run's logs out of the staging directory before it is removed."""
    import shutil

    kept: list[Path] = []
    for log in logs:
        log = Path(log)
        if log.is_file():
            destination.mkdir(parents=True, exist_ok=True)
            target = destination / log.name
            shutil.copy2(log, target)
            kept.append(target)
    return tuple(kept)


def _config_fields(config: EFUNDConfig) -> dict[str, Any]:
    return {name: getattr(config, name) for name in EFUNDConfig.__dataclass_fields__}
