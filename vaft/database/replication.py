"""Replicate finalized canonical FileDB products into a named HSDS source.

The canonical FileDB is the authoritative store. HSDS is a synchronized remote
representation of it, so this module copies an already-finalized product; it
does not construct one, and it disseminates nothing.

Three states are kept apart on purpose:

1. the local stage product is completed
2. it has been replicated to HSDS
3. the replica has been read back and compared against what was sent

A product sitting on disk says nothing about (2), so replication records its own
state in a ``replication.json`` beside the stage manifest rather than letting the
presence of either imply the other.

Each stage replicates only the IDS subtree it owns
(:data:`vaft.database.sources.STAGE_REPLICATION`), so stages that share a shot
folder -- or an IDS name across two sources -- do not overwrite one another.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import re
import logging
from pathlib import Path
import shutil
import tempfile
import time
from collections.abc import Iterable
from collections.abc import Callable
from typing import Any, NamedTuple

from . import sources as _sources
from .filedb import (
    LEGACY_FAMILY,
    LEGACY_REFINEMENT,
    FileDB,
    OMASStage,
    stage_lineage,
)
from ._master_lock import shot_master_lock
from .sources import MissingSourceError


logger = logging.getLogger(__name__)

REPLICATION_SCHEMA_VERSION = 1

#: Manifest statuses whose product is finished enough to replicate. A stage that
#: was skipped or blocked has no product to send, and a failed one must
#: not have its partial output mistaken for a result.
REPLICABLE_STATUSES = frozenset({"success", "partial", "completed"})
#: The stage status a solver stage records when it finished and produced
#: nothing -- an EFIT run whose slices all failed is ``no_output``, and the
#: CHEASE stage that follows it is ``no_output`` too. Replication records
#: ``skipped`` for it instead of failing: a failure leaves the record missing,
#: and a new-shot worker would retry the same replication until it gave up
#: while the shot's other stages were already published (48940, 2026-10-02).
NOTHING_TO_REPLICATE_STATUSES = frozenset({"no_output"})

#: ``no_output`` alone does not say *why*. The solver stage's own
#: ``<stage>_status`` does, and only these reasons are "nothing to publish":
#: the solver ran and no slice survived, there was no upstream equilibrium to
#: refine, the stage is switched off in the configuration, or (eddy) a PF
#: circuit the solve needs was never recorded for the shot -- a property of the
#: data that no rerun changes. Anything else -- an executable that is
#: not there, any other missing input, an error -- is a fault a person has to
#: see, and still fails the replication. In particular an EFIT
#: ``completed: returncode=0; gfiles=N`` that still ended ``no_output`` wrote
#: g-files that could not be read or converted: a fault, so it is not listed.
_NOTHING_BY_DESIGN = re.compile(
    r"^(completed_no_gfiles\b"      # EFIT ran: no slice produced a g-file
    r"|failed: refined_gfiles=0\b"  # CHEASE ran: every slice a solver verdict
    r"|skipped: no EFIT gfiles\b"   # CHEASE: nothing upstream to refine
    r"|skipped: required input unavailable\b"  # eddy: a PF circuit was never recorded
    r"|skipped: not applicable: "  # EFIT: a vacuum / BD-failure shot has no plasma current
    r"|skipped: \w+\.run=false\b)"   # switched off on purpose
)


def _nothing_to_replicate(manifest: dict[str, Any], stage: str) -> str | None:
    """Why a finished stage has nothing to publish, or ``None`` if it may."""
    status = str(manifest.get("status", "")).strip().lower()
    if status not in NOTHING_TO_REPLICATE_STATUSES:
        return None
    reason = str(manifest.get(f"{stage}_status", "")).strip()
    if not _NOTHING_BY_DESIGN.match(reason):
        raise ProductNotEligibleError(
            f"The {stage} stage is {status!r} for a reason that is a fault, not a result "
            f"({reason or f'no {stage}_status recorded'}); there is nothing to replicate."
        )
    return f"The {stage} stage finished as {status!r} ({reason.splitlines()[0]}): nothing to publish."


class ReplicationError(RuntimeError):
    """Raised when a stage product cannot be replicated."""


class StageNotReplicableError(ReplicationError):
    """Raised when a stage has no destination or no wired rule."""


class ProductNotEligibleError(ReplicationError):
    """Raised when the local stage product is not finished enough to send."""


class RoundTripValidationError(ReplicationError):
    """Raised when the replica does not match what was sent."""


@dataclass(frozen=True)
class ReplicationRecord:
    """What happened when one stage product was sent to a named HSDS source."""

    stage: str
    shot: int
    source: str
    remote_uri: str
    ids: tuple[str, ...]
    occurrence: int
    product_sha256: str
    #: ``replicated``, ``validated``, ``failed``, or ``skipped``: nothing was
    #: published, and the record says why -- an optional stage with nothing
    #: accepted (e.g. no IMPA product for the sparse `impa` source), or a solver
    #: stage that finished ``no_output``.
    state: str
    attempts: int
    started_at: str
    completed_at: str | None = None
    round_trip: dict[str, Any] | None = None
    error: str | None = None
    #: The IDS a subset replication was asked for (``replicate_stage(...,
    #: ids=...)``); ``None`` for a replication of the whole stage.  A subset
    #: record never stands for a whole-stage replication.
    requested_ids: tuple[str, ...] | None = None
    schema_version: int = REPLICATION_SCHEMA_VERSION
    vaft_version: str = field(default_factory=lambda: _vaft_version())

    @property
    def replicated(self) -> bool:
        return self.state in {"replicated", "validated"}

    @property
    def validated(self) -> bool:
        return self.state == "validated"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ids"] = list(self.ids)
        if self.requested_ids is not None:
            payload["requested_ids"] = list(self.requested_ids)
        return payload


def _vaft_version() -> str:
    from ..version import __version__

    return __version__


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_record(path: Path) -> ReplicationRecord | None:
    """Return a previously written record, or ``None`` when there is none."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("schema_version") != REPLICATION_SCHEMA_VERSION:
        return None
    known = {f for f in ReplicationRecord.__dataclass_fields__}
    payload = {key: value for key, value in payload.items() if key in known}
    payload["ids"] = tuple(payload.get("ids", ()))
    if payload.get("requested_ids") is not None:
        payload["requested_ids"] = tuple(payload["requested_ids"])
    try:
        return ReplicationRecord(**payload)
    except TypeError:
        return None


def write_record(record: ReplicationRecord, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def is_reusable(
    record: ReplicationRecord | None,
    *,
    product_sha256: str,
    require_validation: bool,
    requested_ids: Iterable[str] | None = None,
) -> bool:
    """Whether a recorded replication still stands for the current product.

    Existence is not enough: the record has to describe *this* product, and to
    have reached the state the caller's contract asks for. A rebuilt product
    with the same path is a different product. A record of a subset
    replication (``replicate_stage(..., ids=...)``) stands only for a request
    of the same or fewer IDS (``requested_ids``), never for a whole-stage one
    (``requested_ids=None``).
    """
    if record is None:
        return False
    if record.product_sha256 != product_sha256:
        return False
    if record.requested_ids is not None and (
        requested_ids is None or not set(requested_ids) <= set(record.requested_ids)
    ):
        return False
    return record.validated if require_validation else record.replicated


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProductNotEligibleError(
            f"No stage manifest at {path}; a product is only replicated once the "
            "stage that produced it has recorded how."
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ProductNotEligibleError(f"Unreadable stage manifest {path}: {exc}") from exc


def _check_eligible(manifest: dict[str, Any], stage: str, product: Path) -> None:
    if not product.exists():
        raise ProductNotEligibleError(f"No {stage} product at {product}")
    status = str(manifest.get("status", "")).strip().lower()
    if not status:
        raise ProductNotEligibleError(
            f"The {stage} manifest records no status; refusing to replicate a "
            "product whose completion state is unknown."
        )
    if status not in REPLICABLE_STATUSES:
        raise ProductNotEligibleError(
            f"The {stage} stage is {status!r}, not one of "
            f"{', '.join(sorted(REPLICABLE_STATUSES))}; there is nothing to replicate."
        )


def _interferometer_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = _read_manifest(path)
    except (ValueError, RecursionError) as exc:
        raise ProductNotEligibleError(f"Unreadable interferometer manifest {path}") from exc
    if not isinstance(manifest, dict):
        raise ProductNotEligibleError(f"Invalid interferometer manifest {path}")
    return manifest


def _interferometer_sha256(manifest: dict[str, Any], shot: int, product: Path) -> str:
    """Bind a replicable LID manifest to this shot and its canonical product."""
    _check_eligible(manifest, "interferometer", product)
    output = manifest.get("output")
    if (
        manifest.get("stage") != "interferometer"
        or type(manifest.get("shot")) is not int
        or manifest["shot"] != shot
        or not isinstance(output, dict)
        or output.get("name") != product.name
    ):
        raise ProductNotEligibleError(
            f"Interferometer manifest does not identify shot {shot} product {product}"
        )
    try:
        digest = sha256_file(product)
    except OSError as exc:
        raise ProductNotEligibleError(f"Cannot read interferometer product {product}") from exc
    if output.get("sha256") != digest:
        raise ProductNotEligibleError(f"Interferometer manifest SHA-256 mismatch for {product}")
    return digest


def _check_interferometer_provenance(ods, manifest: dict[str, Any], shot: int) -> None:
    """A swap before the generator hashes its output can pass the file digest check."""
    import numpy as np

    pulse = ods.get("dataset_description.data_entry.pulse")
    if isinstance(pulse, (np.integer, np.ndarray)) and pulse.ndim == 0 and pulse.dtype.kind in "iu":
        pulse = int(pulse)
    if type(pulse) is not int or pulse != shot:
        raise ProductNotEligibleError(f"Interferometer pulse does not identify shot {shot}")

    inputs = manifest.get("input")
    sources = inputs.get("sources") if isinstance(inputs, dict) else None
    if not isinstance(sources, dict) or not sources or sources.keys() - {"94ghz", "282ghz"}:
        raise ProductNotEligibleError(f"Invalid interferometer input sources for shot {shot}")
    if "systems" in manifest:
        systems = manifest["systems"]
        if not isinstance(systems, list) or sorted(systems) != sorted(sources):
            raise ProductNotEligibleError(f"Conflicting interferometer systems for shot {shot}")

    expected = []
    for system, record in sources.items():
        if not isinstance(record, dict):
            raise ProductNotEligibleError(f"Invalid {system} input record for shot {shot}")
        uri, digest = record.get("source"), record.get("sha256")
        if (
            # Path.as_uri() grammar only: local file:///... or UNC file://host/share/file.
            not isinstance(uri, str)
            or not re.fullmatch(r"file://(?:/\S+|[^/\s]+/[^/\s]+/\S*[^/\s])", uri)
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ProductNotEligibleError(f"Invalid {system} input provenance for shot {shot}")
        expected.append(f"{uri} sha256={digest} ({system}; line_den, m^-2)")

    embedded = ods.get("interferometer.ids_properties.provenance.node.0.sources")
    if isinstance(embedded, np.ndarray):
        embedded = embedded.tolist()
    # Preserve multiplicity: a repeated source is not a second acquisition.
    if (
        not isinstance(embedded, (list, tuple))
        or not all(isinstance(item, str) for item in embedded)
        or sorted(embedded) != sorted(expected)
    ):
        raise ProductNotEligibleError(f"Interferometer sources do not match inputs for shot {shot}")


def _project(ods, ids_names: tuple[str, ...]) -> tuple[Any, tuple[str, ...]]:
    """Return a copy holding only the IDS this stage owns, plus provenance.

    The inverse is :func:`vaft.database.composition.compose_stage_products`,
    which unions per-stage subtrees back into one shot for a reader that needs
    more than one of them.  This splits on the way out; that joins on the way
    in, and neither hides which stage a subtree came from.
    """
    from omas import ODS

    projected = ODS(consistency_check=False)
    if "dataset_description" in ods:
        projected["dataset_description"] = ods["dataset_description"]
    present: list[str] = []
    for name in ids_names:
        if name in ods:
            projected[name] = ods[name]
            present.append(name)
    return projected, tuple(present)


#: HSDS status codes that say "this folder does not exist", as opposed to "the
#: folder could not be read". The same pair `require_source_exists` trusts.
_ABSENT_STATUS = (404, 410)


def _remote_entries(source: str, shot: int) -> tuple[str, ...]:
    """List a shot folder, treating a folder that *does not exist* as empty.

    Only a definite 404/410 is an absence -- a shot's first write has no folder
    and that is not an error. Every other failure (a timeout, a 503 from a busy
    server) is raised as itself: the callers decide from this listing whether a
    master exists to be merged, and reading "could not list" as "no master"
    replaces the shot's union master with a stage-only one.
    """
    from .utils import h5pyd

    try:
        return tuple(sorted(h5pyd.Folder(f"/{source}/{shot}/", mode="r")))
    except OSError as exc:
        status = exc.args[0] if exc.args else None
        if status in _ABSENT_STATUS:
            logger.debug("No shot folder at %s/%s: %s", source, shot, exc)
            return ()
        raise


def _published_ids(source: str, shot: int, ids: Iterable[str]) -> tuple[str, ...]:
    """The files of ``ids`` already stored in the shot's folder."""
    entries = set(_remote_entries(source, shot))
    return tuple(f"{name}.h5" for name in ids if f"{name}.h5" in entries)


def _remote_canonical_files(entries: Iterable[str]) -> tuple[str, ...]:
    from .h5image import is_derived_filename

    return tuple(
        sorted(
            name
            for name in entries
            if name.endswith(".h5")
            and name != "master.h5"
            and not is_derived_filename(name)
        )
    )


def _fetch_remote_master(source: str, shot: int, target: Path) -> Path | None:
    """Download the shot's master, or ``None`` when the shot has none yet.

    A failed download of a master that *does* exist is an error, not an absence.
    Reading it as an absence would skip the merge and quietly drop every other
    stage's IDS from the shot, so the two cases are distinguished by listing the
    folder first.
    """
    from .transport import run_hsget

    if "master.h5" not in _remote_entries(source, shot):
        return None
    run_hsget(f"hdf5://{source}/{shot}/master.h5", target)
    if not target.exists():
        raise ReplicationError(
            f"hdf5://{source}/{shot}/master.h5 is listed but could not be "
            "materialized; refusing to write a master that would hide the "
            "IDS already stored for this shot."
        )
    return target


def _require_remote_entries(source: str, shot: int) -> tuple[str, ...]:
    """List a shot folder, letting a failure surface instead of reading as empty.

    :func:`_remote_entries` reads a folder that does not exist (404/410) as
    empty, because a shot's first write has no folder and that is not an error.
    Here even that is a failure: the caller has just uploaded a payload, so the
    folder must exist.
    """
    from .utils import h5pyd

    return tuple(sorted(h5pyd.Folder(f"/{source}/{shot}/", mode="r")))


def _master_finalizer(
    source: str, shot: int, previous_master: Path | None
) -> Callable[[Path], None] | None:
    """Return a hook that merges ``previous_master``'s links into a local master.

    Handed to the writer so it runs after the payload is remote and before the
    master is replaced. The remote master therefore moves from the previous
    state straight to the previous state plus this stage, in one write, and is
    never observably stage-only.
    """
    if previous_master is None:
        return None

    def finalize(local_master: Path) -> None:
        from .staging import merge_master_links

        # `_remote_entries` reads an absent folder as empty, which is right for
        # a first write but dangerous here: an empty listing makes
        # `merge_master_links` drop every carried link, and this master is
        # about to become the commit point. So the listing is taken strictly.
        # The payload is already uploaded, so a
        # healthy folder cannot be empty, and a failure is retried by the caller
        # rather than committed as a pruned master.
        present = _remote_canonical_files(_require_remote_entries(source, shot))
        if not present:
            raise ReplicationError(
                f"/{source}/{shot}/ lists no IDS files immediately after this "
                "write uploaded its payload. Refusing to merge against an empty "
                "listing: it would drop every link the stored master carries and "
                "publish a master describing only this stage."
            )
        merge_master_links(local_master, previous_master, present_files=present)

    return finalize


def merge_remote_master(source: str, shot: int, previous_master: Path | None) -> tuple[str, ...]:
    """Fold a pre-write master's links back into the one the write just left.

    Writing a stage leaves a master describing only that stage's IDS. The eager
    reader resolves a shot's contents from those links, so without this every
    other stage's IDS would go missing from the shot the moment one stage was
    replicated.
    """
    if previous_master is None:
        return ()
    from .staging import merge_master_links
    from .transport import run_hsload, verify_uploaded_image

    with shot_master_lock(source, shot), tempfile.TemporaryDirectory(prefix="vaft-master-merge-") as workdir:
        current = Path(workdir) / "master.h5"
        if _fetch_remote_master(source, shot, current) is None:
            # The write we just made must have left one.
            raise ReplicationError(
                f"hdf5://{source}/{shot}/master.h5 is missing after a write; "
                "cannot merge the IDS already stored for this shot."
            )
        added = merge_master_links(
            current,
            previous_master,
            present_files=_remote_canonical_files(_remote_entries(source, shot)),
        )
        if not added:
            return ()
        remote_uri = f"hdf5://{source}/{shot}/master.h5"
        run_hsload(current, remote_uri)
        verify_uploaded_image(current, remote_uri)
    return added


def _link_template(master) -> tuple[str, str] | None:
    """Return the ``(filename prefix, path prefix)`` this master's links use.

    Read off a link the master already carries rather than assumed, so a
    rebuilt link has exactly the shape the IMAS writer chose for its siblings
    (``./magnetics.h5`` -> ``magnetics`` today).
    """
    import h5py

    for name in master:
        link = master.get(name, getlink=True)
        if not isinstance(link, h5py.ExternalLink):
            continue
        filename, target = f"{name}.h5", str(link.path)
        if link.filename.endswith(filename) and target.endswith(name):
            return (
                link.filename[: -len(filename)],
                target[: -len(name)],
            )
    return None


#: The IMAS "no value" fills: EMPTY_FLOAT is -9e40, EMPTY_INT -999999999.
_EMPTY_FLOAT_BELOW = -8.9e40
_EMPTY_INT = -999999999


def _leaf_holds_data(name: str, value) -> bool:
    """Whether one dataset of an IMAS HDF5 file carries a value.

    ``ids_properties`` and the ``*SHAPE`` bookkeeping are written for every
    IDS, data or not, so they never count.
    """
    import numpy as np

    leaf = name.rsplit("/", 1)[-1]
    if leaf.startswith("ids_properties") or leaf.endswith("SHAPE"):
        return False
    array = np.asarray(value)
    if array.size == 0:
        return False
    if array.dtype.kind == "f":
        return bool(np.any(array > _EMPTY_FLOAT_BELOW))
    if array.dtype.kind in "iu":
        return bool(np.any(array != _EMPTY_INT))
    if array.dtype.kind in "SOU":
        return any(
            (item.decode("utf-8", "replace") if isinstance(item, bytes) else str(item)) != ""
            for item in array.ravel()
        )
    return True


def _leaf_is_nan(name: str, value) -> bool:
    """Whether one float dataset carries NaN: shaped, computed, undefined -- not a fill."""
    import numpy as np

    leaf = name.rsplit("/", 1)[-1]
    if leaf.startswith("ids_properties") or leaf.endswith("SHAPE"):
        return False
    array = np.asarray(value)
    return array.size > 0 and array.dtype.kind == "f" and bool(np.any(np.isnan(array)))


#: What :func:`ids_file_content` can say about a stored IDS file.
DATA = "data"
NAN_ONLY = "nan_only"
STUB = "stub"


def ids_file_content(path: Path) -> str:
    """Classify a local IMAS HDF5 IDS file by what its leaves carry.

    ``data`` when any leaf holds a value. ``stub`` when every leaf is an IMAS
    fill value and every array of structures has zero entries: five
    ``equilibrium.h5`` files on ``main`` (39240, 43245, 44148, 44453, 44604)
    are like that -- ``time_slice`` empty, ``time`` -9e40 -- and a master that
    does not link them hides nothing; linking them makes the shot read as
    having an equilibrium with no data in it. ``nan_only`` when no leaf holds
    a value but some float array holds NaN: a fit that failed and was stored
    as computed is shaped data with no number in it, which is neither a
    value to show nor the empty file a stub is, so it is reported apart.
    """
    import h5py

    found = STUB

    def visit(name, node):
        nonlocal found
        if found == DATA or not isinstance(node, h5py.Dataset):
            return
        value = node[()]
        if _leaf_holds_data(name, value):
            found = DATA
        elif found == STUB and _leaf_is_nan(name, value):
            found = NAN_ONLY

    with h5py.File(path, "r") as handle:
        handle.visititems(visit)
    return found


def ids_file_holds_data(path: Path) -> bool:
    """Whether a local IMAS HDF5 IDS file carries any value (:func:`ids_file_content`)."""
    return ids_file_content(path) == DATA


class UnlinkedFiles(NamedTuple):
    """IDS files in a shot folder that its master does not link."""

    #: Files carrying data: a reader resolving the shot cannot see them.
    hidden: tuple[str, ...]
    #: Files carrying no value at all (:func:`ids_file_content`). Leaving
    #: them unlinked hides nothing, so a repair never links them.
    stubs: tuple[str, ...]
    #: Files whose arrays are shaped but hold only NaN: no value to show, yet
    #: not empty. Reported apart from the stubs; a repair does not link them
    #: either, a shot must not read as having a profile made of NaN.
    nan_only: tuple[str, ...] = ()


def classify_unlinked_remote_files(
    source: str, shot: int, *, repair: bool = False
) -> UnlinkedFiles:
    """Report, and optionally relink, IDS files the shot's master does not name.

    A master left stage-only -- by a client older than the merge-before-upload
    ordering, or by a write interrupted between its master upload and its merge
    -- hides every other stage's IDS although their files are still in the
    folder. No previous master survives to carry the links from, so they are
    rebuilt from the folder listing, in the shape of a link the master still
    holds.

    Each unlinked file is downloaded and read first: one holding no value is a
    stub, not hidden data, and is reported apart and never linked; one whose
    arrays hold only NaN is reported under ``nan_only``, apart from both. With
    ``repair`` only the ``hidden`` files are relinked.
    """
    import h5py

    from .staging import external_h5_links
    from .transport import run_hsget, run_hsload, verify_uploaded_image

    with shot_master_lock(source, shot), tempfile.TemporaryDirectory(prefix="vaft-master-repair-") as workdir:
        current = _fetch_remote_master(source, shot, Path(workdir) / "master.h5")
        if current is None:
            return UnlinkedFiles((), ())
        present = _remote_canonical_files(_require_remote_entries(source, shot))
        linked = set(external_h5_links(current))
        hidden: list[str] = []
        stubs: list[str] = []
        nan_only: list[str] = []
        by_content = {DATA: hidden, STUB: stubs, NAN_ONLY: nan_only}
        for name in present:
            if name in linked:
                continue
            local = run_hsget(f"hdf5://{source}/{shot}/{name}", Path(workdir) / name)
            by_content[ids_file_content(local)].append(name)
        result = UnlinkedFiles(tuple(hidden), tuple(stubs), tuple(nan_only))
        if not hidden or not repair:
            return result
        with h5py.File(current, "r+") as master:
            template = _link_template(master)
            if template is None:
                raise ReplicationError(
                    f"hdf5://{source}/{shot}/master.h5 does not link {', '.join(hidden)} "
                    "and carries no link to copy the shape of; it cannot be "
                    "rebuilt from the folder listing."
                )
            file_prefix, path_prefix = template
            for filename in hidden:
                stem = filename[: -len(".h5")]
                master[stem] = h5py.ExternalLink(
                    f"{file_prefix}{filename}", f"{path_prefix}{stem}"
                )
        remote_uri = f"hdf5://{source}/{shot}/master.h5"
        run_hsload(current, remote_uri)
        verify_uploaded_image(current, remote_uri)
    return result


def unlinked_remote_files(
    source: str, shot: int, *, repair: bool = False
) -> tuple[str, ...]:
    """The data-carrying files of :func:`classify_unlinked_remote_files`."""
    return classify_unlinked_remote_files(source, shot, repair=repair).hidden


#: Leaves the IMAS Access Layer stamps into an IDS as it writes it. They record
#: which library performed the write -- ``access_layer`` is the imas_core
#: version, ``access_layer_language`` the binding -- so they exist in a replica
#: and cannot exist in the OMAS JSON product it was built from. Comparing them
#: measures the writer, not the data.
WRITE_PROVENANCE_LEAVES = (
    "access_layer",
    "access_layer_language",
)


def _is_write_provenance(path: str) -> bool:
    """Whether an ODS path is an Access Layer write stamp rather than data."""
    return any(
        path.endswith(f"ids_properties.version_put.{leaf}")
        for leaf in WRITE_PROVENANCE_LEAVES
    )


def _is_empty_left_unwritten(entry) -> bool:
    """Whether a difference is just an empty local array the AL did not store.

    A diagnostic channel that was unavailable for a shot -- a disabled PF coil,
    a field code the DAQ never recorded -- reaches the product as a zero-length
    array. IMAS stores no such node, so the replica simply lacks the path. Both
    sides say "no data here"; only the representation differs, and reporting it
    as a regression would leave almost every shot unvalidated, since some
    channel is unavailable on most of them.

    Deliberately narrow: it fires only when the local side is genuinely empty.
    A path missing from the replica while the local product has values is real
    data loss and still fails.
    """
    from ..omas.comparison import DifferenceKind

    if entry.kind is not DifferenceKind.MISSING_CANDIDATE:
        return False
    shape = entry.reference_shape
    if shape is None:
        return False
    try:
        return any(int(dim) == 0 for dim in shape)
    except (TypeError, ValueError):
        return False


def _round_trip(sent, *, shot: int, source: str, ids: tuple[str, ...], occurrence: int) -> dict[str, Any]:
    """Read the replica back and compare it against what was sent."""
    from ..omas.comparison import ParityClassification, compare_ods
    from . import load as load_remote

    # cache="off": the check must read the server, and a copy of what was just
    # uploaded is never read again -- with "auto" every validated replica
    # piled up in ~/.cache/vaft/hsds (539 GiB on vestserver).
    replica = load_remote(
        shot,
        source=source,
        paths=list(ids),
        occurrence=occurrence or None,
        cache="off",
    )
    comparison = compare_ods(
        sent,
        replica,
        scope="reference",
        paths=[f"{name}.*" for name in ids],
        reference_label="local product",
        candidate_label=f"hdf5://{source}/{shot}/",
    )
    summary = comparison.summary()

    # The comparator has no exclusion filter, so the write stamps are dropped
    # from the verdict here rather than from the inputs -- nothing is mutated,
    # nothing is copied, and the count stays visible in the record.
    regressions = [
        entry
        for entry in comparison.entries
        if entry.classification is ParityClassification.REGRESSION
        and not _is_write_provenance(entry.path)
        and not _is_empty_left_unwritten(entry)
    ]
    excluded = sum(
        1
        for entry in comparison.entries
        if _is_write_provenance(entry.path)
    )
    empty_unwritten = sum(
        1 for entry in comparison.entries if _is_empty_left_unwritten(entry)
    )
    summary = {
        **summary,
        "passed": not regressions,
        "write_provenance_excluded": excluded,
        "empty_arrays_unwritten": empty_unwritten,
    }
    if regressions:
        paths = ", ".join(entry.path for entry in regressions[:5])
        raise RoundTripValidationError(
            f"The {source} replica of shot {shot} does not match what was sent "
            f"({len(regressions)} path(s), e.g. {paths}): {summary}"
        )
    return summary


def replicate_stage(
    stage: str | OMASStage,
    shot: int,
    *,
    filedb: FileDB,
    family: str = LEGACY_FAMILY,
    refinement: str = LEGACY_REFINEMENT,
    product: str | None = None,
    attempts: int = 3,
    retry_delay: float = 5.0,
    validate: bool = True,
    force: bool = False,
    ids: Iterable[str] | None = None,
) -> ReplicationRecord:
    """Replicate one completed canonical FileDB stage product into HSDS.

    ``ids`` publishes only those of the stage's owned IDS -- a corrective update
    that changed one IDS of a product (``vaft.database.barometry_update``)
    rewrites that IDS file and nothing else.  It must name IDS the stage owns;
    the default is all of them.

    Returns the record that was written. Re-running is cheap: a record that
    already describes this exact product in the required state is reused rather
    than re-sent, so a rerun never repeats the solver stage that produced it.

    Durability, stated exactly. A shot's ``master.h5`` names every IDS file
    beside it and is what a reader resolves the shot from, so replacing it is
    the commit point. It is uploaded last, and the pre-write master's links are
    merged into it locally beforehand, so the remote master moves from the
    previous state straight to the previous state plus this stage in one write.
    A crash at any point therefore cannot orphan IDS already published for this
    shot.

    This is commit ordering, **not** transactionality. An interrupted write can
    still leave its own payload partly uploaded with the master not yet
    replaced, so this stage's data may be missing until a retry. Nothing here
    rolls a partial payload back.
    """
    name = OMASStage(stage).value

    # One statement of the lineage, used twice: it names the local product's
    # path and computes the remote destination. Deriving the destination from
    # the same values is what stops the two from disagreeing -- a stage product
    # read from `magnetic/chease/rdcon` cannot be sent to another product's
    # source without changing this one call.
    entry = _sources.replication_for_stage(
        stage, family=family, refinement=refinement, product=product
    )
    if entry.source is None:
        raise StageNotReplicableError(
            f"The {name} stage is not replicated to HSDS"
            + (f" ({entry.note})" if entry.note else "")
        )
    if entry.deferred_to is not None:
        raise StageNotReplicableError(
            f"Replication of the {name} stage is not wired yet; it belongs to "
            f"issue {entry.deferred_to}."
        )
    # After the two "there is nowhere to send this" guards, so a stage that is
    # not replicated at all says that rather than complaining about a lineage
    # argument it would never have used.
    lineage = stage_lineage(
        name, family=family, refinement=refinement, product=product
    )
    # writable=True is what makes it impossible to replicate into `public`.
    source = _sources.resolve(entry.source, writable=True)
    if ids is not None:
        requested = tuple(dict.fromkeys(str(item) for item in ids))
        foreign = [item for item in requested if item not in entry.ids]
        if not requested or foreign:
            raise ValueError(
                f"ids must name IDS the {name} stage owns ({', '.join(entry.ids)}); "
                f"got {list(requested)}"
            )
        entry = replace(entry, ids=requested)
    requested_ids = entry.ids if ids is not None else None

    shot = int(shot)
    product_path = filedb.omas_product(name, shot=shot, **lineage)
    manifest_path = filedb.omas_manifest(name, shot=shot, **lineage)
    record_path = filedb.omas_replication_record(name, shot=shot, **lineage)

    def skipped(reason: str) -> ReplicationRecord:
        """Record why the stage published nothing, and carry on."""
        record = ReplicationRecord(
            requested_ids=requested_ids,
            stage=name, shot=shot, source=source,
            remote_uri=f"hdf5://{source}/{shot}/", ids=entry.ids,
            occurrence=entry.occurrence,
            product_sha256=sha256_file(product_path) if product_path.exists() else "",
            state="skipped", attempts=0, started_at=_now(), completed_at=_now(),
            error=reason,
        )
        write_record(record, record_path)
        logger.info("shot %s %s not published to %s: %s", shot, name, source, reason)
        return record

    def published_ids_retried() -> tuple[str, ...]:
        """List what the shot already holds, retried like a write would be.

        The listing is the one remote call on the skipped path. A busy or
        refusing server is transient, not a verdict on the stage, so it is
        tried ``attempts`` times and then recorded ``failed`` and raised as a
        ReplicationError, the same bookkeeping as a failed publish; letting
        the OSError escape left no record and no retry at all.
        """
        started_at = _now()
        for attempt in range(1, max(1, attempts) + 1):
            try:
                return _published_ids(source, shot, entry.ids)
            except OSError as exc:
                logger.warning(
                    "shot %s %s listing attempt %s/%s failed: %s",
                    shot, name, attempt, attempts, exc,
                )
                if attempt < attempts:
                    time.sleep(retry_delay)
                    continue
                record = ReplicationRecord(
                    requested_ids=requested_ids,
                    stage=name, shot=shot, source=source,
                    remote_uri=f"hdf5://{source}/{shot}/", ids=entry.ids,
                    occurrence=entry.occurrence,
                    product_sha256=sha256_file(product_path) if product_path.exists() else "",
                    state="failed", attempts=attempt, started_at=started_at,
                    error=f"could not list hdf5://{source}/{shot}/: {exc}",
                )
                write_record(record, record_path)
                raise ReplicationError(
                    f"Could not list hdf5://{source}/{shot}/ for shot {shot} {name} "
                    f"after {attempts} attempt(s): {exc}"
                ) from exc
        raise AssertionError("unreachable")  # pragma: no cover

    if name == "interferometer":
        # An optional LID acquisition can be absent, but a broken binding
        # must never become a skip or reuse a previously validated record.
        manifest = _interferometer_manifest(manifest_path)
        status = str(manifest.get("status", "")).strip().lower()
        if status in {"unavailable", "failed"}:
            return skipped(f"The interferometer stage is {status!r} and has nothing to replicate.")
        product_sha256 = _interferometer_sha256(manifest, shot, product_path)
    else:
        try:
            manifest = _read_manifest(manifest_path)
            nothing = _nothing_to_replicate(manifest, name)
            if nothing is not None:
                stale = published_ids_retried()
                if stale:
                    # Skipping would leave an earlier run's IDS on the shot,
                    # linked and read as current, under a record saying nothing
                    # was published. Fail instead, so it is seen and retired.
                    raise ProductNotEligibleError(
                        f"{nothing[:-1]}, but hdf5://{source}/{shot}/ still holds "
                        f"{', '.join(stale)} from an earlier run; retire it before "
                        "recording this stage as skipped."
                    )
                return skipped(nothing)
            _check_eligible(manifest, name, product_path)
        except ProductNotEligibleError as error:
            if not entry.optional:
                raise
            return skipped(str(error))
        product_sha256 = sha256_file(product_path)

    if name == "interferometer":
        from ..omas import load as load_local

        # Even a matching replication record cannot attest to the current input manifest.
        # A pathname can be replaced and restored entirely inside load_local.
        # Check the private copy itself before handing it to the HDF5 reader.
        try:
            with tempfile.TemporaryDirectory(prefix="vaft-lid-") as workdir:
                snapshot = Path(workdir) / product_path.name
                shutil.copyfile(product_path, snapshot)
                if sha256_file(snapshot) != product_sha256:
                    raise ProductNotEligibleError(
                        f"Interferometer product changed during copy: {product_path}"
                    )
                ods = load_local(snapshot)
                _check_interferometer_provenance(ods, manifest, shot)
        except (OSError, ValueError, TypeError, LookupError, AttributeError) as exc:
            raise ProductNotEligibleError(f"Cannot load interferometer product {product_path}") from exc
        current = _interferometer_manifest(manifest_path)
        current_sha256 = _interferometer_sha256(current, shot, product_path)
        if current_sha256 != product_sha256 or current != manifest:
            raise ProductNotEligibleError(
                f"Interferometer manifest changed during load: {manifest_path}"
            )

    previous = read_record(record_path)
    if not force and is_reusable(
        previous,
        product_sha256=product_sha256,
        require_validation=validate,
        requested_ids=requested_ids,
    ):
        logger.info(
            "shot %s %s already replicated to %s; product unchanged", shot, name, source
        )
        return previous

    from . import save as save_remote

    if name != "interferometer":
        from ..omas import load as load_local

        ods = load_local(product_path)
    projected, present = _project(ods, entry.ids)
    if not present and entry.optional:
        return skipped(
            f"The {name} product at {product_path} carries none of the IDS this stage "
            f"owns ({', '.join(entry.ids)})."
        )
    if not present:
        raise ProductNotEligibleError(
            f"The {name} product at {product_path} carries none of the IDS this stage "
            f"owns ({', '.join(entry.ids)}); there is nothing to replicate."
        )

    occurrence = {ids_name: entry.occurrence for ids_name in present} if entry.occurrence else {}
    started_at = _now()
    remote_uri = f"hdf5://{source}/{shot}/"
    last_error: Exception | None = None
    made = 0

    with tempfile.TemporaryDirectory(prefix="vaft-replicate-") as workdir:
        from .utils import require_source_exists

        previous_master: Path | None = None
        captured = False

        for attempt in range(1, max(1, attempts) + 1):
            made = attempt
            try:
                # Inside the loop: a genuinely missing namespace still fails
                # fast and unretried (MissingSourceError is not transient), but
                # a server too busy to answer the probe is retried like any
                # other transient remote failure.
                require_source_exists(source)
                # One writer of this shot's master at a time on this host
                # (vaft.database._master_lock), from the capture below through
                # the safety-net merge.
                # The write path takes the same lock again (it is re-entrant)
                # and re-reads the stored master right before replacing it.
                with shot_master_lock(source, shot):
                    if not captured:
                        # Captured once, before any write: a write leaves behind a
                        # master describing only this stage, so a retry that
                        # re-read it would merge against its own first attempt and
                        # lose the other stages for good. Behind the probe so an
                        # unprovisioned namespace costs no remote fetch; a fetch
                        # that fails is retried, having written nothing.
                        previous_master = _fetch_remote_master(
                            source, shot, Path(workdir) / "master.previous.h5"
                        )
                        captured = True
                    # The merge happens locally, on the master about to be
                    # uploaded, rather than afterwards on the one already there.
                    # Doing it afterwards leaves the remote master describing only
                    # this stage for the length of a fetch-merge-upload round trip,
                    # and a crash inside that window hides every other stage's IDS
                    # exactly as an out-of-order payload upload would.
                    save_remote(
                        projected,
                        shot,
                        source=source,
                        occurrence=occurrence or None,
                        finalize_master=_master_finalizer(source, shot, previous_master),
                    )
                    # Kept as a safety net: after a local merge it finds nothing to
                    # add and returns without writing. It still repairs a master
                    # left stage-only by an older client or an interrupted write.
                    merge_remote_master(source, shot, previous_master)
                last_error = None
                break
            except MissingSourceError:
                # Provisioning is an operator action; retrying cannot fix it.
                raise
            except Exception as exc:  # noqa: BLE001 - retried, then recorded
                last_error = exc
                logger.warning(
                    "shot %s %s replication attempt %s/%s failed: %s",
                    shot, name, attempt, attempts, exc,
                )
                if attempt < attempts:
                    time.sleep(retry_delay)

    if last_error is not None:
        record = ReplicationRecord(
            requested_ids=requested_ids,
            stage=name, shot=shot, source=source, remote_uri=remote_uri,
            ids=present, occurrence=entry.occurrence,
            product_sha256=product_sha256, state="failed", attempts=made,
            started_at=started_at, error=str(last_error),
        )
        write_record(record, record_path)
        raise ReplicationError(
            f"Could not replicate shot {shot} {name} to {source} after "
            f"{attempts} attempt(s): {last_error}"
        ) from last_error

    replicated = ReplicationRecord(
        requested_ids=requested_ids,
        stage=name, shot=shot, source=source, remote_uri=remote_uri,
        ids=present, occurrence=entry.occurrence,
        product_sha256=product_sha256, state="replicated",
        attempts=made, started_at=started_at, completed_at=_now(),
    )
    if not validate:
        write_record(replicated, record_path)
        logger.info(
            "shot %s %s replicated to %s (%s)", shot, name, source, ", ".join(present)
        )
        return replicated

    try:
        round_trip = _round_trip(
            projected, shot=shot, source=source, ids=present, occurrence=entry.occurrence
        )
    except Exception as exc:  # noqa: BLE001 - the write stands, the check did not
        # The bytes are on the server. Saying only "failed" here would send a
        # rerun back through the upload instead of straight to the comparison.
        write_record(replace(replicated, error=str(exc)), record_path)
        raise

    record = replace(replicated, state="validated", round_trip=round_trip)
    write_record(record, record_path)
    logger.info("shot %s %s replicated to %s (%s)", shot, name, source, ", ".join(present))
    return record


__all__ = [
    "REPLICABLE_STATUSES",
    "REPLICATION_SCHEMA_VERSION",
    "NOTHING_TO_REPLICATE_STATUSES",
    "ProductNotEligibleError",
    "ReplicationError",
    "ReplicationRecord",
    "RoundTripValidationError",
    "StageNotReplicableError",
    "is_reusable",
    "merge_remote_master",
    "read_record",
    "replicate_stage",
    "write_record",
]
