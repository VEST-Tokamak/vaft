"""Access packaged VAFT sample and fixture data."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml

__all__ = [
    "available_samples",
    "data_path",
    "mhd_stability_manifest",
    "mhd_stability_sample",
    "require_repository_sample",
    "sample",
    "sample_camera_visible_frame_paths",
    "sample_file",
    "sample_geqdsk",
    "sample_manifest",
]


def data_path(name: str = "") -> Path:
    """Return an absolute path inside the packaged ``vaft/data`` directory."""
    root = resources.files("vaft.data")
    target = root.joinpath(name) if name else root
    return Path(str(target))


def require_repository_sample(path: Path) -> Path:
    """Return an archived sample path or explain how to obtain it.

    Large reference samples are deliberately kept in the Git repository but
    excluded from PyPI distributions.
    """
    if not path.exists():
        raise FileNotFoundError(
            "This sample dataset is not included in the PyPI distribution. "
            "Clone the VAFT GitHub repository to access the archived samples."
        )
    return path


_SAMPLE_REPRESENTATIONS = frozenset({"omas", "imas"})


def sample_manifest(shot: int) -> dict:
    """Return the validated manifest for one registered reference sample."""
    try:
        shot_number = int(shot)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Sample shot must be an integer, got {shot!r}") from exc

    manifest_path = data_path(f"samples/{shot_number}/manifest.yaml")
    if not manifest_path.is_file():
        available = ", ".join(str(value) for value in available_samples()) or "none"
        raise ValueError(
            f"Unknown VAFT sample shot {shot_number}; available shots: {available}"
        )
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle) or {}
    if int(manifest.get("schema_version", 0)) != 1:
        raise ValueError(f"Invalid sample manifest schema: {manifest_path}")
    if int(manifest.get("shot", -1)) != shot_number:
        raise ValueError(
            f"Sample manifest shot does not match its directory: {manifest_path}"
        )
    representations = manifest.get("representations")
    if not isinstance(representations, dict) or not representations:
        raise ValueError(f"Sample manifest has no representations: {manifest_path}")
    for name, record in representations.items():
        if name not in _SAMPLE_REPRESENTATIONS or not isinstance(record, dict):
            raise ValueError(f"Invalid sample representation {name!r}: {manifest_path}")
        if not record.get("path") or not record.get("sha256"):
            raise ValueError(
                f"Sample representation {name!r} requires path and sha256: {manifest_path}"
            )
        adapters = record.get("compatible_adapters", [name])
        if not isinstance(adapters, list) or not adapters:
            raise ValueError(
                f"Sample representation {name!r} requires compatible_adapters: "
                f"{manifest_path}"
            )
        unsupported = sorted(set(adapters) - _SAMPLE_REPRESENTATIONS)
        if unsupported:
            raise ValueError(
                f"Sample representation {name!r} declares unsupported adapters "
                f"{unsupported}: {manifest_path}"
            )
    return manifest


def available_samples() -> tuple[int, ...]:
    """Return registered sample shot numbers in ascending order."""
    root = data_path("samples")
    if not root.is_dir():
        return ()
    shots = []
    for manifest in root.glob("*/manifest.yaml"):
        try:
            shots.append(int(manifest.parent.name))
        except ValueError:
            continue
    return tuple(sorted(shots))


def sample(shot: int, representation: str = "omas") -> Path:
    """Return an artifact path compatible with the requested data adapter.

    The returned path can be passed to either :func:`vaft.omas.load` or
    :func:`vaft.imas.load`. An exact stored representation is preferred; when
    it is absent, a manifest-declared compatible representation is returned.

    The file is verified against its registered SHA-256. When it is not in the
    checkout (or installed package) it comes from the shared cache, or is
    downloaded once from the published Release
    (:mod:`vaft.data.reference_resolver`; ``VAFT_OFFLINE=1`` forbids that).
    """
    representation_name = str(representation).lower()
    if representation_name not in _SAMPLE_REPRESENTATIONS:
        choices = ", ".join(sorted(_SAMPLE_REPRESENTATIONS))
        raise ValueError(
            f"Unsupported sample representation {representation!r}; expected one of: {choices}"
        )
    manifest = sample_manifest(shot)
    representations = manifest["representations"]
    storage_name = (
        representation_name if representation_name in representations else None
    )
    if storage_name is None:
        storage_name = next(
            (
                name
                for name, record in sorted(representations.items())
                if representation_name in record.get("compatible_adapters", [name])
            ),
            None,
        )
    if storage_name is None:
        choices = ", ".join(
            sorted(
                {
                    adapter
                    for name, record in representations.items()
                    for adapter in record.get("compatible_adapters", [name])
                }
            )
        )
        raise ValueError(
            f"Sample shot {int(shot)} is not compatible with the "
            f"{representation_name!r} adapter; compatible adapters: {choices}"
        )
    record = representations[storage_name]
    from vaft.data import reference_resolver

    try:
        return reference_resolver.resolve(int(shot), str(record["path"])).path
    except reference_resolver.ReferenceUnavailableError as exc:
        if exc.reason not in {"unpublished", "not_released"}:
            raise  # offline, network or cache failure: its own message says what to do
        path = data_path(f"samples/{int(shot)}/{record['path']}")
        if record.get("package") == "repository-only":
            raise reference_resolver.ReferenceUnavailableError(
                _repository_only_message(int(shot), storage_name, path, representations)
                + f" ({exc})",
                exc.reason,
            ) from exc
        raise reference_resolver.ReferenceUnavailableError(
            f"Registered VAFT sample artifact is missing: {path} ({exc})", exc.reason
        ) from exc


def sample_file(shot: int, path: str) -> Path:
    """Return a verified local copy of any file of a registered sample.

    ``path`` is relative to the sample directory, e.g.
    ``"source/pipeline-until-efit.json.gz"``. Files the Release lock or the
    manifest pins are checked against their SHA-256 and, when they are not in
    the checkout, taken from the shared cache or downloaded from the published
    Release (:mod:`vaft.data.reference_resolver`); other files are returned only
    from the checkout. Raises :class:`FileNotFoundError` (a
    ``ReferenceUnavailableError``) when the file is not available.
    """
    from vaft.data import reference_resolver

    return reference_resolver.resolve(int(shot), str(path)).path


def _repository_only_message(
    shot: int, storage_name: str, path: Path, representations: dict
) -> str:
    """Explain a repository-only sample representation that an install lacks.

    Names the missing file and, when another representation of the same shot
    is installed (the OMAS form of 39915 ships in the wheel while its IMAS
    netCDF twin is repository-only since 0.8.0), says which adapter to use.
    """
    media = {
        "imas": "IMAS netCDF",
        "omas": "OMAS JSON",
    }.get(storage_name, storage_name)
    message = (
        f"VAFT sample shot {shot} is a repository-only {storage_name} artifact: "
        f"{path.name} ({media} form) is not included in the PyPI distribution. "
        "Clone the VAFT GitHub repository to access it."
    )
    shipped = sorted(
        name
        for name, other in representations.items()
        if name != storage_name and (path.parent / other["path"]).is_file()
    )
    if shipped:
        message += " The shipped form of this shot loads with " + " or ".join(
            f'representation="{name}" ({representations[name]["path"]})'
            for name in shipped
        ) + "."
    return message


def _require_shipped_fixture(path: Path) -> Path:
    """Return ``path`` or raise a FileNotFoundError that names the unified fixture.

    The unified VEST diagnostics fixture ships in the wheel since 0.8.0, so a
    missing file means an incomplete installation, not a repository-only sample.
    """
    if path.is_file():
        return path
    raise FileNotFoundError(
        f"{path} is missing: the unified VEST diagnostics fixture ships with vaft "
        "(vaft/data/unified/vest_diagnostics); reinstall the package or check the "
        "checkout, it is not a repository-only sample."
    )


def unified_diagnostics_manifest() -> dict:
    """Validate and return the provenance contract for the VEST cross-shot fixture."""
    import hashlib

    root = data_path("unified/vest_diagnostics")
    with _require_shipped_fixture(root / "manifest.yaml").open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    if (
        manifest.get("schema_version") != 1
        or manifest.get("kind") != "cross-shot-diagnostic-fixture"
        or manifest.get("physical_discharge") is not False
        or manifest.get("machine") != "VEST"
        or manifest.get("geometry_reference", {}).get("source_shot") != 39915
        or "shot" in manifest
    ):
        raise ValueError("Invalid cross-shot diagnostic fixture contract")
    for name, source in manifest.get("sources", {}).items():
        if not isinstance(source.get("source_shot"), int) or not all(
            source.get(key) for key in (
                "source_artifact", "source_sha256", "ids", "source_time",
                "processing", "value_kind", "geometry_compatibility",
            )
        ):
            raise ValueError(f"Incomplete provenance for {name}")
    for name, source in manifest.get("geometry_sources", {}).items():
        if "source_shot" in source or not (
            isinstance(source.get("model_reference_shot", source.get("source_model_key")), int)
            and all(source.get(key) for key in (
                "source_artifact", "source_sha256", "ids", "source_time",
                "processing", "value_kind", "geometry_compatibility",
            ))
        ):
            raise ValueError(f"Incomplete model geometry provenance for {name}")
    source_keys = set(manifest.get("sources", {})) | set(manifest.get("geometry_sources", {}))
    for index, record in enumerate(manifest.get("geometry_records", ())):
        if (
            "source_shot" in record
            or not set(record.get("source_keys", ())) <= source_keys
            or not record.get("source_keys")
            or not all(record.get(key) for key in (
                "family", "semantic", "label", "r_m", "z_m", "phi_rad",
                "value_kind", "derivation",
            ))
        ):
            raise ValueError(f"Invalid derived geometry record {index}")
    for calibration in manifest.get("camera_calibration_reference", {}).get("assets", ()):
        file_path = data_path(calibration["path"])
        if hashlib.sha256(file_path.read_bytes()).hexdigest() != calibration["sha256"]:
            raise ValueError("Camera calibration reference checksum mismatch")
    record = manifest["artifact"]
    artifact = root / record["path"]
    if artifact.stat().st_size != record["size"]:
        raise ValueError("Cross-shot diagnostic fixture size mismatch")
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Cross-shot diagnostic fixture checksum mismatch")
    return manifest


def unified_diagnostics_fixture():
    """Load the offline VEST cross-shot fixture as an OMAS ODS."""
    from vaft.omas import load

    manifest = unified_diagnostics_manifest()
    return load(_require_shipped_fixture(data_path("unified/vest_diagnostics") / manifest["artifact"]["path"]))


_MHD_STABILITY_DIR = "samples/39915/mhd_stability"


def mhd_stability_manifest() -> dict:
    """The manifest of the Tutorial 05 MHD-stability sample, validated.

    The sample is the CHEASE -> DCON/RDCON -> GPEC chain of shot 39915 at
    319 ms, mapped to IMAS and stored as OMAS JSON products: one per
    (solver, case, resolution).  The manifest names each product's IDS, the
    check it was accepted on, its SHA-256 and its validation status, and the
    inputs (source g-file, solver revisions, configuration) that regenerate it
    with ``workflow/tutorial_05_mhd_samples/build_mhd_stability_sample.py``.
    Repository-only, like the g-files it was computed from.
    """
    path = require_repository_sample(data_path(f"{_MHD_STABILITY_DIR}/manifest.yaml"))
    with path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle) or {}
    if int(manifest.get("schema_version", 0)) != 1 or manifest.get("kind") != "tutorial-05-mhd-stability-sample":
        raise ValueError(f"not a Tutorial 05 MHD-stability manifest: {path}")
    if manifest.get("status") != "validated":
        raise ValueError(f"the MHD-stability sample is not validated (status {manifest.get('status')!r}): {path}")
    for name, record in (manifest.get("products") or {}).items():
        if not isinstance(record, dict) or not record.get("path") or not record.get("sha256"):
            raise ValueError(f"MHD-stability product {name!r} has no path and sha256: {path}")
    return manifest


def mhd_stability_sample(product: str, *, verify: bool = False):
    """Load one precomputed Tutorial 05 MHD-stability product as an OMAS ODS.

    ``product`` is a key of :func:`mhd_stability_manifest`'s ``products``:
    ``chease_stable``, ``chease_high_ip``, ``dcon_<case>_mpsi<N>``,
    ``rdcon_stable_mpsi<N>``, ``gpec_UP``/``gpec_LOW`` and ``gpec_MID_n1``/``n2``/``n3``.  The ODS carries the
    same IDS a live run maps (``equilibrium``; ``mhd_linear``; ``mhd_linear`` +
    ``ntms``; ``mhd_linear`` + ``coils_non_axisymmetric``), so every reader and
    plot downstream is the one a live run uses.  ``verify=True`` re-hashes the
    file against the manifest first.
    """
    import hashlib

    from vaft.omas import load

    manifest = mhd_stability_manifest()
    products = manifest["products"]
    if product not in products:
        raise KeyError(f"unknown MHD-stability product {product!r}; available: {', '.join(sorted(products))}")
    record = products[product]
    path = require_repository_sample(data_path(f"{_MHD_STABILITY_DIR}/{record['path']}"))
    if verify:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"{path} does not match its manifest sha256")
    # The products carry no DD version of their own; they were mapped under the
    # parent sample's, which the manifest links.
    return load(path, imas_version=sample_manifest(int(manifest["shot"])).get("imas_dd_version"))


def sample_geqdsk(name: str = "efit/g039915.00319"):
    """Load one packaged GEQDSK sample as a :class:`vaft.data.eqdsk.GEQDSK`."""
    from .eqdsk import read_geqdsk

    return read_geqdsk(require_repository_sample(data_path(name)))


def sample_camera_visible_frame_paths(shot: int = 39915) -> list[tuple[float, Path]]:
    """Return ``(time_s, path)`` pairs for packaged FAST-camera sample frames.

    Frames are archived PNGs under ``data/legacy/{shot}_{time_ms}_ms.png`` --
    already-arranged, time-labeled camera frames restricted to the valid
    (non-dark) interval (see
    :func:`vaft.machine_mapping.camera_visible.find_valid_frame_interval`,
    which was applied once at packaging time). Like the large legacy
    digitizer/`.mat` samples, these are Git-repository-only and excluded from
    the PyPI distribution -- see :func:`require_repository_sample`.
    """
    import re

    legacy_dir = require_repository_sample(data_path("legacy"))
    pattern = re.compile(rf"^{int(shot)}_(\d+\.?\d*)_ms\.png$")
    frames: list[tuple[float, Path]] = []
    for path in legacy_dir.glob(f"{int(shot)}_*_ms.png"):
        match = pattern.match(path.name)
        if match:
            frames.append((float(match.group(1)) / 1000.0, path))
    if not frames:
        raise FileNotFoundError(
            f"No packaged camera_visible sample frames found for shot {shot} in "
            f"{legacy_dir}. Clone the VAFT GitHub repository to access archived samples."
        )

    return sorted(frames, key=lambda item: item[0])
